"""
Does flood memory come from the weather or from the river?

The plan, written before any real data was analyzed, is in PLAN_flood_memory.md.

    python memory_source_test.py selftest            # made-up rivers, no internet
    python memory_source_test.py analyze --zip basin_timeseries_v1p2_metForcing_obsFlow.zip

The zip is the CAMELS dataset (3.4 GB, CC BY 4.0), which has daily flow and
basin-average weather for 671 US basins with little human influence:
https://zenodo.org/records/15529996

THE IDEA
Floods cluster when, on flood days, there is more recent flooding behind the
river than the season alone predicts. Call that the excess. A second model, given
the season and the rain and snowmelt of the last three days but nothing about past
floods, predicts how much excess there should be if floods cluster only because
storms do.

    weather share = excess predicted from rain / excess observed

What is left over means the same rain does more after a flood: the river is primed.
"""

import argparse
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

import grudge_test as grudge
from grudge_test import STRENGTHS as TABLE_STRENGTHS
from grudge_test import TAUS, find_floods, memory, recession_time, season

SEED = 42
MIN_EXCESS = 1.05        # below 5% more flood history than the season predicts, call it no clustering
# On made-up rivers the weather share comes out up to 0.18 too high, so a weather
# verdict has to clear a higher bar than a river one.
WEATHER_BAR, RIVER_BAR = 0.68, 0.5
MAX_SNOW = 0.2             # main analysis: share of precipitation falling as snow
MELT = 3.0                 # mm per day per degree C above freezing
START, END = "1980-10-01", "2014-09-30"


# ── Data ──────────────────────────────────────────────────────────────────────

def water_input(rain, temp):
    """(rain plus snowmelt per day, share of precipitation that fell as snow)."""
    snow = np.where(temp < 0, rain, 0)
    out, pack = rain - snow, 0.0
    for d in range(len(rain)):
        pack += snow[d]
        melt = min(pack, MELT * max(temp[d], 0))
        pack -= melt
        out[d] += melt
    return out, snow.sum() / max(rain.sum(), 1e-9)


def read_camels(path):
    """Yields (basin, region, dates, flow, water, snow share)."""
    dates = pd.date_range(START, END)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if "__MACOSX" not in n]
        weather = {Path(n).name[:8]: n for n in names
                   if "/basin_mean_forcing/daymet/" in n and n.endswith("_forcing_leap.txt")}
        flows = {Path(n).name[:8]: n for n in names
                 if "/usgs_streamflow/" in n and n.endswith("_streamflow_qc.txt")}
        if not weather or not flows:
            raise SystemExit("The zip does not look like the CAMELS time series file.")
        for basin in sorted(set(weather) & set(flows)):
            f = pd.read_csv(io.BytesIO(z.read(flows[basin])), sep=r"\s+", header=None,
                            usecols=[1, 2, 3, 4], names=["_", "year", "month", "day", "q", "flag"])
            f.index = pd.to_datetime(f[["year", "month", "day"]])
            q = f.q.where(f.q >= 0).reindex(dates).to_numpy(float)
            w = pd.read_csv(io.BytesIO(z.read(weather[basin])), sep=r"\s+", skiprows=4, header=None)
            w.index = pd.to_datetime(dict(year=w[0], month=w[1], day=w[2]))
            w = w[~w.index.duplicated()].reindex(dates)
            rain, temp = w[5].interpolate().bfill().ffill(), (w[8] + w[9]).div(2).interpolate().bfill().ffill()
            if rain.isna().any() or temp.isna().any():
                continue
            water, snow = water_input(rain.to_numpy(float), temp.to_numpy(float))
            yield basin, Path(flows[basin]).parent.name, dates, q, water, snow


# ── One basin ─────────────────────────────────────────────────────────────────

def prepare(q, water, dates, per_year, gap):
    """(basin, None), or (None, why it was skipped)."""
    g, why = grudge.prepare(q, dates, argparse.Namespace(per_year=per_year, gap=gap))
    if g is None:
        return None, why
    lag = [np.log1p(np.r_[np.zeros(k), water[:len(water) - k]]) for k in range(3)]
    total = np.log1p(sum(np.r_[np.zeros(k), water[:len(water) - k]] for k in range(3)))
    x = np.column_stack(lag + [total] + [v ** 2 for v in lag + [total]])
    at_risk = g["ok"].copy()
    # The gap rule keeps the larger of two close peaks, so no second flood can be
    # recorded within `gap` days on either side.
    for f in g["floods"]:
        at_risk[max(0, f - gap + 1):f] = False
        at_risk[f + 1:f + gap] = False
    at_risk[g["floods"]] = True
    rate = season(g["doy"], g["floods"])
    is_flood = np.zeros(len(q), bool)
    is_flood[g["floods"]] = True
    g.update(x=x[at_risk], rate=rate[at_risk], y=is_flood[at_risk], at_risk=at_risk)
    return g, None


def excess(g, tau):
    """Flood history on flood days: (observed, predicted from rain, predicted from season)."""
    x = (g["x"] - g["x"].mean(0)) / (g["x"].std(0) + 1e-9)
    x = np.column_stack([np.ones(len(x)), x])
    ridge = np.r_[0, np.full(x.shape[1] - 1, 1.0)]
    y, rate, offset = g["y"], g["rate"], np.log(g["rate"])
    history = memory(g["floods"], g["size"], tau, g["n"])[g["at_risk"]]

    # Logistic, because on the wettest days a flood is close to certain.
    def score(b):
        eta = np.clip(offset + x @ b, -30, 30)
        return (eta[y].sum() - np.logaddexp(0, eta).sum() - 0.5 * (ridge * b * b).sum(),
                1 / (1 + np.exp(-eta)))

    b = np.zeros(x.shape[1])
    b[0] = np.log(y.sum() / rate.sum())
    goal, p = score(b)
    for _ in range(60):
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + np.diag(ridge + 1e-9),
                               x.T @ (y - p) - ridge * b)
        size = 1.0
        while size > 1e-6:
            new, p_new = score(b + size * step)
            if new >= goal:
                break
            size /= 2
        else:
            break
        b, gain, goal, p = b + size * step, new - goal, new, p_new
        if gain < 1e-6:
            break
    return history[y].sum(), p @ history, rate @ history * y.sum() / rate.sum()


def _excess(job):
    return excess(*job)


# ── All basins ────────────────────────────────────────────────────────────────

def compare(gauges, region, rng, boots=2000, pool=None):
    tables = np.stack([g["table"] for g in gauges])                  # basin x fade time x strength
    i, j = np.unravel_index(tables.sum(0).argmax(), tables.shape[1:])
    tau = TAUS[i]
    jobs = [(g, tau) for g in gauges]
    sums = np.array(list(pool.map(_excess, jobs, chunksize=4) if pool else map(_excess, jobs)))

    # Whole regions are resampled, because neighbouring basins share storms.
    codes = pd.factorize(region)[0]
    k = codes.max() + 1
    draw = rng.multinomial(k, np.ones(k) / k, boots)
    seen, rain, calendar = (draw @ np.stack([sums[codes == c].sum(0) for c in range(k)])).T
    ci = lambda v: [round(float(c), 3) for c in np.percentile(v, [2.5, 97.5])]
    s, r, c = sums.sum(0)
    out = {"basins": len(gauges), "regions": int(k), "fade_time_days": round(float(tau), 1),
           "strength": round(float(TABLE_STRENGTHS[j]), 3),
           "flood_history_vs_season": round(float(s / c), 3), "flood_history_vs_season_95ci": ci(seen / calendar),
           "rain_predicts": round(float(r / c), 3), "rain_predicts_95ci": ci(rain / calendar)}
    if out["flood_history_vs_season_95ci"][0] <= MIN_EXCESS:
        out.update(verdict="no_memory", meaning="No reliable flood clustering beyond the seasons.")
        return out
    share = ci((rain - calendar) / (seen - calendar))
    out.update(weather_share=round(float((r - c) / (s - c)), 3), weather_share_95ci=share)
    if share[0] > WEATHER_BAR:
        out.update(verdict="mostly_weather", meaning="Recent rain and melt explain most of the clustering.")
    elif share[1] < RIVER_BAR:
        out.update(verdict="mostly_river", meaning="Most of the clustering remains after allowing for recent rain "
                                                   "and melt: the same rain does more after a flood.")
    else:
        out.update(verdict="mixed", meaning="Weather and river can't be ranked with this data.")
    return out


def run(basins, per_year, gap, rng, pool):
    gauges, regions, skipped = [], [], {}
    for basin, region, dates, q, water, snow in basins:
        g, why = prepare(q, water, dates, per_year, gap)
        if g:
            g["basin"], g["snow"] = basin, snow
            gauges.append(g)
            regions.append(region)
        else:
            skipped[why] = skipped.get(why, 0) + 1
    result = compare(gauges, np.array(regions), rng, pool=pool)
    result["skipped"] = skipped
    return result, gauges, np.array(regions)


def analyze(args):
    args.work.mkdir(parents=True, exist_ok=True)
    print("Reading CAMELS...", flush=True)
    basins = list(read_camels(args.zip))
    rainy = [b for b in basins if b[5] < MAX_SNOW]
    print(f"{len(basins)} basins, {len(rainy)} with under {MAX_SNOW:.0%} snow", flush=True)
    results = {}
    with ProcessPoolExecutor() as pool:
        plan = [("main", rainy, 3, 7), ("all basins, snow included", basins, 3, 7),
                ("2 floods a year", rainy, 2, 7), ("4 floods a year", rainy, 4, 7),
                ("14-day gap", rainy, 3, 14)]
        for name, group, per_year, gap in plan:
            rng = np.random.default_rng(SEED)
            r, gauges, regions = run(group, per_year, gap, rng, pool)
            if name == "main":
                clock, _ = grudge.compare(np.stack([g["table"] for g in gauges]),
                                          np.array([g["tau"] for g in gauges]), regions, rng)
                r["own_recession_clock"] = clock
            results[name] = r
            print(f"\n{name.upper()}: {r['verdict']}\n{json.dumps(r, indent=2)}", flush=True)
    (args.work / "memory_source.json").write_text(json.dumps(results, indent=2))


# ── Self-test ─────────────────────────────────────────────────────────────────

def fake_basin(storms, soil, dates, rng):
    """(flow, water). storms: how strongly storms come in runs. soil: how much wet soil boosts runoff."""
    n, doy = len(dates), dates.dayofyear.to_numpy()
    cycle = np.cos(2 * np.pi * (doy - rng.integers(366)) / 365.25)
    fade = np.exp(-1 / 25)
    spell = storms * lfilter([np.sqrt(1 - fade ** 2)], [1, -fade], rng.normal(size=n))
    wet = rng.random(n) < np.clip(0.3 * np.exp(0.35 * spell + 0.2 * cycle), 0, 0.95)
    water = wet * rng.gamma(0.7, 12, n) * np.exp(0.45 * spell + 0.2 * cycle)
    runoff, store = np.zeros(n), 0.0
    room, drain = rng.uniform(60, 150), np.exp(-1 / rng.uniform(20, 40))
    for d in range(n):
        runoff[d] = water[d] * min((1 - soil) * 0.3 + soil * (0.03 + 0.9 * (store / room) ** 2), 0.95)
        store = min(store + water[d] - runoff[d], room) * drain
    quick, slow = np.exp(-1 / rng.uniform(1.2, 5)), np.exp(-1 / rng.uniform(20, 60))
    q = 0.7 * (1 - quick) * lfilter([1], [1, -quick], runoff) + 0.3 * (1 - slow) * lfilter([1], [1, -slow], runoff)
    return (q + 0.01) * np.exp(rng.normal(0, 0.02, n)), water


def selftest(args):
    dates = pd.date_range(START, END)
    cases = [("storms only", 1, 0, "mostly_weather"), ("soil only", 0, 1, "mostly_river"),
             ("mostly soil", 0.4, 1, None), ("both", 1, 1, None), ("neither", 0, 0, "no_memory")]
    with ProcessPoolExecutor() as pool:
        for name, storms, soil, want in cases:
            rng = np.random.default_rng(args.seed)
            basins = [(str(i), str(i // 10), dates, *fake_basin(storms, soil, dates, rng), 0.0)
                      for i in range(args.rivers)]
            r, _, _ = run(basins, 3, 7, rng, pool)
            mark = "" if want is None else ("ok" if r["verdict"] == want else "DIFFERENT")
            print(f"made-up rivers, cause = {name:12s} -> {r['verdict']:15s} {mark:9s} fade {r['fade_time_days']} d, "
                  f"flood history {r['flood_history_vs_season']}x season, rain predicts {r['rain_predicts']}x, "
                  f"weather share {r.get('weather_share')} {r.get('weather_share_95ci', '')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="run the planned analysis on CAMELS")
    a.add_argument("--zip", type=Path, required=True)
    a.add_argument("--work", type=Path, default=Path("memory_work"))
    t = sub.add_parser("selftest", help="check the method on made-up rivers")
    t.add_argument("--rivers", type=int, default=150)
    t.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    {"analyze": analyze, "selftest": selftest}[args.command](args)


if __name__ == "__main__":
    main()
