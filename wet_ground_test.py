"""
Is wet ground enough to explain why floods cluster?

The plan, written before this was run on real data, is in PLAN_wet_ground.md.

    python wet_ground_test.py selftest              # made-up rivers, no internet
    python wet_ground_test.py analyze --zip basin_timeseries_v1p2_metForcing_obsFlow.zip

memory_source_test.py found that the last three days of rain explain little of why
floods cluster. This adds the rain and melt of the three months before that, which
is what wets the ground, and asks how much clustering is left:

    left over = (excess observed - excess predicted) / excess observed

Little left over means wet ground is enough. A lot left over has no clear meaning:
on made-up rivers, rain data that is 60% off or dry spells the rain record doesn't
show leave as much behind as anything else. And floods that leave a lasting mark on
the river look the same as wet ground. So this can't show that floods prime rivers,
and "wet ground is enough" doesn't rule it out.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

import memory_source_test as source
from grudge_test import TAUS, memory

SEED = 42
WINDOWS = [(3, 10), (10, 30), (30, 90)]       # days before today: from, up to
YEAR = [(90, 365)]
ENOUGH = 0.25              # wet ground is enough if the whole 95% range left over is below this


def before(series, start, stop):
    """Total over the days from `start` up to `stop` days ago."""
    c = np.r_[0, np.cumsum(series)]
    day = np.arange(len(series))
    return c[np.maximum(day - start + 1, 0)] - c[np.maximum(day - stop + 1, 0)]


def prepare(q, water, dates, per_year, gap):
    g, why = source.prepare(q, water, dates, per_year, gap)
    if g is None:
        return None, why
    today = np.log1p(before(water, 0, 3))
    wet = lambda w: np.log1p(before(water, *w))
    ground = [wet(w) for w in WINDOWS]
    flow = pd.Series(q).interpolate(limit_direction="both").clip(lower=0).to_numpy()
    flow = np.log(np.r_[np.full(3, flow[0]), flow[:-3]] + 0.01 * flow.mean())
    risk = g["at_risk"]
    with_squares = lambda cols: np.column_stack(
        [v for c in cols for v in (c, c ** 2, c * today)])[risk]
    g["recent"] = g.pop("x")
    g["ground"] = with_squares(ground)
    g["year"] = with_squares([wet(w) for w in YEAR])
    g["flow"] = with_squares([flow])
    return g, None


MODELS = {"last 3 days": ["recent"], "plus 3 months": ["recent", "ground"],
          "plus a year": ["recent", "ground", "year"], "plus flow before the rain": ["recent", "ground", "flow"]}


def _excess(job):
    g, tau = job
    rows = [source.excess({**g, "x": np.hstack([g[p] for p in parts])}, tau) for parts in MODELS.values()]
    return [rows[0][0], rows[0][2]] + [r[1] for r in rows]


def compare(gauges, region, rng, pool, boots=2000):
    tables = np.stack([g["table"] for g in gauges])
    tau = TAUS[np.unravel_index(tables.sum(0).argmax(), tables.shape[1:])[0]]
    keep = ("rate", "y", "floods", "size", "n", "at_risk", "recent", "ground", "year", "flow")
    sums = np.array(list(pool.map(_excess, [({k: g[k] for k in keep}, tau) for g in gauges], chunksize=4)))
    codes = pd.factorize(region)[0]
    k = codes.max() + 1
    draw = rng.multinomial(k, np.ones(k) / k, boots) @ np.stack([sums[codes == c].sum(0) for c in range(k)])
    total = sums.sum(0)
    ci = lambda v: [round(float(c), 3) for c in np.percentile(v, [2.5, 97.5])]
    left = lambda t, i: (t[..., 0] - t[..., i]) / (t[..., 0] - t[..., 1])
    out = {"basins": len(gauges), "regions": int(k), "fade_time_days": round(float(tau), 1),
           "flood_history_vs_season": round(float(total[0] / total[1]), 3),
           "left_over": {name: {"share": round(float(left(total, i)), 3), "95ci": ci(left(draw, i))}
                         for i, name in enumerate(MODELS, 2)}}
    _, hi = out["left_over"]["plus 3 months"]["95ci"]
    if ci(draw[:, 0] / draw[:, 1])[0] <= source.MIN_EXCESS:
        out.update(verdict="no_memory", meaning="No reliable flood clustering beyond the seasons.")
    elif hi < ENOUGH:
        out.update(verdict="wet_ground_is_enough", meaning="Rain and melt over three months account for most "
                                                           "of the clustering.")
    else:
        out.update(verdict="not_shown", meaning="Wet ground, as measured by rain, does not account for enough. "
                                                "Errors in the rain data could cause this by themselves.")
    flow_hi = out["left_over"]["plus flow before the rain"]["95ci"][1]
    out["flow_before_the_rain_is_enough"] = bool(flow_hi < ENOUGH)
    return out


def run(basins, per_year, gap, rng, pool):
    gauges, regions, skipped = [], [], {}
    for _, region, dates, q, water, _ in basins:
        g, why = prepare(q, water, dates, per_year, gap)
        if g:
            gauges.append(g)
            regions.append(region)
        else:
            skipped[why] = skipped.get(why, 0) + 1
    return {**compare(gauges, np.array(regions), rng, pool), "skipped": skipped}


def analyze(args):
    args.work.mkdir(parents=True, exist_ok=True)
    print("Reading CAMELS...", flush=True)
    basins = list(source.read_camels(args.zip))
    rainy = [b for b in basins if b[5] < source.MAX_SNOW]
    print(f"{len(basins)} basins, {len(rainy)} with under {source.MAX_SNOW:.0%} snow", flush=True)
    results = {}
    with ProcessPoolExecutor() as pool:
        for name, group, per_year, gap in [
                ("main", rainy, 3, 7), ("all basins, snow included", basins, 3, 7), ("2 floods a year", rainy, 2, 7),
                ("4 floods a year", rainy, 4, 7), ("14-day gap", rainy, 3, 14)]:
            results[name] = run(group, per_year, gap, np.random.default_rng(SEED), pool)
            print(f"\n{name.upper()}: {results[name]['verdict']}\n{json.dumps(results[name])}", flush=True)
    (args.work / "wet_ground.json").write_text(json.dumps(results, indent=2))


# ── Self-test ─────────────────────────────────────────────────────────────────

def fake_basin(scar, error, dates, rng, storms=0.4, drying=0.0):
    """(flow, estimated water). Wet soil always sheds more rain.

    scar: how much a flood itself raises runoff for about a month afterwards.
    error: how wrong the rain estimate is, day by day and for weeks at a time.
    drying: slow swings in evaporation that no rain record shows.
    """
    n, doy = len(dates), dates.dayofyear.to_numpy()
    slow = lambda days: lfilter([np.sqrt(1 - np.exp(-2 / days))], [1, -np.exp(-1 / days)], rng.normal(size=n))
    cycle = np.cos(2 * np.pi * (doy - rng.integers(366)) / 365.25)
    spell = storms * slow(25)
    wet = rng.random(n) < np.clip(0.3 * np.exp(0.35 * spell + 0.2 * cycle), 0, 0.95)
    water = wet * rng.gamma(0.7, 12, n) * np.exp(0.45 * spell + 0.2 * cycle)
    room, loss = rng.uniform(60, 150), 1 / rng.uniform(20, 40)
    keep = np.exp(-loss * np.exp(0.3 * cycle + drying * slow(90)))
    runoff, store, mark, big = np.zeros(n), 0.0, 0.0, np.quantile(water, 0.99) * 0.3
    for d in range(n):
        runoff[d] = water[d] * min((0.03 + 0.9 * (store / room) ** 2) * (1 + scar * mark), 0.95)
        store = min(store + water[d] - runoff[d], room) * keep[d]
        mark = (mark + (runoff[d] > big)) * np.exp(-1 / 30)
    quick, slower = np.exp(-1 / rng.uniform(1.2, 5)), np.exp(-1 / rng.uniform(20, 60))
    q = (0.7 * (1 - quick) * lfilter([1], [1, -quick], runoff)
         + 0.3 * (1 - slower) * lfilter([1], [1, -slower], runoff))
    seen = water * np.exp(error * rng.normal(size=n) + 0.5 * error * slow(30))
    return (q + 0.01) * np.exp(rng.normal(0, 0.02, n)), seen


CASES = [("wet ground, perfect rain data", dict(scar=0, error=0)),
         ("wet ground, rain data 30% off", dict(scar=0, error=0.3)),
         ("wet ground, rain data 60% off", dict(scar=0, error=0.6)),
         ("wet ground, hidden dry spells", dict(scar=0, error=0.3, drying=0.4)),
         ("floods leave a small mark", dict(scar=0.5, error=0.3)),
         ("floods leave a big mark", dict(scar=2, error=0.3))]


def selftest(args):
    dates = pd.date_range(source.START, source.END)
    with ProcessPoolExecutor() as pool:
        for name, settings in CASES:
            rng = np.random.default_rng(args.seed)
            basins = [(str(i), str(i // 10), dates, *fake_basin(**settings, dates=dates, rng=rng), 0.0)
                      for i in range(args.rivers)]
            r = run(basins, 3, 7, rng, pool)
            left = ", ".join(f"{k} {v['share']:.2f}" for k, v in r["left_over"].items())
            print(f"{name:30s} -> {r['verdict']:20s} {r['left_over']['plus 3 months']['95ci']} "
                  f"flood history {r['flood_history_vs_season']}x | left over: {left}", flush=True)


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
