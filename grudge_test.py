"""
Grudge Number: does a river's own recession time matter?

Put this file next to flood_memory_national.py (it reuses that script's USGS
download code), then:

    python grudge_test.py selftest                 # no internet needed
    export USGS_API_KEY=...                        # free: https://api.waterdata.usgs.gov/signup/
    python grudge_test.py fetch                    # gauges in flood_memory_gauges.geojson
    python grudge_test.py analyze

`fetch` can be stopped and restarted. To use other gauges, pass
--sites FILE with one USGS site number per line.

RESULT, January 2027
On 133 USGS gauges the shared clock won and shuffled recession times did as well
as the real ones, so the claim that a river's own recession time matters is
dropped. memory_source_test.py follows up on what remains: why floods cluster.

THE TEST
Floods raise the chance of another flood for a while, and that effect fades
over some number of days. Two clocks for the fading compete:

    own     fade time = k * (this river's recession time)
    shared  fade time = k                (the same for every river)

Each has one free number, k, fitted to all gauges together, plus one shared
strength, so neither has a head start. Season is accounted for in both. The
clock that better explains when floods happened wins. As a check, recession
times are also shuffled between rivers: the real pairing should beat shuffles.

Comparing G between clocks is reported too, but it cannot decide the question.
G changes with the recession time by construction, so a gap between the two
versions will track geology even if the river's own clock means nothing.

OUTPUT (in --work)
    grudge_gauges.csv    one row per gauge, with G for both clocks
    grudge_summary.json  the test result
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import spearmanr

SEED = 42
MIN_COVERAGE = 0.9                            # share of days that need a reading
MIN_FLOODS = 20
SEASON_DAYS = 30                              # smoothing of the flood season
TAUS = np.geomspace(0.5, 730, 60)             # fade times tabulated, days
STRENGTHS = np.r_[0, np.geomspace(0.02, 50, 40)]
SCALES = np.geomspace(0.1, 30, 50)            # k for the own clock


# ── Data ──────────────────────────────────────────────────────────────────────

def load_sites(args):
    if args.sites:
        ids = [s.strip() for s in Path(args.sites).read_text().splitlines() if s.strip()]
        sites = pd.DataFrame({"site_no": ids})
    else:
        if not args.gauges.exists():
            sys.exit(f"{args.gauges} not found. Point --gauges at it, or use --sites.")
        rows = []
        for f in json.loads(args.gauges.read_text())["features"]:
            lon, lat = f["geometry"]["coordinates"][:2]
            p = f["properties"]
            rows.append({"site_no": str(p["site_no"]), "station_nm": p.get("station_nm"),
                         "cluster_name": p.get("cluster_name"), "lon": lon, "lat": lat})
        sites = pd.DataFrame(rows)
    sites = sites.drop_duplicates("site_no")
    if args.limit:
        sites = sites.sample(min(args.limit, len(sites)), random_state=SEED)
    return sites.reset_index(drop=True)


def fetch_one(site, args):
    from flood_memory_national import API, pages
    path = args.work / "daily" / f"{site}.csv"
    if path.exists():
        return "already had"
    location = site if "-" in site else f"USGS-{site}"
    rows = [f["properties"] for f in pages(
        f"{API}/ogcapi/v0/collections/daily/items",
        {"f": "json", "monitoring_location_id": location, "parameter_code": "00060",
         "statistic_id": "00003", "time": f"{args.start}/{args.end}",
         "properties": "time_series_id,time,value", "skipGeometry": "true", "limit": 50000})]
    df = pd.DataFrame(rows, columns=["time_series_id", "time", "value"])
    if len(df):
        # A few sites publish several series. Use the longest.
        df = df[df.time_series_id == df.time_series_id.value_counts().index[0]]
    part = path.with_suffix(".part")          # so a stopped run leaves no half file
    df[["time", "value"]].sort_values("time").to_csv(part, index=False)
    part.replace(path)
    return "downloaded" if len(df) else "no daily flow"


def fetch(args):
    sites = load_sites(args)
    (args.work / "daily").mkdir(parents=True, exist_ok=True)
    sites.to_csv(args.work / "sites.csv", index=False)
    (args.work / "window.json").write_text(json.dumps({"start": args.start, "end": args.end}))
    tally = {}
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(fetch_one, s, args): s for s in sites.site_no}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                result = job.result()
            except Exception as e:
                result = "failed"
                print(f"  {jobs[job]}: {e}")
            tally[result] = tally.get(result, 0) + 1
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} {tally}", flush=True)
    if tally.get("failed") == len(jobs):
        sys.exit("Every download failed.")
    if tally.get("failed"):
        print("Some gauges failed. Run fetch again to retry only those.")


# ── One gauge ─────────────────────────────────────────────────────────────────

def recession_time(q):
    """Days for flow to fall by a factor of e, from the third falling day on."""
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.diff(np.log(np.where(q > 0, q, np.nan)))
    falling = step < 0
    late = step[2:][falling[2:] & falling[1:-1] & falling[:-2]]
    return 1 / np.median(-late) if len(late) >= 50 else np.nan


def find_floods(q, tau, count, gap):
    """(days, sizes) of the `count` largest floods at least `gap` days apart.

    Size is the new water in a rise: the peak minus what would have been left of
    the flow just before it. Ranking by the peak itself would count a small rise
    on top of a receding flood as another flood, which looks like memory in
    rivers that have none.
    """
    v = np.where(np.isfinite(q), q, -np.inf)
    peak = np.flatnonzero((v > np.r_[-np.inf, v[:-1]]) & (v >= np.r_[v[1:], -np.inf]))
    low = np.r_[True, (v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:]), False]   # last day before a rise
    before = np.maximum.accumulate(np.where(low, np.arange(len(v)), 0))[peak]
    start = v[before]
    good = np.isfinite(start) & (before < peak)
    peak, before, start = peak[good], before[good], start[good]
    new = v[peak] - start * np.exp(-(peak - before) / tau)
    taken = np.zeros(len(v), bool)
    days, sizes = [], []
    for i in np.argsort(-new, kind="stable"):
        d = peak[i]
        if len(days) == count:
            break
        if not taken[d]:
            days.append(d)
            sizes.append(new[i])
            taken[max(0, d - gap + 1):d + gap] = True
    order = np.argsort(days)
    return np.array(days, int)[order], np.array(sizes)[order]


def season(doy, floods):
    """Relative flood chance for each day of the year, smoothed around the calendar."""
    grid = np.arange(1, 367)
    away = np.abs(grid[:, None] - doy[floods][None])
    away = np.minimum(away, 366 - away)
    rate = np.exp(-0.5 * (away / SEASON_DAYS) ** 2).sum(1)
    rate = 0.95 * rate / rate.mean() + 0.05
    return rate[doy - 1]


def memory(floods, size, tau, n):
    """What is left each day of all earlier floods."""
    x = np.zeros(n)
    x[floods] = size
    fade = np.exp(-1 / tau)
    return lfilter([0, fade], [1, -fade], x)


def grudge(days, size, tau, span):
    lag = days[None] - days[:, None]
    pairs = np.triu(np.outer(size, size) * np.exp(-np.abs(lag) / tau), 1).sum()
    return span / tau * pairs / size.sum() ** 2


def shuffled_years(floods, doy, year, lookup, years, ok, gap, rng):
    """The same floods on the same calendar dates, each in a random year."""
    out = []
    for f in rng.permutation(floods):
        for _ in range(50):
            d = lookup.get((years[rng.integers(len(years))], doy[f]), -1)
            if d >= 0 and ok[d] and all(abs(d - o) >= gap for o in out):
                break
        else:
            d = f
        out.append(d)
    return np.array(out)          # not sorted: sizes are matched by the caller


def prepare(q, dates, args):
    """(gauge, None), or (None, why it was skipped)."""
    ok = np.isfinite(q)
    if ok.mean() < MIN_COVERAGE:
        return None, "too many missing days"
    if (q[ok] < 0).mean() > 0.01:
        return None, "reverse flow (tidal)"
    tau = recession_time(q)
    if not np.isfinite(tau):
        return None, "no clear recessions"
    floods, water = find_floods(q, tau, int(round(args.per_year * ok.sum() / 365.25)), args.gap)
    if len(floods) < MIN_FLOODS or water.min() <= 0:
        return None, "too few floods"
    size = np.log(water / water.min())
    if not size.sum() > 0:
        return None, "too few floods"
    size = size / size.mean()
    n, doy = len(q), dates.dayofyear.to_numpy()

    # Log-likelihood of the flood dates for every fade time and strength.
    # The gauge's average flood rate cancels out, so it needs no parameter.
    rate = season(doy, floods)
    at_risk = ok.copy()
    for f in floods:
        at_risk[f + 1:f + args.gap] = False
    table = np.empty((len(TAUS), len(STRENGTHS)))
    for i, t in enumerate(TAUS):
        left = memory(floods, size, t, n)
        base, extra = rate[at_risk].sum(), (rate * left)[at_risk].sum()
        table[i] = (np.log1p(np.outer(STRENGTHS, left[floods])).sum(1)
                    - len(floods) * np.log1p(STRENGTHS * extra / base))
    return {"tau": tau, "floods": floods, "size": size, "table": table, "n": n,
            "doy": doy, "year": dates.year.to_numpy(), "ok": ok}, None


# ── All gauges ────────────────────────────────────────────────────────────────

def lookup_table(tables, taus):
    """Each gauge's table at its own fade time (interpolated in log time)."""
    x = np.interp(np.log(taus), np.log(TAUS), np.arange(len(TAUS)))
    lo = np.minimum(x.astype(int), len(TAUS) - 2)
    w = (x - lo)[:, None]
    i = np.arange(len(tables))
    return (1 - w) * tables[i, lo] + w * tables[i, lo + 1]


def best(tables, clock, scales):
    """Fit k and the strength to all gauges. Returns per-gauge gain, k, strength."""
    top = (-np.inf,)
    for k in scales:
        t = np.clip(k * clock, TAUS[0], TAUS[-1])
        ll = lookup_table(tables, t)
        total = ll.sum(0)
        j = int(total.argmax())
        if total[j] > top[0]:
            top = (total[j], ll[:, j], k, STRENGTHS[j])
    return top[1], top[2], top[3]


def compare(tables, taus, region, rng, boots=2000, shuffles=500):
    ones = np.ones(len(taus))
    own, k_own, a_own = best(tables, taus, SCALES)
    shared, k_shared, a_shared = best(tables, ones, TAUS)

    # Neighbouring gauges see the same storms, so whole regions are resampled.
    codes = pd.factorize(region)[0]
    per = lambda v: np.bincount(codes, v)
    draw = rng.multinomial(codes.max() + 1, np.ones(codes.max() + 1) / (codes.max() + 1), boots)
    ci = lambda v: np.percentile(draw @ per(v), [2.5, 97.5])
    diff = own - shared
    mixed = np.array([best(tables, rng.permutation(taus), SCALES)[0].sum() for _ in range(shuffles)])
    p = (1 + (mixed >= own.sum()).sum()) / (1 + shuffles)
    lo, hi = ci(diff)
    memory_lo = max(ci(own)[0], ci(shared)[0])

    if memory_lo <= 0:
        verdict, text = "no_memory", ("No reliable clustering beyond the seasons, so the clocks can't be "
                                      "compared. The Grudge Number has nothing to measure here.")
    elif lo > 0 and p < 0.05:
        verdict, text = "own_clock_wins", ("Each river's own recession time explains flood timing better than "
                                           "one shared clock. The new part of the Grudge Number holds up.")
    elif hi < 0:
        verdict, text = "shared_clock_wins", ("One shared clock explains flood timing better. The new part of "
                                              "the Grudge Number does not hold up.")
    else:
        verdict, text = "inconclusive", ("Floods do cluster, but the data can't separate the clocks. Don't "
                                         "claim that the river's own clock matters.")
    return {
        "verdict": verdict, "meaning": text, "gauges": len(taus), "regions": int(codes.max() + 1),
        "own_minus_shared_loglik": round(float(diff.sum()), 2),
        "own_minus_shared_95ci": [round(float(lo), 2), round(float(hi), 2)],
        "shuffled_clocks_p": round(float(p), 4),
        "own_fade_time_as_multiple_of_recession": round(float(k_own), 2),
        "shared_fade_time_days": round(float(k_shared), 1),
        "own_strength": round(float(a_own), 3), "shared_strength": round(float(a_shared), 3),
        "own_gain_over_no_memory": round(float(own.sum()), 2),
        "shared_gain_over_no_memory": round(float(shared.sum()), 2),
    }, diff


def add_grudge(g, shared_tau, gap, draws, rng):
    """G divided by its average over shuffled years, for both clocks."""
    lookup = {(y, d): i for i, (y, d) in enumerate(zip(g["year"], g["doy"]))}
    years = np.unique(g["year"])
    f, s = g["floods"], g["size"]
    clocks = {"own": g["tau"], "shared": shared_tau}
    null = {c: [] for c in clocks}
    for _ in range(draws):
        order = rng.permutation(len(f))
        moved = shuffled_years(f, g["doy"], g["year"], lookup, years, g["ok"], gap, rng)
        for c, t in clocks.items():
            null[c].append(grudge(moved, s[order], t, g["n"]))
    out = {}
    for c, t in clocks.items():
        raw, mean = grudge(f, s, t, g["n"]), np.mean(null[c])
        out[f"G_{c}"] = raw / mean if mean > 0 else np.nan
        out[f"p_{c}"] = (1 + np.sum(np.array(null[c]) >= raw)) / (1 + draws)
    return out


def report(summary):
    lo, hi = summary["own_minus_shared_95ci"]
    print(f"\nVERDICT: {summary['verdict']}\n{summary['meaning']}\n")
    print(f"  gauges                        {summary['gauges']} in {summary['regions']} regions")
    print(f"  own clock minus shared clock  {summary['own_minus_shared_loglik']} (95% interval {lo} to {hi}; "
          "above 0 favours own)")
    print(f"  chance shuffled clocks do as well  {summary['shuffled_clocks_p']}")
    print(f"  best shared fade time         {summary['shared_fade_time_days']} days")
    print(f"  best own fade time            {summary['own_fade_time_as_multiple_of_recession']} x recession time")


def analyze(args):
    if not (args.work / "sites.csv").exists():
        sys.exit(f"Nothing in {args.work}. Run fetch first.")
    sites = pd.read_csv(args.work / "sites.csv", dtype={"site_no": str})
    window = json.loads((args.work / "window.json").read_text())
    dates = pd.date_range(window["start"], window["end"])
    rng = np.random.default_rng(SEED)
    kept, gauges, skipped = [], [], {}
    for row in sites.to_dict("records"):
        path = args.work / "daily" / f"{row['site_no']}.csv"
        why = "not downloaded"
        if path.exists():
            d = pd.read_csv(path, parse_dates=["time"]).drop_duplicates("time").set_index("time")["value"]
            q = pd.to_numeric(d, errors="coerce").reindex(dates)
            first, last = q.first_valid_index(), q.last_valid_index()
            why = "record too short"
            if first is not None and (last - first).days >= args.min_years * 365.25:
                q = q[first:last]
                g, why = prepare(q.to_numpy(float), q.index, args)
                if g:
                    gauges.append(g)
                    kept.append(row)
                    continue
        skipped[why] = skipped.get(why, 0) + 1
    print(f"{len(gauges)} gauges usable. Skipped: {skipped or 'none'}")
    if len(gauges) < 30:
        sys.exit("Fewer than 30 usable gauges is too few for this test.")
    table = pd.DataFrame(kept)
    if "lon" in table:
        region = (np.floor(table.lon / 5).astype(int).astype(str) + "/"
                  + np.floor(table.lat / 5).astype(int).astype(str))
    else:
        region = table.site_no.str[:4]        # first digits follow the river basin
    taus = np.array([g["tau"] for g in gauges])
    summary, diff = compare(np.stack([g["table"] for g in gauges]), taus, region, rng)

    print("Computing the Grudge Number for each gauge...")
    middle = float(np.exp(np.median(np.log(taus))))
    extra = pd.DataFrame([add_grudge(g, middle, args.gap, args.draws, rng) for g in gauges])
    table = pd.concat([table, pd.DataFrame({
        "recession_days": taus, "floods": [len(g["floods"]) for g in gauges],
        "years": [g["n"] / 365.25 for g in gauges], "own_minus_shared": diff}), extra], axis=1)
    both = table[["G_own", "G_shared"]].dropna()
    summary["rank_agreement_of_G"] = round(float(spearmanr(both.G_own, both.G_shared)[0]), 3)
    summary["settings"] = {"per_year": args.per_year, "gap": args.gap, "min_years": args.min_years, **window}
    summary["skipped"] = skipped
    table.round(4).to_csv(args.work / "grudge_gauges.csv", index=False)
    (args.work / "grudge_summary.json").write_text(json.dumps(summary, indent=2))
    report(summary)
    print(f"  rank agreement of G           {summary['rank_agreement_of_G']} (1 = identical order)")
    print(f"\nSaved grudge_gauges.csv and grudge_summary.json in {args.work}")


# ── Self-test ─────────────────────────────────────────────────────────────────

def fake_river(world, tau, dates, rng, strength=1.5):
    """Daily flow for a river whose floods follow a known rule."""
    n, doy = len(dates), dates.dayofyear.to_numpy()
    season_rate = 1 + 0.7 * np.cos(2 * np.pi * (doy - rng.integers(366)) / 365.25)
    fade = {"own": np.exp(-1 / (2 * tau)), "shared": np.exp(-1 / 20), "none": 0}[world]
    u, left, x = rng.random(n), 0.0, np.zeros(n)
    for d in range(n):
        if u[d] < 2.2 / 365 * season_rate[d] * (1 + strength * left):
            x[d] = 20 * np.exp(rng.exponential(0.5))
            left += 1
        left *= fade
    x += (rng.random(n) < 0.08) * rng.exponential(1.5, n)
    q = lfilter([1], [1, -np.exp(-1 / tau)], x) + 0.02
    return q * np.exp(rng.normal(0, 0.01, n))


def selftest(args):
    rng = np.random.default_rng(args.seed)
    dates = pd.date_range("1984-10-01", "2024-09-30")
    expected = {"own": "own_clock_wins", "shared": "shared_clock_wins", "none": "no_memory"}
    for world, want in expected.items():
        gauges = []
        while len(gauges) < args.rivers:
            tau = np.exp(rng.uniform(np.log(3), np.log(40)))
            g, _ = prepare(fake_river(world, tau, dates, rng), dates, args)
            if g:
                gauges.append(g)
        summary, _ = compare(np.stack([g["table"] for g in gauges]), np.array([g["tau"] for g in gauges]),
                             np.arange(args.rivers) // 5, rng, shuffles=200)
        mark = "ok" if summary["verdict"] == want else "DIFFERENT"
        print(f"made-up rivers, true clock = {world:6s} -> {summary['verdict']:18s} {mark}  "
              f"own-shared {summary['own_minus_shared_loglik']} {summary['own_minus_shared_95ci']}, "
              f"p {summary['shuffled_clocks_p']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download daily flow from USGS")
    f.add_argument("--gauges", type=Path, default=Path("flood_memory_gauges.geojson"))
    f.add_argument("--sites", help="text file of USGS site numbers, used instead of --gauges")
    f.add_argument("--start", default="1984-10-01")
    f.add_argument("--end", default="2024-09-30")
    f.add_argument("--limit", type=int, default=0, help="random sample of this many gauges; 0 = all")
    f.add_argument("--workers", type=int, default=4)
    a = sub.add_parser("analyze", help="run the test")
    a.add_argument("--min-years", type=float, default=25)
    a.add_argument("--draws", type=int, default=200, help="shuffled records per gauge")
    t = sub.add_parser("selftest", help="check the method on made-up rivers")
    t.add_argument("--rivers", type=int, default=240)
    t.add_argument("--seed", type=int, default=SEED)
    for s in (a, t):
        s.add_argument("--per-year", type=float, default=3, help="floods kept per year of record")
        s.add_argument("--gap", type=int, default=7, help="least days between two floods")
    for s in (f, a):
        s.add_argument("--work", type=Path, default=Path("grudge_work"))
    args = parser.parse_args()
    {"fetch": fetch, "analyze": analyze, "selftest": selftest}[args.command](args)


if __name__ == "__main__":
    main()
