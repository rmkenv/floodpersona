"""
Flood Memory Map, national run: every active USGS stream gauge with discharge.

Uses the USGS Water Data APIs and their nightly Parquet files. (The older
flood_memory_colab.py uses waterservices.usgs.gov, which USGS shuts down on
2027-02-22.)

    export USGS_API_KEY=...    # free: https://api.waterdata.usgs.gov/signup/
    python flood_memory_national.py discover
    python flood_memory_national.py features --shard 0 --shards 12
    python flood_memory_national.py cluster

Working files go in --work. `cluster` writes flood_memory_gauges.geojson and
flood_memory_meta.json to --output, which the dashboard reads.
"""

import argparse
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = os.environ.get("USGS_API_BASE", "https://api.waterdata.usgs.gov")
SEED = 42

FEATURES = [
    "flashiness_index", "time_to_peak_hr", "recession_rate", "peak_duration_hr",
    "cv_discharge", "seasonal_variability", "base_flow_index", "mean_discharge", "n_events",
]
# These span orders of magnitude. Clustering them raw lets a few huge rivers
# claim clusters of their own, so they are log-scaled first.
LOG_FEATURES = [f for f in FEATURES if f not in ("recession_rate", "base_flow_index")]

MIN_COVERAGE = 0.6       # share of hours in the window that need a reading
MAX_NEGATIVE = 0.01      # more reverse flow than this means tides, not rain
MAX_GAP_HOURS = 6        # shorter gaps are interpolated

STATES = dict(zip(
    "01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56 60 66 69 72 78".split(),
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY AS GU MP PR VI".split(),
))


# ── USGS access ───────────────────────────────────────────────────────────────

_local = threading.local()


def get(url, params=None, tries=8):
    """GET with the API key. Waits out the hourly rate limit and retries outages."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        if os.environ.get("USGS_API_KEY"):
            _local.session.headers["X-Api-Key"] = os.environ["USGS_API_KEY"]
    failures = 0
    while True:
        try:
            r = _local.session.get(url, params=params, timeout=180)
            if r.status_code == 429:
                wait = r.headers.get("Retry-After", "")
                wait = min(int(wait), 3600) if wait.isdigit() else 300
                print(f"  hourly limit reached, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            if r.status_code < 500:
                r.raise_for_status()
                return r
            error = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            error = type(e).__name__
        failures += 1
        if failures >= tries:
            raise RuntimeError(f"{url.split('?')[0]} failed {tries} times ({error})")
        time.sleep(min(2 ** failures, 60))


def pages(url, params):
    """Every feature of a paged GeoJSON search."""
    while url:
        body = get(url, params).json()
        yield from body["features"]
        url, params = next((l["href"] for l in body["links"] if l["rel"] == "next"), None), None


def discover(args):
    if not os.environ.get("USGS_API_KEY"):
        sys.exit("Set USGS_API_KEY first. Without a key USGS allows too few requests per hour "
                 "for this run. Keys are free: https://api.waterdata.usgs.gov/signup/")
    # Each gauge's "historical" file stops about 150 days ago, so end the window
    # before that: one download per gauge, and the same dates for all of them.
    end = pd.Timestamp(args.end, tz="UTC") if args.end else (
        pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=165)).normalize().replace(day=1)
    start = end - pd.Timedelta(days=args.days)

    print("Finding gauges that report discharge...")
    active = {f["properties"]["monitoring_location_id"] for f in pages(
        f"{API}/ogcapi/v0/collections/latest-continuous/items",
        {"f": "json", "parameter_code": "00060", "time": f"{end:%Y-%m-%dT%H:%M:%SZ}/..", "limit": 50000})}
    print(f"  {len(active)} sites have discharge since {end:%Y-%m-%d}")

    print("Finding their data files...")
    rows = {}
    # ST is freshwater streams. Tidal streams, canals and ditches have other codes.
    for f in pages(f"{API}/stac/v0/search",
                   {"collections": "continuous", "filter": "site_type_code = 'ST'", "limit": 10000}):
        p, asset = f["properties"], f["assets"].get("historical")
        if f["id"] not in active or not asset or not f.get("geometry"):
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        rows[f["id"]] = {
            "location_id": f["id"], "site_no": p["monitoring_location_number"],
            "station_nm": p["monitoring_location_name"],
            "state": STATES.get(p.get("state_code"), p.get("state_name") or ""),
            "drainage_area": p.get("drainage_area"), "lon": lon, "lat": lat, "url": asset["href"],
        }
    df = pd.DataFrame(rows.values())
    if df.empty:
        sys.exit("No gauges found. The USGS catalog may have changed its format.")
    df = df.sort_values("location_id")
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=SEED).sort_values("location_id")
    args.work.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.work / "gauges.csv", index=False)
    (args.work / "run.json").write_text(json.dumps({"start": start.isoformat(), "end": end.isoformat()}))
    print(f"{len(df)} stream gauges in {df.state.nunique()} states and territories, "
          f"{start:%Y-%m-%d} to {end:%Y-%m-%d}")


# ── Features ──────────────────────────────────────────────────────────────────

def read_discharge(content, start, end):
    """Discharge (cfs) from one gauge's Parquet file."""
    df = pd.read_parquet(
        io.BytesIO(content), columns=["time_series_id", "time", "value"],
        filters=[("parameter_code", "==", "00060"), ("time", ">=", start), ("time", "<", end)])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    if df.empty:
        return pd.Series(dtype=float)
    # A few sites publish several discharge series. Use the most complete one.
    df = df[df["time_series_id"] == df["time_series_id"].value_counts().index[0]]
    return df.drop_duplicates("time").set_index("time")["value"].sort_index()


def engineer(raw, start, end):
    """(features, None) for one gauge, or (None, reason) if it can't be used."""
    if raw.empty:
        return None, "no discharge in window"
    if (raw < 0).mean() > MAX_NEGATIVE:
        return None, "reverse flow (tidal)"
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    # Gauges report every 5, 15, 30 or 60 minutes. Hourly means make them comparable.
    q = raw.clip(lower=0).resample("h").mean().reindex(hours)
    if q.notna().mean() < MIN_COVERAGE:
        return None, "too many missing readings"
    gap = q.isna()
    length = gap.groupby((~gap).cumsum()).transform("sum")
    q = q.interpolate(limit_area="inside").where(~gap | (length <= MAX_GAP_HOURS))
    mean = q.mean()
    if not mean > 0:
        return None, "no flow"

    # Events: unbroken runs above the gauge's own 75th percentile.
    v = q.to_numpy()
    above = np.concatenate([[False], v > np.nanquantile(v, 0.75), [False]])
    edges = np.flatnonzero(np.diff(above.astype(int)))
    starts, stops = edges[::2], edges[1::2]
    if not len(starts):
        return None, "constant flow"
    rise = [np.argmax(v[a:b]) + 1 for a, b in zip(starts, stops)]

    daily = q.resample("D").mean()
    drop = -daily.diff().shift(-1) / daily
    falling = drop[(daily > daily.quantile(0.75)) & (drop > 0)]
    monthly = q.resample("MS").median()
    return {
        "flashiness_index": q.diff().abs().sum() / q.sum(),
        "time_to_peak_hr": float(np.median(rise)),
        "recession_rate": falling.median(),
        "peak_duration_hr": float(np.median(stops - starts)),
        "cv_discharge": q.std() / mean,
        "seasonal_variability": monthly.std(),
        "base_flow_index": daily.rolling(7, center=True, min_periods=1).min().where(daily.notna()).sum() / daily.sum(),
        "mean_discharge": mean,
        "n_events": len(starts),
    }, None


def features(args):
    gauges = pd.read_csv(args.work / "gauges.csv", dtype={"site_no": str})
    run = json.loads((args.work / "run.json").read_text())
    start, end = pd.Timestamp(run["start"]), pd.Timestamp(run["end"])
    todo = gauges.iloc[args.shard::args.shards]
    out = args.work / f"features-{args.shard:03d}.csv"

    # Finished gauges are kept, so a stopped run picks up where it left off.
    done = []
    if out.exists():
        old = pd.read_csv(out)
        done = old[old["skipped"].fillna("") != "error"].to_dict("records")
        todo = todo[~todo["location_id"].isin([d["location_id"] for d in done])]
    print(f"Shard {args.shard + 1} of {args.shards}: {len(todo)} gauges to process")

    def one(g):
        try:
            feats, skipped = engineer(read_discharge(get(g.url).content, start, end), start, end)
        except Exception as e:
            print(f"  {g.location_id}: {type(e).__name__}: {e}", flush=True)
            feats, skipped = None, "error"
        return {"location_id": g.location_id, "skipped": skipped, **(feats or {})}

    def save():
        pd.DataFrame(done, columns=["location_id", "skipped", *FEATURES]).to_csv(out, index=False)

    save()
    with ThreadPoolExecutor(args.workers) as pool:
        for i, job in enumerate(as_completed([pool.submit(one, g) for g in todo.itertuples()]), 1):
            done.append(job.result())
            if i % 25 == 0:
                save()
                print(f"  {i}/{len(todo)}", flush=True)
    save()
    print(pd.Series([d["skipped"] if isinstance(d["skipped"], str) else "ok" for d in done]).value_counts().to_string())


# ── Clustering ────────────────────────────────────────────────────────────────

# The README's five archetypes, as signed combinations of z-scored features.
ARCHETYPES = {
    "Flashers": {"flashiness_index": 1, "recession_rate": 1, "time_to_peak_hr": -1, "peak_duration_hr": -1},
    "Slow Risers": {"time_to_peak_hr": 1, "peak_duration_hr": 0.5, "flashiness_index": -1},
    "Holders": {"peak_duration_hr": 1, "time_to_peak_hr": 0.5},
    "Stable Baseflow": {"base_flow_index": 1, "cv_discharge": -1, "flashiness_index": -1},
    "Pulse Driven": {"seasonal_variability": 1, "flashiness_index": -1},
}


def standardize(df):
    x = df[FEATURES].astype(float)
    for f in LOG_FEATURES:
        x[f] = np.log10(x[f].clip(lower=x.loc[x[f] > 0, f].min()))
    x = x.fillna(x.median())
    return (x - x.mean()) / x.std()


def assign_clusters(z):
    """Labels, names and scores. k stops at 5 because there are five archetypes."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    pca = PCA(n_components=0.95, random_state=SEED)
    x = pca.fit_transform(z)
    scores, labels = {}, {}
    for k in range(3, 6):
        labels[k] = KMeans(k, random_state=SEED, n_init=10).fit_predict(x)
        scores[k] = float(silhouette_score(x, labels[k]))
    k = max(scores, key=scores.get)
    centers = z.groupby(labels[k]).median()
    fit = pd.DataFrame({a: sum(centers[f] * w for f, w in ws.items()) for a, ws in ARCHETYPES.items()})
    r, c = linear_sum_assignment(-fit.to_numpy())
    return x, pca, labels[k], {int(fit.index[i]): fit.columns[j] for i, j in zip(r, c)}, scores


def sig(v, digits=4):
    return None if v is None or not np.isfinite(v) else float(f"{v:.{digits}g}")


def cluster(args):
    import umap

    gauges = pd.read_csv(args.work / "gauges.csv", dtype={"site_no": str})
    run = json.loads((args.work / "run.json").read_text())
    parts = sorted(args.work.glob("features-*.csv"))
    if not parts:
        sys.exit("No features found. Run the features step first.")
    feats = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("location_id", keep="last")
    skipped = feats["skipped"].value_counts().to_dict()
    missing = len(gauges) - len(feats) + skipped.get("error", 0)
    print(f"{len(gauges)} gauges, {feats['skipped'].isna().sum()} usable, skipped: {skipped}")
    if missing > 0.05 * len(gauges):
        sys.exit(f"{missing} gauges are missing or failed to download. Re-run the failed shards first.")
    df = gauges.merge(feats[feats["skipped"].isna()], on="location_id").reset_index(drop=True)
    if len(df) < 20:
        sys.exit("Too few usable gauges to cluster.")

    z = standardize(df)
    x, pca, labels, names, scores = assign_clusters(z)
    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(x)
    for k, s in scores.items():
        print(f"  k={k}: silhouette={s:.4f}")
    df["cluster_name"] = pd.Series(labels).map(names)
    print(df["cluster_name"].value_counts().to_string())

    points = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [round(g["lon"], 5), round(g["lat"], 5)]},
        "properties": {
            "site_no": g["site_no"], "location_id": g["location_id"], "station_nm": g["station_nm"],
            "state": g["state"] if isinstance(g["state"], str) else "",
            "cluster": int(labels[i]), "cluster_name": g["cluster_name"],
            **{f: sig(g[f]) for f in FEATURES}, "n_events": int(g["n_events"]),
            "umap_x": sig(float(xy[i, 0])), "umap_y": sig(float(xy[i, 1])),
        },
    } for i, g in enumerate(df.to_dict("records"))]
    meta = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "n_gauges": len(df), "n_clusters": len(names),
        "window_start": run["start"][:10], "window_end": run["end"][:10],
        "days_history": (pd.Timestamp(run["end"]) - pd.Timestamp(run["start"])).days,
        "embedding": "UMAP", "pca_components": int(pca.n_components_),
        "pca_variance_explained": float(pca.explained_variance_ratio_.sum()),
        "silhouette_by_k": scores, "n_candidates": len(gauges), "skipped": skipped,
        "cluster_names": {str(k): v for k, v in sorted(names.items())}, "feature_cols": FEATURES,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "flood_memory_gauges.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": points}, separators=(",", ":"), allow_nan=False))
    (args.output / "flood_memory_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(points)} gauges to {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    d = sub.add_parser("discover", help="list gauges and their data files")
    d.add_argument("--days", type=int, default=730, help="length of the window")
    d.add_argument("--end", help="last day of the window, YYYY-MM-DD (default: about 6 months ago)")
    d.add_argument("--limit", type=int, default=0, help="random sample of this many gauges; 0 = all")
    f = sub.add_parser("features", help="download discharge and compute features")
    f.add_argument("--shard", type=int, default=0)
    f.add_argument("--shards", type=int, default=1)
    f.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("cluster", help="cluster all gauges and write the dashboard files")
    c.add_argument("--output", type=Path, default=Path("."))
    for s in (d, f, c):
        s.add_argument("--work", type=Path, default=Path("national_work"))
    args = p.parse_args()
    {"discover": discover, "features": features, "cluster": cluster}[args.step](args)


if __name__ == "__main__":
    main()
