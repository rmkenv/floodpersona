# 🌊 Flood Memory Map

**Unsupervised machine learning pipeline that clusters USGS stream gauges by hydrological behavioral personality — how a watershed remembers and responds to rainfall.**

No API key required. All data is free and public via [USGS NWIS](https://waterservices.usgs.gov/).

---

## What It Does

Most flood analysis is event-focused. This pipeline is behavior-focused.

It pulls 2 years of 15-minute instantaneous discharge data for up to 300 active
USGS stream gauges across all 50 states, engineers 9 behavioral features per gauge,
then uses PCA + K-Means clustering to group watersheds by *how they act* — not
where they are or how big they are.

The result is a national map of **flood personalities**: distinct behavioral archetypes
that reflect the underlying hydrology, land cover, and geology of each watershed.

---

## Flood Personalities

| Personality | Behavior |
|---|---|
| 🔴 **Flashers** | Rapid response, short time-to-peak, fast recession. Urban streams, steep terrain. |
| 🟢 **Slow Risers** | Long lag time, large basin mainstems. Gradual rise and fall. |
| 🔵 **Holders** | Sustained high flows, long peak duration. Wetland or floodplain-influenced. |
| 🟡 **Stable Baseflow** | Groundwater-dominated, low variability, highly predictable. |
| 🟣 **Pulse Driven** | Snowmelt-dominated, high seasonal variability, minimal storm response. |

---

## Dashboard

`dashboard/` is a static site (D3, no framework, no API keys) with a gauge map, a
per-gauge behavioral fingerprint, comparison plots and a sortable table.

**Deploy:** import this repo in Vercel and accept the defaults. `vercel.json` sets the
build, which copies `flood_memory_gauges.geojson` and `flood_memory_meta.json` from
the repo root into the site.

**Update the data:** re-run the pipeline, copy those two files from `./flood_memory`
to the repo root, and push. Vercel redeploys on its own.

**Run locally:** `python3 -m http.server` from the repo root, then open
`http://localhost:8000/dashboard/`.

---

## National Run: Every Active Stream Gauge

`flood_memory_national.py` runs the same nine features on every USGS freshwater
stream gauge that currently reports discharge. It reads the nightly Parquet files
from the USGS Water Data APIs. The original `flood_memory_colab.py` depends on
`waterservices.usgs.gov`, which USGS shuts down on February 22, 2027.

1. Get a free [USGS API key](https://api.waterdata.usgs.gov/signup/) and save it as a
   repository secret named `USGS_API_KEY` (Settings, Secrets and variables, Actions).
2. In the Actions tab, open **National run** and run it. The default is a 200-gauge test.
3. When the test looks right, run it again with the limit set to `0`. The results land on
   a `national-run-...` branch. Merge it to update the dashboard.

What differs from the original script:

- **Same dates for every gauge.** A two-year window ending about six months ago.
- **Hourly flow.** Gauges report every 5 to 60 minutes, which skews flashiness and timing.
- **Log scaling** before clustering, so a few huge rivers don't form their own clusters.
- **Left out:** tidal streams, canals, ditches, dry channels, and gauges with readings for
  less than 60% of the window.

---

## Features Engineered

| Feature | Description |
|---|---|
| Richards-Baker Flashiness Index | Ratio of flow reversals to total flow volume |
| Time-to-Peak | Median hours from rise start to flood peak |
| Recession Rate | Rate of flow decline after peak |
| Peak Duration | Hours above 75th percentile discharge |
| CV of Discharge | Coefficient of variation — overall flow volatility |
| Seasonal Variability | Month-to-month spread in median discharge |
| Base Flow Index | Fraction of flow from groundwater (7-day min method) |
| Mean Discharge | Absolute flow scale (cfs) |
| Event Count | Number of threshold-crossing events in the record |

---

## Pipeline Architecture
