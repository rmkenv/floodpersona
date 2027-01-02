# Plan: does flood memory come from the weather or the river?

Written January 1, 2027, before any of the data below was downloaded or analyzed.
The git history shows the order. Changes after the first run go under "Changes",
with the reason.

## Why

Floods cluster: a recent flood makes another more likely, beyond the seasons. In a
trial on 133 USGS gauges (`grudge_test.py`, run 53222526637) the effect faded over
about 29 days, and each river's own recession time did not help explain it. That
trial is why this question is being asked, so it is not evidence for the answer.

Two explanations compete:

- **Weather.** Storms come in runs, and floods follow them.
- **River.** A flood leaves the basin wet, so the same rain does more.

Anand, van der Velde and Berghuijs (preprint, egusphere-2026-5691) conclude that
streamflow memory in Europe comes mainly from catchments rather than weather, and
suggest it could cluster extremes. This tests that suggestion for floods.

## Dropped

The claim that a river's own recession time sets how long flood memory lasts. The
same comparison is repeated here once, on cleaner data, and reported either way.

## Data

CAMELS daily flow and Daymet basin-average weather, October 1980 to September 2014
([Zenodo 15529996](https://zenodo.org/records/15529996), CC BY 4.0). It has 671 US
basins chosen for little human influence. Some of the 133 trial gauges may be in it.

Left out: basins missing over 10% of days, with reverse flow, or with fewer than 20
floods. The main analysis uses basins where under 20% of precipitation falls as snow.

## Method

1. **Floods:** the largest rises in flow, 3 per year of record, at least 7 days
   apart. Size is the new water in the rise, not the height of the peak.
2. **Flood history:** the sum of earlier floods' sizes, fading at one rate shared by
   all basins. The rate is fitted to flood dates and season only.
3. **Excess observed:** flood history on flood days, compared with what the season
   predicts.
4. **Excess predicted from rain:** the same, from a model that knows the season and
   the last three days of rain and snowmelt, and nothing about past floods.
5. **Weather share** = excess predicted from rain / excess observed, over all basins.
   The 95% range comes from resampling the major river regions.

## Decision rule

| Result | Verdict |
|---|---|
| Flood history on flood days under 1.05 times the season's | No clustering to explain |
| Whole 95% range of the weather share above 0.68 | Mostly weather |
| Whole 95% range below 0.50 | Mostly river |
| Anything else | Mixed: can't be ranked |

The bars differ because the method leans toward weather. On made-up rivers where
storms were the only cause, the share came out at 1.14 to 1.18 instead of 1.

## Other analyses

Reported whatever they show. None can change the main verdict.

- All basins, with snowmelt from a simple temperature rule
- 2 and 4 floods a year
- 14-day gap between floods
- Each river's own recession time against one shared fade time

## Checks on made-up rivers

`python memory_source_test.py selftest` covers storms only, soil only, both, and
neither. With both causes the share lands in between.

## What this can't show

- The weather share counts only rain and melt in the last three days. Wet soil left
  by ordinary rain counts as river, and so does a run of low evaporation.
- Three days may be too short for the largest basins.
- Daymet rain is an estimate. Errors in it make weather look weaker than it is.
- The basins are small to medium and all in the contiguous US.

## Changes

None.
