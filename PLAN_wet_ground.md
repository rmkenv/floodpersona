# Plan: is wet ground enough to explain why floods cluster?

Written January 1, 2027, after `RESULTS_flood_memory.md` and before this analysis was
run on real data. The data itself has been used once, for that first analysis.
Changes after the first run go under "Changes", with the reason.

## Why

The first analysis found 61% more flood history behind a flood than the season
predicts, and only 13% of that excess came from rain and melt in the last three days.
The obvious explanation for the rest is ground wetted by earlier rain.

## The question this does not answer

The original question was whether a past flood still matters once earlier rain is
accounted for. Tests on made-up rivers showed this method can't tell:

| Made-up rivers | Left over after three months of rain |
|---|---|
| Wet ground only, perfect rain data | 0.01 to 0.02 |
| Wet ground only, rain data 30% off | 0.11 to 0.17 |
| Wet ground only, rain data 60% off | 0.34 to 0.41 |
| Wet ground only, dry spells the rain record misses | 0.38 to 0.39 |
| Floods leave a small mark on the river | 0.17 to 0.23 |
| Floods leave a big mark on the river | 0.16 to 0.18 |

Rivers with a real mark fall inside the range that bad rain data produces alone. So
"floods prime rivers" was removed as a possible verdict before running.

## Method

Same data, floods, flood history and resampling as `PLAN_flood_memory.md`. The rain
model is extended in steps, and each step reports the share of the excess left over:

1. Last three days of rain and melt (the first analysis)
2. **Plus days 4 to 10, 11 to 30 and 31 to 90 (main)**
3. Plus days 91 to 365
4. Step 2 plus the river's own flow three days earlier

Each earlier period can raise flood chances by itself and by making the current rain
count for more.

## Decision rule

| Whole 95% range left over at step 2 | Verdict |
|---|---|
| Below 0.25 | Wet ground is enough |
| Anything else | Not shown, and rain errors could be why |

Step 4 is judged by the same 0.25 bar and reported separately: is flow before the
storm enough?

## Other analyses

Snowy basins included, 2 and 4 floods a year, and a 14-day gap. Reported whatever they
show. None can change the main verdict.

## Changes

None.
