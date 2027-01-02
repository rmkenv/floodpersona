# Results: is wet ground enough to explain why floods cluster?

First and only run of the analysis in `PLAN_wet_ground.md`, January 1, 2027
([run 53225463706](https://github.com/rmkenv/floodpersona/actions/runs/53225463706)).
Nothing was changed after seeing the results.

**Main verdict under the plan's rule: not shown.** The 95% range left over after three
months of rain reaches 0.45, above the 0.25 bar.

**Secondary: flow before the storm is enough.** Its whole range is below the bar.

Share of the flood clustering left over (95% range), 476 basins in the main analysis:

| Analysis | Last 3 days | Plus 3 months | Plus a year | 3 months plus flow before the storm |
|---|---|---|---|---|
| **Main** | 0.87 (0.82 to 0.92) | **0.31 (0.17 to 0.45)** | 0.21 (0.10 to 0.32) | -0.15 (-0.26 to -0.07) |
| Snow included, 609 basins | 0.86 (0.79 to 0.92) | 0.22 (0.09 to 0.34) | 0.14 (0.02 to 0.24) | -0.32 (-0.49 to -0.18) |
| 2 floods a year | 0.87 (0.82 to 0.92) | 0.30 (0.15 to 0.44) | 0.19 (0.06 to 0.31) | -0.15 (-0.31 to -0.02) |
| 4 floods a year | 0.87 (0.81 to 0.93) | 0.34 (0.21 to 0.46) | 0.24 (0.14 to 0.34) | -0.14 (-0.22 to -0.08) |
| 14-day gap | 0.85 (0.76 to 0.94) | 0.40 (0.25 to 0.55) | 0.28 (0.17 to 0.39) | -0.15 (-0.23 to -0.09) |

## Reading this carefully

- Three months of rain account for about 69% of the clustering, up from 13% for the
  last three days.
- The remaining 31% is not evidence that floods prime rivers. Wet ground alone left
  0.34 to 0.41 on made-up rivers when the rain data was 60% off.
- Below zero means the model predicts more clustering than was observed. The method is
  known to lean that way, so read those as "nothing left", not as an effect.
- Flow before the storm reflects everything stored in the basin, including any lasting
  effect of an earlier flood. It shows that the river's state is enough to predict the
  clustering, not what put the river in that state.
