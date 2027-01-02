# Results: does flood memory come from the weather or the river?

First and only run of the analysis in `PLAN_flood_memory.md`, January 1, 2027
([run 53223685311](https://github.com/rmkenv/floodpersona/actions/runs/53223685311)).
Nothing was changed after seeing data.

**Verdict under the plan's rule: mostly river.**

| Analysis | Basins | Fade time (days) | Flood history vs season | Rain predicts | Weather share (95% range) |
|---|---|---|---|---|---|
| **Main** | 476 | 33.3 | 1.61x | 1.08x | **13% (8 to 18)** |
| All basins, snow included | 609 | 23.0 | 1.69x | 1.10x | 14% (8 to 21) |
| 2 floods a year | 476 | 37.7 | 1.64x | 1.08x | 13% (8 to 18) |
| 4 floods a year | 476 | 33.3 | 1.57x | 1.07x | 13% (7 to 19) |
| 14-day gap | 476 | 37.7 | 1.51x | 1.08x | 16% (6 to 25) |

On flood days there is 61% more recent flood history behind a river than the season
predicts. Rain and melt in the last three days account for about 13% of that excess.

**Own recession time:** the shared clock won again (log-likelihood difference -219,
95% range -357 to -76), and shuffled recession times did as well as the real ones
(p = 0.90). The claim stays dropped.

## Reading this carefully

- "River" means everything except rain and melt in the last three days. It includes
  soil left wet by weeks of ordinary rain, wet years, and runs of low evaporation.
  So this does not show that the earlier flood itself primes the river.
- Errors in the Daymet rain estimates make weather look weaker than it is.

## Next question (not yet tested)

With one to three months of earlier rain added to the rain model, does flood history
still matter? If not, past floods only stand in for wet ground. Write that plan
before running it.
