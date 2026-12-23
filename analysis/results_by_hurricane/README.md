# Results for each held-out hurricane

Each row is one hurricane, predicted by models that were trained on the other 16 hurricanes.
Models: R = NeedCast-R (simple ratio), P = NeedCast-P (Poisson regression), T = NeedCast-T (boosted trees, main model), N = NeedCast-N (neural network).
Tests: T1 = Hazus + wind; T2 = + NOAA flood records; T3 = + SVI + SLOSH surge forecast. NeedCast-R uses Hazus only, so it is the same in every test.

## Files

- `storm_totals_off_by.csv`: for each hurricane, actual owner unmet need ($ millions) and how far off each model's storm total was.
  Shown as percent off: 100 x (predicted - actual) / actual. Positive = too high (+100 means twice the actual), negative = too low (-50 means half the actual, -90 means 10 times too low). Rebuilt by `analysis/percent_off_tables.py`.
- `county_ranking_within_storm.csv`: Spearman rank correlation between predicted and actual county unmet need inside each hurricane (1 = counties in exactly the right order). Not available for NeedCast-N, whose county predictions were not saved.
- `by_hurricane_all_models.csv`: everything in one long table (storm totals, percent off, county error and county ranking for R, P and T; storm totals and percent off for N).

Built from `results_unmet/`, `results_unmet_flood/`, `results_unmet_early/` and `results_mlp/` (no new model runs).

## What stands out

- Harvey is too low for every model in every test (5 to 28 times too low); Ian is 2 to 7 times too low.
- For storms where most damage came from wind and surge (Florence, Laura, Michael, Sally, Ida), NeedCast-T's storm totals are within about 2x in every test (1.0x to 2.2x); the other models miss some of them by more.
- The smallest storms (Debby, Hermine, Zeta) are often far too high: with little damage, small absolute errors become big ratios.
- NeedCast-N has the storm total closest to actual most often (6 of 17 hurricanes in each test), but it also has some of the worst misses (Harvey 28x low in Test 1, Fiona 17x high and Michael 14x high in Test 2).
- Within a storm, NeedCast-R ranks counties well for wind storms (Ida 0.91, Michael 0.82, Florence 0.81) but not for Harvey (-0.17), where Hazus estimated $0 for most flooded counties.
