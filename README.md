# NeedCast

**Estimating Unmet Hurricane Housing Need and Assessing Relative Data Importance**

**Live demo:** open `index.html`, or the GitHub Pages link for this repository.

2027 Presidential SI Challenge, Trailblazer Track. Team MBHS-TRAIL, Montgomery Blair High School.

## What it does

After a hurricane, FEMA inspects damaged homes and pays for some repairs. **Owner unmet need** is the inspected damage that FEMA's repair money did not cover. HUD uses unmet need to set recovery funding, but the real numbers take months.

Our tool does two things:

1. **An early estimate:** a county-level estimate of owner unmet need right after a hurricane, from Hazus and wind only, which exist soon after landfall (the demo page's form and `predict_unmet_need.py` without `--flood`; the form's model is exported by `analysis/export_demo_model.py`).
2. **An honest data test:** a fair test of which data that estimate can rely on, and of any new dataset (`test_new_data.py`).

We tested three kinds of data:

- FEMA **Hazus** damage estimates (summed from census tracts to counties) and the storm's maximum wind near land (NOAA IBTrACS) (Test 1),
- **NOAA Storm Events** flood and storm-surge records (Test 2; published months after a storm, so it asks "would flood data help if we had it early?"),
- the **CDC/ATSDR Social Vulnerability Index** and NHC's **SLOSH-based P-Surge storm-surge forecast** (Test 3; both known by landfall).

**What the tool found:** the early estimate is a rough guide (typical county error 17% lower than a simple ratio, but not certainly better), and it is weakest exactly when need is largest: none of the data available by landfall captures flood-driven need. Flood records help a little but come months later. Early flood and rainfall data is what would improve the estimate most, which tells FEMA and HUD which data early estimates need most.

The **data tester** (`analysis/test_new_data.py`) lets anyone run the same test on a new county dataset; see below.

Data: 666 counties from 17 hurricanes, 2012–2022, that have both FEMA Housing Assistance data and a Hazus result. Owners only: FEMA records damage dollars for owners, not renters.

Every result comes from a test where the model never saw that hurricane: each hurricane is held out in turn and the model is trained on the other 16. The rules were written into the scripts before the results were seen.

## Results (each hurricane held out)

| Method | Typical county error | Better than the ratio (95% range) | Ranks counties (Spearman) | Storm totals off by (median) |
|---|---|---|---|---|
| Simple ratio, Hazus only (baseline) | $11.3M | — | 0.63 | 78% |
| Boosted trees, Hazus only (Test 1) | $9.5M | 17% (−27% to 42%) | 0.49 | 79% |
| Neural network (MLP), Hazus only (Test 1) | $9.4M | 17% (−29% to 47%) | 0.41 | 72% |
| Boosted trees, Hazus + NOAA flooding (Test 2) | $8.4M | 26% (−4% to 47%) | 0.57 | 78% |
| Neural network (MLP), Hazus + NOAA flooding (Test 2) | $12.1M | −6% (−97% to 38%) | 0.44 | 65% |
| Boosted trees, Hazus + SVI + SLOSH surge (Test 3) | $9.5M | 16% (−35% to 51%) | 0.42 | 86% |
| Neural network (MLP), Hazus + SVI + SLOSH surge (Test 3) | $11.6M | −3% (−64% to 35%) | 0.37 | 69% |

- Hazus alone does no better than a simple ratio. Adding NOAA flood records cuts county error by about a quarter, though the 95% range still just includes no improvement.
- Inputs known by landfall (Test 3) did not help: large forecast surges (Laura, Michael, over 20 ft) did not mean large unmet need, and Ian (24 ft forecast, $1.06B actual) was still predicted at $147M.
- We also tried a small neural network (MLP, `analysis/run_mlp.py`, settings fixed before running). It matched the boosted trees with Hazus + wind (17% better than the ratio, 95% range −29% to 47%), got worse as inputs were added (Test 2: −6%; Test 3: −3%) because it overfit the 16 training storms, and predicted Harvey at $45M–$93M. Four kinds of model, from a simple ratio to a neural network, all underestimate Harvey 5 to 14 times, which points to the data, not the model.
- Overall, with 17 hurricanes no model can be told apart from the simple ratio. "Did not help" means we found no evidence it helps, not proof that it never could.
- Check: predicting total need (FEMA-inspected damage = aid + unmet need) instead gave nearly identical results (ranks counties 0.51 vs. 0.49; Harvey $2.18B actual, $205M predicted), so the difficulty is in the early damage data, not in how aid is paid out.
- Record flood storms are badly under-predicted: Harvey 2017 had $1.28B of owner unmet need and was predicted at $161M. 95% of Harvey's unmet need was in counties where Hazus estimated under $1M of loss: Hazus's wind-based estimates miss flood damage.

Results for **each held-out hurricane** (every model, every test: storm totals and county ranking) are in `analysis/results_by_hurricane/` (see its README).

### What the model leans on (feature weights)

How much weight the trained boosted-trees model gives each input, measured on hurricanes it never saw: the % rise in held-out county error when that one input is scrambled (replaced with values from random counties), summed over all 17 held-out hurricanes. Bigger = the model relies on it more; negative = scrambling it made predictions slightly better, so on unseen storms it added noise. Bold: 5% or more. (`analysis/feature_weights.py`)

| Input | Test 1 (Hazus + wind) | Test 2 (+ NOAA flood) | Test 3 (+ SVI + surge) |
|---|---|---|---|
| Hazus economic loss ($) | -7.7% | -2.6% | +0.3% |
| Hazus homes affected | 0.0% | +0.2% | -0.9% |
| Hazus homes, minor damage | -3.1% | -0.3% | +1.4% |
| Hazus homes, major damage | +2.9% | **+5.2%** | +2.0% |
| Hazus homes destroyed | -2.5% | -4.9% | +2.8% |
| Hazus displaced households | -0.7% | +2.3% | +0.4% |
| Hazus shelter needs | +2.8% | -0.2% | 0.0% |
| Households in county (county size) | **+23.9%** | **+16.7%** | -1.2% |
| Max wind near land | +1.9% | -0.5% | -5.3% |
| NOAA flood events | — | +0.2% | — |
| NOAA flood damage ($) | — | **+5.9%** | — |
| NOAA surge events | — | -0.1% | — |
| NOAA surge damage ($) | — | +0.5% | — |
| SVI overall | — | — | +1.5% |
| SVI socioeconomic | — | — | -0.4% |
| SVI % age 65+ | — | — | -4.8% |
| SVI % mobile homes | — | — | -0.1% |
| SLOSH surge forecast (ft) | — | — | -2.7% |

- In Tests 1 and 2 the model leans most on **county size** (households), not on Hazus's damage estimate: scrambling Hazus economic loss made predictions slightly *better*.
- NOAA flood damage is one of the two most-used inputs in Test 2, alongside Hazus major damage, after county size.
- In Test 3 the surge forecast, wind and most SVI inputs have negative weights: on unseen hurricanes they added noise.
- With 17 hurricanes these weights are rough, and inputs that move together (like the Hazus columns) can share or swap weight. They show what the model relies on, not what causes unmet need.

## Test your own data

`analysis/test_new_data.py` runs the same fair test on any county dataset: each hurricane held out, the model with and without the new data, compared with the ratio baseline, with 95% ranges from resampling whole hurricanes. It reports how much the new data **adds** on top of Hazus + wind, and whether that is helped, hurt, or no evidence either way.

```
cd analysis
python3 test_new_data.py my_rainfall.csv --name rainfall
```

The CSV needs a `county_fips` column, plus `storm` and `year` if the data is different for each hurricane (like rainfall); without them it is treated as fixed county data (like Census housing counts). Every other number column is tested; `--only col1,col2` picks columns, `--total` tests total need instead. Results go to `analysis/results_new_data/NAME/`.

Check: given Test 2's and Test 3's data, the tester reproduces their results exactly:

| Data tested | Model with it, better than the ratio (95% range) | Added on top of Hazus + wind (95% range) | Verdict |
|---|---|---|---|
| NOAA flood records (Test 2) | +25.5% (−4.3% to +46.7%) | +8.9% (−0.3% to +29.8%) | no evidence either way (just) |
| SVI + SLOSH surge (Test 3) | +16.4% (−35.2% to +50.5%) | −0.2% (−15.1% to +11.5%) | no evidence either way |

Before calling a result an early estimate, check that every column would really exist by landfall.

### Rainfall forecasts (added after the main tests)

We tested NOAA's rainfall forecasts issued about one day before landfall (12:00 UTC the day before first U.S. landfall): each county's average and maximum forecast rain over the next 72 hours (60 hours for Florence and Michael), from WPC's QPF archive (2016-2017 storms) and NDFD rainfall grids (2018-2022 storms). Archives cover 11 of the 17 hurricanes; Debby, Isaac, Sandy, Maria, Fiona and Laura (no forecast file that day) are left blank, as in Test 3. Download script: `analysis/get_rain_forecasts.py`; county values: `analysis/rain_forecast/qpf72_county.csv`; results: `analysis/results_new_data/rain_forecast_qpf72/`.

| Boosted trees, each hurricane held out | Typical county error | Better than ratio (95% range) | Ranks counties | Harvey ($1.28B actual) |
|---|---|---|---|---|
| Hazus + wind (Test 1) | $9.5M | +16.6% (−27.2% to +41.7%) | 0.49 | $111M |
| Hazus + wind + forecast rain | $8.8M | +22.1% (−9.9% to +49.3%) | 0.57 | $146M |

Forecast rain added +5.5% (95% range −6.9% to +23.6%): no evidence either way. It helped most on small storms the model had overestimated (Zeta 10.5x → 2.5x too high, Hermine 16x → 5x) and helped Harvey only a little (11.5x → 8.7x too low), while Ian got worse (3.3x → 5.3x too low). Harris County's forecast (13.2 inches average) was lower than coastal Aransas County's (20.6 inches), where unmet need was far smaller, so county rainfall totals alone do not show where flooding will hurt homes. Compare the positive control below: data that sees the actual damage moves Harvey to 2x; forecast rain moves it to 8.7x.

### Ranking: which data sets add anything? (added after the main tests)

`analysis/rank_data_sets.py` scores every data set the same way (results `analysis/results_ranking/`, figure `figures/data_value_ranking.png`): hold out each hurricane, train on the other 16 with and without the data set, and measure how much the typical county error shrinks compared with Hazus + wind alone. 95% ranges come from resampling whole hurricanes 2,000 times. Both the main model (Poisson trees, aims for the average) and the median-aiming trees are shown.

| Data set | When it exists | Main model | Median-aiming model |
|---|---|---|---|
| FEMA damage counts (positive control) | weeks after | +32.5% (−7.9% to +67.7%) | **+39.4% (+30.6% to +54.7%)** |
| Storm track: distance, hours nearby, speed | hours to days after (forecast version before) | +13.7% (−1.2% to +30.5%) | +1.2% (−2.0% to +5.1%) |
| NOAA flood records (Test 2) | months after | +10.7% (−0.4% to +26.8%) | +0.8% (−0.4% to +2.2%) |
| Rainfall forecast, 72 h (11 storms) | 1 day before | +6.6% (−8.4% to +23.4%) | −1.9% (−5.4% to +1.7%) |
| SVI + surge forecast (Test 3) | before | −0.3% (−16.2% to +17.3%) | −0.6% (−4.1% to +2.4%) |
| FEMA flood-risk scores (NRI) | before (fixed) | −7.2% (−42.1% to +14.0%) | −0.6% (−4.4% to +1.4%) |

Only the FEMA damage counts clearly help, which shows the test can detect useful data when it exists. No data set available before landfall showed a clear gain. The storm-track features (`analysis/track_features/track_county.csv`, from IBTrACS best tracks: distance from each county to the track, hours the storm center spent within 150 km, forward speed and signed distance at closest approach) are the most promising early-ish data: they also cut the median storm-total error from 79% to 54% and raised Harvey from $111M to $207M ($1.28B actual). They use the measured track, so a forecast track would do somewhat worse.

### FEMA flood-risk scores (added after the main tests)

We tested FEMA's National Risk Index (county table, version 1.20, December 2025): inland-flood and coastal-flood expected annual building loss and risk scores (`analysis/flood_risk_nri/nri_flood_county.csv`; results `analysis/results_new_data/nri_flood_risk/`). These are fixed county values, the same for every storm. Caution: the index is built partly from past flood events and losses, including our hurricanes, so it has a head start (leakage) that real early data would not have.

Even so, it added −6.0% (95% range −32.6% to +13.0%): no evidence either way, and Harvey got worse ($111M → $80M). Harris County has the highest possible inland-flood risk score (100), but a fixed risk score cannot say which counties a given storm will flood. Flood risk would need to be combined with storm-specific information (for example, forecast rain over high-risk areas).

### Does any data beat a know-nothing guess? (added after the main tests)

A constant guess of the training hurricanes' median county unmet need (about $1M) has a typical county error of $8.2M, lower than every original model ($8.4M at best). Half the counties have under $1M of unmet need, and the typical county error rewards predicting the median, while our models aim for the average (Poisson loss). Predictive power = 1 − (model error / median-guess error); `analysis/data_value.py` and `analysis/nested_selection.py` (model chosen using only the other 16 hurricanes) give it for each data set: negative for every early-data set with the original models, +22% for the FEMA damage counts.

When the models instead aim for the median (`analysis/run_mlp_median.py`, `analysis/run_median_models.py`; results `analysis/results_median_models/`), three of four beat the median guess clearly:

| Median-aiming model | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| NeedCast-R (ratio chosen for lowest absolute error) | +10.8% (4.6% to 21.1%) | same | same |
| NeedCast-Q (quantile regression) | +11.3% (2.1% to 24.9%) | +11.0% | +11.1% |
| NeedCast-T (absolute-error trees) | +12.8% (2.9% to 26.7%) | +13.5% (3.2% to 27.9%) | +12.3% |
| NeedCast-N (absolute-error network) | +1.7% (−24% to +17%) | −10.7% | −7.7% |
| **Predictive value of the data** (best of Q, T, N in each test) | +12.8% (3.1% to 26.7%) | +13.5% (3.4% to 27.9%) | +12.3% (2.8% to 26.5%) |

So the early data does carry information, but adding flood records or SVI and surge still barely changes it, and Harvey is still predicted at only $40M–$204M. Per-hurricane tables for these models: `analysis/results_median_models/by_hurricane.csv` and `storm_totals_off_by.csv`.

### Independent check of the county data set

`analysis/verify_county_table.py` (results `analysis/results_verify/`). To check that `county_table.csv` was put together correctly, FEMA's original owner records (OpenFEMA `HousingAssistanceOwners` v2, every record for each storm's disaster numbers) were downloaded again in a web browser and added up by county with separate code written in JavaScript, not the Python builder. County names were turned into FIPS codes with the Census Bureau's 2020 county code list instead of FEMA's declaration list. The recount is `analysis/check_copy/fema_owner_recount.csv`; the script compares every county, number by number (dollars to the cent, counts exactly).

| Number | Counties used in the models that match (of 666) |
|---|---|
| Owner home damage (totalDamage) | 666 |
| FEMA repair/replace aid (repairReplaceAmount) | 666 |
| Owner unmet need | 666 |
| Valid registrations | 665 |
| Homes inspected | 665 |

The one difference is Bertie County, NC (Matthew): one registration and one inspection, with no difference in dollars. In 5 Puerto Rico counties after Irma, FEMA's repair aid was larger than the inspected damage; `county_table.csv` sets unmet need to $0 there, as the builder intends. Three rows in `county_table.csv` with no county code (tribal-land records, code ending in 000) are outside the Hazus area and not used in the models. The Hazus numbers were not rechecked this way.

### Predictive value of every data set (added after the main tests)

`analysis/data_value_median.py` (results `analysis/results_data_value/data_value_median_models.csv`). For each data set, the median-aiming NeedCast-Q, -T and -N are trained with each hurricane held out. Predictive value = max over Q, T, N of 1 − (model county error / simple-guess county error); the simple guess (training median for every county) has a county error of $8.22M. 95% ranges take the max within each of 2,000 resamples of whole hurricanes.

| Data | When it exists | County error, Q | County error, T | County error, N | Predictive value (95% range) | Best | Change vs Hazus + wind |
|---|---|---|---|---|---|---|---|
| Hazus + wind only (baseline) | soon after landfall | $7.29M | $7.17M | $8.08M | **+12.8%** (+3.1% to +26.7%) | NeedCast-T | — |
| + FEMA damage counts (positive control) | weeks after landfall | $6.49M | $4.34M | $3.51M | **+57.2%** (+46.9% to +68.4%) | NeedCast-N | +44.4 pts |
| + Storm track | hours to days after (forecast version before) | $7.31M | $7.08M | $7.88M | **+13.8%** (+4.0% to +28.3%) | NeedCast-T | +1.0 pts |
| + NOAA flood records (Test 2) | months after | $7.32M | $7.11M | $9.10M | **+13.5%** (+3.4% to +27.9%) | NeedCast-T | +0.7 pts |
| + Rainfall forecast (72 h) | 1 day before landfall (11 of 17 storms) | $7.28M | $7.30M | $8.24M | **+11.4%** (+3.3% to +24.9%) | NeedCast-Q | −1.4 pts |
| + SVI + surge forecast (Test 3) | before landfall | $7.31M | $7.21M | $8.85M | **+12.3%** (+2.8% to +26.5%) | NeedCast-T | −0.5 pts |
| + FEMA flood-risk scores (NRI) | before landfall (fixed) | $7.30M | $7.21M | $8.55M | **+12.3%** (+2.5% to +26.7%) | NeedCast-T | −0.5 pts |

Only FEMA damage counts raise the predictive value much above Hazus + wind alone; every other data set moves it by about a point or less, and the rainfall forecast, SVI + surge and flood-risk scores slightly lower it.

Rainfall forecast with the original (average-aiming) models (`analysis/rain_original_models.py`, results `analysis/results_data_value/rain_original_models.csv`; same settings as the main tests, each hurricane held out). Power = 1 − (model county error / simple-guess county error, $8.22M); predictive value = best of P, T, N.

| Data | County error, P | County error, T | County error, N | Predictive value (95% range) | Best | Harvey, P / T / N (actual $1.28B) |
|---|---|---|---|---|---|---|
| Hazus + wind only | $11.55M | $9.46M | $9.41M | −14.5% (−46.4% to +10.1%) | NeedCast-N | $139M / $111M / $45M |
| + Rainfall forecast (72 h) | $12.09M | $8.83M | $9.61M | −7.5% (−48.5% to +14.8%) | NeedCast-T | $134M / $146M / $171M |

Forecast rain lowered NeedCast-T's county error by 6.6% (the same result as the ranking table) but raised NeedCast-P's by 4.7% and NeedCast-N's by 2.2%. All three original models still have a larger county error than the simple guess, with or without rain, because they aim for the average while the county error rewards aiming for the median.

Clean check (`analysis/nested_selection_median.py`, results `analysis/results_median_models/nested_predictive_value.csv`): the model for each held-out hurricane is chosen using only the other 16 hurricanes, so picking the best model gives no head start.

| Test | Predictive value, clean (95% range) | Times each model was chosen |
|---|---|---|
| Test 1 | +11.4% (+1.5% to +25.2%) | Q 7, T 10, N 0 |
| Test 2 | +13.5% (+3.2% to +27.9%) | Q 0, T 17, N 0 |
| Test 3 | +11.6% (+1.3% to +25.4%) | Q 4, T 13, N 0 |

### Low / middle / high estimates (added after the main tests)

NeedCast-T trained for the 10th, 50th and 90th percentile (`analysis/run_quantile_ranges.py`; results `analysis/results_quantile_ranges/`). The actual value fell inside the 10th–90th range for only 59–65% of held-out counties (it should be about 80%), and for the biggest 10% of counties about 58% were above the high estimate. For Harvey the counties' high estimates add up to $297M against $1.28B actual, so even an upper bound from early data should never be used to cap aid.

### Positive control: does the method work when the data does capture the damage?

To check that the method itself is not the problem, we gave the data tester three FEMA counts for each county: homeowners who registered, homeowners inspected, and homeowners with more than $30,000 of inspected damage (`analysis/positive_control/fema_damage_counts.csv`, from the same FEMA Housing Assistance data). These counts build up over the weeks after a storm, so they are **not** early data, and they come from the same inspections as unmet need. This is a "best case" check, added after the main tests.

| Boosted trees, each hurricane held out | Typical county error | Ranks counties (Spearman) | Storm totals off by (median) | Storm totals within 1.5× | Harvey ($1.28B actual) |
|---|---|---|---|---|---|
| Hazus + wind (Test 1) | $9.5M | 0.49 | 79% | 5 of 17 | $111M |
| Hazus + wind + FEMA damage counts | $6.4M | **0.94** | **34%** | **11 of 17** | **$626M** |

With inputs that actually see the damage, the same model ranks counties almost perfectly and gets most storm totals within 1.5×, and Harvey goes from 11.5× too low to 2× too low. The method works; what early estimates are missing is early data on where the damage is, especially flooding. (Typical county error improves 44% over the ratio, 95% range −4.6% to +76.4%; Sandy is overestimated 2.5×.) Results: `analysis/results_new_data/positive_control_fema_counts/`.

## Reproduce

```
cd analysis
python3 build_unmet_county.py         # downloads FEMA + Hazus, writes unmet_county/county_table.csv
python3 build_noaa_flood_county.py    # downloads NOAA Storm Events, writes unmet_county/noaa_flood_county.csv
python3 run_unmet_models.py           # Test 1, writes results_unmet/
python3 run_unmet_models.py --flood   # Test 2, writes results_unmet_flood/
python3 build_test3_inputs.py         # CDC SVI (download the 5 county CSVs by hand if CDC's links fail; see the script)
python3 build_psurge_county.py        # NHC P-Surge (SLOSH) surge forecasts -> unmet_county/psurge_county.csv
python3 run_unmet_models.py --early   # Test 3, writes results_unmet_early/
python3 run_unmet_models.py --total   # check: total need (aid + unmet), writes results_total_need/
python3 test_new_data.py unmet_county/noaa_flood_county.csv --name noaa_flood   # data tester, see above
python3 feature_weights.py            # feature weights for Tests 1-3, writes results_feature_weights/
python3 run_mlp.py                    # neural network (MLP) for Tests 1-3, writes results_mlp/
python3 test_new_data.py positive_control/fema_damage_counts.csv --name positive_control_fema_counts   # positive control (not early data)
python3 get_rain_forecasts.py           # downloads NOAA rainfall forecasts (run where NOAA sites are reachable)
python3 test_new_data.py rain_forecast/qpf72_county.csv --name rain_forecast_qpf72   # forecast rainfall test
python3 test_new_data.py flood_risk_nri/nri_flood_county.csv --name nri_flood_risk   # FEMA National Risk Index flood scores
python3 test_new_data.py track_features/track_county.csv --name storm_track   # storm track distance, hours nearby, speed
python3 rank_data_sets.py               # ranking table: every data set scored the same way
python3 data_value_median.py            # predictive value of every data set, median-aiming models (about 15 min)
python3 nested_selection_median.py      # clean model choice for Tests 1-3, median-aiming models (about 60 min)
python3 rain_original_models.py         # original P, T, N with and without forecast rain (about 4 min)
python3 verify_county_table.py          # compares county_table.csv with an independent recount of FEMA's records
python3 data_value.py                    # predictive power of each data set vs a median guess
python3 nested_selection.py              # same, with the model chosen using only the other 16 hurricanes (about 30 min)
python3 run_mlp_median.py                # median-aiming neural network
python3 run_median_models.py             # all four median-aiming models + per-hurricane tables
python3 run_quantile_ranges.py           # low / middle / high estimates and how often they hold
python3 predict_unmet_need.py --hazus NewStorm_Results.csv --wind 110   # new storm, early estimate (add --flood flood.csv once NOAA records exist)
python3 export_demo_model.py          # rebuilds the demo form's model (Hazus + wind), checks it against scikit-learn
```

Needs Python 3 with pandas, numpy, scipy, scikit-learn and requests (and geopandas for the surge script). The downloaded tables are included in `analysis/unmet_county/`, so the models can be re-run without downloading.

## Data (all public)

- FEMA Housing Assistance Program Data, Owners and Renters (OpenFEMA)
- FEMA Disaster Declarations Summaries (OpenFEMA), to match county names to codes
- FEMA Hazus Loss Library (historic hurricane runs)
- NOAA Storm Events Database, and the NWS zone–county correlation file
- NOAA IBTrACS (storm dates and wind)
- CDC/ATSDR Social Vulnerability Index, county files 2014–2022
- NHC Probabilistic Storm Surge (P-Surge, SLOSH) GIS archive, and 2020 Census county boundaries

## Limits

- Owners only; renters' damage dollars are not in the county data.
- 18 counties outside the Hazus study area (about 10% of unmet need, mostly Sandy in New York) are left out.
- 369 NOAA surge events could not be matched to counties (forecast zones have changed since 2012).
- SVI and P-Surge do not cover Puerto Rico or the Virgin Islands; those counties are missing (not zero) in Test 3.
- FEMA's NFIP flood-insurance claims API was offline (both v2 and v3 returned "not found" on Dec 20, 2026), so flood-insurance data could not be checked.
- NOAA damage figures are rough estimates, and NOAA finalizes them months after a storm, so Test 2 explains the gap rather than giving a true early warning.
- Timing: some "early" inputs were not truly available at landfall. IBTrACS wind is the best-track record, finalized after the storm; some Hazus Loss Library runs may have been made or updated after landfall; for 2012 storms the nearest SVI edition is 2014. A real early-warning version must use only forecasts that exist before landfall. These would make an early model worse, not better, so they do not change the finding.

## SI tools

Claude (Anthropic) helped write code and gather sources. Results are reproduced by the scripts here, and the demo page's model was checked against the Python model on all 666 counties.
