# NeedCast

**Estimating Unmet Hurricane Housing Need and Assessing Relative Data Importance**

**Live demo:** open `index.html`, or the GitHub Pages link for this repository.

2027 Presidential SI Challenge, Trailblazer Track. Team MBHS-TRAIL, Montgomery Blair High School.

## What it does

After a hurricane, FEMA inspects damaged homes and provides funds for some repairs. **Owner unmet need** is the part of the inspected damage that FEMA's repair money did not cover. HUD uses unmet need to decide how much to fund for recovery, but the real figures take many months to become available.

Our system provides:

1. **An early estimate:** an estimate of owner unmet need for each county soon after a hurricane, based on Hazus and wind information (both available soon after a hurricane makes landfall). This is provided by the `predict_unmet_need.py` script (without the `--flood` option) and by the demo page's form, whose model is exported by `analysis/export_demo_model.py`.
2. **A fair evaluation:** a test of which data can support the early estimate, which can also assess any new data (`test_new_data.py`).

Three kinds of data were evaluated:

- FEMA **Hazus** damage information (summed from census tracts to counties) and the storm's maximum wind near land (NOAA IBTrACS) (Test 1),
- **NOAA Storm Events** flood and storm-surge information (Test 2; published months after a storm, so it asks "would flood data help if we had it early?"),
- the **CDC/ATSDR Social Vulnerability Index** and NHC's **SLOSH-based P-Surge storm-surge forecast** (Test 3; both known by landfall).

**What we found:** the early estimate is a general guide (typically 17% better than a simple ratio, but not certainly better), and it performs worst where unmet need is greatest. None of the data available at landfall captures flood-driven unmet need. Flood information helps a little but comes months later. Early flood and rain information would help most to improve the early estimate, which tells FEMA and HUD which data they most need for early estimates.

Anyone can use the **data tester** (`analysis/test_new_data.py`) to run the same evaluation on a new county dataset; details below.

**Data:** 666 counties from 17 hurricanes (2012 to 2022) with both FEMA Housing Assistance data and a Hazus result. Owners only: FEMA records damage dollars only for owners, not renters.

Every result comes from a test where the model never saw that hurricane: each hurricane is held out in turn and the model is trained on the other 16. The rules were written into the scripts before any results were seen.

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

- A model using Hazus alone does not perform better than the simple ratio. Adding NOAA flood information reduces the typical county error by about a quarter, but the 95% range still includes no improvement.
- Data known at landfall (Test 3) did not help. Large forecast storm surges (Laura and Michael, over 20 ft) did not mean large unmet need, and Ian (24 ft forecast, $1.06B actual) was still predicted at $147M.
- We also tested a small neural network (MLP, `analysis/run_mlp.py`, settings fixed before running). It performed as well as the boosted trees with Hazus and wind (17% better than the simple ratio, 95% range −29% to +47%) but performed worse as more data were added (Test 2: −6%; Test 3: −3%) because it overfit the 16 training hurricanes. It predicted Harvey at $45M to $93M. All four kinds of model greatly (5 to 14 times) underpredict Harvey, which indicates that the data, not the models, is the main problem.
- Overall, with 17 hurricanes, no model can be clearly distinguished from the simple ratio. "Did not help" means we found no evidence that the data helps, not proof that it never could.
- Check: predicting total need (FEMA-inspected damage = aid + unmet need) instead produced very similar results (ranks counties 0.51 vs. 0.49), and Harvey's total need was predicted at $205M ($2.18B actual). So the problem lies with the early damage data, not with how FEMA provides aid.
- Especially large storms are badly underpredicted. For example, Harvey 2017 had $1.28B of owner unmet need but was predicted at just $161M. 95% of Harvey's unmet need was in counties where Hazus estimated less than $1M of loss, which shows that Hazus's wind-based estimates miss flood damage.

Results for **each held-out hurricane** (every model, every test: storm totals and county ranking) are in `analysis/results_by_hurricane/` (see its README).

### Model reliance (feature weights)

How much the trained boosted-trees model relies on each input, for hurricanes it did not see: the percentage increase in held-out county error when that one input is scrambled (replaced with values from random counties). Larger percentages mean greater reliance; negative percentages mean that scrambling the input slightly improved predictions, so it added noise for unseen storms. Bold: 5% or more. (`analysis/feature_weights.py`)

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

- In Tests 1 and 2, the model relies most on **county size** (number of households), not on Hazus's damage estimate: scrambling Hazus economic loss slightly *improved* predictions.
- NOAA flood damage is among the most relied-upon inputs in Test 2, along with Hazus major damage.
- In Test 3, the storm-surge forecast, wind and most SVI inputs have negative weights: they added noise for unseen storms.
- With 17 hurricanes these weights are approximate, and related inputs (such as the Hazus columns) can share or swap weight. They show which data the model relies on, not what causes unmet need.

## Test your own data

`analysis/test_new_data.py` runs the same fair evaluation on any county dataset. For each hurricane (held out in turn), the model is trained and tested both with and without the new data and compared with the simple ratio baseline. 95% ranges come from resampling whole hurricanes 2,000 times. It reports how much (if at all) the new data adds on top of Hazus + wind, and whether it helped, hurt, or showed no evidence either way.

```
cd analysis
python3 test_new_data.py my_rainfall.csv --name rainfall
```

The CSV needs a `county_fips` column, plus `storm` and `year` columns if the data varies by hurricane (for example, rainfall). Otherwise the data is treated as the same for every hurricane (for example, Census housing counts). All other number columns are tested; use `--only col1,col2` to pick columns, and `--total` to test total need instead. Results go to `analysis/results_new_data/NAME/`.

Check: given the Test 2 and Test 3 data, the tester reproduces their results exactly:

| Data tested | Model with the data, better than the ratio (95% range) | Added on top of Hazus + wind (95% range) | Verdict |
|---|---|---|---|
| NOAA flood records (Test 2) | +25.5% (−4.3% to +46.7%) | +8.9% (−0.3% to +29.8%) | no evidence either way (just) |
| SVI + SLOSH surge (Test 3) | +16.4% (−35.2% to +50.5%) | −0.2% (−15.1% to +11.5%) | no evidence either way |

Before calling any result an early estimate, check that every data column would really be available at landfall.

### Rainfall forecasts (added after the main tests)

We also tested NOAA's rainfall forecasts issued about one day before landfall (12:00 UTC the day before first U.S. landfall): each county's average and maximum forecast rain over the next 72 hours (60 hours for Florence and Michael), from WPC's QPF archive (2016 to 2017 storms) and NDFD rainfall grids (2018 to 2022 storms). The archives cover 11 of the 17 hurricanes; Debby, Isaac, Sandy, Maria, Fiona and Laura (no forecast file that day) are left blank, as in Test 3. Download script: `analysis/get_rain_forecasts.py`; county values: `analysis/rain_forecast/qpf72_county.csv`; results: `analysis/results_new_data/rain_forecast_qpf72/`.

| Boosted trees, each hurricane held out | Typical county error | Better than the ratio (95% range) | Ranks counties | Harvey ($1.28B actual) |
|---|---|---|---|---|
| Hazus + wind (Test 1) | $9.5M | +16.6% (−27.2% to +41.7%) | 0.49 | $111M |
| Hazus + wind + forecast rain | $8.8M | +22.1% (−9.9% to +49.3%) | 0.57 | $146M |

Adding rain forecasts gave +5.5% (95% range −6.9% to +23.6%): again, no evidence either way. It helped most for smaller storms where the model had overestimated unmet need (Zeta 10.5x → 2.5x too high; Hermine 16x → 5x) and a little for Harvey (11.5x → 8.7x too low). For Ian, however, the prediction got worse (3.3x → 5.3x too low). Also, Harris County had a lower average rain forecast (13.2 inches) than coastal Aransas County (20.6 inches), yet unmet need was much smaller in Aransas. So county rain amounts alone do not show where flooding will affect homes. Compare with the positive control below: data that sees the actual damage brings Harvey to 2x too low; rain forecasts bring it to 8.7x.

### Which datasets add anything? (added after the main tests)

`analysis/rank_data_sets.py` evaluates every dataset the same way (results in `analysis/results_ranking/`, figure `figures/data_value_ranking.png`). For each hurricane (held out in turn), the model is trained and tested both with and without each dataset, and we measure how much the typical county error shrinks compared with Hazus + wind alone. 95% ranges come from resampling whole hurricanes 2,000 times. Both the main model (which aims for the average) and the median-targeting trees are shown.

| Dataset | When available | Main model | Median-targeting model |
|---|---|---|---|
| FEMA damage counts (positive control) | weeks after | +32.5% (−7.9% to +67.7%) | **+39.4% (+30.6% to +54.7%)** |
| Storm track: distance, hours nearby, speed | hours to days after (forecast version before) | +13.7% (−1.2% to +30.5%) | +1.2% (−2.0% to +5.1%) |
| NOAA flood records (Test 2) | months after | +10.7% (−0.4% to +26.8%) | +0.8% (−0.4% to +2.2%) |
| Rainfall forecast, 72 h (11 storms) | 1 day before | +6.6% (−8.4% to +23.4%) | −1.9% (−5.4% to +1.7%) |
| SVI + surge forecast (Test 3) | before | −0.3% (−16.2% to +17.3%) | −0.6% (−4.1% to +2.4%) |
| FEMA flood-risk scores (NRI) | before (fixed) | −7.2% (−42.1% to +14.0%) | −0.6% (−4.4% to +1.4%) |

Only the FEMA damage counts clearly help, which shows that our evaluation can recognize helpful data when it exists. No dataset available before landfall showed a clear benefit. The most promising early data are the storm-track features (`analysis/track_features/track_county.csv`, from IBTrACS best tracks: distance from each county to the track, hours the storm center was within 150 km of the county, and forward speed and signed distance at closest approach). They also reduced the median error in storm-total unmet need from 79% to 54% and raised Harvey's prediction from $111M to $207M ($1.28B actual). These features use the observed track, so a forecast track would likely perform somewhat worse.

### FEMA flood-risk scores (added after the main tests)

We also tested FEMA's National Risk Index (county table, version 1.20, December 2025): expected annual building loss and risk scores for both inland and coastal flooding (`analysis/flood_risk_nri/nri_flood_county.csv`; results `analysis/results_new_data/nri_flood_risk/`). These are fixed county values, the same for every storm. Note, however, that the index is partly based on past flood events and losses, including our hurricanes, which gives it an advantage (leakage) that real early data would not have.

Even so, it added −6.0% (95% range −32.6% to +13.0%): again, no evidence either way, and Harvey's prediction got worse ($111M → $80M). Although Harris County has the highest possible inland-flood risk score (100), a fixed risk score cannot show which counties a particular storm will flood. Flood risk would need to be combined with storm-specific information (for example, rain forecasts over high-risk areas).

### Does any data beat a simple guess? (added after the main tests)

A constant guess equal to the training hurricanes' median county unmet need (about $1M) has a typical county error of $8.2M, less than the best of our original models ($8.4M). Half of the counties have less than $1M of unmet need, so the typical county error rewards guessing the median, while our original models aim for the average (Poisson loss). Predictive value = 1 − (model error / median-guess error); `analysis/data_value.py` and `analysis/nested_selection.py` (model chosen using only the other 16 hurricanes) give it for each dataset. With the original models it is negative or about zero for every early dataset, and positive for the FEMA damage counts (+22% with boosted trees; +78.8% with NeedCast-P, see the full tables below).

When the models instead aim for the median (`analysis/run_mlp_median.py`, `analysis/run_median_models.py`; results `analysis/results_median_models/`), two of the three clearly outperform the median guess. (NeedCast-R is left out here: it only scales Hazus economic loss, so it cannot judge any other dataset. It stays as the "simple ratio" comparison in Tests 1 to 3.)

| Median-targeting model | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| NeedCast-Q (quantile regression) | +11.3% (2.1% to 24.9%) | +11.0% | +11.1% |
| NeedCast-T (absolute-error trees) | +12.8% (2.9% to 26.7%) | +13.5% (3.2% to 27.9%) | +12.3% |
| NeedCast-N (absolute-error network) | +1.7% (−24% to +17%) | −10.7% | −7.7% |
| **Predictive value of the data** (best of Q, T, N in each test) | +12.8% (3.1% to 26.7%) | +13.5% (3.4% to 27.9%) | +12.3% (2.8% to 26.5%) |

So the early data does contain useful information, but adding flood records or SVI and surge information barely improves it, and Harvey is still predicted at only $40M to $204M. Per-hurricane results for these models: `analysis/results_median_models/by_hurricane.csv` and `storm_totals_off_by.csv`.

### Independent check of the county dataset

`analysis/verify_county_table.py` (results in `analysis/results_verify/`). To check that the county data were compiled correctly, FEMA's original owner records (OpenFEMA `HousingAssistanceOwners` v2, every record for each storm's disaster numbers) were downloaded again in a web browser and added up by county with separately written JavaScript code (not the Python code used to build the data). County names were turned into FIPS codes with the Census Bureau's 2020 county code list instead of FEMA's disaster declaration list. The recount is in `analysis/check_copy/fema_owner_recount.csv`. The script compares the recount with the original data for every county: dollars to the cent and counts exactly.

| Number | Counties used in the models that match (of 666) |
|---|---|
| Owner home damage (totalDamage) | 666 |
| FEMA repair/replace aid (repairReplaceAmount) | 666 |
| Owner unmet need | 666 |
| Valid registrations | 665 |
| Homes inspected | 665 |

The one exception is Bertie County, North Carolina (Matthew): one registration and one home inspection, with no difference in dollars. In 5 Puerto Rico counties after Irma, FEMA's repair aid was larger than the inspected damage, so unmet need is set to $0 there in `county_table.csv`, as intended. Three rows in `county_table.csv` with no county code (tribal-land records, code ending in 000) are outside the Hazus area and were not used in any model. The Hazus data were not rechecked this way.

### Predictive value of every dataset (added after the main tests)

`analysis/data_value_median.py` (results in `analysis/results_data_value/data_value_median_models.csv`). For each dataset, the median-targeting NeedCast-Q, -T and -N models are trained with each hurricane held out. Predictive value is the highest of 1 − (model county error / simple-guess county error) across Q, T and N. The simple guess (training median for every county) has a typical county error of $8.22M. 95% ranges take the highest value within each of 2,000 resamples of whole hurricanes.

| Data | When available | County error, Q | County error, T | County error, N | Predictive value (95% range) | Best | Change vs Hazus + wind |
|---|---|---|---|---|---|---|---|
| Hazus + wind only (baseline) | soon after landfall | $7.29M | $7.17M | $8.08M | **+12.8%** (+3.1% to +26.7%) | NeedCast-T | — |
| + FEMA damage counts (positive control) | weeks after landfall | $6.49M | $4.34M | $3.51M | **+57.2%** (+46.9% to +68.4%) | NeedCast-N | +44.4 pts |
| + Storm track | hours to days after (forecast version before) | $7.31M | $7.08M | $7.88M | **+13.8%** (+4.0% to +28.3%) | NeedCast-T | +1.0 pts |
| + NOAA flood records (Test 2) | months after | $7.32M | $7.11M | $9.10M | **+13.5%** (+3.4% to +27.9%) | NeedCast-T | +0.7 pts |
| + Rainfall forecast (72 h) | 1 day before landfall (11 of 17 storms) | $7.28M | $7.30M | $8.24M | **+11.4%** (+3.3% to +24.9%) | NeedCast-Q | −1.4 pts |
| + SVI + surge forecast (Test 3) | before landfall | $7.31M | $7.21M | $8.85M | **+12.3%** (+2.8% to +26.5%) | NeedCast-T | −0.5 pts |
| + FEMA flood-risk scores (NRI) | before landfall (fixed) | $7.30M | $7.21M | $8.55M | **+12.3%** (+2.5% to +26.7%) | NeedCast-T | −0.5 pts |

Only the FEMA damage counts clearly improve on the predictive value of Hazus + wind. Every other dataset changes it by about one point or less, and the rainfall forecast, SVI + surge and flood-risk scores slightly reduce it.

Rainfall forecast with the original models (`analysis/rain_original_models.py`, results in `analysis/results_data_value/rain_original_models.csv`; same settings as the main tests, each hurricane held out). Predictive value = 1 − (model county error / simple-guess county error, $8.22M), best of P, T and N.

| Data | County error, P | County error, T | County error, N | Predictive value (95% range) | Best | Harvey, P / T / N ($1.28B actual) |
|---|---|---|---|---|---|---|
| Hazus + wind only | $11.55M | $9.46M | $9.41M | −14.5% (−46.4% to +10.1%) | NeedCast-N | $139M / $111M / $45M |
| + Rainfall forecast (72 h) | $12.09M | $8.83M | $9.61M | −7.5% (−48.5% to +14.8%) | NeedCast-T | $134M / $146M / $171M |

Forecast rain reduced NeedCast-T's county error by 6.6% (the same result as the ranking table) but increased NeedCast-P's by 4.7% and NeedCast-N's by 2.2%. All three original models still had a larger county error than the simple guess, with and without rain, because they aim for the average while the county error rewards aiming for the median.

Clean check (`analysis/nested_selection_median.py`, results in `analysis/results_median_models/nested_predictive_value.csv`): the model for each held-out hurricane is chosen using only the other 16 hurricanes, so picking the best model gives no head start.

| Test | Predictive value, clean (95% range) | Times each model was chosen |
|---|---|---|
| Test 1 | +11.4% (+1.5% to +25.2%) | Q 7, T 10, N 0 |
| Test 2 | +13.5% (+3.2% to +27.9%) | Q 0, T 17, N 0 |
| Test 3 | +11.6% (+1.3% to +25.4%) | Q 4, T 13, N 0 |

### Full tables: every model on every dataset (added after the main tests)

`analysis/original_models_more_data.py` ran the original NeedCast-P, -T and -N on the three datasets that had not had all three (FEMA damage counts, storm track, flood-risk scores); `analysis/full_model_tables.py` collects every county error and predictive value into `analysis/results_data_value/full_table_original.csv` and `full_table_median.csv`. Each dataset is added to Hazus + wind on its own (they are not cumulative), and every column uses the same 666 counties. NeedCast-R is left out of these tables: it uses only Hazus economic loss, so it cannot judge any other dataset (its error would be the same in every column).

Original models (aim for the average):

| County error | Hazus + wind | + NOAA flood | + SVI + surge | + Rainfall | + Flood-risk scores | + Storm track | + FEMA damage counts |
|---|---|---|---|---|---|---|---|
| NeedCast-P (Poisson regression) | $11.55M | $12.02M | $11.84M | $12.09M | $11.63M | $10.41M | $1.75M |
| NeedCast-T (boosted trees) | $9.46M | $8.45M | $9.48M | $8.83M | $10.13M | $8.16M | $6.38M |
| NeedCast-N (neural network) | $9.41M | $12.05M | $11.64M | $9.61M | $10.62M | $13.80M | $5.41M |
| Predictive value vs simple guess (best of P, T, N) | −14.5% (N) | −2.8% (T) | −15.3% (T) | −7.5% (T) | −23.3% (T) | +0.7% (T) | +78.8% (P) |
| Change vs Hazus + wind | — | +11.7 pts | −0.9 pts | +7.0 pts | −8.8 pts | +15.2 pts | +93.3 pts |

Median-targeting models:

| County error | Hazus + wind | + NOAA flood | + SVI + surge | + Rainfall | + Flood-risk scores | + Storm track | + FEMA damage counts |
|---|---|---|---|---|---|---|---|
| NeedCast-Q (quantile regression) | $7.29M | $7.32M | $7.31M | $7.28M | $7.30M | $7.31M | $6.49M |
| NeedCast-T (absolute-error trees) | $7.17M | $7.11M | $7.21M | $7.30M | $7.21M | $7.08M | $4.34M |
| NeedCast-N (absolute-error network) | $8.08M | $9.10M | $8.85M | $8.24M | $8.55M | $7.88M | $3.51M |
| Predictive value vs simple guess (best of Q, T, N) | +12.8% (T) | +13.5% (T) | +12.3% (T) | +11.4% (Q) | +12.3% (T) | +13.8% (T) | +57.2% (N) |
| Change vs Hazus + wind | — | +0.7 pts | −0.5 pts | −1.4 pts | −0.5 pts | +1.0 pts | +44.4 pts |

The simple guess has a county error of $8.22M in every column. "Predictive value" compares a model with the simple guess; "change vs Hazus + wind" is how much a dataset moves that value compared with Hazus + wind alone. 95% ranges are in the CSV files. The best model was picked after seeing the results. A clean choice (the model for each held-out hurricane chosen using only the other 16) was run for every median-targeting column and gave similar values: +11.4%, +13.5%, +11.6%, +10.0%, +11.8%, +13.8% and +52.6% (95% ranges in `analysis/results_data_value/full_table_median.csv`; `analysis/nested_more_median.py` and `nested_more_median_finish.py` for the last four, with the slow step for three of them run on a second computer). For the original models it was run for Tests 1 to 3, and for rainfall and FEMA counts choosing between R and T only. With the original models, NeedCast-P does very well with the FEMA damage counts, because homes with over $30,000 of inspected damage track unmet need almost directly; these counts are not early data.

### Control trials without Hazus (added after the main tests)

`analysis/no_hazus_median.py` (results in `analysis/results_data_value/no_hazus_median_models.csv`). To see how much Hazus itself is worth, the median-targeting NeedCast-Q, -T and -N were trained with **no Hazus columns at all**, starting from the storm's maximum wind near land and adding the early datasets one at a time or all together. Scoring is the same as above (each hurricane held out; simple-guess county error $8.22M). NeedCast-R needs Hazus loss, so it is left out.

| Data (no Hazus) | County error, Q | County error, T | County error, N | Predictive value (95% range) | Best |
|---|---|---|---|---|---|
| Wind only | $8.20M | $8.67M | $8.80M | +0.2% (−1.5% to +2.5%) | NeedCast-Q |
| Wind + SVI | $8.17M | $9.09M | $8.94M | +0.6% (−1.3% to +2.1%) | NeedCast-Q |
| Wind + rainfall forecast | $8.13M | $8.61M | $8.92M | +1.1% (−0.5% to +2.9%) | NeedCast-Q |
| Wind + surge forecast | $8.16M | $9.43M | $8.87M | +0.8% (−2.1% to +3.0%) | NeedCast-Q |
| Wind + SVI + rainfall + surge | $8.07M | $9.30M | $8.78M | +1.8% (−1.0% to +4.2%) | NeedCast-Q |
| For comparison: Hazus + wind | $7.29M | $7.17M | $8.08M | **+12.8%** (+3.1% to +26.7%) | NeedCast-T |

Without Hazus, no combination of wind, SVI, rainfall and surge forecasts does clearly better than the simple guess (every 95% range includes zero), while Hazus + wind beats it by 12.8%. So almost all of the early estimate's predictive value comes from the Hazus columns. Part of that may be county size: the Hazus columns include the number of households, which the feature weights show the model relies on most.

### County error for each hurricane (added after the main tests)

`analysis/mae_by_hurricane_median.py` (no retraining; reads the saved held-out predictions) writes `analysis/results_data_value/mae_by_hurricane_median.csv`: for each of the 17 held-out hurricanes and each input set (Hazus + wind, the six added datasets, and the five no-Hazus trials), the county error in dollars of NeedCast-Q, -T and -N and the simple guess, plus the best model and that hurricane's predictive value (a fraction: 0.10 = 10% lower error than the simple guess). `mae_by_hurricane_median_wide.csv` shows the predictive values side by side, one row per hurricane. With Hazus + wind, the big flood storms barely beat the simple guess (Harvey +1.7%, Sandy +2.3%), several storms do much better (Maria +40%, Laura +39%, Ida +38%), and two small storms are far worse than the guess (Delta, Zeta).

### Low, middle and high estimates (added after the main tests)

NeedCast-T was also trained for the 10th, 50th and 90th percentiles (`analysis/run_quantile_ranges.py`; results in `analysis/results_quantile_ranges/`). The actual value fell within the 10th to 90th percentile range for only 59% to 65% of held-out counties (it should be about 80%), and for the top 10% of counties about 58% were above the high estimate. For Harvey, the counties' high estimates add up to $297M, far short of the $1.28B actual. Early estimates should never be used to limit aid.

### Positive control: does the approach work when the data does capture damage?

To confirm that the approach itself is not the problem, we gave the data tester three FEMA counts for each county: homeowners who registered with FEMA, homes inspected, and homes with more than $30,000 of inspected damage (`analysis/positive_control/fema_damage_counts.csv`, from the same FEMA Housing Assistance data). These counts build up over the weeks after a storm, so they are **not** early data, and they come from the same inspections as unmet need. This makes it a "best case" check, added after the main tests.

| Boosted trees, each hurricane held out | Typical county error | Ranks counties (Spearman) | Storm totals off by (median) | Storm totals within 1.5× | Harvey ($1.28B actual) |
|---|---|---|---|---|---|
| Hazus + wind (Test 1) | $9.5M | 0.49 | 79% | 5 of 17 | $111M |
| Hazus + wind + FEMA damage counts | $6.4M | **0.94** | **34%** | **11 of 17** | **$626M** |

With data that does capture damage, counties are ranked almost perfectly and most storm totals are within 1.5×. Harvey goes from 11.5× too low to just 2× too low. The approach works; what early estimates lack is early information on where damage occurred, especially flooding. (Typical county error is 44% better than the ratio, 95% range −4.6% to +76.4%; Sandy is overestimated 2.5×.) Results: `analysis/results_new_data/positive_control_fema_counts/`.

## Reproduce

```
cd analysis
python3 build_unmet_county.py         # downloads FEMA + Hazus, writes unmet_county/county_table.csv
python3 build_noaa_flood_county.py    # downloads NOAA Storm Events, writes unmet_county/noaa_flood_county.csv
python3 run_unmet_models.py           # Test 1, writes results_unmet/
python3 run_unmet_models.py --flood   # Test 2, writes results_unmet_flood/
python3 build_test3_inputs.py         # CDC SVI (downloads the 5 county CSVs; if that fails, the script says how to get them by hand)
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
python3 rank_data_sets.py               # ranking table: every dataset scored the same way
python3 data_value_median.py            # predictive value of every dataset, median-targeting models (about 15 min)
python3 nested_selection_median.py      # clean model choice for Tests 1-3, median-targeting models (about 60 min)
python3 rain_original_models.py         # original P, T, N with and without forecast rain (about 4 min)
python3 original_models_more_data.py    # original P, T, N on FEMA counts, storm track and flood-risk scores (about 5 min)
python3 full_model_tables.py            # collects the two full tables (no retraining)
python3 no_hazus_median.py              # control trials without any Hazus columns (about 10 min)
python3 nested_more_median.py "+ Rainfall forecast (72 h)" "+ FEMA flood-risk scores (NRI)" "+ Storm track" "+ FEMA damage counts (positive control)"   # clean model choice, slow step
python3 nested_more_median_finish.py     # clean predictive value for those four datasets
python3 mae_by_hurricane_median.py       # county error for each hurricane, median-targeting models
python3 verify_county_table.py          # compares county_table.csv with an independent recount of FEMA's records
python3 data_value.py                    # predictive value of each dataset vs a median guess (original models)
python3 nested_selection.py              # same, with the model chosen using only the other 16 hurricanes (about 30 min)
python3 run_mlp_median.py                # median-targeting neural network
python3 run_median_models.py             # median-targeting models + per-hurricane tables
python3 run_quantile_ranges.py           # low / middle / high estimates and how often they hold
python3 predict_unmet_need.py --hazus NewStorm_Results.csv --wind 110   # new storm, early estimate (add --flood flood.csv once NOAA records exist)
python3 export_demo_model.py          # rebuilds the demo form's model (Hazus + wind), checks it against scikit-learn
```

Requires Python 3 with pandas, numpy, scipy, scikit-learn and requests (and geopandas for the surge script). The downloaded tables are included in `analysis/unmet_county/`, so the models can be rerun without downloading anything.

## Data (all publicly available)

- FEMA Housing Assistance Program Data, Owners and Renters (OpenFEMA)
- FEMA Disaster Declarations Summaries (OpenFEMA), to match county names to codes
- FEMA Hazus Loss Library (historical hurricane analyses)
- NOAA Storm Events Database, and the NWS zone-to-county correlation file
- NOAA IBTrACS (storm dates and winds)
- CDC/ATSDR Social Vulnerability Index, United States county CSV files: [2014](https://svi2.cdc.gov/webapi/Documents/download?year=2014&type=csv&category=states_counties&name=SVI_2014_US_COUNTY), [2016](https://svi2.cdc.gov/webapi/Documents/download?year=2016&type=csv&category=states_counties&name=SVI_2016_US_COUNTY), [2018](https://svi2.cdc.gov/webapi/Documents/download?year=2018&type=csv&category=states_counties&name=SVI_2018_US_COUNTY), [2020](https://svi2.cdc.gov/webapi/Documents/download?year=2020&type=csv&category=states_counties&name=SVI_2020_US_COUNTY), [2022](https://svi2.cdc.gov/webapi/Documents/download?year=2022&type=csv&category=states_counties&name=SVI_2022_US_COUNTY) (or on the [download page](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html), pick the year, "United States", "Counties", CSV, then Go)
- NHC Probabilistic Storm Surge (P-Surge, SLOSH) GIS archive, and 2020 Census county boundaries

## Limitations

- Only owners are included; renters' damage dollars are not in the data.
- 18 counties outside the Hazus study area (about 10% of unmet need, mainly Sandy in New York) were left out.
- 369 NOAA surge events could not be matched to counties, because forecast zones have changed since 2012.
- SVI and P-Surge do not cover Puerto Rico or the U.S. Virgin Islands; those counties are treated as missing (not zero) in Test 3.
- FEMA's NFIP flood-insurance claims API was unavailable (both versions 2 and 3 returned "not found" on Dec 20, 2026), so flood-insurance data could not be checked.
- NOAA's damage figures are approximate, and NOAA finalizes them only months after a storm. Test 2 reflects this delay and does not give genuine early-warning information.
- NOAA's damage figures may also overlap with the answer: the National Weather Service gathers them from emergency managers, insurers and local officials, and some of those may draw on FEMA's own damage reports. Any such overlap could only make NOAA flood data look more helpful than it is. Even so, it gave no clear improvement (+0.8%, 95% range −0.4% to +2.2%, with the median-targeting model), so the overlap does not change our conclusions; Test 2 should be read as an upper bound on what flood records could add, not as early data.
- Some "early" data were not truly available at landfall. IBTrACS wind is the best-track record, finalized after a storm; some Hazus Loss Library analyses may have been made or updated after landfall; and for 2012 storms the nearest SVI edition is 2014. A genuine early-warning model would use only forecasts available before landfall, which would make it perform worse, not better, so this does not change our conclusions.

## SI tools

Claude (Anthropic) and ChatGPT (OpenAI) assisted with coding and finding sources. All results are reproduced by the scripts here, and the model on the demo page was cross-checked against the Python model for all 666 counties.
