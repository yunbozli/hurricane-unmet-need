# NeedCast

**Assessing Relative Data Importance for Predicting Unmet Hurricane Housing Need**

See: https://yunbozli.github.io/hurricane-unmet-need/ (or open `index.html`)

2027 Presidential SI Challenge, Trailblazer Track. Team MBHS-TRAIL, Montgomery Blair High School.

## What it does

Following a hurricane, FEMA inspects houses and pays to repair some of them. **Owner unmet need** is the part of this inspected damage that was not paid for by FEMA (FEMA `totalDamage` minus `repairReplaceAmount`), summed for each county. HUD then uses this information to determine how much recovery funding to provide to each state. However, the real information takes many months to become available.

NeedCast investigates which data (available soon after a hurricane) can be used to estimate unmet need early. Eight sets of datasets are scored using three models aimed at estimating the median, and the best model's performance is compared to a simple guess, giving the **Predictive Value (PV)** of each set (how much better the best model is than the guess). Anyone can perform this test on new data using our data tester (`analysis/test_new_data.py`).

**Data:** 666 county-hurricane records (413 different counties) across 17 hurricanes (2012 to 2022) with both FEMA Housing Assistance information and a Hazus Loss Library analysis. Only owners are included, because FEMA's public data record damage costs only for owners.

**What we found:** only FEMA's damage counts (available weeks after landfall) clearly helped to estimate unmet need (PV = 57.2% vs. 12.8% for Hazus + wind). No pre-landfall data clearly helped. Further, all models severely underestimated the largest flood-causing storms. For Harvey 2017 ($1.28B actual), for example, the Hazus + wind models estimated between $73M and $138M, around 9 to 18 times too low. Adding rainfall, storm surge, or flood-risk data still left Harvey estimates about 6 to 18 times too low.

## How we did it

- **Fair test:** each hurricane in turn was held out, and the models were trained on the remaining 16 to predict unmet need for the held-out hurricane. All errors are pooled across the 17 held-out hurricanes.
- **Base models** (all target the median, as most counties have low unmet need and the typical county error favors a median prediction):
  - **NeedCast-Q:** scikit-learn `QuantileRegressor` (quantile 0.5) with regularization strength (alpha) 0.01; missing values filled with the training median, then scaled.
  - **NeedCast-T:** `HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=0)`.
  - **NeedCast-N:** a neural network with two hidden layers (32 and 16 neurons) trained on mean absolute error; five networks are averaged.
- **Simple guess (our baseline):** a constant predictor that gives every county the median unmet need of the 16 training hurricanes (around $1M), with a typical county error of $8.22M.
- **Predictive Value:** PV = maximum of (1 − model MAE / simple-guess MAE) across NeedCast-Q, -T and -N.
- **95% ranges:** based on 2,000 resamples of whole hurricanes (seed 0), taking the best model in each resample.
- **NeedCast-R** (Hazus economic loss multiplied by a ratio, the weighted median of unmet need / Hazus loss) is not used for PV, as it relies solely on Hazus loss and cannot assess other data. It is kept only as a simple ratio comparison (typical county error $7.33M for every set that includes Hazus).
- Inputs are log-transformed (log(1 + x)), and missing values stay missing (filled with the training median for NeedCast-Q and -N).

## The eight sets

`analysis/data_value_median.py` (Sets 1 to 7) and `analysis/no_hazus_median.py` (Set 8). Tables collected by `analysis/full_model_tables.py`.

| Set | Datasets | Available | NeedCast-Q MAE | NeedCast-T MAE | NeedCast-N MAE | Predictive Value (95% range) | Difference from Set 1 |
|---|---|---|---|---|---|---|---|
| 1 | Hazus + IBTrACS wind | soon after landfall | $7.29M | $7.17M | $8.08M | 12.8% (3.1% to 26.7%) | 0 |
| 2 | Set 1 + NOAA Storm Events (flood and surge) | months after | $7.32M | $7.11M | $9.10M | 13.5% (3.4% to 27.9%) | +0.7 |
| 3 | Set 1 + SVI + NHC P-Surge | before landfall | $7.31M | $7.21M | $8.85M | 12.3% (2.8% to 26.5%) | −0.5 |
| 4 | Set 1 + rainfall forecasts (WPC QPF / NDFD) | 1 day before (11 of 17 storms) | $7.28M | $7.30M | $8.24M | 11.4% (3.3% to 24.9%) | −1.4 |
| 5 | Set 1 + FEMA flood-risk scores (NRI) | before landfall (fixed) | $7.30M | $7.21M | $8.55M | 12.3% (2.5% to 26.7%) | −0.5 |
| 6 | Set 1 + storm track | hours to days after | $7.31M | $7.08M | $7.88M | 13.8% (4.0% to 28.3%) | +1.0 |
| 7 | Set 1 + FEMA damage counts (positive control) | weeks after | $6.49M | $4.34M | $3.51M | 57.2% (46.9% to 68.4%) | +44.4 |
| 8 | IBTrACS wind + SVI + rainfall forecasts + P-Surge (no Hazus) | before landfall | $8.07M | $9.30M | $8.78M | 1.8% (−1.0% to 4.2%) | −11.0 |

- Only FEMA damage counts (Set 7) clearly provided useful information. These data become available weeks after a hurricane and are very close to the correct answer, showing that NeedCast can identify useful data where it exists. With these data, NeedCast-T reduced the typical county error by 39% (95% range 31% to 55%), and the Harvey estimate rose from $87M to $554M (NeedCast-T) and $904M (NeedCast-N).
- For all other added datasets, PV changed by 1 point or less, and the 95% ranges largely overlapped with that of Set 1, indicating that none provided clearly useful additional information.
- Without Hazus (Set 8), PV dropped to just 1.8%, showing that Hazus contains most of the information that the models can use before FEMA's own data arrive.
- **Clean check:** choosing the model for each held-out hurricane using only the other 16 (`nested_selection_median.py`, `nested_more_median.py` and `nested_more_median_finish.py`) produced PVs of 11.4%, 13.5%, 11.6%, 10.0%, 11.8%, 13.8% and 52.6% for Sets 1 to 7, within 1 to 5 points of the table above.
- **Without Hazus, one dataset at a time** (`no_hazus_median.py`): wind only +0.2% (−1.5% to +2.5%), wind + SVI +0.6%, wind + rainfall +1.1%, and wind + surge +0.8%; all 95% ranges include zero.

### County error for each hurricane

`analysis/mae_by_hurricane_median.py` writes `results_data_value/mae_by_hurricane_median.csv` (17 hurricanes × 12 input sets), giving the county error (MAE, in dollars) of each model and the simple guess and the PV (as a fraction) for each hurricane, plus `mae_by_hurricane_median_wide.csv`. With Hazus + wind, the large flood-driven storms only marginally outperformed the simple guess (Harvey +1.7%, Sandy +2.3%), while Maria, Laura and Ida did much better (+38% to +40%). Two smaller storms (Delta and Zeta) were much worse than the simple guess.

### Low, middle and high estimates

NeedCast-T was also trained for the 10th, 50th and 90th percentiles (`run_quantile_ranges.py`). These ranges covered the true value for just 59% to 65% of held-out counties (it should be about 80%). For Harvey, the high county estimates based on Hazus + wind sum to just $279M, well short of the $1.28B true value. Early estimates should never be used to restrict aid.

## Test your own data

```
cd analysis
python3 test_new_data.py my_data.csv --name my_data
```

A CSV file with a `county_fips` column is required, plus `storm` and `year` columns if the data vary by storm. All other numeric columns are tested. NeedCast-Q and -T are trained both with and without your data (add `--with-nn` to also train NeedCast-N, which is slower), and the tester reports the PV of Hazus + wind with your data and how much your data added, each with a 95% range. Results are saved in `results_new_data/NAME/`. It reproduces the table above: Set 2 (NOAA flood records) added +0.7 points (95% range −0.7 to +1.6) and Set 3 (SVI + surge forecast) −0.5 points (−2.9 to +1.9). Before using any result for early estimates, confirm that the data would have been available by the time of landfall.

## Independent check of the county data

FEMA's original owner records (OpenFEMA `HousingAssistanceOwners` v2) were downloaded again in a web browser and summed by county using separately written code (`analysis/verify_county_table.py`; results in `analysis/results_verify/`). County names were converted to FIPS codes using the Census Bureau's 2020 county code list. The recount (`analysis/check_copy/fema_owner_recount.csv`) was then compared with the model data for every county. All 666 county-hurricane records match exactly on house damage, FEMA repair aid and unmet need (to the cent). For 665 of 666 records, the numbers of owner registrations and inspections also match; the one exception (Bertie County, NC, after Matthew) differs by one registration and one inspection, with no difference in dollar amounts.

## Demo

`index.html` is generated from `demo_template.html` by `analysis/build_demo_data.py`, which reads the saved held-out model predictions and tables (without retraining) and confirms that every Predictive Value matches the table above. It shows totals for each storm, all inputs of all 8 sets for each county, and estimated vs. actual unmet need for all counties, for any set and model.

## Reproduce

```
cd analysis
python3 build_unmet_county.py         # FEMA Housing Assistance + Hazus -> unmet_county/county_table.csv
python3 build_noaa_flood_county.py    # NOAA Storm Events -> unmet_county/noaa_flood_county.csv
python3 build_test3_inputs.py         # CDC/ATSDR SVI -> unmet_county/svi_county.csv
python3 build_psurge_county.py        # NHC P-Surge -> unmet_county/psurge_county.csv
python3 get_rain_forecasts.py         # WPC QPF / NDFD rainfall forecasts (run where NOAA sites are reachable)
python3 data_value_median.py          # Sets 1-7: MAEs, Predictive Values, held-out predictions (about 15 min)
python3 no_hazus_median.py            # Set 8 and the other no-Hazus trials (about 10 min)
python3 nested_selection_median.py    # clean check, Sets 1-3 (about 60 min)
python3 nested_more_median.py "+ Rainfall forecast (72 h)" "+ FEMA flood-risk scores (NRI)" "+ Storm track" "+ FEMA damage counts (positive control)"
python3 nested_more_median_finish.py  # clean check, Sets 4-7
python3 full_model_tables.py          # collects the tables (no retraining)
python3 mae_by_hurricane_median.py    # county error for each hurricane
python3 run_quantile_ranges.py        # low / middle / high estimates
python3 verify_county_table.py        # independent check of the county data
python3 build_demo_data.py            # rebuilds the demo page
python3 test_new_data.py unmet_county/noaa_flood_county.csv --name noaa_flood   # data tester (reproduces Set 2)
```

The prepared county datasets are included (`unmet_county/`, `rain_forecast/`, `flood_risk_nri/`, `track_features/`, `positive_control/`), so the models can be rerun without downloading anything. Python 3 with pandas, numpy, scipy, scikit-learn, joblib and requests (and geopandas for the surge script) is required. Some older scripts from previous versions of this work are also in `analysis/`, but none of the results above use them.

## Data (all publicly available)

- FEMA OpenFEMA Housing Assistance Program Data, Owners v2 (the target, and the FEMA damage counts in Set 7)
- FEMA Hazus Loss Library (historical hurricane analyses, summed from census tracts to counties)
- NOAA IBTrACS v04r01 (maximum wind near land, and storm tracks)
- NOAA Storm Events Database (flood and storm-surge events and damage)
- CDC/ATSDR Social Vulnerability Index, United States county CSV files: [2014](https://svi2.cdc.gov/webapi/Documents/download?year=2014&type=csv&category=states_counties&name=SVI_2014_US_COUNTY), [2016](https://svi2.cdc.gov/webapi/Documents/download?year=2016&type=csv&category=states_counties&name=SVI_2016_US_COUNTY), [2018](https://svi2.cdc.gov/webapi/Documents/download?year=2018&type=csv&category=states_counties&name=SVI_2018_US_COUNTY), [2020](https://svi2.cdc.gov/webapi/Documents/download?year=2020&type=csv&category=states_counties&name=SVI_2020_US_COUNTY), [2022](https://svi2.cdc.gov/webapi/Documents/download?year=2022&type=csv&category=states_counties&name=SVI_2022_US_COUNTY) (or on the [download page](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html), select the year, "United States", "Counties", CSV, then Go)
- NHC Probabilistic Storm Surge (P-Surge, SLOSH) GIS archive
- NOAA WPC Quantitative Precipitation Forecast archive and NOAA NDFD (72-hour rainfall forecasts)
- FEMA National Risk Index v1.20 (December 2025), inland and coastal flooding
- U.S. Census Bureau 2020 county boundaries

## Limitations

- Only owners' damage dollars are in FEMA's public data; renters are not included.
- With just 17 hurricanes, the 95% ranges are wide. "No clear benefit" means we found no evidence that a dataset helps, not that it can never help.
- 18 counties (around 10% of unmet need, mainly Sandy in New York) were excluded because they lay outside the area analyzed by Hazus.
- Neither SVI nor P-Surge covers Puerto Rico or the U.S. Virgin Islands; those counties are treated as missing (not zero). Rainfall forecasts cover 11 of the 17 hurricanes.
- NOAA damage information is approximate and published months after a storm, and some of it may come from FEMA's own information, so Set 2 is an upper limit on what flood information could add, not early information. Also, 369 NOAA surge events could not be matched to counties because forecast zones have changed since 2012.
- Some "early" data were not truly available at landfall. IBTrACS wind and storm tracks are final best-track records, produced after a storm. Some Hazus analyses may also have been carried out after landfall. For 2012 storms, the nearest SVI edition is from 2014. Using only forecasts available before landfall would likely make the models perform worse, not better.
- Unmet need may be underestimated in lower-income areas, where fewer people may apply for FEMA assistance.
- FEMA's NFIP flood insurance claims API was not available, so flood insurance information could not be checked.
- NeedCast is for general planning only. It never analyzes specific people or houses, and a low estimate must never be used to restrict aid.

## SI tools

Both Claude (Anthropic) and ChatGPT (OpenAI) assisted with research, coding and editing. All scripts were rerun and all numbers confirmed against the output files. The county data were also rebuilt independently (above).
