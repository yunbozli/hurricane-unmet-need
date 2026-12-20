# [Project title]

**Live demo:** open `index.html`, or the GitHub Pages link for this repository.

2027 Presidential SI Challenge, Trailblazer Track. Team MBHS T, Montgomery Blair High School.

## What it does

After a hurricane, FEMA inspects damaged homes and pays for some repairs. **Owner unmet need** is the inspected damage that FEMA's repair money did not cover. HUD uses unmet need to set recovery funding, but the real numbers take months. We test whether it can be estimated earlier, county by county, from:

- FEMA **Hazus** damage estimates (summed from census tracts to counties),
- the storm's maximum wind near land (NOAA IBTrACS),
- **NOAA Storm Events** flood and storm-surge records (Test 2; published months after a storm),
- the **CDC/ATSDR Social Vulnerability Index** and NHC's **SLOSH-based P-Surge storm-surge forecast** (Test 3; both known by landfall).

Data: 666 counties from 17 hurricanes, 2012–2022, that have both FEMA Housing Assistance data and a Hazus result. Owners only: FEMA records damage dollars for owners, not renters.

Every result comes from a test where the model never saw that hurricane: each hurricane is held out in turn and the model is trained on the other 16. The rules were written into the scripts before the results were seen.

## Results (each hurricane held out)

| Method | Typical county error | Better than the ratio (95% range) | Ranks counties (Spearman) | Storm totals off by (median) |
|---|---|---|---|---|
| Simple ratio, Hazus only (baseline) | $11.3M | — | 0.63 | 78% |
| Boosted trees, Hazus only (Test 1) | $9.5M | 17% (−27% to 42%) | 0.49 | 79% |
| Boosted trees, Hazus + NOAA flooding (Test 2) | $8.4M | 26% (−4% to 47%) | 0.57 | 78% |
| Boosted trees, Hazus + SVI + SLOSH surge (Test 3) | $9.5M | 16% (−35% to 51%) | 0.42 | 86% |

- Hazus alone does no better than a simple ratio. Adding NOAA flood records cuts county error by about a quarter, though the 95% range still just includes no improvement.
- Inputs known by landfall (Test 3) did not help: large forecast surges (Laura, Michael, over 20 ft) did not mean large unmet need, and Ian (24 ft forecast, $1.06B actual) was still predicted at $147M.
- Overall, with 17 hurricanes no model can be told apart from the simple ratio.
- Check: predicting total need (FEMA-inspected damage = aid + unmet need) instead gave nearly identical results (ranks counties 0.51 vs. 0.49; Harvey $2.18B actual, $205M predicted), so the difficulty is in the early damage data, not in how aid is paid out.
- Record flood storms are badly under-predicted: Harvey 2017 had $1.28B of owner unmet need and was predicted at $161M. 95% of Harvey's unmet need was in counties where Hazus estimated under $1M of loss: Hazus's wind-based estimates miss flood damage.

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
python3 predict_unmet_need.py --hazus NewStorm_Results.csv --wind 110 --flood flood.csv   # new storm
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

## SI tools

Claude (Anthropic) helped write code and gather sources. Results are reproduced by the scripts here, and the demo page's model was checked against the Python model on all 666 counties.
