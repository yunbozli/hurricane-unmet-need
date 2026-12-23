# Independent recount of FEMA owner records

`fema_owner_recount.csv` was made separately from `build_unmet_county.py`, to check `unmet_county/county_table.csv`.

1. Every record of OpenFEMA's `HousingAssistanceOwners` (v2) for each storm's disaster numbers was downloaded again in a web browser (Dec 22, 2026).
2. The records were added up by state and county name with new JavaScript code.
3. County names were matched to FIPS codes with the Census Bureau's 2020 county list (`national_county2020.txt`). Virgin Islands names ("St. Thomas Island (County-equivalent)") were matched by hand to 78010, 78020 and 78030. Records named "Statewide", tribal-land records and the few records filed under another state were left out.

Columns: storm, year, state, county_fips, validRegistrations, totalInspected, totalDamage, repairReplaceAmount (sums over FEMA's zip-code rows). The file's SHA-256 matched the copy computed in the browser.

Run `python3 ../verify_county_table.py` to compare it with `county_table.csv`.
