"""
Independent check of unmet_county/county_table.csv against FEMA's original records.

How the check copy was made (separately from build_unmet_county.py, which made the table):
  1. Every owner record of FEMA's "Housing Assistance Program Data - Owners" (OpenFEMA API v2,
     HousingAssistanceOwners) was downloaded again for each storm's disaster numbers, in a web browser.
  2. The records were added up by state and county name with new code written in JavaScript
     (not the Python builder).
  3. County names were turned into FIPS codes with the Census Bureau's 2020 county code list
     (national_county2020.txt), not with FEMA's declaration list that the builder used.
  The result is check_copy/fema_owner_recount.csv (storm, year, state, county_fips, and four sums).

This script compares every county, number by number, and writes results_verify/verify_report.csv
plus a short summary. A number "matches" if it agrees to within one cent (dollars) or exactly (counts).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_verify")
os.makedirs(OUT, exist_ok=True)

ours = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
ours["county_fips"] = ours.county_fips.str.zfill(5)
chk = pd.read_csv(os.path.join(HERE, "check_copy", "fema_owner_recount.csv"), dtype={"county_fips": str})
chk["county_fips"] = chk.county_fips.str.zfill(5)
chk = chk.groupby(["storm", "year", "state", "county_fips"], as_index=False).sum(numeric_only=True)
chk["unmet_raw"] = chk.totalDamage - chk.repairReplaceAmount
# county_table.csv sets unmet need to $0 where FEMA paid more than the inspected damage (5 Puerto Rico counties
# after Irma); the raw difference is kept in unmet_raw so those counties show up in the report.
chk["unmet"] = chk.unmet_raw.clip(lower=0)

key = ["storm", "year", "state", "county_fips"]
m = ours.merge(chk, on=key, how="outer", indicator=True)
pairs = [("owner_validRegistrations", "validRegistrations", 0.5),
         ("owner_totalInspected", "totalInspected", 0.5),
         ("owner_totalDamage", "totalDamage", 0.01),
         ("owner_repairReplaceAmount", "repairReplaceAmount", 0.01),
         ("owner_unmet_need", "unmet", 0.01)]
both = m[m._merge == "both"].copy()
rows = []
for a, b, tol in pairs:
    diff = (both[a] - both[b]).abs()
    both[f"match_{a}"] = diff <= tol + 1e-9
    rows.append({"number": a, "counties_compared": len(both), "matching": int(both[f"match_{a}"].sum()),
                 "largest_difference": round(float(diff.max()), 2)})
summ = pd.DataFrame(rows)
only_ours = m[m._merge == "left_only"][key]
only_chk = m[m._merge == "right_only"][key + ["validRegistrations"]]

both.to_csv(os.path.join(OUT, "verify_report.csv"), index=False)
only_ours.to_csv(os.path.join(OUT, "only_in_county_table.csv"), index=False)
only_chk.to_csv(os.path.join(OUT, "only_in_fema_recount.csv"), index=False)
summ.to_csv(os.path.join(OUT, "verify_summary.csv"), index=False)
print(summ.to_string(index=False))
print(f"\nCounties in county_table.csv: {len(ours)}; in the recount: {len(chk)}; in both: {len(both)}")
print(f"Only in county_table.csv: {len(only_ours)}; only in the recount: {len(only_chk)}")
use = both[both.in_hazus_area == 1]
print(f"\nThe {len(use)} counties used in the models:")
for a, b, tol in pairs:
    print(f"  {a}: {int(use[f'match_{a}'].sum())} of {len(use)} match")
neg = use[use.unmet_raw < 0]
print(f"  counties where FEMA paid more than the inspected damage (unmet need set to $0): {len(neg)}")
bad = both[~both[[f'match_{a}' for a, _, _ in pairs]].all(axis=1)]
if len(bad):
    print("\nCounties that differ:")
    print(bad[key + [x for a, b, _ in pairs for x in (a, b)]].to_string(index=False))
