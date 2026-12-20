"""
Predict owner unmet housing need for a NEW hurricane, by county and for the whole storm.

Inputs
  --hazus   a Hazus Results.csv for the new storm (tract level, as the Hazus Loss Library gives it)
  --wind    the storm's maximum wind near land, in knots
  --flood   (optional) a CSV of NOAA flood records for the storm's counties, with columns
            county_fips, n_flood_events, noaa_flood_damage, n_surge_events, noaa_surge_damage
  --out     where to write the county predictions (default: predictions_new_storm.csv)

What it does
  Trains on all 17 past hurricanes (unmet_county/county_table.csv, and noaa_flood_county.csv when --flood is given)
  with the same settings as the tests in run_unmet_models.py, then predicts each county in the Hazus file.
  With --flood it uses the boosted-tree model with flood inputs (Test 2, the best on held-out storms);
  without it, the Hazus-only boosted model (Test 1). It always also gives the simple ratio baseline.
  For a true early estimate, leave out --flood: NOAA flood records are published months after a storm.

Limits (print with every run): tested error is large (typical county error about $8-10 million; storm totals
typically off by about 80%), and record flood storms like Harvey are badly under-predicted. Use as a first
rough estimate, never as a final number.

Usage
  cd data
  python3 predict_unmet_need.py --hazus NewStorm_Results.csv --wind 110 --flood new_storm_flood.csv
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
NOAA = ["n_flood_events", "noaa_flood_damage", "n_surge_events", "noaa_surge_damage"]


def model():
    return HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3, learning_rate=0.05,
                                         min_samples_leaf=20, random_state=0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--hazus", required=True); a.add_argument("--wind", type=float, required=True)
    a.add_argument("--flood"); a.add_argument("--out", default="predictions_new_storm.csv")
    a = a.parse_args()

    t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
    t = t[t.in_hazus_area == 1].copy()
    t["county_fips"] = t.county_fips.str.zfill(5)
    feats = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
    if a.flood:
        nf = pd.read_csv(os.path.join(HERE, "unmet_county", "noaa_flood_county.csv"), dtype={"county_fips": str})
        nf["county_fips"] = nf.county_fips.str.zfill(5)
        t = t.merge(nf, on=["storm", "year", "state", "county_fips"], how="left", validate="one_to_one")
        feats += NOAA
    X = np.log1p(t[feats].fillna(0).clip(lower=0).values)
    y = t.owner_unmet_need.astype(float).values
    m = model().fit(X, y)
    ratio = y.sum() / t.hazus_EconLoss.sum()

    h = pd.read_csv(a.hazus, dtype={"tract": str})
    h["county_fips"] = h.tract.str.zfill(11).str[:5]
    new = h.groupby("county_fips")[[c for c in HZ if c in h.columns]].sum().reset_index()
    missing = [c for c in HZ if c not in new.columns]
    if missing:
        raise SystemExit(f"The Hazus file lacks columns {missing}")
    new = new.rename(columns={c: "hazus_" + c for c in HZ})
    new["near_land_max_wind_kt"] = a.wind
    if a.flood:
        f = pd.read_csv(a.flood, dtype={"county_fips": str})
        f["county_fips"] = f.county_fips.str.zfill(5)
        new = new.merge(f[["county_fips"] + NOAA], on="county_fips", how="left")
        print(f"Counties with no flood row (treated as no flooding): {int(new[NOAA[0]].isna().sum())}")
        new[NOAA] = new[NOAA].fillna(0)
    Xn = np.log1p(new[feats].clip(lower=0).values)
    new["predicted_unmet_need_model"] = m.predict(Xn).round()
    new["predicted_unmet_need_ratio"] = (ratio * new.hazus_EconLoss).round()
    out = new[["county_fips", "hazus_EconLoss", "predicted_unmet_need_model", "predicted_unmet_need_ratio"]]
    out.to_csv(a.out, index=False)
    print(f"Model: boosted trees, {'Hazus + NOAA flooding' if a.flood else 'Hazus only'}; trained on {len(t)} counties, "
          f"{t.storm.nunique()} hurricanes")
    print(f"{len(out)} counties written to {a.out}")
    print(f"Whole storm: model ${out.predicted_unmet_need_model.sum():,.0f}; ratio baseline ${out.predicted_unmet_need_ratio.sum():,.0f}")
    print("Caution: on held-out past storms, totals were typically off by about 80%, and record flood storms "
          "(Harvey 2017) were under-predicted about 8-fold. Treat this as a rough first estimate.")


if __name__ == "__main__":
    main()
