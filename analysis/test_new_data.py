"""
Data tester: does a new county-level dataset help estimate owner unmet need on hurricanes the model has never seen?

This is the diagnostic tool of the project. Give it one or more CSV files of county data and it runs the same fair
test we used for Tests 1-3:
  * every hurricane is held out in turn (the model is trained on the other 16),
  * the yardstick is the simple ratio baseline (total unmet need / total Hazus loss on the training hurricanes),
  * the model is boosted trees (HistGradientBoosting, Poisson loss, 200 trees, depth 3, learning rate 0.05,
    min 20 counties per leaf), as in run_unmet_models.py,
  * 95% ranges come from resampling whole hurricanes 2,000 times.

It answers two questions:
  1. Is the model with the new data better than the ratio baseline?          (skill = 1 - MAE / ratio MAE)
  2. Does the new data add anything on top of the base inputs (Hazus + wind)? (added skill, with its own 95% range)
If a 95% range includes 0, we found no evidence that the data helps. With 17 hurricanes that is not proof that
it is useless, only that this test can't tell.

Input CSV format
  Required column: county_fips (5 digits; leading zeros may be missing).
  Optional key columns: storm, year, state. If storm and year are present the data is matched per hurricane
  (e.g. rainfall during the storm); if not, it is treated as fixed county data (e.g. Census housing counts).
  Every other numeric column is used as a new input. Missing values stay missing (boosted trees handle them).

  Before you trust a result, check WHEN each column would really have been available. A tool for early estimates
  must only use data that exists by landfall; data published later (like NOAA Storm Events) answers a different
  question: "would this help if we had it early?"

Usage (from the analysis/ folder):
  python3 test_new_data.py unmet_county/noaa_flood_county.csv --name noaa_flood        reproduces Test 2
  python3 test_new_data.py unmet_county/svi_county.csv unmet_county/psurge_county.csv --name svi_surge \
      --only svi_overall,svi_socioeconomic,svi_pct_65plus,svi_pct_mobile_homes,slosh_surge_ft
                                                                                         reproduces Test 3
  python3 test_new_data.py my_rainfall.csv --name rainfall                               a new dataset
  Options: --name NAME   folder name under results_new_data/ (default: first file's name)
           --total       predict total need (aid + unmet) instead of unmet need
           --only COL1,COL2   use only these columns from the files
Writes results_new_data/NAME/summary.csv, storm_totals_held_out.csv and predictions_held_out.csv.
(needs pandas, numpy, scipy, scikit-learn)
"""
import os, sys, argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description="Test whether new county data helps estimate unmet need on unseen hurricanes.")
ap.add_argument("files", nargs="+", help="CSV files with county_fips (+ optional storm, year, state) and new columns")
ap.add_argument("--name", default=None)
ap.add_argument("--total", action="store_true", help="target = owner total need (aid + unmet)")
ap.add_argument("--only", default=None, help="comma-separated list of columns to use")
args = ap.parse_args()
name = args.name or os.path.splitext(os.path.basename(args.files[0]))[0]
OUT = os.path.join(HERE, "results_new_data", name)
os.makedirs(OUT, exist_ok=True)

HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
KEYS = ["storm", "year", "state", "county_fips"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
d["county_fips"] = d.county_fips.str.zfill(5)
for c in BASE:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)

only = set(args.only.split(",")) if args.only else None
NEW = []
for f in args.files:
    e = pd.read_csv(f if os.path.isabs(f) else os.path.join(os.getcwd(), f), dtype={"county_fips": str})
    if "county_fips" not in e.columns:
        raise SystemExit(f"{f}: needs a county_fips column")
    e["county_fips"] = e.county_fips.str.zfill(5)
    keys = [k for k in KEYS if k in e.columns]
    if ("storm" in keys) != ("year" in keys):
        raise SystemExit(f"{f}: give both storm and year, or neither")
    cols = [c for c in e.columns if c not in KEYS and pd.api.types.is_numeric_dtype(e[c])]
    if only is not None:
        cols = [c for c in cols if c in only]
    cols = [c for c in cols if c not in d.columns and c not in NEW]
    if not cols:
        raise SystemExit(f"{f}: no new numeric columns to test")
    e = e[keys + cols]
    if e.duplicated(keys).any():
        raise SystemExit(f"{f}: more than one row for the same {', '.join(keys)}")
    d = d.merge(e, on=keys, how="left", validate="many_to_one")
    kind = "per hurricane" if "storm" in keys else "fixed county data"
    print(f"{os.path.basename(f)} ({kind}): " + ", ".join(f"{c} ({int(d[c].isna().sum())} missing)" for c in cols))
    NEW += cols
for c in NEW:
    d[c] = pd.to_numeric(d[c], errors="coerce")

d["storm_id"] = d.storm + " " + d.year.astype(str)
TARGET = "owner_totalDamage" if args.total else "owner_unmet_need"
y = d[TARGET].astype(float).values
storms = d.storm_id.values
econ = d.hazus_EconLoss.values
Xb = np.log1p(d[BASE].clip(lower=0).values)
Xn = np.log1p(d[BASE + NEW].clip(lower=0).values)
print(f"{len(d)} counties, {d.storm_id.nunique()} hurricanes; target {TARGET}; base inputs {len(BASE)}, new inputs {len(NEW)}")


def boosted():
    return HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3, learning_rate=0.05,
                                         min_samples_leaf=20, random_state=0)


pred = {k: np.zeros(len(d)) for k in ["ratio", "base", "with_new"]}
for s in np.unique(storms):
    te, tr = storms == s, storms != s
    pred["ratio"][te] = y[tr].sum() / max(econ[tr].sum(), 1) * econ[te]
    pred["base"][te] = boosted().fit(Xb[tr], y[tr]).predict(Xb[te])
    pred["with_new"][te] = boosted().fit(Xn[tr], y[tr]).predict(Xn[te])


def scores(idx):
    out = {}
    for k, p in pred.items():
        tot = pd.DataFrame({"s": storms[idx], "p": p[idx], "y": y[idx]}).groupby("s").sum()
        tot = tot[tot.y > 0]
        out[k] = {"mae": np.abs(p[idx] - y[idx]).mean(), "rho": spearmanr(p[idx], y[idx])[0],
                  "storm_err": np.median(np.abs(tot.p - tot.y) / tot.y)}
    for k in ["base", "with_new"]:
        out[k]["skill"] = 1 - out[k]["mae"] / out["ratio"]["mae"]
    out["added"] = out["with_new"]["skill"] - out["base"]["skill"]
    return out


full = scores(np.arange(len(d)))
rng = np.random.default_rng(0)
ids = {s: np.where(storms == s)[0] for s in np.unique(storms)}
keys = list(ids)
boot = []
for _ in range(2000):
    idx = np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)])
    sc = scores(idx)
    boot.append({"base_skill": sc["base"]["skill"], "new_skill": sc["with_new"]["skill"], "added": sc["added"],
                 "new_rho": sc["with_new"]["rho"]})
boot = pd.DataFrame(boot)
ci = lambda c: tuple(np.nanpercentile(boot[c], [2.5, 97.5]))
pct = lambda v: f"{v * 100:+.1f}%"
rng_s = lambda c: f"{pct(ci(c)[0])} to {pct(ci(c)[1])}"

summary = pd.DataFrame([
    {"model": "ratio baseline", "county_MAE": round(full["ratio"]["mae"]), "better_than_ratio": "", "range_95": "",
     "spearman": round(full["ratio"]["rho"], 3), "storm_total_error_median": round(full["ratio"]["storm_err"], 3)},
    {"model": "boosted, base inputs (Hazus + wind)", "county_MAE": round(full["base"]["mae"]),
     "better_than_ratio": pct(full["base"]["skill"]), "range_95": rng_s("base_skill"),
     "spearman": round(full["base"]["rho"], 3), "storm_total_error_median": round(full["base"]["storm_err"], 3)},
    {"model": f"boosted, base + {name}", "county_MAE": round(full["with_new"]["mae"]),
     "better_than_ratio": pct(full["with_new"]["skill"]), "range_95": rng_s("new_skill"),
     "spearman": round(full["with_new"]["rho"], 3), "storm_total_error_median": round(full["with_new"]["storm_err"], 3)},
    {"model": f"added by {name}", "county_MAE": "", "better_than_ratio": pct(full["added"]), "range_95": rng_s("added"),
     "spearman": "", "storm_total_error_median": ""}])
summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)

o = d[["storm", "year", "state", "county_fips", TARGET]].copy()
for k, p in pred.items():
    o["pred_" + k] = p.round()
o.to_csv(os.path.join(OUT, "predictions_held_out.csv"), index=False)
st = o.groupby(["storm", "year"])[[TARGET] + ["pred_" + k for k in pred]].sum().round()
st.sort_values(TARGET, ascending=False).to_csv(os.path.join(OUT, "storm_totals_held_out.csv"))

lo, hi = ci("added")
verdict = ("helped: the 95% range of the added skill is above 0" if lo > 0 else
           "hurt: the 95% range of the added skill is below 0" if hi < 0 else
           "no evidence it helps or hurts: the 95% range of the added skill includes 0")
print("\n" + summary.to_string(index=False))
print(f"\nVerdict for {name}: {verdict}.")
top = st.sort_values(TARGET, ascending=False).head(3)
print("Biggest hurricanes, held out (actual vs base vs with new data):")
for (s, yr), r in top.iterrows():
    print(f"  {s} {yr}: ${r[TARGET] / 1e6:,.0f}M actual, ${r.pred_base / 1e6:,.0f}M base, ${r.pred_with_new / 1e6:,.0f}M with {name}")
print(f"\nReminder: check that every column of {name} would really have been available when the estimate is made.")
print(f"Results written to {os.path.relpath(OUT, HERE)}/")
