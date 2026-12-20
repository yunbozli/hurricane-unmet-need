"""
Unmet-need project: can Hazus outputs predict county-level FEMA-recorded owner unmet need
on hurricanes the model has never seen?

Rules fixed BEFORE any result is seen (do not change after running):
  Rows:     unmet_county/county_table.csv with in_hazus_area == 1 (county has both FEMA data and a Hazus result).
  Target:   owner_unmet_need = FEMA-inspected owner damage - FEMA repair/replace aid, in dollars.
  Inputs:   Hazus county totals (EconLoss, Affected, Minor, Major, Destroyed, DisplacedHouseholds, ShelterNeeds,
            Households) and the storm's near-land maximum wind. Only things known before FEMA inspections.
  Methods:  A. Baseline: historical ratio (total unmet need / total Hazus EconLoss on training hurricanes) x county EconLoss.
            B. Poisson regression (linear, on log inputs).
            C. Gradient-boosted trees (scikit-learn HistGradientBoosting, Poisson loss, 200 trees, depth 3,
               learning rate 0.05, min 20 counties per leaf).
            Poisson loss predicts mean dollars directly, so no log back-transform correction is needed.
  Test:     leave one hurricane out (all its counties, in every state, held out together).
  Scores:   county mean absolute error (MAE, $), county Spearman rank correlation, and storm-wide total error
            (|predicted total - actual total| / actual total, per hurricane). Skill = 1 - MAE / baseline MAE.
            95% ranges by resampling whole hurricanes 2,000 times.
  If B or C does not beat A on unseen hurricanes, that is reported as the result.

Test 2 (added Dec 19 after Test 1 showed Hazus misses flood-driven storms; rules fixed before running it):
  same rows, methods and scores, with four NOAA Storm Events inputs added to B and C:
  n_flood_events, noaa_flood_damage, n_surge_events, noaa_surge_damage (from build_noaa_flood_county.py).
  The baseline A stays the Hazus-only ratio, so Test 1 and Test 2 share one yardstick.

Test 3 (added Dec 19-20, rules fixed before running it): EARLY-ONLY inputs, all known by landfall:
  Test 1 inputs + CDC/ATSDR SVI (svi_overall, svi_socioeconomic, svi_pct_65plus, svi_pct_mobile_homes)
  + slosh_surge_ft (NHC P-Surge 10%-exceedance surge forecast). No NOAA Storm Events or NFIP inputs.
  Missing values (SVI for Puerto Rico / Virgin Islands; storms absent from the P-Surge archive) stay missing:
  the boosted trees handle them natively; the Poisson regression fills them with the training median.
  Same rows, methods (A, B, C), scores and 95% ranges as Tests 1 and 2.

Diagnostic (added Dec 20 at a teammate's suggestion, rules fixed before running it): --total uses the Test 1 inputs
  and methods but changes the TARGET to owner total need = FEMA-inspected owner damage (aid + unmet need), to ask
  whether unmet need is hard to predict because of the storm or because of how aid is paid out.

Usage:  cd data && python3 run_unmet_models.py            Test 1, writes results_unmet/
        cd data && python3 run_unmet_models.py --flood    Test 2, writes results_unmet_flood/
        cd data && python3 run_unmet_models.py --early    Test 3, writes results_unmet_early/
        cd data && python3 run_unmet_models.py --total    diagnostic, writes results_total_need/
(needs pandas, numpy, scipy, scikit-learn)
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOD = "--flood" in sys.argv
EARLY = "--early" in sys.argv
TOTAL = "--total" in sys.argv
OUT = os.path.join(HERE, "results_total_need" if TOTAL else "results_unmet_early" if EARLY else "results_unmet_flood" if FLOOD else "results_unmet")
os.makedirs(OUT, exist_ok=True)
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
FEATS = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
NOAA = ["n_flood_events", "noaa_flood_damage", "n_surge_events", "noaa_surge_damage"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
if FLOOD:
    nf = pd.read_csv(os.path.join(HERE, "unmet_county", "noaa_flood_county.csv"), dtype={"county_fips": str})
    nf["county_fips"] = nf.county_fips.str.zfill(5); d["county_fips"] = d.county_fips.str.zfill(5)
    d = d.merge(nf, on=["storm", "year", "state", "county_fips"], how="left", validate="one_to_one")
    assert d[NOAA].notna().all().all(), "some counties have no NOAA flood row"
    FEATS = FEATS + NOAA
    print("Test 2: Hazus + NOAA flooding inputs")
EARLY_COLS = ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes", "slosh_surge_ft"]
if EARLY:
    d["county_fips"] = d.county_fips.str.zfill(5)
    for f in ["svi_county.csv", "psurge_county.csv"]:
        e = pd.read_csv(os.path.join(HERE, "unmet_county", f), dtype={"county_fips": str})
        e["county_fips"] = e.county_fips.str.zfill(5)
        e = e[["storm", "year", "state", "county_fips"] + [c for c in EARLY_COLS if c in e.columns]]
        d = d.merge(e, on=["storm", "year", "state", "county_fips"], how="left", validate="one_to_one")
    FEATS = FEATS + EARLY_COLS
    print("Test 3: early-only inputs (Hazus, wind, SVI, SLOSH P-Surge); missing values: "
          + ", ".join(f"{c} {int(d[c].isna().sum())}" for c in EARLY_COLS))
d["storm_id"] = d.storm + " " + d.year.astype(str)
for c in FEATS:
    d[c] = pd.to_numeric(d[c], errors="coerce")
    if not (EARLY and c in EARLY_COLS):
        d[c] = d[c].fillna(0)
TARGET = "owner_totalDamage" if TOTAL else "owner_unmet_need"
y = d[TARGET].astype(float).values
X = np.log1p(d[FEATS].clip(lower=0).values)
storms = d.storm_id.values
print(f"{len(d)} counties, {d.storm_id.nunique()} hurricanes, {d.groupby(['storm_id', 'state']).ngroups} storm-states; "
      f"target {TARGET}, total ${y.sum():,.0f}")
if d.storm_id.nunique() < 3:
    raise SystemExit("Fewer than 3 hurricanes: stop rule says fall back to a proof of concept.")


def models():
    return {"B_poisson": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000)),
            "C_boosted": HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3,
                                                       learning_rate=0.05, min_samples_leaf=20, random_state=0)}


pred = {k: np.zeros(len(d)) for k in ["A_ratio", "B_poisson", "C_boosted"]}
econ = d.hazus_EconLoss.values
for s in np.unique(storms):
    te, tr = storms == s, storms != s
    pred["A_ratio"][te] = y[tr].sum() / max(econ[tr].sum(), 1) * econ[te]
    for k, mdl in models().items():
        mdl.fit(X[tr], y[tr])
        pred[k][te] = mdl.predict(X[te])


def scores(idx):
    out = {}
    for k, p in pred.items():
        e = np.abs(p[idx] - y[idx])
        tot = pd.DataFrame({"s": storms[idx], "p": p[idx], "y": y[idx]}).groupby("s").sum()
        tot = tot[tot.y > 0]
        out[k] = {"county_MAE": e.mean(),
                  "county_spearman": spearmanr(p[idx], y[idx])[0],
                  "storm_total_error_median": np.median(np.abs(tot.p - tot.y) / tot.y)}
    return out


full = scores(np.arange(len(d)))
rng = np.random.default_rng(0)
ids = {s: np.where(storms == s)[0] for s in np.unique(storms)}
keys = list(ids)
boot = []
for _ in range(2000):
    pick = rng.choice(keys, len(keys), replace=True)
    idx = np.concatenate([ids[s] for s in pick])
    sc = scores(idx)
    boot.append({f"{k}_{m}": v for k, r in sc.items() for m, v in r.items()}
                | {f"{k}_skill": 1 - sc[k]["county_MAE"] / sc["A_ratio"]["county_MAE"] for k in sc})
boot = pd.DataFrame(boot)

rows = []
for k, r in full.items():
    lo_hi = lambda m: tuple(np.nanpercentile(boot[f"{k}_{m}"], [2.5, 97.5]))
    sk = 1 - r["county_MAE"] / full["A_ratio"]["county_MAE"]
    rows.append({"method": k, "county_MAE": round(r["county_MAE"]), "MAE_95": tuple(round(v) for v in lo_hi("county_MAE")),
                 "skill_vs_baseline": round(sk, 3), "skill_95": tuple(round(v, 3) for v in lo_hi("skill")),
                 "county_spearman": round(r["county_spearman"], 3), "spearman_95": tuple(round(v, 3) for v in lo_hi("county_spearman")),
                 "storm_total_error_median": round(r["storm_total_error_median"], 3)})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "metrics.csv"), index=False)

o = d[["storm", "year", "state", "county_fips", TARGET]].copy()
for k, p in pred.items():
    o["pred_" + k] = p.round()
o.to_csv(os.path.join(OUT, "predictions_held_out.csv"), index=False)
st = o.groupby(["storm", "year"])[[TARGET] + ["pred_" + k for k in pred]].sum().round()
st.to_csv(os.path.join(OUT, "storm_totals_held_out.csv"))

print("\nEach hurricane held out:")
print(res.to_string(index=False))
print("\nStorm-wide totals (held out):")
print(st.to_string())
