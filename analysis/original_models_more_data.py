"""
Original (average-aiming) NeedCast-P, -T and -N on the three data sets that had not been run with all three:
FEMA damage counts (positive control), storm track and FEMA flood-risk scores (NRI). Check added after the main tests.

Each data set is added to Hazus + wind (not on top of each other). Each hurricane held out in turn; same model
settings as run_unmet_models.py and run_mlp.py, same columns as rank_data_sets.py. Power = 1 - (model county error /
error of guessing the training median for every county); predictive value = best of P, T, N, with 95% ranges from
2,000 resamples of whole hurricanes (max taken within each resample). Writes results_data_value/original_models_more_data.csv.
"""
import os, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_data_value")
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
KEYS = ["storm", "year", "state", "county_fips"]
SETS = [("+ FEMA damage counts (positive control)", "positive_control/fema_damage_counts.csv"),
        ("+ Storm track", "track_features/track_county.csv"),
        ("+ FEMA flood-risk scores (NRI)", "flood_risk_nri/nri_flood_county.csv")]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d0 = t[t.in_hazus_area == 1].copy().reset_index(drop=True)
d0["county_fips"] = d0.county_fips.str.zfill(5)
for c in BASE:
    d0[c] = pd.to_numeric(d0[c], errors="coerce").fillna(0)
y = d0.owner_unmet_need.astype(float).values
sid = (d0.storm + " " + d0.year.astype(str)).values
U = np.unique(sid)


def add_set(f):
    e = pd.read_csv(os.path.join(HERE, f), dtype={"county_fips": str})
    e["county_fips"] = e.county_fips.str.zfill(5)
    keys = [k for k in KEYS if k in e.columns]
    cols = [c for c in e.columns if c not in KEYS and pd.api.types.is_numeric_dtype(e[c]) and c not in d0.columns]
    d = d0.merge(e[keys + cols], on=keys, how="left", validate="many_to_one")
    assert len(d) == len(d0)
    return np.log1p(d[BASE + cols].apply(pd.to_numeric, errors="coerce").clip(lower=0).values), cols


def fold(X, s):
    te, tr = sid == s, sid != s
    p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      PoissonRegressor(alpha=1.0, max_iter=1000)).fit(X[tr], y[tr]).predict(X[te])
    tt = HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3, learning_rate=0.05,
                                       min_samples_leaf=20, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    nn = np.mean([make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000, random_state=k))
                  .fit(X[tr], np.log1p(y[tr])).predict(X[te]) for k in range(5)], axis=0)
    return s, np.clip(p, 0, None), np.clip(tt, 0, None), np.clip(np.expm1(nn), 0, None)


guess = np.zeros(len(y))
for k in U:
    guess[sid == k] = np.median(y[sid != k])
ids = {s: np.where(sid == s)[0] for s in U}
rng = np.random.default_rng(0)
draws = [np.concatenate([ids[s] for s in rng.choice(U, len(U), replace=True)]) for _ in range(2000)]
mae = lambda p, idx=slice(None): np.abs(p[idx] - y[idx]).mean()
power = lambda p, idx: 1 - mae(p, idx) / mae(guess, idx)

rows = []
for name, f in SETS:
    X, cols = add_set(f)
    P = {m: np.zeros(len(y)) for m in "PTN"}
    for s, p, tt, nn in Parallel(n_jobs=-1)(delayed(fold)(X, s) for s in U):
        P["P"][sid == s], P["T"][sid == s], P["N"][sid == s] = p, tt, nn
    full = {m: power(P[m], np.arange(len(y))) for m in "PTN"}
    best = max("PTN", key=lambda m: full[m])
    bmax = np.array([max(power(P[m], i) for m in "PTN") for i in draws])
    row = {"data_set": name, "columns_added": " ".join(cols), "MAE_simple_guess": round(mae(guess))}
    for m in "PTN":
        row.update({f"MAE_{m}": round(mae(P[m])), f"power_{m}": round(full[m], 3)})
    row.update({"predictive_value": round(full[best], 3), "pv_95_low": round(np.percentile(bmax, 2.5), 3),
                "pv_95_high": round(np.percentile(bmax, 97.5), 3), "best_model": f"NeedCast-{best}"})
    rows.append(row)
    print(row, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "original_models_more_data.csv"), index=False)
