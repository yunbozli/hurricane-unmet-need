"""
Original (average-aiming) NeedCast-P, -T and -N on the rainfall-forecast data (check added after the main tests).

Inputs: Hazus + wind (Test 1 inputs) + 72-hour forecast rain (qpf72_mean_in, qpf72_max_in; 11 of 17 storms have it,
the rest are missing). Each hurricane held out in turn. Same model settings as run_unmet_models.py and run_mlp.py
(P: Poisson regression; T: boosted trees with Poisson loss; N: neural network on log scale, 5 seeds).
Reports each model's county error (MAE), power vs the simple guess (1 - MAE / simple-guess MAE) and the predictive
value (best of P, T, N), with 95% ranges from 2,000 resamples of whole hurricanes. Hazus + wind alone is shown for
comparison. Writes results_data_value/rain_original_models.csv.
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
RAIN = ["qpf72_mean_in", "qpf72_max_in"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
d["county_fips"] = d.county_fips.str.zfill(5)
e = pd.read_csv(os.path.join(HERE, "rain_forecast", "qpf72_county.csv"), dtype={"county_fips": str})
e["county_fips"] = e.county_fips.str.zfill(5)
d = d.merge(e[["storm", "year", "county_fips"] + RAIN], on=["storm", "year", "county_fips"], how="left", validate="one_to_one")
for c in BASE:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
d = d.reset_index(drop=True)
sid = (d.storm + " " + d.year.astype(str)).values
y = d.owner_unmet_need.astype(float).values
U = np.unique(sid)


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
for name, feats in [("Hazus + wind only (Test 1)", BASE), ("+ Rainfall forecast (72 h)", BASE + RAIN)]:
    X = np.log1p(d[feats].apply(pd.to_numeric, errors="coerce").clip(lower=0).values)
    P = {m: np.zeros(len(y)) for m in "PTN"}
    for s, p, tt, nn in Parallel(n_jobs=-1)(delayed(fold)(X, s) for s in U):
        P["P"][sid == s], P["T"][sid == s], P["N"][sid == s] = p, tt, nn
    full = {m: power(P[m], np.arange(len(y))) for m in "PTN"}
    best = max("PTN", key=lambda m: full[m])
    bmax = np.array([max(power(P[m], i) for m in "PTN") for i in draws])
    row = {"data_set": name, "MAE_simple_guess": round(mae(guess))}
    for m in "PTN":
        b = np.array([power(P[m], i) for i in draws])
        row.update({f"MAE_{m}": round(mae(P[m])), f"power_{m}": round(full[m], 3),
                    f"power_{m}_95_low": round(np.percentile(b, 2.5), 3), f"power_{m}_95_high": round(np.percentile(b, 97.5), 3)})
    row.update({"predictive_value": round(full[best], 3), "pv_95_low": round(np.percentile(bmax, 2.5), 3),
                "pv_95_high": round(np.percentile(bmax, 97.5), 3), "best_model": f"NeedCast-{best}",
                "harvey_P": round(P["P"][sid == "HARVEY 2017"].sum()), "harvey_T": round(P["T"][sid == "HARVEY 2017"].sum()),
                "harvey_N": round(P["N"][sid == "HARVEY 2017"].sum())})
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "rain_original_models.csv"), index=False)
print(res.T.to_string())
