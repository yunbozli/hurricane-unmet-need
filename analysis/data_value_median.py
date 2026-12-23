"""
Predictive value of every data set, with the median-aiming models (check added after the main tests).

For each data set (added to Hazus + wind, or Hazus + wind alone):
  * train the median-aiming NeedCast-Q (quantile regression), NeedCast-T (absolute-error boosted trees)
    and NeedCast-N (absolute-error neural network) with each hurricane held out in turn,
  * report each model's typical county error (MAE) and the simple-guess MAE (training median for every county),
  * predictive value = max over Q, T, N of (1 - model MAE / simple-guess MAE); its 95% range takes the max
    within each of 2,000 resamples of whole hurricanes (same draws for every model and data set).
NeedCast-R (median ratio) uses Hazus only, so it is the same for every data set and is shown once.
Taking the best of three after seeing the results gives a small head start (see nested_selection_median.py
for the clean version of Tests 1-3).

Same model settings as run_median_models.py and run_mlp_median.py; same data sets and columns as rank_data_sets.py.
Writes results_data_value/data_value_median_models.csv and per-model held-out predictions.
"""
import os, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_data_value")
os.makedirs(OUT, exist_ok=True)
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
KEYS = ["storm", "year", "state", "county_fips"]
SETS = [
    ("Hazus + wind only (baseline)", [], None, "soon after landfall"),
    ("+ FEMA damage counts (positive control)", ["positive_control/fema_damage_counts.csv"], None, "weeks after landfall"),
    ("+ Storm track", ["track_features/track_county.csv"], None, "hours to days after (forecast version before)"),
    ("+ NOAA flood records (Test 2)", ["unmet_county/noaa_flood_county.csv"], None, "months after"),
    ("+ Rainfall forecast (72 h)", ["rain_forecast/qpf72_county.csv"], None, "1 day before landfall (11 of 17 storms)"),
    ("+ SVI + surge forecast (Test 3)", ["unmet_county/svi_county.csv", "unmet_county/psurge_county.csv"],
     ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes", "slosh_surge_ft"], "before landfall"),
    ("+ FEMA flood-risk scores (NRI)", ["flood_risk_nri/nri_flood_county.csv"], None, "before landfall (fixed)"),
]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d0 = t[t.in_hazus_area == 1].copy().reset_index(drop=True)
d0["county_fips"] = d0.county_fips.str.zfill(5)
for c in BASE:
    d0[c] = pd.to_numeric(d0[c], errors="coerce").fillna(0)
y = d0.owner_unmet_need.astype(float).values
sid = (d0.storm + " " + d0.year.astype(str)).values
econ = d0.hazus_EconLoss.values
U = np.unique(sid)


def add_set(files, only):
    d, new = d0.copy(), []
    for f in files:
        e = pd.read_csv(os.path.join(HERE, f), dtype={"county_fips": str})
        e["county_fips"] = e.county_fips.str.zfill(5)
        keys = [k for k in KEYS if k in e.columns]
        cols = [c for c in e.columns if c not in KEYS and pd.api.types.is_numeric_dtype(e[c])]
        if only:
            cols = [c for c in cols if c in only]
        cols = [c for c in cols if c not in d.columns]
        d = d.merge(e[keys + cols], on=keys, how="left", validate="many_to_one")
        new += cols
    assert len(d) == len(d0)
    return np.log1p(d[BASE + new].apply(pd.to_numeric, errors="coerce").clip(lower=0).values), new


def nn_train_predict(Xtr, ytr, Xte, seed, steps=3000, lr=1e-3, alpha=1e-2):
    # identical to run_mlp_median.py (target in $ millions)
    rng = np.random.default_rng(seed)
    sizes = [Xtr.shape[1], 32, 16, 1]
    W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    bvec = [np.zeros(b) for b in sizes[1:]]
    bvec[-1][:] = np.median(ytr)
    params = W + bvec
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    n = len(ytr)
    for it in range(1, steps + 1):
        h1 = np.maximum(Xtr @ W[0] + bvec[0], 0)
        h2 = np.maximum(h1 @ W[1] + bvec[1], 0)
        out = (h2 @ W[2] + bvec[2]).ravel()
        g = (np.sign(out - ytr) / n)[:, None]
        gW2, gb2 = h2.T @ g + alpha * W[2] / n, g.sum(0)
        g2 = (g @ W[2].T) * (h2 > 0)
        gW1, gb1 = h1.T @ g2 + alpha * W[1] / n, g2.sum(0)
        g1 = (g2 @ W[1].T) * (h1 > 0)
        gW0, gb0 = Xtr.T @ g1 + alpha * W[0] / n, g1.sum(0)
        grads = [gW0, gW1, gW2, gb0, gb1, gb2]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr ** 2
            p -= lr * (m[i] / (1 - 0.9 ** it)) / (np.sqrt(v[i] / (1 - 0.999 ** it)) + 1e-8)
    h1 = np.maximum(Xte @ W[0] + bvec[0], 0)
    h2 = np.maximum(h1 @ W[1] + bvec[1], 0)
    return np.clip((h2 @ W[2] + bvec[2]).ravel(), 0, None)


def fold(X, s):
    te, tr = sid == s, sid != s
    q = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")).fit(X[tr], y[tr]).predict(X[te])
    tt = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, max_depth=3, learning_rate=0.05,
                                       min_samples_leaf=20, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    med = np.nanmedian(X[tr], axis=0)
    Xs = np.where(np.isnan(X), med, X)
    mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
    Xs = (Xs - mu) / sd
    nn = 1e6 * np.mean([nn_train_predict(Xs[tr], y[tr] / 1e6, Xs[te], k) for k in range(5)], axis=0)
    return s, np.clip(q, 0, None), np.clip(tt, 0, None), nn


def wmedian(v, w):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w)
    return v[np.searchsorted(c, c[-1] / 2)]


guess = np.zeros(len(y)); ratio = np.zeros(len(y))
for k in U:
    te, tr = sid == k, sid != k
    guess[te] = np.median(y[tr])
    m = tr & (econ > 0)
    ratio[te] = wmedian(y[m] / econ[m], econ[m]) * econ[te]
mae = lambda p, idx=slice(None): np.abs(p[idx] - y[idx]).mean()
ids = {s: np.where(sid == s)[0] for s in U}
rng = np.random.default_rng(0)
draws = [np.concatenate([ids[s] for s in rng.choice(U, len(U), replace=True)]) for _ in range(2000)]
power = lambda p, idx: 1 - mae(p, idx) / mae(guess, idx)

rows = []
preds = d0[KEYS].copy(); preds["owner_unmet_need"] = y; preds["median_guess"] = guess; preds["R_med"] = np.round(ratio)
for name, files, only, when in SETS:
    X, cols = add_set(files, only)
    res = Parallel(n_jobs=-1)(delayed(fold)(X, s) for s in U)
    P = {m: np.zeros(len(y)) for m in "QTN"}
    for s, q, tt, nn in res:
        P["Q"][sid == s], P["T"][sid == s], P["N"][sid == s] = q, tt, nn
    full = {m: power(P[m], np.arange(len(y))) for m in "QTN"}
    best = max("QTN", key=lambda m: full[m])
    bmax = np.array([max(power(P[m], i) for m in "QTN") for i in draws])
    tag = name.split("(")[0].strip("+ ").strip()
    for m in "QTN":
        preds[f"{m}_med | {tag}"] = np.round(P[m])
    rows.append({"data_set": name, "available": when, "columns_added": " ".join(cols),
                 "MAE_simple_guess": round(mae(guess)), "MAE_R": round(mae(ratio)),
                 "MAE_Q": round(mae(P["Q"])), "MAE_T": round(mae(P["T"])), "MAE_N": round(mae(P["N"])),
                 "power_Q": round(full["Q"], 3), "power_T": round(full["T"], 3), "power_N": round(full["N"], 3),
                 "predictive_value": round(full[best], 3), "pv_95_low": round(np.percentile(bmax, 2.5), 3),
                 "pv_95_high": round(np.percentile(bmax, 97.5), 3), "best_model": f"NeedCast-{best} (median)"})
    print(f"{name}: predictive value {full[best]:+.1%} ({np.percentile(bmax, 2.5):+.1%} to {np.percentile(bmax, 97.5):+.1%}), "
          f"MAE Q ${mae(P['Q'])/1e6:.2f}M T ${mae(P['T'])/1e6:.2f}M N ${mae(P['N'])/1e6:.2f}M", flush=True)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "data_value_median_models.csv"), index=False)
preds.to_csv(os.path.join(OUT, "data_value_median_predictions.csv"), index=False)
print(res[["data_set", "MAE_simple_guess", "MAE_Q", "MAE_T", "MAE_N", "predictive_value", "pv_95_low", "pv_95_high", "best_model"]].to_string(index=False))
