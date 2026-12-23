"""
Clean (nested) model choice for the median-targeting models on the four data sets not covered by
nested_selection_median.py: rainfall forecast, FEMA flood-risk scores (NRI), storm track, FEMA damage counts.
Check added after the main tests.

Step 1 (this script, slow): for each held-out hurricane s, leave out each of the other 16 hurricanes in turn,
train NeedCast-Q, -T and -N on the remaining 15, score on the one left out, and save the pooled county error
of each model (results_data_value/nested_more_inner_errors_<part>.csv). Same models, settings and columns as
data_value_median.py. Run with the data-set names to do, e.g.:
    python3 nested_more_median.py "+ Storm track" "+ FEMA flood-risk scores (NRI)"
Step 2 (nested_more_median_finish.py, fast): pick the model with the lowest inner error for each held-out
hurricane, use its ordinary held-out prediction (data_value_median_predictions.csv), and score it.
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
import sys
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



def fit_predict(m, X, tr, te):
    if m == "Q":
        mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs"))
        return np.clip(mdl.fit(X[tr], y[tr]).predict(X[te]), 0, None)
    if m == "T":
        mdl = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, max_depth=3, learning_rate=0.05,
                                            min_samples_leaf=20, random_state=0)
        return np.clip(mdl.fit(X[tr], y[tr]).predict(X[te]), 0, None)
    med = np.nanmedian(X[tr], axis=0)
    Xs = np.where(np.isnan(X), med, X)
    mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
    Xs = (Xs - mu) / sd
    return 1e6 * np.mean([nn_train_predict(Xs[tr], y[tr] / 1e6, Xs[te], k) for k in range(5)], axis=0)


def inner_errors(name, s, X):
    err = {m: 0.0 for m in "QTN"}
    n = 0
    for j in U:
        if j == s:
            continue
        te = sid == j
        tr = (sid != s) & (sid != j)
        for m in "QTN":
            err[m] += np.abs(fit_predict(m, X, tr, te) - y[te]).sum()
        n += te.sum()
    return name, s, {m: v / n for m, v in err.items()}


names = sys.argv[1:]
spec = {name: (files, only) for name, files, only, when in SETS}
jobs = []
for name in names:
    X, _ = add_set(*spec[name])
    jobs += [(name, s, X) for s in U]
res = Parallel(n_jobs=-1, verbose=5)(delayed(inner_errors)(n, s, X) for n, s, X in jobs)
part = "_".join("".join(ch for ch in n if ch.isalnum())[:12] for n in names)
out = pd.DataFrame([{"data": n, "held_out": s, **{f"inner_MAE_{m}": v for m, v in e.items()}} for n, s, e in res])
out.to_csv(os.path.join(OUT, f"nested_more_inner_errors_{part}.csv"), index=False)
print(out.groupby("data").size())
