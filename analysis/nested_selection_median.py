"""
Fully clean predictive value of the data for the median-aiming models (check added after the main tests).

run_median_models.py reports the predictive value of each test's data as the BEST power among NeedCast-Q, -T
and -N (median versions), where power = 1 - (model county error / median-guess county error). Picking the best
after seeing every result gives a small head start. Here the model is chosen cleanly instead:

For each held-out hurricane s, leave out one of the other 16 hurricanes at a time, train Q, T and N on the
remaining 15, score each on the one left out, and pick the model with the lowest pooled county error. That
model's ordinary held-out prediction for s (trained on all 16, read from results_median_models/) is used.
Hurricane s never influences which model is used for it. The 95% range comes from resampling whole
hurricanes 2,000 times (same draws as run_median_models.py).

Same model settings as run_median_models.py and run_mlp_median.py. Runs in roughly 30-40 minutes on
2 CPU cores (the neural network is trained about 4,000 times).
Writes results_median_models/nested_predictive_value.csv and nested_inner_errors.csv.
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
OUT = os.path.join(HERE, "results_median_models")
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
NOAA = ["n_flood_events", "noaa_flood_damage", "n_surge_events", "noaa_surge_damage"]
EARLY = ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes", "slosh_surge_ft"]
K4 = ["storm", "year", "state", "county_fips"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
d["county_fips"] = d.county_fips.str.zfill(5)
for f, cols in [("noaa_flood_county.csv", NOAA), ("svi_county.csv", EARLY[:4]), ("psurge_county.csv", EARLY[4:])]:
    e = pd.read_csv(os.path.join(HERE, "unmet_county", f), dtype={"county_fips": str})
    e["county_fips"] = e.county_fips.str.zfill(5)
    d = d.merge(e[K4 + cols], on=K4, how="left", validate="one_to_one")
for c in BASE + NOAA:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
d = d.reset_index(drop=True)
sid = (d.storm + " " + d.year.astype(str)).values
y = d.owner_unmet_need.astype(float).values
TESTS = {"Test 1": BASE, "Test 2": BASE + NOAA, "Test 3": BASE + EARLY}
MODELS = "QTN"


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


def inner_errors(name, s):
    X = np.log1p(d[TESTS[name]].clip(lower=0).values)
    err = {m: 0.0 for m in MODELS}
    n = 0
    for j in np.unique(sid):
        if j == s:
            continue
        te = sid == j
        tr = (sid != s) & (sid != j)
        for m in MODELS:
            err[m] += np.abs(fit_predict(m, X, tr, te) - y[te]).sum()
        n += te.sum()
    return name, s, {m: v / n for m, v in err.items()}


jobs = [(name, s) for name in TESTS for s in np.unique(sid)]
res = Parallel(n_jobs=-1, verbose=5)(delayed(inner_errors)(n, s) for n, s in jobs)
inner = pd.DataFrame([{"test": n, "held_out": s, **{f"inner_MAE_{m}": v for m, v in e.items()}} for n, s, e in res])
inner["chosen"] = inner[[f"inner_MAE_{m}" for m in MODELS]].idxmin(axis=1).str[-1]
inner.to_csv(os.path.join(OUT, "nested_inner_errors.csv"), index=False)

pred = pd.read_csv(os.path.join(OUT, "predictions_held_out.csv"), dtype={"county_fips": str})
pred["county_fips"] = pred.county_fips.str.zfill(5)
pred = d[K4].merge(pred, on=K4, how="left", validate="one_to_one")
guess = pred.median_guess.values
ids = {s: np.where(sid == s)[0] for s in np.unique(sid)}
keys = list(ids)
rows = []
for n, name in enumerate(TESTS, 1):
    pick = inner[inner.test == name].set_index("held_out").chosen
    p = np.zeros(len(y))
    for s, idx in ids.items():
        p[idx] = pred[f"{pick[s]}_med_test{n}"].values[idx]

    def power(idx):
        return 1 - np.abs(p[idx] - y[idx]).mean() / np.abs(guess[idx] - y[idx]).mean()
    rng = np.random.default_rng(0)
    boot = [power(np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)])) for _ in range(2000)]
    rows.append({"test": name, "predictive_value_clean": round(power(np.arange(len(y))), 3),
                 "power_95_low": round(np.percentile(boot, 2.5), 3), "power_95_high": round(np.percentile(boot, 97.5), 3),
                 "county_MAE": round(np.abs(p - y).mean()),
                 **{f"times_chosen_{m}": int((pick == m).sum()) for m in MODELS}})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "nested_predictive_value.csv"), index=False)
print(res.to_string(index=False))
