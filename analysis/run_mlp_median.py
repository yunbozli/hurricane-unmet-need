"""
Median-aiming neural network (NeedCast-N, median version). Check added after the main tests.

Why: county error (mean absolute error) is lowest for a prediction of the MEDIAN, while the original
NeedCast-N learns on a log scale with squared error. This version trains the same network shape to minimise
absolute error directly, so it aims for the median, like the median-aiming trees and quantile regression.

Settings (fixed before running): inputs log1p(x), missing filled with the training median, standardised;
two hidden layers of 32 and 16 ReLU units; output = unmet need in $ millions; loss = mean absolute error
+ L2 penalty 1e-2 * sum(w^2) / (2 n) (as in scikit-learn's alpha); Adam, learning rate 1e-3, 3000 full-batch
steps; average of 5 networks (seeds 0-4). Written in NumPy because scikit-learn's network cannot use
absolute-error loss. Each hurricane held out in turn. Writes results_median_models/mlp_median_predictions.csv.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_median_models")
os.makedirs(OUT, exist_ok=True)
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
storms = (d.storm + " " + d.year.astype(str)).values
y = d.owner_unmet_need.astype(float).values / 1e6
TESTS = {"test1": BASE, "test2": BASE + NOAA, "test3": BASE + EARLY}


def train_predict(Xtr, ytr, Xte, seed, steps=3000, lr=1e-3, alpha=1e-2):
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


out = d[K4].copy()
out["owner_unmet_need"] = y * 1e6
for name, feats in TESTS.items():
    X = np.log1p(d[feats].clip(lower=0).values)
    pred = np.zeros(len(d))
    for s in np.unique(storms):
        te, tr = storms == s, storms != s
        med = np.nanmedian(X[tr], axis=0)
        Xs = np.where(np.isnan(X), med, X)
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        Xs = (Xs - mu) / sd
        pred[te] = np.mean([train_predict(Xs[tr], y[tr], Xs[te], k) for k in range(5)], axis=0)
    out[f"pred_mlp_median_{name}"] = np.round(pred * 1e6)
    print(name, "county MAE $M", round(np.abs(pred - y).mean(), 2))
out.to_csv(os.path.join(OUT, "mlp_median_predictions.csv"), index=False)
