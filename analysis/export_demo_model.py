"""
Export the demo page's "Try the model" model: boosted trees trained on all 17 hurricanes with the Test 1 inputs
(Hazus + wind only), so the form gives an early estimate from data that exists soon after landfall.
(The NOAA flood records used in Test 2 are published months later, so they are not used here.)

Same settings as run_unmet_models.py (HistGradientBoosting, Poisson loss, 200 trees, depth 3, learning rate 0.05,
min 20 counties per leaf; inputs are log1p of each column). Writes demo_model.json in the format index.html reads
({base, trees: [{v, f, t, l, r, leaf}], features, ratio}) and checks that a plain re-implementation of the page's
predict() gives the same answers as scikit-learn on all counties.

Usage:  cd analysis && python3 export_demo_model.py
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
FEATS = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
for c in FEATS:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
y = d.owner_unmet_need.astype(float).values
X = np.log1p(d[FEATS].clip(lower=0).values)
m = HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3, learning_rate=0.05,
                                  min_samples_leaf=20, random_state=0).fit(X, y)

trees = []
for pr in m._predictors:
    n = pr[0].nodes
    trees.append({"v": [float(v) for v in n["value"]], "f": [int(v) for v in n["feature_idx"]],
                  "t": [float(v) for v in n["num_threshold"]], "l": [int(v) for v in n["left"]],
                  "r": [int(v) for v in n["right"]], "leaf": [int(v) for v in n["is_leaf"]]})
out = {"base": float(np.ravel(m._baseline_prediction)[0]), "trees": trees, "features": FEATS,
       "ratio": float(y.sum() / d.hazus_EconLoss.sum())}


def js_predict(row):  # same steps as predict() in index.html
    s = out["base"]
    for tr in out["trees"]:
        i = 0
        while not tr["leaf"][i]:
            i = tr["l"][i] if row[tr["f"][i]] <= tr["t"][i] else tr["r"][i]
        s += tr["v"][i]
    return np.exp(s)


mine = np.array([js_predict(r) for r in X])
sk = m.predict(X)
print(f"{len(trees)} trees, {len(FEATS)} inputs; ratio {out['ratio']:.4f}")
print(f"largest relative difference, page vs scikit-learn, over {len(X)} counties: {np.max(np.abs(mine - sk) / sk):.2e}")
json.dump(out, open(os.path.join(HERE, "demo_model.json"), "w"))
print("wrote demo_model.json")
