"""
Step 2 of the clean (nested) model choice for rainfall, flood-risk scores, storm track and FEMA damage counts
(median-targeting models; check added after the main tests). For each held-out hurricane, the model with the
lowest inner error (from nested_more_median.py, computed without that hurricane) is chosen, and its ordinary
held-out prediction from data_value_median_predictions.csv is scored. Predictive value = 1 - (county error of
the chosen predictions / county error of the constant median model); 95% range from 2,000 resamples of whole
hurricanes (same draws as data_value_median.py). Writes results_data_value/nested_more_predictive_value.csv.
The inner errors for three of the data sets were computed on a second machine (scikit-learn 1.7.2 instead of 1.9.1),
which affects only which model is chosen.
"""
import glob, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DV = os.path.join(HERE, "results_data_value")
inner = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(DV, "nested_more_inner_errors_*.csv")))], ignore_index=True)
p = pd.read_csv(os.path.join(DV, "data_value_median_predictions.csv"), dtype={"county_fips": str})
y = p.owner_unmet_need.values
g = p.median_guess.values
sid = (p.storm + " " + p.year.astype(str)).values
U = np.unique(sid)
ids = {s: np.where(sid == s)[0] for s in U}
rng = np.random.default_rng(0)
draws = [np.concatenate([ids[s] for s in rng.choice(U, len(U), replace=True)]) for _ in range(2000)]
TAG = {"+ FEMA damage counts (positive control)": "FEMA damage counts", "+ Storm track": "Storm track",
       "+ Rainfall forecast (72 h)": "Rainfall forecast", "+ FEMA flood-risk scores (NRI)": "FEMA flood-risk scores"}
rows = []
for name, tag in TAG.items():
    e = inner[inner.data == name].set_index("held_out")
    if len(e) != len(U):
        print("missing", name, len(e)); continue
    pick = {s: min("QTN", key=lambda m: e.loc[s, f"inner_MAE_{m}"]) for s in U}
    clean = np.array([p[f"{pick[s]}_med | {tag}"].values[i] for i, s in enumerate(sid)], dtype=float)
    pw = lambda idx: 1 - np.abs(clean[idx] - y[idx]).mean() / np.abs(g[idx] - y[idx]).mean()
    b = np.array([pw(i) for i in draws])
    c = pd.Series(pick).value_counts()
    rows.append({"data_set": name, "predictive_value_clean": round(pw(np.arange(len(y))), 3),
                 "pv_95_low": round(np.percentile(b, 2.5), 3), "pv_95_high": round(np.percentile(b, 97.5), 3),
                 "county_MAE": round(np.abs(clean - y).mean()),
                 **{f"times_chosen_{m}": int(c.get(m, 0)) for m in "QTN"}})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(DV, "nested_more_predictive_value.csv"), index=False)
print(res.to_string(index=False))
