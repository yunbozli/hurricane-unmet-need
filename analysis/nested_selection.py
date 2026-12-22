"""
Fully clean model choice for the predictive-power measure (data_value.py).

For each held-out hurricane s, the model is chosen using ONLY the other 16 hurricanes:
leave one of those 16 out at a time, train each model on the remaining 15, score it on the one left out,
and pick the model with the lowest pooled county error. The chosen model's prediction for s is then the
ordinary held-out prediction (trained on all 16), read from the saved result files. Hurricane s never
influences which model is used for it.

    predictive power = 1 - A / B
    B = county error of guessing, for every county, the median county unmet need of the training hurricanes
    A = county error of the cleanly chosen model

Models: Tests 1-3 choose among NeedCast-R, -P, -T and -N (same settings as run_unmet_models.py and run_mlp.py);
the rainfall-forecast test and the positive control choose between NeedCast-R and -T (data tester settings).
Runs in about 30 minutes on 2 CPU cores (the neural network is trained about 4,000 times). Writes results_data_value/.
"""
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_data_value")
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
for f, cols, keys in [("rain_forecast/qpf72_county.csv", ["qpf72_mean_in", "qpf72_max_in"], ["storm", "year", "county_fips"]),
                      ("positive_control/fema_damage_counts.csv",
                       ["fema_owner_registrations", "fema_owner_inspected", "fema_owner_damage_over_30k"], K4)]:
    e = pd.read_csv(os.path.join(HERE, f), dtype={"county_fips": str})
    e["county_fips"] = e.county_fips.str.zfill(5)
    d = d.merge(e[keys + cols], on=keys, how="left", validate="one_to_one")
for c in BASE + NOAA:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
d = d.reset_index(drop=True)
storms = (d.storm + " " + d.year.astype(str)).values
y = d.owner_unmet_need.astype(float).values
econ = d.hazus_EconLoss.values
SETS = {"Test 1": (BASE, "RPTN"), "Test 2": (BASE + NOAA, "RPTN"), "Test 3": (BASE + EARLY, "RPTN"),
        "Rain forecast": (BASE + ["qpf72_mean_in", "qpf72_max_in"], "RT"),
        "Positive control": (BASE + ["fema_owner_registrations", "fema_owner_inspected", "fema_owner_damage_over_30k"], "RT")}


def fit_predict(m, X, tr, te):
    if m == "R":
        return y[tr].sum() / max(econ[tr].sum(), 1) * econ[te]
    if m == "P":
        mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000))
        return mdl.fit(X[tr], y[tr]).predict(X[te])
    if m == "T":
        mdl = HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3, learning_rate=0.05,
                                            min_samples_leaf=20, random_state=0)
        return mdl.fit(X[tr], y[tr]).predict(X[te])
    p = np.mean([make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000, random_state=k))
                 .fit(X[tr], np.log1p(y[tr])).predict(X[te]) for k in range(5)], axis=0)
    return np.clip(np.expm1(p), 0, None)


def inner_errors(name, s):
    feats, models = SETS[name]
    X = np.log1p(d[feats].clip(lower=0).values)
    others = [k for k in np.unique(storms) if k != s]
    err = {m: 0.0 for m in models}
    n = 0
    for j in others:
        te = storms == j
        tr = (storms != s) & (storms != j)
        for m in models:
            err[m] += np.abs(fit_predict(m, X, tr, te) - y[te]).sum()
        n += te.sum()
    return name, s, {m: v / n for m, v in err.items()}


jobs = [(name, s) for name in SETS for s in np.unique(storms)]
res = Parallel(n_jobs=-1, verbose=5)(delayed(inner_errors)(n, s) for n, s in jobs)
inner = pd.DataFrame([{"data": n, "held_out": s, **{f"inner_MAE_{m}": v for m, v in e.items()}} for n, s, e in res])
inner.to_csv(os.path.join(OUT, "nested_inner_errors.csv"), index=False)

# outer (ordinary held-out) predictions, as saved by the earlier scripts
mlp = pd.read_csv(os.path.join(HERE, "results_mlp", "predictions_held_out.csv"), dtype={"county_fips": str})
OUTER = {}
for n, folder in [(1, "results_unmet"), (2, "results_unmet_flood"), (3, "results_unmet_early")]:
    p = pd.read_csv(os.path.join(HERE, folder, "predictions_held_out.csv"), dtype={"county_fips": str})
    p = p.merge(mlp[K4 + [f"pred_mlp_test{n}"]].assign(county_fips=lambda x: x.county_fips.str.zfill(5)),
                on=K4, how="left", validate="one_to_one")
    OUTER[f"Test {n}"] = p.rename(columns={"pred_A_ratio": "R", "pred_B_poisson": "P", "pred_C_boosted": "T", f"pred_mlp_test{n}": "N"})
for name, folder in [("Rain forecast", "rain_forecast_qpf72"), ("Positive control", "positive_control_fema_counts")]:
    p = pd.read_csv(os.path.join(HERE, "results_new_data", folder, "predictions_held_out.csv"), dtype={"county_fips": str})
    OUTER[name] = p.rename(columns={"pred_ratio": "R", "pred_with_new": "T"})

LABEL = {"Test 1": "Hazus + wind (Test 1)", "Test 2": "+ NOAA flood records (Test 2)",
         "Test 3": "+ SVI + SLOSH surge (Test 3)", "Rain forecast": "+ forecast rain (11 storms)",
         "Positive control": "+ FEMA damage counts (best case, not early)"}
rows = []
for name, (feats, models) in SETS.items():
    p = OUTER[name].copy()
    p["county_fips"] = p.county_fips.astype(str).str.zfill(5)
    sid = (p.storm + " " + p.year.astype(str)).values
    yy = p.owner_unmet_need.values
    g = np.zeros(len(p))
    for k in np.unique(sid):
        g[sid == k] = np.median(yy[sid != k])
    pick = inner[inner.data == name].set_index("held_out")
    chosen_model = {s: min(models, key=lambda m: pick.loc[s, f"inner_MAE_{m}"]) for s in pick.index}
    clean = np.array([p.iloc[i][chosen_model[sid[i]]] for i in range(len(p))], dtype=float)
    ids = {s: np.where(sid == s)[0] for s in np.unique(sid)}
    keys = list(ids)

    def power(idx):
        return 1 - np.abs(clean[idx] - yy[idx]).mean() / np.abs(g[idx] - yy[idx]).mean()

    rng = np.random.default_rng(0)
    boot = [power(np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)])) for _ in range(2000)]
    counts = pd.Series(chosen_model).value_counts().to_dict()
    rows.append({"data": LABEL[name], "models": models, "median_guess_MAE": round(np.abs(g - yy).mean()),
                 "clean_MAE": round(np.abs(clean - yy).mean()), "power_clean": round(power(np.arange(len(p))), 3),
                 "power_clean_95_low": round(np.percentile(boot, 2.5), 3), "power_clean_95_high": round(np.percentile(boot, 97.5), 3),
                 "chosen_models_by_storm": " ".join(f"{k}:{v}" for k, v in sorted(counts.items()))})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "data_value_nested.csv"), index=False)
print(out.to_string(index=False))
