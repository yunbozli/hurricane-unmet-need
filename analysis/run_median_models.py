"""
Median-aiming versions of all four NeedCast models (check added after the main tests).

Why: the typical county error (mean absolute error) rewards predicting the MEDIAN, but the original models aim
for the average (Poisson loss) or work on a log scale. Because county unmet need is very lopsided (median about
$1M, average about $8.5M), a constant guess of the training median beat every original model on county error.
These versions aim for the median, as that score rewards:
  R-med  ratio chosen to minimise total absolute error on the training counties (weighted median of need / Hazus loss)
  Q-med  quantile regression (NeedCast-Q) at the median (scikit-learn QuantileRegressor, alpha 0.01, same inputs as NeedCast-P)
  T-med  boosted trees with absolute-error loss (same settings as NeedCast-T otherwise)
  N-med  neural network trained on absolute error (run_mlp_median.py; run that first)
Each hurricane held out in turn. Compared with the median guess (training median for every county).
Writes results_median_models/: predictions, summary (with 95% ranges from resampling whole hurricanes),
and a per-hurricane table.
"""
import os, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
warnings.filterwarnings("ignore")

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
sid = (d.storm + " " + d.year.astype(str)).values
y = d.owner_unmet_need.astype(float).values
econ = d.hazus_EconLoss.values
TESTS = {"Test 1": BASE, "Test 2": BASE + NOAA, "Test 3": BASE + EARLY}
mlp = pd.read_csv(os.path.join(OUT, "mlp_median_predictions.csv"), dtype={"county_fips": str})
mlp["county_fips"] = mlp.county_fips.str.zfill(5)
mlp = d[K4].merge(mlp, on=K4, how="left", validate="one_to_one")


def wmedian(v, w):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w)
    return v[np.searchsorted(c, c[-1] / 2)]


guess = np.zeros(len(y)); ratio = np.zeros(len(y))
for k in np.unique(sid):
    te, tr = sid == k, sid != k
    guess[te] = np.median(y[tr])
    m = tr & (econ > 0)
    ratio[te] = wmedian(y[m] / econ[m], econ[m]) * econ[te]

preds = d[K4].copy(); preds["owner_unmet_need"] = y; preds["median_guess"] = guess
for n, (name, feats) in enumerate(TESTS.items(), 1):
    X = np.log1p(d[feats].clip(lower=0).values)
    P = np.zeros(len(y)); T = np.zeros(len(y))
    for k in np.unique(sid):
        te, tr = sid == k, sid != k
        P[te] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")).fit(X[tr], y[tr]).predict(X[te])
        T[te] = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, max_depth=3, learning_rate=0.05,
                                              min_samples_leaf=20, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    preds[f"R_med_test{n}"] = np.round(ratio)
    preds[f"Q_med_test{n}"] = np.round(np.clip(P, 0, None))
    preds[f"T_med_test{n}"] = np.round(np.clip(T, 0, None))
    preds[f"N_med_test{n}"] = mlp[f"pred_mlp_median_test{n}"].values
preds.to_csv(os.path.join(OUT, "predictions_held_out.csv"), index=False)

ids = {s: np.where(sid == s)[0] for s in np.unique(sid)}
keys = list(ids)
rows, per = [], []
for n, name in enumerate(TESTS, 1):
    M = {m: preds[f"{m}_med_test{n}"].values.astype(float) for m in "RQTN"}
    full, boots = {}, {}
    for m, p in M.items():
        def power(idx):
            return 1 - np.abs(p[idx] - y[idx]).mean() / np.abs(guess[idx] - y[idx]).mean()
        rng = np.random.default_rng(0)
        boot = [power(np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)])) for _ in range(2000)]
        full[m], boots[m] = power(np.arange(len(y))), np.array(boot)
        tot = pd.DataFrame({"s": sid, "p": p, "y": y}).groupby("s").sum()
        label = f"NeedCast-{m} (median)" if len(m) == 1 else m
        rows.append({"test": name, "model": label, "county_MAE": round(np.abs(p - y).mean()),
                     "power_vs_median_guess": round(power(np.arange(len(y))), 3),
                     "power_95_low": round(np.percentile(boot, 2.5), 3), "power_95_high": round(np.percentile(boot, 97.5), 3),
                     "spearman": round(spearmanr(p, y)[0], 3),
                     "storm_total_error_median": round(np.median(np.abs(tot.p - tot.y) / tot.y), 3),
                     "harvey_predicted": round(tot.loc["HARVEY 2017", "p"])})
        for s, idx in ids.items():
            a, pt = y[idx].sum(), p[idx].sum()
            per.append({"storm_id": s, "test": name, "model": label, "counties": len(idx), "actual_total": round(a),
                        "predicted_total": round(pt), "percent_off": round(100 * (pt - a) / a),
                        "county_MAE": round(np.abs(p[idx] - y[idx]).mean()),
                        "spearman_within_storm": round(spearmanr(p[idx], y[idx])[0], 2) if len(idx) >= 5 and np.unique(p[idx]).size > 1 else np.nan})
    # Predictive value of this test's data: the best power among the models that use it (Q, T, N),
    # taking the max in each resample too (same resamples for every model). R uses Hazus only.
    best = max("QTN", key=lambda m: full[m])
    bmax = np.max([boots[m] for m in "QTN"], axis=0)
    rows.append({"test": name, "model": "Predictive value of the data (best of Q, T, N)",
                 "power_vs_median_guess": round(full[best], 3),
                 "power_95_low": round(np.percentile(bmax, 2.5), 3), "power_95_high": round(np.percentile(bmax, 97.5), 3),
                 "best_model": f"NeedCast-{best} (median)"})
gb = np.abs(guess - y).mean()
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
per = pd.DataFrame(per).sort_values(["test", "model", "actual_total"], ascending=[True, True, False])
per.to_csv(os.path.join(OUT, "by_hurricane.csv"), index=False)
wide = per.pivot_table(index="storm_id", columns=["test", "model"], values="percent_off").round().astype(int)
wide.columns = [f"{m.replace('NeedCast-', '').replace(' (median)', '')}_{t.replace('Test ', 'T')}" for t, m in wide.columns]
act = per.drop_duplicates("storm_id").set_index("storm_id")[["counties", "actual_total"]]
wide = act.join(wide).sort_values("actual_total", ascending=False)
wide["actual_total"] = (wide.actual_total / 1e6).round(1)
wide.to_csv(os.path.join(OUT, "storm_totals_off_by.csv"))
print(f"median guess county MAE ${gb/1e6:.2f}M")
print(summ.assign(county_MAE=lambda x: (x.county_MAE / 1e6).round(2), harvey_predicted=lambda x: (x.harvey_predicted / 1e6).round(0)).to_string(index=False))
