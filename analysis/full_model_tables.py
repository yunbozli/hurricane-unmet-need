"""
NeedCast-R (Hazus loss x a ratio) is left out of the tables: it uses only Hazus loss, so it cannot judge other data.
Two complete tables (original models and median-aiming models) for all seven data-set configurations,
assembled from saved results; nothing is retrained here. Each configuration adds one data set to Hazus + wind
(they are not cumulative), and every configuration uses the same 666 counties.

Sources:
  original, Tests 1-3: results_unmet*/ and results_mlp/ held-out predictions (PV recomputed here, best of P, T, N)
  original, rainfall:  results_data_value/rain_original_models.csv
  original, FEMA counts / storm track / NRI: results_data_value/original_models_more_data.csv
  original, clean (nested) PV: results_data_value/data_value_nested.csv (Tests 1-3 chose among R, P, T, N and rainfall and
           FEMA counts among R and T, but R was never chosen, so these equal the P, T, N (or T only) results)
  median-aiming, all 7: results_data_value/data_value_median_models.csv
  median-aiming, clean (nested) PV: results_median_models/nested_predictive_value.csv (Tests 1-3) and
           results_data_value/nested_more_predictive_value.csv (the other four)
Writes results_data_value/full_table_original.csv and full_table_median.csv.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DV = os.path.join(HERE, "results_data_value")
K4 = ["storm", "year", "state", "county_fips"]
COLS = ["Hazus + wind only", "+ NOAA flood records", "+ SVI + surge forecast", "+ Rainfall forecast",
        "+ FEMA flood-risk scores", "+ Storm track", "+ FEMA damage counts"]
pct = lambda v: "" if v is None or pd.isna(v) else f"{v * 100:+.1f}%"
M = lambda v: f"${v / 1e6:.2f}M"

# ---- original models, Tests 1-3 from saved held-out predictions
mlp = pd.read_csv(os.path.join(HERE, "results_mlp", "predictions_held_out.csv"), dtype={"county_fips": str})
mlp["county_fips"] = mlp.county_fips.str.zfill(5)
orig = {}
for n, folder, col in [(1, "results_unmet", COLS[0]), (2, "results_unmet_flood", COLS[1]), (3, "results_unmet_early", COLS[2])]:
    p = pd.read_csv(os.path.join(HERE, folder, "predictions_held_out.csv"), dtype={"county_fips": str})
    p["county_fips"] = p.county_fips.str.zfill(5)
    p = p.merge(mlp[K4 + [f"pred_mlp_test{n}"]], on=K4, how="left", validate="one_to_one")
    y = p.owner_unmet_need.values
    sid = (p.storm + " " + p.year.astype(str)).values
    U = np.unique(sid)
    g = np.zeros(len(y))
    for k in U:
        g[sid == k] = np.median(y[sid != k])
    P = {"R": p.pred_A_ratio.values, "P": p.pred_B_poisson.values, "T": p.pred_C_boosted.values, "N": p[f"pred_mlp_test{n}"].values}
    mae = lambda q, idx=slice(None): np.abs(q[idx] - y[idx]).mean()
    pw = lambda q, idx: 1 - mae(q, idx) / mae(g, idx)
    ids = {s: np.where(sid == s)[0] for s in U}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([ids[s] for s in rng.choice(U, len(U), replace=True)]) for _ in range(2000)]
    full = {m: pw(P[m], np.arange(len(y))) for m in "PTN"}
    best = max("PTN", key=lambda m: full[m])
    bmax = np.array([max(pw(P[m], i) for m in "PTN") for i in draws])
    orig[col] = {"R": mae(P["R"]), "P": mae(P["P"]), "T": mae(P["T"]), "N": mae(P["N"]), "guess": mae(g),
                 "pv": full[best], "lo": np.percentile(bmax, 2.5), "hi": np.percentile(bmax, 97.5), "best": best}
R_orig = orig[COLS[0]]["R"]
rain = pd.read_csv(os.path.join(DV, "rain_original_models.csv")).iloc[1]
orig[COLS[3]] = {"R": R_orig, "P": rain.MAE_P, "T": rain.MAE_T, "N": rain.MAE_N, "guess": rain.MAE_simple_guess,
                 "pv": rain.predictive_value, "lo": rain.pv_95_low, "hi": rain.pv_95_high, "best": rain.best_model[-1]}
more = pd.read_csv(os.path.join(DV, "original_models_more_data.csv")).set_index("data_set")
for col, name in [(COLS[4], "+ FEMA flood-risk scores (NRI)"), (COLS[5], "+ Storm track"),
                  (COLS[6], "+ FEMA damage counts (positive control)")]:
    r = more.loc[name]
    orig[col] = {"R": R_orig, "P": r.MAE_P, "T": r.MAE_T, "N": r.MAE_N, "guess": r.MAE_simple_guess,
                 "pv": r.predictive_value, "lo": r.pv_95_low, "hi": r.pv_95_high, "best": r.best_model[-1]}
nest = pd.read_csv(os.path.join(DV, "data_value_nested.csv"))
nmap = {COLS[0]: 0, COLS[1]: 1, COLS[2]: 2, COLS[3]: 3, COLS[6]: 4}
for col, i in nmap.items():
    r = nest.iloc[i]
    orig[col]["clean"] = f"{pct(r.power_clean)} ({pct(r.power_clean_95_low)} to {pct(r.power_clean_95_high)})" + \
        ("" if r.models == "RPTN" else ", T only")

# ---- median-aiming models
md = pd.read_csv(os.path.join(DV, "data_value_median_models.csv"))
mmap = {COLS[0]: "Hazus + wind only (baseline)", COLS[1]: "+ NOAA flood records (Test 2)",
        COLS[2]: "+ SVI + surge forecast (Test 3)", COLS[3]: "+ Rainfall forecast (72 h)",
        COLS[4]: "+ FEMA flood-risk scores (NRI)", COLS[5]: "+ Storm track", COLS[6]: "+ FEMA damage counts (positive control)"}
med = {}
for col, name in mmap.items():
    r = md[md.data_set == name].iloc[0]
    med[col] = {"R": r.MAE_R, "Q": r.MAE_Q, "T": r.MAE_T, "N": r.MAE_N, "guess": r.MAE_simple_guess,
                "pv": r.predictive_value, "lo": r.pv_95_low, "hi": r.pv_95_high, "best": r.best_model.split("-")[1][0]}
mn = pd.read_csv(os.path.join(HERE, "results_median_models", "nested_predictive_value.csv")).set_index("test")
for col, t in [(COLS[0], "Test 1"), (COLS[1], "Test 2"), (COLS[2], "Test 3")]:
    r = mn.loc[t]
    med[col]["clean"] = f"{pct(r.predictive_value_clean)} ({pct(r.power_95_low)} to {pct(r.power_95_high)})"
nm = pd.read_csv(os.path.join(DV, "nested_more_predictive_value.csv")).set_index("data_set")
for col, name in [(COLS[3], "+ Rainfall forecast (72 h)"), (COLS[4], "+ FEMA flood-risk scores (NRI)"),
                  (COLS[5], "+ Storm track"), (COLS[6], "+ FEMA damage counts (positive control)")]:
    r = nm.loc[name]
    med[col]["clean"] = f"{pct(r.predictive_value_clean)} ({pct(r.pv_95_low)} to {pct(r.pv_95_high)})"


def table(D, models, labels):
    rows = []
    for m, lab in zip(models, labels):
        rows.append([lab] + [M(D[c][m]) for c in COLS])
    rows.append(["Simple guess (training median), county error"] + [M(D[c]["guess"]) for c in COLS])
    rows.append(["Predictive value vs simple guess (best model, 95% range)"] +
                [f"{pct(D[c]['pv'])} ({pct(D[c]['lo'])} to {pct(D[c]['hi'])}), {D[c]['best']}" for c in COLS])
    rows.append(["Change vs Hazus + wind (percentage points of predictive value)"] +
                ["(baseline)"] + [f"{(D[c]['pv'] - D[COLS[0]]['pv']) * 100:+.1f} pts" for c in COLS[1:]])
    rows.append(["Clean predictive value (model chosen without the held-out hurricane)"] +
                [D[c].get("clean", "not run") for c in COLS])
    return pd.DataFrame(rows, columns=["Row"] + COLS)


to = table(orig, "PTN", ["NeedCast-P (Poisson regression), county error",
                          "NeedCast-T (Poisson boosted trees)", "NeedCast-N (neural network, log target)"])
tm = table(med, "QTN", ["NeedCast-Q (quantile regression), county error",
                         "NeedCast-T (absolute-error trees)", "NeedCast-N (absolute-error network)"])
to.to_csv(os.path.join(DV, "full_table_original.csv"), index=False)
tm.to_csv(os.path.join(DV, "full_table_median.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
print(to.T.to_string()); print(); print(tm.T.to_string())
