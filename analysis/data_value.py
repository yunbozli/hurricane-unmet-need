"""
Predictive power of each set of data (one number per data set).

    predictive power = 1 - A / B

B = typical county error (mean absolute error) of a "know-nothing" guess: every county in the
    held-out hurricane gets the median county unmet need of the training hurricanes (the other 16).
A = typical county error of NeedCast on the same held-out hurricanes, two ways:
    best:     the most accurate of the NeedCast models (lowest error), chosen after seeing the results,
              so it is slightly optimistic;
    ensemble: the average of the NeedCast models' predictions (one combined NeedCast, no choosing);
    chosen:   for each held-out hurricane, the model with the lowest error on the OTHER hurricanes' held-out
              predictions, so the test hurricane's own result never decides which model it gets.
1.0 would be perfect; 0 means no better than the median guess; below 0 means worse.
95% ranges come from resampling whole hurricanes 2,000 times.

Models used: Tests 1-3 use P, T and N. The rainfall-forecast test and the positive control were run with the
data tester, so they use NeedCast-T only. NeedCast-R (Hazus loss x a ratio) is left out of the predictive value:
it uses only Hazus loss, so it cannot judge any other data, and it never had the lowest error.

Run after run_unmet_models.py (all three tests), run_mlp.py and test_new_data.py. Writes results_data_value/.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_data_value")
os.makedirs(OUT, exist_ok=True)
K = ["storm", "year", "county_fips"]


def load(path, cols):
    d = pd.read_csv(os.path.join(HERE, path), dtype={"county_fips": str})
    d["county_fips"] = d.county_fips.str.zfill(5)
    return d[K + ["owner_unmet_need"] + list(cols)].rename(columns=cols)


mlp = pd.read_csv(os.path.join(HERE, "results_mlp", "predictions_held_out.csv"), dtype={"county_fips": str})
mlp["county_fips"] = mlp.county_fips.str.zfill(5)
SETS = {}
for n, folder in [(1, "results_unmet"), (2, "results_unmet_flood"), (3, "results_unmet_early")]:
    d = load(f"{folder}/predictions_held_out.csv", {"pred_A_ratio": "R", "pred_B_poisson": "P", "pred_C_boosted": "T"})
    d = d.merge(mlp[K + [f"pred_mlp_test{n}"]].rename(columns={f"pred_mlp_test{n}": "N"}), on=K, how="left", validate="one_to_one")
    assert d.N.notna().all(), f"NeedCast-N predictions missing for Test {n}"
    SETS[f"Test {n}"] = d
SETS["Rain forecast"] = load("results_new_data/rain_forecast_qpf72/predictions_held_out.csv", {"pred_ratio": "R", "pred_with_new": "T"})
SETS["Positive control"] = load("results_new_data/positive_control_fema_counts/predictions_held_out.csv", {"pred_ratio": "R", "pred_with_new": "T"})
LABEL = {"Test 1": "Hazus + wind (Test 1)", "Test 2": "+ NOAA flood records (Test 2)",
         "Test 3": "+ SVI + SLOSH surge (Test 3)", "Rain forecast": "+ forecast rain (11 storms)",
         "Positive control": "+ FEMA damage counts (best case, not early)"}


def median_guess(d):
    s = (d.storm + " " + d.year.astype(str)).values
    y = d.owner_unmet_need.values
    g = np.zeros(len(d))
    for k in np.unique(s):
        g[s == k] = np.median(y[s != k])
    return g


rows = []
for name, d in SETS.items():
    models = [c for c in ["P", "T", "N"] if c in d]   # NeedCast-R left out (Dec 23): it uses only Hazus loss, so it cannot judge other data
    d = d.copy()
    d["median_guess"] = median_guess(d)
    d["ensemble"] = d[models].mean(axis=1)
    sid = (d.storm + " " + d.year.astype(str)).values
    # chosen without peeking: for each held-out storm, the model with the lowest error on the OTHER storms
    d["chosen"], d["chosen_model"] = np.nan, ""
    for k in np.unique(sid):
        o = sid != k
        m = min(models, key=lambda c: np.abs(d[c].values[o] - d.owner_unmet_need.values[o]).mean())
        d.loc[sid == k, "chosen"] = d.loc[sid == k, m]
        d.loc[sid == k, "chosen_model"] = m
    ids = {s: np.where(sid == s)[0] for s in np.unique(sid)}
    keys = list(ids)
    y = d.owner_unmet_need.values

    def score(idx):
        B = np.abs(d.median_guess.values[idx] - y[idx]).mean()
        maes = {m: np.abs(d[m].values[idx] - y[idx]).mean() for m in models}
        best = min(maes, key=maes.get)
        A_ens = np.abs(d.ensemble.values[idx] - y[idx]).mean()
        A_sel = np.abs(d.chosen.values[idx] - y[idx]).mean()
        return 1 - maes[best] / B, 1 - A_ens / B, 1 - A_sel / B, best, B, maes[best], A_ens, A_sel

    pb, pe, ps, best, B, Ab, Ae, As = score(np.arange(len(d)))
    rng = np.random.default_rng(0)
    boot = np.array([score(np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)]))[:3] for _ in range(2000)])
    picks = d.drop_duplicates("storm")["chosen_model"].value_counts().to_dict()
    rows.append({"data": LABEL[name], "models": "".join(models), "median_guess_MAE": round(B), "best_model": "NeedCast-" + best,
                 "best_MAE": round(Ab), "power_best": round(pb, 3),
                 "power_best_95_low": round(np.percentile(boot[:, 0], 2.5), 3), "power_best_95_high": round(np.percentile(boot[:, 0], 97.5), 3),
                 "ensemble_MAE": round(Ae), "power_ensemble": round(pe, 3),
                 "power_ensemble_95_low": round(np.percentile(boot[:, 1], 2.5), 3), "power_ensemble_95_high": round(np.percentile(boot[:, 1], 97.5), 3),
                 "chosen_MAE": round(As), "power_chosen": round(ps, 3),
                 "power_chosen_95_low": round(np.percentile(boot[:, 2], 2.5), 3), "power_chosen_95_high": round(np.percentile(boot[:, 2], 97.5), 3),
                 "chosen_models_by_storm": " ".join(f"{k}:{v}" for k, v in sorted(picks.items()))})

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "data_value.csv"), index=False)
print(res.to_string(index=False))
