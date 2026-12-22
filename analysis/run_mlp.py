"""
Adds a basic neural network (multilayer perceptron, MLP) to the comparison, with the same fair test as
run_unmet_models.py: each hurricane held out in turn, compared with the ratio baseline, 95% ranges from
resampling whole hurricanes 2,000 times.

Settings were fixed before the first run and not tuned afterwards:
  scikit-learn MLPRegressor, two hidden layers (32 and 16 units, ReLU), L2 penalty alpha = 1e-2, Adam,
  max_iter = 3000, early_stopping = False. Inputs: log1p of each column, then standardized (missing values,
  Test 3 only, filled with the training median). Target: log1p(owner unmet need); predictions are expm1 of the
  output. The average of 5 networks (random seeds 0-4) is used, so one lucky or unlucky start doesn't decide the result.
  Note: training on log(unmet need) tends to predict a typical county rather than the mean, so it can run low
  on big storms; this is a known limit of the simple setup, stated before the run.

Usage:  cd analysis && python3 run_mlp.py      writes results_mlp/summary.csv and storm_totals_held_out.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_mlp")
os.makedirs(OUT, exist_ok=True)
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
NOAA = ["n_flood_events", "noaa_flood_damage", "n_surge_events", "noaa_surge_damage"]
EARLY = ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes", "slosh_surge_ft"]
KEYS = ["storm", "year", "state", "county_fips"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
d["county_fips"] = d.county_fips.str.zfill(5)
for f, cols in [("noaa_flood_county.csv", NOAA), ("svi_county.csv", EARLY[:4]), ("psurge_county.csv", EARLY[4:])]:
    e = pd.read_csv(os.path.join(HERE, "unmet_county", f), dtype={"county_fips": str})
    e["county_fips"] = e.county_fips.str.zfill(5)
    d = d.merge(e[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
for c in BASE + NOAA:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
for c in EARLY:
    d[c] = pd.to_numeric(d[c], errors="coerce")
storms = (d.storm + " " + d.year.astype(str)).values
y = d.owner_unmet_need.astype(float).values
econ = d.hazus_EconLoss.values

TESTS = {"Test 1 (Hazus + wind)": BASE, "Test 2 (+ NOAA flood records)": BASE + NOAA,
         "Test 3 (+ SVI + SLOSH surge)": BASE + EARLY}


def mlp(seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000, random_state=seed))


ratio = np.zeros(len(d))
for s in np.unique(storms):
    te, tr = storms == s, storms != s
    ratio[te] = y[tr].sum() / max(econ[tr].sum(), 1) * econ[te]

rows, totals, county_preds = [], {}, d[KEYS].copy()
ids = {s: np.where(storms == s)[0] for s in np.unique(storms)}
keys = list(ids)
for name, feats in TESTS.items():
    X = np.log1p(d[feats].clip(lower=0).values)
    pred = np.zeros(len(d))
    for s in keys:
        te, tr = storms == s, storms != s
        p = np.mean([mlp(k).fit(X[tr], np.log1p(y[tr])).predict(X[te]) for k in range(5)], axis=0)
        pred[te] = np.clip(np.expm1(p), 0, None)

    def score(idx):
        mae_m, mae_r = np.abs(pred[idx] - y[idx]).mean(), np.abs(ratio[idx] - y[idx]).mean()
        tot = pd.DataFrame({"s": storms[idx], "p": pred[idx], "y": y[idx]}).groupby("s").sum()
        tot = tot[tot.y > 0]
        return 1 - mae_m / mae_r, mae_m, spearmanr(pred[idx], y[idx])[0], np.median(np.abs(tot.p - tot.y) / tot.y)

    sk, mae, rho, serr = score(np.arange(len(d)))
    rng = np.random.default_rng(0)
    boot = [score(np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)]))[0] for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rows.append({"test": name, "county_MAE": round(mae), "skill_vs_ratio": round(sk, 3),
                 "skill_95_low": round(lo, 3), "skill_95_high": round(hi, 3), "spearman": round(rho, 3),
                 "storm_total_error_median": round(serr, 3)})
    county_preds["pred_mlp_test" + name.split()[1]] = np.round(pred)
    tt = pd.DataFrame({"storm": storms, "actual": y, "mlp": pred}).groupby("storm").sum()
    totals[name] = tt
    print(f"{name}: MAE ${mae/1e6:.2f}M, skill {sk:+.1%} (95% {lo:+.1%} to {hi:+.1%}), Spearman {rho:.2f}, "
          f"storm totals off {serr:.0%}; Harvey ${tt.loc['HARVEY 2017','mlp']/1e6:.0f}M, Ian ${tt.loc['IAN 2022','mlp']/1e6:.0f}M")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.csv"), index=False)
county_preds.insert(4, "owner_unmet_need", y)
county_preds.to_csv(os.path.join(OUT, "predictions_held_out.csv"), index=False)
out = pd.concat({k: v["mlp"] for k, v in totals.items()}, axis=1)
out.insert(0, "actual", totals["Test 1 (Hazus + wind)"]["actual"])
out.sort_values("actual", ascending=False).round().to_csv(os.path.join(OUT, "storm_totals_held_out.csv"))
print(f"ratio baseline MAE ${np.abs(ratio - y).mean()/1e6:.2f}M")
