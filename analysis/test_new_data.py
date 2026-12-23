"""
Data tester: does a new county-level dataset help estimate owner unmet need on hurricanes the model has never seen?

This is the diagnostic tool of the project. Give it one or more CSV files of county data and it runs the same fair
test as the paper (Sets 1 to 8):
  * every hurricane is held out in turn (the models are trained on the other 16),
  * the baseline is the simple guess: the median county unmet need of the training hurricanes, for every county,
  * the base learners are the median-targeting NeedCast-Q (quantile regression, alpha 0.01) and NeedCast-T
    (HistGradientBoosting, absolute-error loss, 200 trees, depth 3, learning rate 0.05, min 20 counties per leaf);
    add --with-nn for NeedCast-N (two hidden layers of 32 and 16, MAE loss, average of 5 networks; takes minutes),
  * Predictive Value (PV) = max over the base learners of (1 - learner MAE / simple-guess MAE),
  * 95% ranges come from resampling whole hurricanes 2,000 times, taking the max over base learners in each resample.

It answers two questions:
  1. What is the PV of Hazus + wind with the new data?
  2. Does the new data add anything on top of Hazus + wind? (added PV = PV with new data - PV of Hazus + wind,
     with its own 95% range)
If a 95% range includes 0, we found no evidence that the data helps. With 17 hurricanes that is not proof that
it is useless, only that this test can't tell.

Input CSV format
  Required column: county_fips (5 digits; leading zeros may be missing).
  Optional key columns: storm, year, state. If storm and year are present the data is matched per hurricane
  (e.g. rainfall during the storm); if not, it is treated as fixed county data (e.g. Census housing counts).
  Every other numeric column is used as a new input. Missing values stay missing.

  Before you trust a result, check WHEN each column would really have been available. A tool for early estimates
  must only use data that exists by landfall; data published later (like NOAA Storm Events) answers a different
  question: "would this help if we had it early?"

Usage (from the analysis/ folder):
  python3 test_new_data.py unmet_county/noaa_flood_county.csv --name noaa_flood        reproduces Set 2
  python3 test_new_data.py unmet_county/svi_county.csv unmet_county/psurge_county.csv --name svi_surge \
      --only svi_overall,svi_socioeconomic,svi_pct_65plus,svi_pct_mobile_homes,slosh_surge_ft
                                                                                         reproduces Set 3
  python3 test_new_data.py my_rainfall.csv --name rainfall                               a new dataset
  Options: --name NAME   folder name under results_new_data/ (default: first file's name)
           --only COL1,COL2   use only these columns from the files
           --with-nn     also train NeedCast-N (needed to reproduce Set 7, where NeedCast-N is best)
Writes results_new_data/NAME/summary.csv, storm_totals_held_out.csv and predictions_held_out.csv.
(needs pandas, numpy, scikit-learn)
"""
import os, sys, argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description="Test whether new county data helps estimate unmet need on unseen hurricanes.")
ap.add_argument("files", nargs="+", help="CSV files with county_fips (+ optional storm, year, state) and new columns")
ap.add_argument("--name", default=None)
ap.add_argument("--with-nn", action="store_true", help="also train NeedCast-N (slow)")
ap.add_argument("--only", default=None, help="comma-separated list of columns to use")
args = ap.parse_args()
name = args.name or os.path.splitext(os.path.basename(args.files[0]))[0]
OUT = os.path.join(HERE, "results_new_data", name)
os.makedirs(OUT, exist_ok=True)

HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
KEYS = ["storm", "year", "state", "county_fips"]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy()
d["county_fips"] = d.county_fips.str.zfill(5)
for c in BASE:
    d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)

only = set(args.only.split(",")) if args.only else None
NEW = []
for f in args.files:
    e = pd.read_csv(f if os.path.isabs(f) else os.path.join(os.getcwd(), f), dtype={"county_fips": str})
    if "county_fips" not in e.columns:
        raise SystemExit(f"{f}: needs a county_fips column")
    e["county_fips"] = e.county_fips.str.zfill(5)
    keys = [k for k in KEYS if k in e.columns]
    if ("storm" in keys) != ("year" in keys):
        raise SystemExit(f"{f}: give both storm and year, or neither")
    cols = [c for c in e.columns if c not in KEYS and pd.api.types.is_numeric_dtype(e[c])]
    if only is not None:
        cols = [c for c in cols if c in only]
    cols = [c for c in cols if c not in d.columns and c not in NEW]
    if not cols:
        raise SystemExit(f"{f}: no new numeric columns to test")
    e = e[keys + cols]
    if e.duplicated(keys).any():
        raise SystemExit(f"{f}: more than one row for the same {', '.join(keys)}")
    d = d.merge(e, on=keys, how="left", validate="many_to_one")
    kind = "per hurricane" if "storm" in keys else "fixed county data"
    print(f"{os.path.basename(f)} ({kind}): " + ", ".join(f"{c} ({int(d[c].isna().sum())} missing)" for c in cols))
    NEW += cols
for c in NEW:
    d[c] = pd.to_numeric(d[c], errors="coerce")

d["storm_id"] = d.storm + " " + d.year.astype(str)
TARGET = "owner_unmet_need"
y = d[TARGET].astype(float).values
storms = d.storm_id.values
econ = d.hazus_EconLoss.values
Xb = np.log1p(d[BASE].clip(lower=0).values)
Xn = np.log1p(d[BASE + NEW].clip(lower=0).values)
print(f"{len(d)} counties, {d.storm_id.nunique()} hurricanes; target {TARGET}; base inputs {len(BASE)}, new inputs {len(NEW)}")


def nn_train_predict(Xtr, ytr, Xte, seed, steps=3000, lr=1e-3, alpha=1e-2):
    # same as data_value_median.py (target in $ millions)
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


MODELS = ["Q", "T"] + (["N"] if args.with_nn else [])


def fit_predict(X, tr, te):
    out = {}
    out["Q"] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")).fit(X[tr], y[tr]).predict(X[te])
    out["T"] = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, max_depth=3, learning_rate=0.05,
                                             min_samples_leaf=20, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    if args.with_nn:
        med = np.nanmedian(X[tr], axis=0)
        Xs = np.where(np.isnan(X), med, X)
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        Xs = (Xs - mu) / sd
        out["N"] = 1e6 * np.mean([nn_train_predict(Xs[tr], y[tr] / 1e6, Xs[te], k) for k in range(5)], axis=0)
    return {k: np.clip(v, 0, None) for k, v in out.items()}


pred = {"guess": np.zeros(len(d))}
for k in MODELS:
    pred["base_" + k] = np.zeros(len(d)); pred["new_" + k] = np.zeros(len(d))
for s in np.unique(storms):
    te, tr = storms == s, storms != s
    pred["guess"][te] = np.median(y[tr])
    for tag, X in (("base", Xb), ("new", Xn)):
        for k, p in fit_predict(X, tr, te).items():
            pred[f"{tag}_{k}"][te] = p
    print(f"  held out {s}", flush=True)

mae = lambda p, idx: np.abs(p[idx] - y[idx]).mean()


def scores(idx):
    g = mae(pred["guess"], idx)
    pv = {tag: max(1 - mae(pred[f"{tag}_{k}"], idx) / g for k in MODELS) for tag in ("base", "new")}
    return {"guess_mae": g, "pv_base": pv["base"], "pv_new": pv["new"], "added": pv["new"] - pv["base"]}


allidx = np.arange(len(d))
full = scores(allidx)
rng = np.random.default_rng(0)
ids = {s: np.where(storms == s)[0] for s in np.unique(storms)}
keys = list(ids)
boot = pd.DataFrame([scores(np.concatenate([ids[s] for s in rng.choice(keys, len(keys), replace=True)]))
                     for _ in range(2000)])
ci = lambda c: tuple(np.nanpercentile(boot[c], [2.5, 97.5]))
pct = lambda v: f"{v * 100:+.1f}%"
rng_s = lambda c: f"{pct(ci(c)[0])} to {pct(ci(c)[1])}"
best = lambda tag: max(MODELS, key=lambda k: -mae(pred[f"{tag}_{k}"], allidx))

rows = [{"row": "simple guess (median of training counties)", "county_MAE": round(full["guess_mae"]),
         "predictive_value": "", "range_95": "", "best_model": ""}]
for tag, label in (("base", "Hazus + wind"), ("new", f"Hazus + wind + {name}")):
    for k in MODELS:
        rows.append({"row": f"NeedCast-{k}, {label}", "county_MAE": round(mae(pred[f'{tag}_{k}'], allidx)),
                     "predictive_value": "", "range_95": "", "best_model": ""})
    rows.append({"row": f"Predictive Value, {label}", "county_MAE": "", "predictive_value": pct(full["pv_" + tag]),
                 "range_95": rng_s("pv_" + tag), "best_model": "NeedCast-" + best(tag)})
rows.append({"row": f"added by {name}", "county_MAE": "", "predictive_value": pct(full["added"]),
             "range_95": rng_s("added"), "best_model": ""})
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)

o = d[["storm", "year", "state", "county_fips", TARGET]].copy()
for k, p in pred.items():
    o["pred_" + k] = p.round()
o.to_csv(os.path.join(OUT, "predictions_held_out.csv"), index=False)
st = o.groupby(["storm", "year"])[[TARGET] + ["pred_" + k for k in pred]].sum().round()
st.sort_values(TARGET, ascending=False).to_csv(os.path.join(OUT, "storm_totals_held_out.csv"))

lo, hi = ci("added")
verdict = ("helped: the 95% range of the added PV is above 0" if lo > 0 else
           "hurt: the 95% range of the added PV is below 0" if hi < 0 else
           "no evidence it helps or hurts: the 95% range of the added PV includes 0")
print("\n" + summary.to_string(index=False))
print(f"\nVerdict for {name}: {verdict}.")
bt, bn = "pred_base_" + best("base"), "pred_new_" + best("new")
top = st.sort_values(TARGET, ascending=False).head(3)
print("Biggest hurricanes, held out (actual vs best model with Hazus + wind vs with new data):")
for (s, yr), r in top.iterrows():
    print(f"  {s} {yr}: ${r[TARGET] / 1e6:,.0f}M actual, ${r[bt] / 1e6:,.0f}M base, ${r[bn] / 1e6:,.0f}M with {name}")
print(f"\nReminder: check that every column of {name} would really have been available when the estimate is made.")
print(f"Results written to {os.path.relpath(OUT, HERE)}/")
