"""
Ranking table: how much does each data set add on top of Hazus + wind?

Every data set is scored the same way, so the rows can be compared directly:
  * each hurricane is held out in turn (train on the other 16),
  * added value = 1 - (county error with the data / county error with Hazus + wind only),
    i.e. how much the typical county miss shrinks when the data is added,
  * 95% ranges come from resampling whole hurricanes 2,000 times (same draws for every data set),
  * two model types: the main boosted trees (Poisson loss, aims for the average) and the
    median-aiming boosted trees (absolute-error loss). Same settings otherwise
    (200 trees, depth 3, learning rate 0.05, min 20 counties per leaf).

The data sets and their columns were fixed before this table was made (same as in test_new_data.py runs).

Usage (from analysis/):  python3 rank_data_sets.py
Writes results_ranking/ranking.csv and results_ranking/ranking_by_hurricane.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_ranking")
os.makedirs(OUT, exist_ok=True)

HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
KEYS = ["storm", "year", "state", "county_fips"]

# name, files, columns (None = all numeric), when it is available, note
SETS = [
    ("FEMA damage counts (positive control)", ["positive_control/fema_damage_counts.csv"], None,
     "weeks after landfall", "FEMA registrations, inspections and homes with damage over $30k"),
    ("Storm track: distance, hours nearby, speed", ["track_features/track_county.csv"], None,
     "hours to days after (forecast version before)", "NOAA best track (IBTrACS); measured track, not the forecast"),
    ("NOAA flood records (Test 2)", ["unmet_county/noaa_flood_county.csv"], None,
     "months after", "NOAA Storm Events flood and surge reports"),
    ("Rainfall forecast (72 h)", ["rain_forecast/qpf72_county.csv"], None,
     "1 day before landfall", "WPC/NDFD forecast; 11 of 17 storms have it"),
    ("SVI + surge forecast (Test 3)", ["unmet_county/svi_county.csv", "unmet_county/psurge_county.csv"],
     ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes", "slosh_surge_ft"],
     "before landfall", "CDC SVI and NOAA P-Surge"),
    ("FEMA flood-risk scores (NRI)", ["flood_risk_nri/nri_flood_county.csv"], None,
     "before landfall (fixed)", "National Risk Index v1.20; partly built from past losses, including these storms"),
]

t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d0 = t[t.in_hazus_area == 1].copy().reset_index(drop=True)
d0["county_fips"] = d0.county_fips.str.zfill(5)
for c in BASE:
    d0[c] = pd.to_numeric(d0[c], errors="coerce").fillna(0)
y = d0.owner_unmet_need.astype(float).values
storms = (d0.storm + " " + d0.year.astype(str)).values
U = np.unique(storms)


def add_set(files, only):
    d, new = d0.copy(), []
    for f in files:
        e = pd.read_csv(os.path.join(HERE, f), dtype={"county_fips": str})
        e["county_fips"] = e.county_fips.str.zfill(5)
        keys = [k for k in KEYS if k in e.columns]
        cols = [c for c in e.columns if c not in KEYS and pd.api.types.is_numeric_dtype(e[c])]
        if only:
            cols = [c for c in cols if c in only]
        cols = [c for c in cols if c not in d.columns]
        d = d.merge(e[keys + cols], on=keys, how="left", validate="many_to_one")
        new += cols
    assert len(d) == len(d0)
    return np.log1p(d[BASE + new].apply(pd.to_numeric, errors="coerce").clip(lower=0).values), new


def model(loss):
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, max_depth=3, learning_rate=0.05,
                                         min_samples_leaf=20, random_state=0)


def held_out(X, loss):
    p = np.zeros(len(y))
    for s in U:
        te, tr = storms == s, storms != s
        p[te] = model(loss).fit(X[tr], y[tr]).predict(X[te])
    return np.clip(p, 0, None)


Xb = np.log1p(d0[BASE].clip(lower=0).values)
base = {L: held_out(Xb, L) for L in ["poisson", "absolute_error"]}

rng = np.random.default_rng(0)
ids = {s: np.where(storms == s)[0] for s in U}
draws = [np.concatenate([ids[s] for s in rng.choice(U, len(U), replace=True)]) for _ in range(2000)]


def storm_err(p, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    tot = pd.DataFrame({"s": storms[idx], "p": p[idx], "y": y[idx]}).groupby("s").sum()
    tot = tot[tot.y > 0]
    return float(np.median(np.abs(tot.p - tot.y) / tot.y))


def added(pw, pb):
    full = 1 - np.abs(pw - y).mean() / np.abs(pb - y).mean()
    bs = np.array([1 - np.abs(pw[i] - y[i]).mean() / np.abs(pb[i] - y[i]).mean() for i in draws])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return full, lo, hi


def verdict(lo, hi):
    return "helps" if lo > 0 else "hurts" if hi < 0 else "no clear effect"


rows, per_storm = [], []
for name, files, only, when, note in SETS:
    X, cols = add_set(files, only)
    r = {"data_set": name, "available": when, "columns": " ".join(cols), "note": note}
    for L, tag in [("poisson", "main"), ("absolute_error", "median")]:
        pw = held_out(X, L)
        a, lo, hi = added(pw, base[L])
        r[f"added_{tag}"] = round(a, 3)
        r[f"added_{tag}_95_low"] = round(lo, 3)
        r[f"added_{tag}_95_high"] = round(hi, 3)
        r[f"verdict_{tag}"] = verdict(lo, hi)
        r[f"county_MAE_{tag}_base"] = round(np.abs(base[L] - y).mean())
        r[f"county_MAE_{tag}_with"] = round(np.abs(pw - y).mean())
        if tag == "main":
            r["storm_total_off_base"] = round(storm_err(base[L]), 3)
            r["storm_total_off_with"] = round(storm_err(pw), 3)
            r["spearman_base"] = round(spearmanr(base[L], y)[0], 3)
            r["spearman_with"] = round(spearmanr(pw, y)[0], 3)
            h = storms == "HARVEY 2017"
            r["harvey_base"] = round(base[L][h].sum())
            r["harvey_with"] = round(pw[h].sum())
            for s in U:
                m = storms == s
                per_storm.append({"data_set": name, "hurricane": s, "actual": round(y[m].sum()),
                                  "pred_base": round(base[L][m].sum()), "pred_with": round(pw[m].sum()),
                                  "county_MAE_base": round(np.abs(base[L][m] - y[m]).mean()),
                                  "county_MAE_with": round(np.abs(pw[m] - y[m]).mean())})
    rows.append(r)
    print(f"{name}: main {r['added_main']:+.1%} ({r['added_main_95_low']:+.1%} to {r['added_main_95_high']:+.1%}), "
          f"median {r['added_median']:+.1%} ({r['added_median_95_low']:+.1%} to {r['added_median_95_high']:+.1%})")

rk = pd.DataFrame(rows).sort_values("added_main", ascending=False)
rk.to_csv(os.path.join(OUT, "ranking.csv"), index=False)
pd.DataFrame(per_storm).to_csv(os.path.join(OUT, "ranking_by_hurricane.csv"), index=False)
print(rk[["data_set", "available", "added_main", "verdict_main", "added_median", "verdict_median",
          "storm_total_off_base", "storm_total_off_with", "harvey_with"]].to_string(index=False))
