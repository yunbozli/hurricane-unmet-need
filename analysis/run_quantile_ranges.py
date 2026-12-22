"""
Low / middle / high estimates for each county (check added after the main tests).

NeedCast-T (boosted trees, same settings) is trained three times with quantile (pinball) loss, aiming for the
10th, 50th and 90th percentile of county unmet need. Each hurricane held out in turn. If the ranges are honest,
the actual unmet need should fall inside the 10th-90th range for about 80% of held-out counties, below the low
estimate about 10% of the time and above the high estimate about 10% of the time.
Writes results_quantile_ranges/: county ranges, coverage summary and coverage for each hurricane.
"""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_quantile_ranges")
os.makedirs(OUT, exist_ok=True)
HZ = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "DisplacedHouseholds", "ShelterNeeds", "Households"]
BASE = ["hazus_" + c for c in HZ] + ["near_land_max_wind_kt"]
NOAA = ["n_flood_events", "noaa_flood_damage", "n_surge_events", "noaa_surge_damage"]
EARLY = ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes", "slosh_surge_ft"]
K4 = ["storm", "year", "state", "county_fips"]
Q = {"low_q10": 0.10, "mid_q50": 0.50, "high_q90": 0.90}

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
TESTS = {"Test 1": BASE, "Test 2": BASE + NOAA, "Test 3": BASE + EARLY}

out = d[K4].copy(); out["owner_unmet_need"] = y
summary, by_storm = [], []
big = y >= np.quantile(y, 0.9)
for n, (name, feats) in enumerate(TESTS.items(), 1):
    X = np.log1p(d[feats].clip(lower=0).values)
    P = {k: np.zeros(len(y)) for k in Q}
    for s in np.unique(sid):
        te, tr = sid == s, sid != s
        for k, q in Q.items():
            P[k][te] = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, max_depth=3, learning_rate=0.05,
                                                     min_samples_leaf=20, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    lo, mid, hi = (np.clip(P[k], 0, None) for k in Q)
    lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)  # keep the three estimates in order
    for k, v in zip(Q, (lo, mid, hi)):
        out[f"{k}_test{n}"] = np.round(v)
    inside, below, above = (y >= lo) & (y <= hi), y < lo, y > hi
    summary.append({"test": name, "counties": len(y), "inside_10_90": round(inside.mean(), 3), "below_low": round(below.mean(), 3),
                    "above_high": round(above.mean(), 3), "inside_biggest_10pct": round(inside[big].mean(), 3),
                    "above_high_biggest_10pct": round(above[big].mean(), 3),
                    "median_range_width": round(np.median(hi - lo)), "county_MAE_mid": round(np.abs(mid - y).mean())})
    for s in np.unique(sid):
        i = sid == s
        by_storm.append({"storm_id": s, "test": name, "counties": int(i.sum()), "inside_10_90": round(inside[i].mean(), 2),
                         "above_high": round(above[i].mean(), 2), "below_low": round(below[i].mean(), 2),
                         "actual_total": round(y[i].sum()), "sum_low": round(lo[i].sum()), "sum_mid": round(mid[i].sum()),
                         "sum_high": round(hi[i].sum())})
out.to_csv(os.path.join(OUT, "county_ranges_held_out.csv"), index=False)
summ = pd.DataFrame(summary); summ.to_csv(os.path.join(OUT, "coverage_summary.csv"), index=False)
bs = pd.DataFrame(by_storm).sort_values(["test", "actual_total"], ascending=[True, False])
bs.to_csv(os.path.join(OUT, "coverage_by_hurricane.csv"), index=False)
print(summ.to_string(index=False))
print(bs[bs.test == "Test 2"].assign(**{c: (lambda c: lambda x: (x[c] / 1e6).round(1))(c) for c in ["actual_total", "sum_low", "sum_mid", "sum_high"]}).to_string(index=False))
