"""
How much weight does the trained model give each input?

Boosted trees have no simple coefficients, so we use permutation importance on held-out hurricanes:
  for each hurricane, train the boosted-trees model on the other 16 (same settings as run_unmet_models.py),
  then, for one input at a time, replace that input in the held-out counties with values drawn at random
  from all 666 counties, and measure how much the county error (MAE) goes up. Repeated 10 times, summed over
  all 17 held-out hurricanes. Values are drawn from all counties (not only the held-out storm) so that
  storm-wide inputs such as wind, which are the same for every county in one storm, can be scored too.

  weight = % increase in county MAE when the input is scrambled (bigger = the model leans on it more)
  share  = that input's weight / sum of positive weights
  A weight near 0 means the model barely uses the input; a negative weight means scrambling it made
  predictions slightly better, i.e. the input was adding noise on unseen storms.
  This measures what the model relies on, not what causes unmet need; inputs that move together
  (e.g. Hazus loss and Hazus damaged homes) can share or split the weight.

Usage:  cd analysis && python3 feature_weights.py      writes results_feature_weights/feature_weights.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_feature_weights")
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

TESTS = {"Test 1 (Hazus + wind)": BASE, "Test 2 (+ NOAA flood records)": BASE + NOAA,
         "Test 3 (+ SVI + SLOSH surge)": BASE + EARLY}
REPEATS = 10
rows = []
for test, feats in TESTS.items():
    X = np.log1p(d[feats].clip(lower=0).values)
    rng = np.random.default_rng(0)
    base_err = 0.0
    inc = np.zeros(len(feats))
    for s in np.unique(storms):
        te, tr = storms == s, storms != s
        m = HistGradientBoostingRegressor(loss="poisson", max_iter=200, max_depth=3, learning_rate=0.05,
                                          min_samples_leaf=20, random_state=0).fit(X[tr], y[tr])
        e0 = np.abs(m.predict(X[te]) - y[te]).sum()
        base_err += e0
        for j in range(len(feats)):
            tot = 0.0
            for _ in range(REPEATS):
                Xp = X[te].copy()
                Xp[:, j] = X[rng.integers(0, len(X), te.sum()), j]
                tot += np.abs(m.predict(Xp) - y[te]).sum()
            inc[j] += tot / REPEATS - e0
    w = inc / base_err
    pos = w[w > 0].sum()
    for f, wj in zip(feats, w):
        rows.append({"test": test, "input": f, "weight_pct_MAE_increase": round(100 * wj, 1),
                     "share_pct": round(100 * max(wj, 0) / pos, 1) if pos > 0 else 0.0})
    print(f"{test}: held-out county MAE ${base_err / len(d):,.0f}")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "feature_weights.csv"), index=False)
wide = res.pivot(index="input", columns="test", values="share_pct")
order = BASE + NOAA + EARLY
wide = wide.reindex([c for c in order if c in wide.index])[list(TESTS)]
wide.to_csv(os.path.join(OUT, "feature_weights_share_table.csv"))
print(res.to_string(index=False))
