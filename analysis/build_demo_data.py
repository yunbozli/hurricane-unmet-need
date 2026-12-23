"""
Builds demo_data.json for the demo page (index.html) from the median-targeting results.

Every number on the page comes from:
  results_data_value/data_value_median_predictions.csv   held-out predictions, Sets 1-7 (NeedCast-Q, -T, -N)
  results_data_value/no_hazus_median_predictions.csv     held-out predictions, Set 8 (no Hazus)
  results_data_value/full_table_median.csv               MAEs and Predictive Values, Sets 1-7
  results_data_value/no_hazus_median_models.csv          MAEs and Predictive Value, Set 8
plus the county inputs of every dataset (the same files the models used).
Run from the analysis/ folder:  python3 build_demo_data.py
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results_data_value")
KEYS = ["storm", "year", "state", "county_fips"]

SETS = [  # (set, label, column tag in the predictions file, file, when available)
    (1, "Hazus + IBTrACS wind", "Hazus + wind only", "pred", "soon after landfall"),
    (2, "Set 1 + NOAA Storm Events (flood and surge)", "NOAA flood records", "pred", "months after"),
    (3, "Set 1 + SVI + NHC P-Surge", "SVI + surge forecast", "pred", "before landfall"),
    (4, "Set 1 + rainfall forecast (WPC QPF / NDFD)", "Rainfall forecast", "pred", "1 day before landfall (11 of 17 storms)"),
    (5, "Set 1 + FEMA flood-risk scores (NRI)", "FEMA flood-risk scores", "pred", "before landfall (fixed)"),
    (6, "Set 1 + storm track", "Storm track", "pred", "hours to days after (forecast version before)"),
    (7, "Set 1 + FEMA damage counts (positive control)", "FEMA damage counts", "pred", "weeks after landfall"),
    (8, "IBTrACS wind + SVI + rainfall forecast + P-Surge (no Hazus)", "Wind + SVI + rainfall + surge", "nohz", "before landfall"),
]

# ---- county inputs (all features used by any set)
t = pd.read_csv(os.path.join(HERE, "unmet_county", "county_table.csv"), dtype={"county_fips": str})
d = t[t.in_hazus_area == 1].copy().reset_index(drop=True)
d["county_fips"] = d.county_fips.str.zfill(5)
FEATS = ["hazus_EconLoss", "hazus_Affected", "hazus_Minor", "hazus_Major", "hazus_Destroyed",
         "hazus_DisplacedHouseholds", "hazus_ShelterNeeds", "hazus_Households", "near_land_max_wind_kt"]
for f, only in [("unmet_county/noaa_flood_county.csv", None),
                ("unmet_county/svi_county.csv", ["svi_overall", "svi_socioeconomic", "svi_pct_65plus", "svi_pct_mobile_homes"]),
                ("unmet_county/psurge_county.csv", None), ("rain_forecast/qpf72_county.csv", None),
                ("flood_risk_nri/nri_flood_county.csv", None), ("track_features/track_county.csv", None),
                ("positive_control/fema_damage_counts.csv", None)]:
    e = pd.read_csv(os.path.join(HERE, f), dtype={"county_fips": str})
    e["county_fips"] = e.county_fips.str.zfill(5)
    keys = [k for k in KEYS if k in e.columns]
    cols = [c for c in e.columns if c not in KEYS and pd.api.types.is_numeric_dtype(e[c])]
    if only:
        cols = only
    d = d.merge(e[keys + cols], on=keys, how="left", validate="many_to_one")
    FEATS += cols
assert len(d) == 666

p1 = pd.read_csv(os.path.join(R, "data_value_median_predictions.csv"), dtype={"county_fips": str})
p8 = pd.read_csv(os.path.join(R, "no_hazus_median_predictions.csv"), dtype={"county_fips": str})
for p in (p1, p8):
    p["county_fips"] = p.county_fips.str.zfill(5)
d = d.merge(p1[KEYS + [c for c in p1.columns if c not in KEYS + ["owner_unmet_need"]]], on=KEYS, how="left", validate="one_to_one")
d = d.merge(p8[KEYS + [c for c in p8.columns if "Wind + SVI + rainfall + surge" in c]], on=KEYS, how="left", validate="one_to_one")
assert d.owner_unmet_need.notna().all() and d.median_guess.notna().all()


def num(v, nd=0):
    if pd.isna(v):
        return None
    v = float(v)
    return int(round(v)) if nd == 0 else round(v, nd)


rows = []
for _, r in d.iterrows():
    row = {"s": f"{r.storm.title()} {r.year}", "st": r.state, "f": r.county_fips,
           "y": num(r.owner_unmet_need), "g": num(r.median_guess), "r": num(r.R_med),
           "x": [num(r[c], 3) for c in FEATS]}
    preds = []
    for k, _, tag, _, _ in SETS:
        preds.append([num(r[f"{m}_med | {tag}"]) for m in "QTN"])
    row["p"] = preds
    rows.append(row)

# ---- Predictive Value table
ft = pd.read_csv(os.path.join(R, "full_table_median.csv")).set_index("Row")
nh = pd.read_csv(os.path.join(R, "no_hazus_median_models.csv")).set_index("data_set").loc["Wind + SVI + rainfall + surge (no Hazus)"]
col_of = {1: "Hazus + wind only", 2: "+ NOAA flood records", 3: "+ SVI + surge forecast", 4: "+ Rainfall forecast",
          5: "+ FEMA flood-risk scores", 6: "+ Storm track", 7: "+ FEMA damage counts"}
y = d.owner_unmet_need.values
mae = lambda p: float(np.abs(p - y).mean())
pv = []
for k, label, tag, _, when in SETS:
    m = {mm: mae(d[f"{mm}_med | {tag}"].values) for mm in "QTN"}
    g = mae(d.median_guess.values)
    best = min(m, key=m.get)
    if k <= 7:
        cell = ft.loc["Predictive value vs simple guess (best model, 95% range)", col_of[k]]
        lo, hi = [float(x.strip("+%")) for x in cell.split("(")[1].split(")")[0].split(" to ")]
        clean = ft.loc["Clean predictive value (model chosen without the held-out hurricane)", col_of[k]].split(" ")[0]
    else:
        lo, hi, clean = nh.pv_95_low * 100, nh.pv_95_high * 100, ""
    pv.append({"set": k, "label": label, "when": when, "Q": m["Q"], "T": m["T"], "N": m["N"], "guess": g,
               "R": mae(d.R_med.values) if k <= 7 else None,
               "pv": round(100 * (1 - m[best] / g), 1), "lo": lo, "hi": hi, "best": best, "clean": clean})
base = pv[0]["pv"]
for r in pv:
    r["diff"] = round(r["pv"] - base, 1)
    assert r["set"] == 8 or abs(r["R"] - 7.33e6) < 5e3, r
    assert abs(r["pv"] - {1: 12.8, 2: 13.5, 3: 12.3, 4: 11.4, 5: 12.3, 6: 13.8, 7: 57.2, 8: 1.8}[r["set"]]) < 0.051, r

out = {"features": FEATS, "sets": [{"set": k, "label": l, "when": w} for k, l, _, _, w in SETS], "rows": rows, "pv": pv}
with open(os.path.join(HERE, "demo_data.json"), "w") as fh:
    json.dump(out, fh, separators=(",", ":"))
print("wrote demo_data.json:", len(rows), "counties,", len(FEATS), "inputs,", len(pv), "sets")
for r in pv:
    print(f"Set {r['set']}: PV {r['pv']:+.1f}% ({r['lo']:+.1f} to {r['hi']:+.1f}), best {r['best']}, diff {r['diff']:+.1f}")

# ---- fill the page template (../demo_template.html -> ../index.html)
tpl = open(os.path.join(HERE, "..", "demo_template.html"), encoding="utf-8").read()
with open(os.path.join(HERE, "..", "index.html"), "w", encoding="utf-8") as fh:
    fh.write(tpl.replace("/*DATA*/", json.dumps(out, separators=(",", ":"))))
print("wrote ../index.html")
