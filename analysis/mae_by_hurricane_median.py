"""
County error (MAE) for each held-out hurricane, for every median-targeting model on every data set
(check added after the main tests). Nothing is retrained: it reads the saved held-out predictions
(results_data_value/data_value_median_predictions.csv and no_hazus_median_predictions.csv).

For each hurricane (held out, model trained on the other 16) and each data set: the county error of
NeedCast-Q, -T and -N (median versions), of NeedCast-R (median ratio, Hazus only, same for every data set)
and of the simple guess (training median for every county). Also the predictive value for that hurricane,
1 - (best of Q, T, N county error / simple-guess county error), and which model was best.
Writes results_data_value/mae_by_hurricane_median.csv (long format) and mae_by_hurricane_median_wide.csv.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DV = os.path.join(HERE, "results_data_value")
K4 = ["storm", "year", "state", "county_fips"]
p = pd.read_csv(os.path.join(DV, "data_value_median_predictions.csv"), dtype={"county_fips": str})
nh = pd.read_csv(os.path.join(DV, "no_hazus_median_predictions.csv"), dtype={"county_fips": str})
for d in (p, nh):
    d["county_fips"] = d.county_fips.str.zfill(5)
p = p.merge(nh.drop(columns=["owner_unmet_need", "median_guess"]), on=K4, how="left", validate="one_to_one")
p["hurricane"] = p.storm.str.title() + " " + p.year.astype(str)
tags = [c.split(" | ")[1] for c in p.columns if c.startswith("Q_med | ")]
rows = []
for h, g in p.groupby("hurricane"):
    y = g.owner_unmet_need.values
    mae = lambda col: np.abs(g[col].values - y).mean()
    guess, ratio = mae("median_guess"), mae("R_med")
    for tag in tags:
        e = {m: mae(f"{m}_med | {tag}") for m in "QTN"}
        best = min(e, key=e.get)
        rows.append({"hurricane": h, "counties": len(g), "data_set": tag, "actual_unmet_need_total": round(y.sum()),
                     "MAE_simple_guess": round(guess), "MAE_R_median": round(ratio) if "no Hazus" not in tag and "Wind" not in tag else None,
                     "MAE_Q": round(e["Q"]), "MAE_T": round(e["T"]), "MAE_N": round(e["N"]),
                     "best_model": f"NeedCast-{best}", "predictive_value": round(1 - e[best] / guess, 3)})
long = pd.DataFrame(rows).sort_values(["data_set", "actual_unmet_need_total"], ascending=[True, False])
long.to_csv(os.path.join(DV, "mae_by_hurricane_median.csv"), index=False)
wide = long.pivot_table(index="hurricane", columns="data_set", values="predictive_value")
wide.insert(0, "actual_unmet_need_total", long.groupby("hurricane").actual_unmet_need_total.first())
wide = wide.sort_values("actual_unmet_need_total", ascending=False)
wide.to_csv(os.path.join(DV, "mae_by_hurricane_median_wide.csv"))
print(long[long.data_set == "Hazus + wind only"][["hurricane", "counties", "MAE_simple_guess", "MAE_R_median", "MAE_Q", "MAE_T", "MAE_N", "best_model", "predictive_value"]].to_string(index=False))
print(len(long), "rows")
