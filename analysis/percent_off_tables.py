"""
Rewrite the original models' per-hurricane storm-total errors as percentages.

percent off = 100 x (predicted total - actual total) / actual total
  -50 means the prediction was half the actual; +100 means it was double; -90 means 10 times too low.

Reads and rewrites results_by_hurricane/by_hurricane_all_models.csv and storm_totals_off_by.csv (no new model runs).
Usage (from analysis/):  python3 percent_off_tables.py
"""
import os
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_by_hurricane")
long = pd.read_csv(os.path.join(D, "by_hurricane_all_models.csv"))
models = ["R", "P", "T", "N"]
for m in models:
    long[f"{m}_percent_off"] = (100 * (long[f"{m}_total"] - long.actual_total) / long.actual_total).round().astype("Int64")
long = long.drop(columns=[f"{m}_off_by" for m in models if f"{m}_off_by" in long.columns])
long.to_csv(os.path.join(D, "by_hurricane_all_models.csv"), index=False)

wide = long.pivot(index="storm_id", columns="test", values=[f"{m}_percent_off" for m in models])
wide.columns = [f"{m.replace('_percent_off', '')}_percent_off_{t}" for m, t in wide.columns]
keep = ["R_percent_off_T1"] + [f"{m}_percent_off_{t}" for t in ["T1", "T2", "T3"] for m in ["P", "T", "N"]]
first = long[long.test == "T1"].set_index("storm_id")[["counties", "actual_total"]]
first["actual_total"] = (first.actual_total / 1e6).round(1)
out = first.join(wide[keep]).sort_values("actual_total", ascending=False)
out.to_csv(os.path.join(D, "storm_totals_off_by.csv"))
print(out.head(5).to_string())
