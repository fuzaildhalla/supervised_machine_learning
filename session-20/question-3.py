"""
Run adfuller on the raw series, the np.log series, the log series with diff(), and the log series with diff() followed by diff(12). Save 'adf_results.csv' with the ADF statistic, p-value and a stationary column (p below 0.05) for each, and name the first stationary version in the notebook.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.stattools import adfuller


df = sns.load_dataset("flights")
df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str), format="%Y-%b")
passengers = df.set_index("date")["passengers"].astype(float)

log_series = np.log(passengers)
versions = [
    ("raw", passengers),
    ("log", log_series),
    ("log_diff1", log_series.diff().dropna()),
    ("log_diff1_diff12", log_series.diff().diff(12).dropna())
]

rows = []
for name, series in versions:
    stat, p_val, *_ = adfuller(series)
    rows.append({
        "version": name,
        "adf_stat": stat,
        "p_value": p_val,
        "stationary": bool(p_val < 0.05)
    })

result = pd.DataFrame(rows)
result.to_csv("adf_results.csv", index=False)
print(result)

first_stationary = result[result["stationary"]]["version"].iloc[0] if result["stationary"].any() else "none"
print("First stationary version:", first_stationary)
