"""
Write your own NumPy functions for MAE, RMSE, MAPE and SMAPE (SMAPE = mean of 2 x absolute error / (absolute actual + absolute forecast), as a percentage). Apply them to all three forecasts and save 'kirana_forecast_metrics.csv'. Run Restart & Run All before submitting.
"""

import numpy as np
import pandas as pd


def mae(actual, forecast):
    return float(np.mean(np.abs(actual - forecast)))


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def mape(actual, forecast):
    return float(np.mean(np.abs((actual - forecast) / actual)) * 100)


def smape(actual, forecast):
    return float(np.mean(2 * np.abs(actual - forecast) / (np.abs(actual) + np.abs(forecast))) * 100)


preds_df = pd.read_csv("rf_predictions.csv")
actual = preds_df["actual"].to_numpy()

models = [
    ("SeasonalNaive_lag7", preds_df["naive_lag7_pred"].to_numpy()),
    ("RandomForest", preds_df["rf_pred"].to_numpy()),
    ("XGBoost", preds_df["xgb_pred"].to_numpy())
]

rows = []
for name, fc in models:
    rows.append({
        "model": name,
        "MAE": mae(actual, fc),
        "RMSE": rmse(actual, fc),
        "MAPE_pct": mape(actual, fc),
        "SMAPE_pct": smape(actual, fc)
    })

metrics = pd.DataFrame(rows)
metrics.to_csv("kirana_forecast_metrics.csv", index=False)
print(metrics)
