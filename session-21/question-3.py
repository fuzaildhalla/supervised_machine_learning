"""
Train XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42) on the same chronological split and add its predictions as a new column to 'rf_predictions.csv'. Plot actual sales against the three forecasts for the 90 test days in 'kirana_forecast.png', with a legend and dates on the x-axis.
"""

import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor


df = pd.read_csv("kirana_features.csv").dropna().reset_index(drop=True)
feature_cols = [
    "lag_1", "lag_7", "lag_14", "rolling_mean_7",
    "rolling_std_7", "day_of_week", "month", "is_weekend"
]

train_df = df.iloc[:-90]
test_df = df.iloc[-90:]

xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
xgb.fit(train_df[feature_cols], train_df["sales"])
xgb_pred = xgb.predict(test_df[feature_cols])

preds_df = pd.read_csv("rf_predictions.csv")
preds_df["xgb_pred"] = xgb_pred
preds_df.to_csv("rf_predictions.csv", index=False)

dates = pd.to_datetime(preds_df["date"])
plt.figure(figsize=(12, 5))
plt.plot(dates, preds_df["actual"], label="Actual", linewidth=2)
plt.plot(dates, preds_df["naive_lag7_pred"], label="Seasonal Naive (lag_7)", linestyle="--", alpha=0.8)
plt.plot(dates, preds_df["rf_pred"], label="RandomForest", alpha=0.85)
plt.plot(dates, preds_df["xgb_pred"], label="XGBoost", alpha=0.85)
plt.title("Kirana Store Daily Sales Forecast (Last 90 Days)")
plt.xlabel("Date")
plt.ylabel("Sales (INR)")
plt.xticks(rotation=30)
plt.legend()
plt.tight_layout()
plt.savefig("kirana_forecast.png")
plt.close()
