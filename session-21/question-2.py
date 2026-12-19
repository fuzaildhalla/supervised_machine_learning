"""
Drop the rows with missing values and split chronologically, using the last 90 days as the test set with no shuffling. Train RandomForestRegressor(n_estimators=200, random_state=42) and also build a seasonal-naive baseline that repeats lag_7. Save the two sets of predictions in 'rf_predictions.csv'.
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


df = pd.read_csv("kirana_features.csv").dropna().reset_index(drop=True)
feature_cols = [
    "lag_1", "lag_7", "lag_14", "rolling_mean_7",
    "rolling_std_7", "day_of_week", "month", "is_weekend"
]

train_df = df.iloc[:-90]
test_df = df.iloc[-90:]

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(train_df[feature_cols], train_df["sales"])

rf_pred = rf.predict(test_df[feature_cols])
naive_pred = test_df["lag_7"].to_numpy()

out = pd.DataFrame({
    "date": test_df["date"].values,
    "actual": test_df["sales"].values,
    "rf_pred": rf_pred,
    "naive_lag7_pred": naive_pred
})
out.to_csv("rf_predictions.csv", index=False)
print(out.head())
