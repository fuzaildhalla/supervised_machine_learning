"""
Load 'society_units.csv', split 70/30 with `random_state=42`, and fit two models: a simple one using flat_area_sqft and a multiple one using flat_area_sqft, occupants and ac_count. Save 'regression_metrics.csv' with MSE, RMSE (`np.sqrt`), MAE and R2 on the test set for both. Hint: if you missed the last session, generate 300 flats with those columns and monthly_units first.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


df = pd.read_csv("society_units.csv")
train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

y_train = train_df["monthly_units"]
y_test = test_df["monthly_units"]

models = {
    "simple": ["flat_area_sqft"],
    "multiple": ["flat_area_sqft", "occupants", "ac_count"]
}

rows = []
for name, cols in models.items():
    model = LinearRegression()
    model.fit(train_df[cols], y_train)
    preds = model.predict(test_df[cols])
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    rows.append({
        "model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

result = pd.DataFrame(rows)
result.to_csv("regression_metrics.csv", index=False)
print(result)
