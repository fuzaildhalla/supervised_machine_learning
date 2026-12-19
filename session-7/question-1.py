"""
Take the better model and group its test-set absolute errors into three bands (under 10 units, 10 to 25 units, over 25 units). Save 'error_bands.csv' with the count and percentage of flats in each band, plus the RMSE as a percentage of the mean monthly_units. Run Restart & Run All before submitting.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


df = pd.read_csv("society_units.csv")
train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

y_train = train_df["monthly_units"]
y_test = test_df["monthly_units"]

simple_cols = ["flat_area_sqft"]
multi_cols = ["flat_area_sqft", "occupants", "ac_count"]

simple_model = LinearRegression().fit(train_df[simple_cols], y_train)
multi_model = LinearRegression().fit(train_df[multi_cols], y_train)

simple_rmse = np.sqrt(mean_squared_error(y_test, simple_model.predict(test_df[simple_cols])))
multi_preds = multi_model.predict(test_df[multi_cols])
multi_rmse = np.sqrt(mean_squared_error(y_test, multi_preds))

if multi_rmse <= simple_rmse:
    best_preds = multi_preds
    best_rmse = multi_rmse
else:
    best_preds = simple_model.predict(test_df[simple_cols])
    best_rmse = simple_rmse

abs_errors = np.abs(y_test.to_numpy() - best_preds)
total = len(abs_errors)

under_10 = int(np.sum(abs_errors < 10))
between_10_25 = int(np.sum((abs_errors >= 10) & (abs_errors <= 25)))
over_25 = int(np.sum(abs_errors > 25))

rmse_pct_mean = (best_rmse / y_test.mean()) * 100

result = pd.DataFrame({
    "band": ["under 10 units", "10 to 25 units", "over 25 units"],
    "count": [under_10, between_10_25, over_25],
    "percentage": [under_10 / total * 100, between_10_25 / total * 100, over_25 / total * 100],
    "rmse_pct_of_mean_monthly_units": [rmse_pct_mean, rmse_pct_mean, rmse_pct_mean]
})

result.to_csv("error_bands.csv", index=False)
print(result)
