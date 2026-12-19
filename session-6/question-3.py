"""
Calculate the VIF of every feature with `variance_inflation_factor` from statsmodels on a DataFrame with a constant column added. Drop the feature with the highest VIF, refit, and save 'vif_before_after.csv' with VIF values and the mean squared error (computed by hand with NumPy) before and after the drop.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")
features = ["flat_area_sqft", "carpet_area_sqft", "occupants", "ac_count"]

X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["monthly_units"], test_size=0.2, random_state=42
)

X_train_const = sm.add_constant(X_train)
vif_before = {
    features[i]: variance_inflation_factor(X_train_const.values, i + 1)
    for i in range(len(features))
}

model_before = LinearRegression()
model_before.fit(X_train, y_train)
pred_before = model_before.predict(X_test)
mse_before = float(np.mean((y_test.to_numpy() - pred_before) ** 2))

highest_vif_feature = max(vif_before, key=vif_before.get)
reduced_features = [f for f in features if f != highest_vif_feature]

X_train_red = X_train[reduced_features]
X_test_red = X_test[reduced_features]

X_red_const = sm.add_constant(X_train_red)
vif_after = {
    reduced_features[i]: variance_inflation_factor(X_red_const.values, i + 1)
    for i in range(len(reduced_features))
}

model_after = LinearRegression()
model_after.fit(X_train_red, y_train)
pred_after = model_after.predict(X_test_red)
mse_after = float(np.mean((y_test.to_numpy() - pred_after) ** 2))

rows = []
for f in features:
    rows.append({
        "feature": f,
        "vif_before": vif_before[f],
        "vif_after": vif_after.get(f, np.nan),
        "mse_before": mse_before,
        "mse_after": mse_after
    })

result = pd.DataFrame(rows)
result.to_csv("vif_before_after.csv", index=False)
print("Dropped feature:", highest_vif_feature)
print(result)
