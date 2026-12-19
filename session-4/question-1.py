"""
Select features for predicting price_inr in three ways on the training rows: absolute correlation above 0.1, `RFE` with `LinearRegression` keeping 5 features, and `RandomForestRegressor(n_estimators=100, random_state=42)` importances. Save a table 'selected_features.csv' that shows which features each method keeps. Constraint: use the forest only to read `feature_importances_`.
"""

import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


train_df = pd.read_csv("bike_capped_train.csv")

X_train = train_df.drop(columns=["price_inr", "price_band"])
y_train = train_df["price_inr"]

abs_corr = X_train.corrwith(y_train).abs()
corr_keep = abs_corr > 0.1

rfe = RFE(LinearRegression(), n_features_to_select=5)
rfe.fit(X_train, y_train)
rfe_keep = rfe.support_

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
importances = rf.feature_importances_
rf_keep = importances > importances.mean()

result = pd.DataFrame({
    "feature": X_train.columns,
    "abs_corr": abs_corr.values,
    "corr_keep": corr_keep.values,
    "rfe_keep": rfe_keep,
    "rf_importance": importances,
    "rf_keep": rf_keep
})

result.to_csv("selected_features.csv", index=False)
print(result)
