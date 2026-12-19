"""
Fit `StandardScaler` on the training rows, refit the reduced model on standardised features, and draw a bar chart 'feature_ranking.png' of the absolute standardised coefficients in descending order. Save the model as 'society_multi_model.joblib'. Run Restart & Run All before submitting.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")
features = ["flat_area_sqft", "carpet_area_sqft", "occupants", "ac_count"]

X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["monthly_units"], test_size=0.2, random_state=42
)

X_train_const = sm.add_constant(X_train)
vifs = {
    features[i]: variance_inflation_factor(X_train_const.values, i + 1)
    for i in range(len(features))
}
drop_feature = max(vifs, key=vifs.get)
reduced_features = [f for f in features if f != drop_feature]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train[reduced_features])

model = LinearRegression()
model.fit(X_train_scaled, y_train)

ranking = pd.DataFrame({
    "feature": reduced_features,
    "abs_std_coef": np.abs(model.coef_)
}).sort_values("abs_std_coef", ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(ranking["feature"], ranking["abs_std_coef"])
plt.title("Feature Ranking by Absolute Standardised Coefficients")
plt.xlabel("Feature")
plt.ylabel("Absolute Standardised Coefficient")
plt.tight_layout()
plt.savefig("feature_ranking.png")
plt.close()

joblib.dump(model, "society_multi_model.joblib")
print("Dropped feature:", drop_feature)
print(ranking)
