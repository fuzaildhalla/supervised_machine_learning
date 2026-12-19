"""
Fit a simple `LinearRegression` of monthly_units on flat_area_sqft only, and print the slope m and intercept c from `coef_` and `intercept_`. Print the Pearson correlation of the two columns as your linearity check, then predict the units for a 1,200 sqft flat both with `predict()` and by hand with y = mx + c.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")

X = df[["flat_area_sqft"]]
y = df["monthly_units"]

model = LinearRegression()
model.fit(X, y)

m = model.coef_[0]
c = model.intercept_

corr = df["flat_area_sqft"].corr(df["monthly_units"])

pred_model = model.predict(pd.DataFrame({"flat_area_sqft": [1200]}))[0]
pred_manual = m * 1200 + c

print(f"Slope (m): {m:.4f}")
print(f"Intercept (c): {c:.4f}")
print(f"Pearson correlation: {corr:.4f}")
print(f"Prediction with predict() for 1200 sqft: {pred_model:.4f}")
print(f"Prediction by hand (mx + c) for 1200 sqft: {pred_manual:.4f}")
