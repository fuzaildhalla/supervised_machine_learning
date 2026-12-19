"""
Build the design matrix with a leading column of ones in NumPy, and compute the coefficients from the training rows as `np.linalg.solve(X.T @ X, X.T @ y)`. Check with `np.allclose(..., atol=1e-6)` that they match the intercept and coefficients from `LinearRegression`, and save the result as 'matrix_vs_sklearn.csv'.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")
features = ["flat_area_sqft", "carpet_area_sqft", "occupants", "ac_count"]

X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["monthly_units"], test_size=0.2, random_state=42
)

X_mat = np.column_stack([np.ones(len(X_train)), X_train.to_numpy()])
y_vec = y_train.to_numpy()

theta_numpy = np.linalg.solve(X_mat.T @ X_mat, X_mat.T @ y_vec)

model = LinearRegression()
model.fit(X_train, y_train)
theta_sklearn = np.concatenate([[model.intercept_], model.coef_])

matches = np.allclose(theta_numpy, theta_sklearn, atol=1e-6)
print("Matches with atol=1e-6:", matches)

result = pd.DataFrame({
    "term": ["intercept"] + features,
    "numpy_solve": theta_numpy,
    "sklearn": theta_sklearn,
    "abs_diff": np.abs(theta_numpy - theta_sklearn),
    "match_1e_6": np.isclose(theta_numpy, theta_sklearn, atol=1e-6)
})

result.to_csv("matrix_vs_sklearn.csv", index=False)
print(result)
