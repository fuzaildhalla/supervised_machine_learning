"""
Use `PolynomialFeatures(degree=2, include_bias=False)` and then degree 3 on horsepower, fit a `LinearRegression` on each, and plot the linear, quadratic and cubic fitted curves over the test points in 'mpg_curves.png'. Hint: draw each curve from an `np.linspace` grid, transformed with the same `PolynomialFeatures` object.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression


df = sns.load_dataset("mpg").dropna()

X = df[["horsepower"]]
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

grid = pd.DataFrame({
    "horsepower": np.linspace(X["horsepower"].min(), X["horsepower"].max(), 200)
})

lin_model = LinearRegression().fit(X_train, y_train)
y_lin = lin_model.predict(grid)

poly2 = PolynomialFeatures(degree=2, include_bias=False)
X_train_p2 = poly2.fit_transform(X_train)
model2 = LinearRegression().fit(X_train_p2, y_train)
y_p2 = model2.predict(poly2.transform(grid))

poly3 = PolynomialFeatures(degree=3, include_bias=False)
X_train_p3 = poly3.fit_transform(X_train)
model3 = LinearRegression().fit(X_train_p3, y_train)
y_p3 = model3.predict(poly3.transform(grid))

plt.figure(figsize=(8, 5))
plt.scatter(X_test["horsepower"], y_test, alpha=0.6, label="Test points")
plt.plot(grid["horsepower"], y_lin, linewidth=2, label="Linear (deg 1)")
plt.plot(grid["horsepower"], y_p2, linewidth=2, label="Quadratic (deg 2)")
plt.plot(grid["horsepower"], y_p3, linewidth=2, label="Cubic (deg 3)")
plt.title("MPG vs Horsepower: Linear, Quadratic and Cubic Fits")
plt.xlabel("Horsepower")
plt.ylabel("MPG")
plt.legend()
plt.tight_layout()
plt.savefig("mpg_curves.png")
plt.close()
