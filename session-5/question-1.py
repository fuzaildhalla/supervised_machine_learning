"""
Compute the cost function by hand as the mean of squared errors with NumPy for slopes from 0.04 to 0.20 in steps of 0.01, keeping the intercept fixed at the fitted value. Plot cost against slope in 'cost_curve.png', mark the lowest point, and print how close it is to the slope `LinearRegression` found.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")

X = df[["flat_area_sqft"]]
x = df["flat_area_sqft"].to_numpy()
y = df["monthly_units"].to_numpy()

model = LinearRegression()
model.fit(X, y)

fitted_m = model.coef_[0]
fitted_c = model.intercept_

slopes = np.arange(0.04, 0.201, 0.01)
costs = np.array([np.mean((y - (m * x + fitted_c)) ** 2) for m in slopes])

best_idx = np.argmin(costs)
best_m = slopes[best_idx]
best_cost = costs[best_idx]

print(f"Lowest-cost slope (grid): {best_m:.2f}")
print(f"LinearRegression slope: {fitted_m:.4f}")
print(f"Difference: {abs(best_m - fitted_m):.4f}")

plt.figure(figsize=(8, 5))
plt.plot(slopes, costs, marker="o")
plt.scatter([best_m], [best_cost], color="red", s=100, zorder=5, label=f"Lowest (m={best_m:.2f})")
plt.title("MSE Cost Function vs Slope")
plt.xlabel("Slope (m)")
plt.ylabel("Mean Squared Error (MSE)")
plt.legend()
plt.tight_layout()
plt.savefig("cost_curve.png")
plt.close()
