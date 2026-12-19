"""
Plot a scatter of flat_area_sqft against monthly_units with the fitted regression line, a title, axis labels in units, and the equation y = mx + c written on the chart. Save it as 'area_vs_units.png'. Hint: draw the line from `np.linspace` points passed through `predict()`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")

X = df[["flat_area_sqft"]]
y = df["monthly_units"]

model = LinearRegression()
model.fit(X, y)

m = model.coef_[0]
c = model.intercept_

x_line = np.linspace(df["flat_area_sqft"].min(), df["flat_area_sqft"].max(), 100)
y_line = model.predict(pd.DataFrame({"flat_area_sqft": x_line}))

plt.figure(figsize=(8, 5))
plt.scatter(df["flat_area_sqft"], y, alpha=0.6)
plt.plot(x_line, y_line, color="red", linewidth=2)
plt.title("Flat Area vs Monthly Electricity Units")
plt.xlabel("Flat Area (sqft)")
plt.ylabel("Monthly Units (kWh)")
plt.text(
    x_line.min() + 30,
    y.max() - 25,
    f"y = {m:.4f}x + {c:.2f}",
    fontsize=11,
    bbox=dict(facecolor="white", alpha=0.8)
)
plt.tight_layout()
plt.savefig("area_vs_units.png")
plt.close()
