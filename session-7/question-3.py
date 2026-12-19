"""
Create a 2 x 2 figure 'residual_plots.png' with residuals against predicted values and a residual histogram for each of the two models, so the two models sit in separate columns. Draw a horizontal line at zero on both scatter plots, and give every panel a title naming the model.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")
train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

y_train = train_df["monthly_units"]
y_test = test_df["monthly_units"]

models = [
    ("Simple Model", ["flat_area_sqft"]),
    ("Multiple Model", ["flat_area_sqft", "occupants", "ac_count"])
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for col_idx, (name, cols) in enumerate(models):
    model = LinearRegression()
    model.fit(train_df[cols], y_train)
    preds = model.predict(test_df[cols])
    residuals = y_test - preds

    axes[0, col_idx].scatter(preds, residuals, alpha=0.7)
    axes[0, col_idx].axhline(0, color="red", linestyle="--")
    axes[0, col_idx].set_title(f"{name}: Residuals vs Predicted")
    axes[0, col_idx].set_xlabel("Predicted Monthly Units")
    axes[0, col_idx].set_ylabel("Residuals")

    axes[1, col_idx].hist(residuals, bins=15)
    axes[1, col_idx].set_title(f"{name}: Residual Histogram")
    axes[1, col_idx].set_xlabel("Residuals")
    axes[1, col_idx].set_ylabel("Count")

plt.tight_layout()
plt.savefig("residual_plots.png")
plt.close()
