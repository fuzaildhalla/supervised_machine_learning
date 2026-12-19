"""
Load 'society_units.csv', split 80/20 with `random_state=42`, and fit a `LinearRegression` on flat_area_sqft, carpet_area_sqft, occupants and ac_count. Save 'coef_table.csv' with the intercept and each coefficient, plus a column stating the change in monthly_units for one extra unit of that feature. Hint: if you missed the last session, generate 300 flats with those columns and monthly_units first.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


df = pd.read_csv("society_units.csv")
features = ["flat_area_sqft", "carpet_area_sqft", "occupants", "ac_count"]

X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["monthly_units"], test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

rows = [
    {
        "term": "intercept",
        "value": model.intercept_,
        "change_per_unit": f"Baseline monthly_units = {model.intercept_:.4f}"
    }
]

for feature, coef in zip(features, model.coef_):
    rows.append({
        "term": feature,
        "value": coef,
        "change_per_unit": f"{coef:+.4f} monthly_units per +1 {feature}"
    })

coef_table = pd.DataFrame(rows)
coef_table.to_csv("coef_table.csv", index=False)
print(coef_table)
