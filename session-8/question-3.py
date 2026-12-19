"""
Build a `Pipeline` of `StandardScaler`, `PolynomialFeatures(include_bias=False)` and `LinearRegression`, and loop it over degrees 1 to 10. Save 'degree_scores.csv' with train and test RMSE for each degree, and plot both against degree in 'degree_curve.png'. Constraint: do not use Ridge or Lasso yet.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


df = sns.load_dataset("mpg").dropna()

X = df[["horsepower"]]
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

rows = []
for d in range(1, 11):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=d, include_bias=False)),
        ("model", LinearRegression())
    ])
    pipe.fit(X_train, y_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, pipe.predict(X_train)))
    test_rmse = np.sqrt(mean_squared_error(y_test, pipe.predict(X_test)))
    rows.append({
        "degree": d,
        "train_RMSE": train_rmse,
        "test_RMSE": test_rmse
    })

scores = pd.DataFrame(rows)
scores.to_csv("degree_scores.csv", index=False)
print(scores)

plt.figure(figsize=(8, 5))
plt.plot(scores["degree"], scores["train_RMSE"], marker="o", label="Train RMSE")
plt.plot(scores["degree"], scores["test_RMSE"], marker="o", label="Test RMSE")
plt.xticks(range(1, 11))
plt.title("Train vs Test RMSE by Polynomial Degree")
plt.xlabel("Polynomial Degree")
plt.ylabel("RMSE")
plt.legend()
plt.tight_layout()
plt.savefig("degree_curve.png")
plt.close()
