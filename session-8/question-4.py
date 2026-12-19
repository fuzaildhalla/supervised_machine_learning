"""
Extract the largest absolute coefficient of the fitted model for each degree 1 to 10, save it as 'coef_growth.csv', and draw a bar chart 'coef_growth.png' on a log scale. Use it to show where unregularised coefficients start to explode and regularisation becomes necessary.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression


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
    max_coef = float(np.max(np.abs(pipe.named_steps["model"].coef_)))
    rows.append({
        "degree": d,
        "max_abs_coef": max_coef
    })

growth = pd.DataFrame(rows)
growth.to_csv("coef_growth.csv", index=False)
print(growth)

plt.figure(figsize=(8, 5))
plt.bar(growth["degree"], growth["max_abs_coef"])
plt.yscale("log")
plt.xticks(range(1, 11))
plt.title("Largest Absolute Coefficient by Polynomial Degree (Log Scale)")
plt.xlabel("Polynomial Degree")
plt.ylabel("Max |Coefficient| (log scale)")
plt.tight_layout()
plt.savefig("coef_growth.png")
plt.close()
