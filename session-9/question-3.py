"""
Plot the sorted absolute coefficients of the four models as lines on one chart, using a log scale on the y-axis with a small constant added to avoid zeros, and save it as 'coef_shrinkage.png'. Hint: use np.abs(model.coef_) and add 1e-6 before the log scale.
"""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet


df = sns.load_dataset("mpg").dropna()
features = ["horsepower", "weight", "displacement", "acceleration"]
X_poly = PolynomialFeatures(degree=3, include_bias=False).fit_transform(df[features])
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.25, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
}

plt.figure(figsize=(9, 5))
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    vals = np.sort(np.abs(model.coef_)) + 1e-6
    plt.plot(vals, marker="o", markersize=3, label=name)

plt.yscale("log")
plt.title("Sorted Absolute Coefficients Across Regularization Models")
plt.xlabel("Coefficient Index (sorted)")
plt.ylabel("|Coefficient| + 1e-6 (log scale)")
plt.legend()
plt.tight_layout()
plt.savefig("coef_shrinkage.png")
plt.close()
