"""
Fit a second LogisticRegression on study_hours alone and plot passed against study_hours with the S-curve computed by hand as 1/(1+np.exp(-(b0 + b1 x))), checked against predict_proba with np.allclose. Draw horizontal lines at thresholds 0.3, 0.5 and 0.7 and vertical lines where the curve crosses them, at x = (log(t/(1-t)) - b0)/b1. Save it as 'sigmoid_curve.png'.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


df = pd.read_csv("coaching_results.csv")
X = df[["study_hours"]]
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

b0 = model.intercept_[0]
b1 = model.coef_[0][0]

x_grid = np.linspace(0, 30, 200)
p_manual = 1 / (1 + np.exp(-(b0 + b1 * x_grid)))
p_sklearn = model.predict_proba(pd.DataFrame({"study_hours": x_grid}))[:, 1]
print("Matches predict_proba:", np.allclose(p_manual, p_sklearn))

plt.figure(figsize=(9, 5))
plt.scatter(df["study_hours"], y, alpha=0.4, label="Students")
plt.plot(x_grid, p_manual, color="red", linewidth=2, label="Sigmoid curve")

for t, color in [(0.3, "green"), (0.5, "blue"), (0.7, "purple")]:
    x_cross = (np.log(t / (1 - t)) - b0) / b1
    plt.axhline(t, color=color, linestyle="--", alpha=0.7)
    plt.axvline(x_cross, color=color, linestyle=":", alpha=0.8, label=f"t={t} at x={x_cross:.2f}")

plt.title("Sigmoid Curve: Study Hours vs Pass Probability")
plt.xlabel("Study Hours per Week")
plt.ylabel("Probability of Passing")
plt.legend()
plt.tight_layout()
plt.savefig("sigmoid_curve.png")
plt.close()
