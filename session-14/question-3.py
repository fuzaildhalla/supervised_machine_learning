"""
Keep only 'mean radius' and 'mean texture', scale them, and fit the three kernels. Use DecisionBoundaryDisplay.from_estimator to draw the three decision regions side by side with the test points on top, and save the figure as 'kernel_boundaries.png'.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay


data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
X = df[["mean radius", "mean texture"]].to_numpy()
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, kernel in zip(axes, ["linear", "rbf", "poly"]):
    svc = SVC(kernel=kernel, degree=3) if kernel == "poly" else SVC(kernel=kernel)
    svc.fit(X_train_s, y_train)
    DecisionBoundaryDisplay.from_estimator(
        svc, X_train_s, response_method="predict", alpha=0.4, ax=ax, cmap=plt.cm.coolwarm
    )
    ax.scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, edgecolor="k", cmap=plt.cm.coolwarm, s=30)
    ax.set_title(f"SVC kernel='{kernel}'")
    ax.set_xlabel("mean radius (scaled)")
    ax.set_ylabel("mean texture (scaled)")

plt.tight_layout()
plt.savefig("kernel_boundaries.png")
plt.close()
