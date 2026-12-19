"""
Sweep Lasso over 20 alphas from np.logspace(-3, 1, 20) with max_iter=50000. Plot the number of non-zero coefficients and the test RMSE against alpha in a two-panel figure 'lasso_alpha_sweep.png', pick the alpha with the lowest test RMSE, and save that model as 'mpg_lasso.joblib'.
"""

import joblib
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error


df = sns.load_dataset("mpg").dropna()
features = ["horsepower", "weight", "displacement", "acceleration"]
X_poly = PolynomialFeatures(degree=3, include_bias=False).fit_transform(df[features])
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.25, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

alphas = np.logspace(-3, 1, 20)
non_zeros = []
test_rmses = []
models = []

for a in alphas:
    model = Lasso(alpha=a, max_iter=50000)
    model.fit(X_train_scaled, y_train)
    rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test_scaled)))
    non_zeros.append(int(np.sum(model.coef_ != 0)))
    test_rmses.append(rmse)
    models.append(model)

best_idx = int(np.argmin(test_rmses))
best_alpha = alphas[best_idx]
best_model = models[best_idx]
joblib.dump(best_model, "mpg_lasso.joblib")
print(f"Best alpha: {best_alpha:.5f}, Test RMSE: {test_rmses[best_idx]:.4f}, Non-zero coefs: {non_zeros[best_idx]}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(alphas, non_zeros, marker="o")
axes[0].set_xscale("log")
axes[0].set_title("Non-Zero Coefficients vs Alpha")
axes[0].set_xlabel("Alpha (log scale)")
axes[0].set_ylabel("Non-Zero Coefficients")

axes[1].plot(alphas, test_rmses, marker="o", color="orange")
axes[1].axvline(best_alpha, color="red", linestyle="--", label=f"Best alpha={best_alpha:.4f}")
axes[1].set_xscale("log")
axes[1].set_title("Test RMSE vs Alpha")
axes[1].set_xlabel("Alpha (log scale)")
axes[1].set_ylabel("Test RMSE")
axes[1].legend()

plt.tight_layout()
plt.savefig("lasso_alpha_sweep.png")
plt.close()
