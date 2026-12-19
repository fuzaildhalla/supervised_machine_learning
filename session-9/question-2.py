"""
Fit Ridge(alpha=1.0), Lasso(alpha=0.1, max_iter=10000) and ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000) on the same scaled features. Save 'regularization_compare.csv' with train RMSE, test RMSE and the number of coefficients exactly equal to zero for all four models, including the unregularised one.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error


df = sns.load_dataset("mpg").dropna()
features = ["horsepower", "weight", "displacement", "acceleration"]
X_poly = PolynomialFeatures(degree=3, include_bias=False).fit_transform(df[features])
y = df["mpg"]

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.25, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
}

rows = []
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train_scaled)))
    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test_scaled)))
    zero_coefs = int(np.sum(model.coef_ == 0))
    rows.append({
        "model": name,
        "train_RMSE": train_rmse,
        "test_RMSE": test_rmse,
        "zero_coefs": zero_coefs
    })

result = pd.DataFrame(rows)
result.to_csv("regularization_compare.csv", index=False)
print(result)
