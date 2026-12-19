"""
Add 30 columns of pure noise named noise_1 to noise_30 with `np.random.randn`, train on only the first 60 rows and test on the last 90, and save 'overfit_detection.csv' with train and test R2 and RMSE for the clean and the noisy models. Constraint: use only `LinearRegression`, with no regularisation.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


np.random.seed(42)

df = pd.read_csv("society_units.csv")
noise_cols = [f"noise_{i}" for i in range(1, 31)]
noise_data = np.random.randn(len(df), 30)
noise_df = pd.DataFrame(noise_data, columns=noise_cols, index=df.index)
df = pd.concat([df, noise_df], axis=1)

train_df = df.iloc[:60]
test_df = df.iloc[-90:]

y_train = train_df["monthly_units"]
y_test = test_df["monthly_units"]

clean_cols = ["flat_area_sqft", "occupants", "ac_count"]
noisy_cols = clean_cols + noise_cols

rows = []
for name, cols in [("clean", clean_cols), ("noisy", noisy_cols)]:
    model = LinearRegression()
    model.fit(train_df[cols], y_train)
    train_preds = model.predict(train_df[cols])
    test_preds = model.predict(test_df[cols])
    rows.append({
        "model": name,
        "train_R2": r2_score(y_train, train_preds),
        "test_R2": r2_score(y_test, test_preds),
        "train_RMSE": np.sqrt(mean_squared_error(y_train, train_preds)),
        "test_RMSE": np.sqrt(mean_squared_error(y_test, test_preds))
    })

result = pd.DataFrame(rows)
result.to_csv("overfit_detection.csv", index=False)
print(result)
