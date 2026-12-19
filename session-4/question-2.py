"""
Build a scikit-learn `Pipeline` of `StandardScaler` and `RFE(LinearRegression(), n_features_to_select=5)` fitted on the capped training rows. Transform both sets and save 'bike_ready_train.csv' and 'bike_ready_test.csv', then save the fitted pipeline as 'bike_prep_pipeline.joblib'. Check that the test set has 5 columns.
"""

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression


train_df = pd.read_csv("bike_capped_train.csv")
test_df = pd.read_csv("bike_capped_test.csv")

X_train = train_df.drop(columns=["price_inr", "price_band"])
y_train = train_df["price_inr"]
X_test = test_df.drop(columns=["price_inr", "price_band"])

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rfe", RFE(LinearRegression(), n_features_to_select=5))
])

X_train_ready = pipeline.fit_transform(X_train, y_train)
X_test_ready = pipeline.transform(X_test)

selected_cols = X_train.columns[pipeline.named_steps["rfe"].support_]

train_ready = pd.DataFrame(X_train_ready, columns=selected_cols)
test_ready = pd.DataFrame(X_test_ready, columns=selected_cols)

train_ready.to_csv("bike_ready_train.csv", index=False)
test_ready.to_csv("bike_ready_test.csv", index=False)

joblib.dump(pipeline, "bike_prep_pipeline.joblib")

print("Test set columns:", test_ready.shape[1])
print("Selected columns:", list(selected_cols))
