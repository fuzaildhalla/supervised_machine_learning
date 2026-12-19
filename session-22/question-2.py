"""
Fill credit_score with the median and cap monthly_income_inr at the IQR fences. Split 80/20 with stratify=y and random_state=42, then use a ColumnTransformer fitted on the training rows only to one-hot encode employment_type and scale the numeric columns. Save the four arrays as 'nbfc_train_test.npz'.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


df = pd.read_csv("nbfc_loans_raw.csv")
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

q1 = df["monthly_income_inr"].quantile(0.25)
q3 = df["monthly_income_inr"].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
df["monthly_income_inr"] = df["monthly_income_inr"].clip(lower=lower, upper=upper)

X = df.drop(columns=["defaulted"])
y = df["defaulted"].to_numpy()

X_train_df, X_test_df, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

num_cols = ["age", "monthly_income_inr", "loan_amount_inr", "tenure_months", "city_tier", "existing_emis", "credit_score"]
cat_cols = ["employment_type"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

X_train = preprocessor.fit_transform(X_train_df)
X_test = preprocessor.transform(X_test_df)

np.savez("nbfc_train_test.npz", X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
print("Saved shapes:", X_train.shape, X_test.shape, y_train.shape, y_test.shape)
