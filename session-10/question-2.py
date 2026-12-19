"""
Split 75/25 with stratify=y and random_state=42, and fit LogisticRegression on all three features. Save 'odds_table.csv' with the intercept, each coefficient (log-odds) and np.exp(coefficient) (odds ratio) in separate columns, and print the test accuracy at the default 0.5 threshold.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("coaching_results.csv")
features = ["study_hours", "attendance_pct", "previous_mock_score"]
X = df[features]
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

rows = [{
    "term": "intercept",
    "log_odds": model.intercept_[0],
    "odds_ratio": np.exp(model.intercept_[0])
}]

for f, coef in zip(features, model.coef_[0]):
    rows.append({
        "term": f,
        "log_odds": coef,
        "odds_ratio": np.exp(coef)
    })

odds_table = pd.DataFrame(rows)
odds_table.to_csv("odds_table.csv", index=False)
print(odds_table)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Test accuracy (threshold 0.5): {acc:.4f}")
