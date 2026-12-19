"""
Sort the rows by plan_type, then compare KFold(n_splits=5) with StratifiedKFold(n_splits=5, shuffle=True, random_state=42) using cross_val_score(scoring='f1') on the random forest. Save 'kfold_vs_stratified.csv' with each fold's churn rate and F1, and the mean and standard deviation for both splitters.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("recharge_churn.csv").sort_values("plan_type").reset_index(drop=True)
X = pd.get_dummies(df.drop(columns=["user_id", "churned"]), columns=["plan_type"])
y = df["churned"].to_numpy()

rf = RandomForestClassifier(n_estimators=100, random_state=42)

splitters = [
    ("KFold", KFold(n_splits=5)),
    ("StratifiedKFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
]

rows = []
for name, splitter in splitters:
    f1_scores = cross_val_score(rf, X, y, cv=splitter, scoring="f1")
    churn_rates = [float(y[test_idx].mean()) for _, test_idx in splitter.split(X, y)]
    for i, (cr, f1) in enumerate(zip(churn_rates, f1_scores), 1):
        rows.append({"splitter": name, "fold": str(i), "churn_rate": cr, "f1": float(f1)})
    rows.append({"splitter": name, "fold": "mean", "churn_rate": float(np.mean(churn_rates)), "f1": float(np.mean(f1_scores))})
    rows.append({"splitter": name, "fold": "std", "churn_rate": float(np.std(churn_rates)), "f1": float(np.std(f1_scores))})

result = pd.DataFrame(rows)
result.to_csv("kfold_vs_stratified.csv", index=False)
print(result)
