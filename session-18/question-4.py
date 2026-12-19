"""
Run cross_val_score with a stratified splitter for 3, 5 and 10 folds, and save 'best_fold_choice.csv' with mean F1, standard deviation and run time for each. Add a column marking the fold count you choose, the one with the lowest standard deviation that finishes in under 2 minutes.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("recharge_churn.csv")
X = pd.get_dummies(df.drop(columns=["user_id", "churned"]), columns=["plan_type"])
y = df["churned"]

rf = RandomForestClassifier(n_estimators=100, random_state=42)

rows = []
for n_splits in [3, 5, 10]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    start = time.perf_counter()
    scores = cross_val_score(rf, X, y, cv=skf, scoring="f1")
    elapsed = time.perf_counter() - start
    rows.append({
        "n_splits": n_splits,
        "mean_f1": float(np.mean(scores)),
        "std_f1": float(np.std(scores)),
        "time_sec": elapsed
    })

result = pd.DataFrame(rows)
valid = result[result["time_sec"] < 120]
best_idx = valid["std_f1"].idxmin()
result["chosen"] = [i == best_idx for i in result.index]

result.to_csv("best_fold_choice.csv", index=False)
print(result)
