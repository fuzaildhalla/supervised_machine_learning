"""
One-hot encode plan_type, then split 25% off with random_state set to 0, 1, 2, 3 and 4 in turn, and train RandomForestClassifier(n_estimators=100, random_state=42) each time. Save 'holdout_f1.csv' with the test F1 of each run plus the minimum, maximum and standard deviation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


df = pd.read_csv("recharge_churn.csv")
X = pd.get_dummies(df.drop(columns=["user_id", "churned"]), columns=["plan_type"])
y = df["churned"]

scores = []
rows = []
for rs in [0, 1, 2, 3, 4]:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=rs)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    f1 = f1_score(y_test, rf.predict(X_test))
    scores.append(f1)
    rows.append({"run": f"random_state={rs}", "test_f1": f1})

rows.append({"run": "min", "test_f1": float(np.min(scores))})
rows.append({"run": "max", "test_f1": float(np.max(scores))})
rows.append({"run": "std", "test_f1": float(np.std(scores))})

result = pd.DataFrame(rows)
result.to_csv("holdout_f1.csv", index=False)
print(result)
