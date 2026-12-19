"""
Loop n_estimators over 10, 50, 100 and 200 and max_depth over 3, 5, 8 and None, with oob_score=True, and save 'forest_tuning.csv' with train accuracy, OOB score and test accuracy for all 16 combinations. Plot a heatmap of the test accuracy in 'forest_heatmap.png'.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("tiffin_orders.csv")
X = pd.get_dummies(df.drop(columns=["late"]), columns=["area"])
y = df["late"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

rows = []
for n_est in [10, 50, 100, 200]:
    for depth in [3, 5, 8, None]:
        rf = RandomForestClassifier(
            n_estimators=n_est, max_depth=depth, oob_score=True, random_state=42
        )
        rf.fit(X_train, y_train)
        rows.append({
            "n_estimators": n_est,
            "max_depth": "None" if depth is None else str(depth),
            "train_accuracy": accuracy_score(y_train, rf.predict(X_train)),
            "oob_score": rf.oob_score_,
            "test_accuracy": accuracy_score(y_test, rf.predict(X_test))
        })

result = pd.DataFrame(rows)
result.to_csv("forest_tuning.csv", index=False)
print(result)

pivot = result.pivot(index="max_depth", columns="n_estimators", values="test_accuracy")
pivot = pivot.reindex(["3", "5", "8", "None"])

plt.figure(figsize=(8, 5))
sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu")
plt.title("Random Forest Test Accuracy Heatmap")
plt.xlabel("n_estimators")
plt.ylabel("max_depth")
plt.tight_layout()
plt.savefig("forest_heatmap.png")
plt.close()
