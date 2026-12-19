"""
One-hot encode area with pd.get_dummies, split 75/25 with stratify=y and random_state=42, and train a single DecisionTreeClassifier(random_state=42) and a RandomForestClassifier(n_estimators=100, random_state=42). Save 'tree_vs_forest.csv' with the train accuracy, test accuracy and gap between them for both models.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("tiffin_orders.csv")
X = pd.get_dummies(df.drop(columns=["late"]), columns=["area"])
y = df["late"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

models = {
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
}

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    rows.append({
        "model": name,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "gap": train_acc - test_acc
    })

result = pd.DataFrame(rows)
result.to_csv("tree_vs_forest.csv", index=False)
print(result)
