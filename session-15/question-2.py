"""
Train a single DecisionTreeClassifier(max_depth=1) stump and then AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42) on the prepared Titanic split. Save 'adaboost_vs_stump.csv' with train and test accuracy for both models, and print the first 5 values of the boosted model's estimator_weights_.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("titanic_ready.csv")
X = df.drop(columns=["survived"])
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

stump = DecisionTreeClassifier(max_depth=1, random_state=42)
ada = AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42)

rows = []
for name, model in [("Stump", stump), ("AdaBoost", ada)]:
    model.fit(X_train, y_train)
    rows.append({
        "model": name,
        "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
        "test_accuracy": accuracy_score(y_test, model.predict(X_test))
    })

result = pd.DataFrame(rows)
result.to_csv("adaboost_vs_stump.csv", index=False)
print(result)
print("First 5 estimator_weights_:", ada.estimator_weights_[:5])
