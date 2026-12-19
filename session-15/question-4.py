"""
Compare a decision tree, a RandomForestClassifier(n_estimators=100, random_state=42), AdaBoost and Gradient Boosting on the same split in 'boosting_compare.csv' (train accuracy, test accuracy, training time). Save the best model as 'titanic_boost.joblib' and predict survival for 3 passengers you invent.
"""

import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("titanic_ready.csv")
X = df.drop(columns=["survived"])
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

models = {
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)
}

rows = []
best_acc = -1
best_name = None
best_model = None

for name, model in models.items():
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    rows.append({
        "model": name,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_time_sec": elapsed
    })
    if test_acc > best_acc:
        best_acc = test_acc
        best_name = name
        best_model = model

result = pd.DataFrame(rows)
result.to_csv("boosting_compare.csv", index=False)
print(result)
print(f"Best model: {best_name} (test accuracy: {best_acc:.4f})")

joblib.dump(best_model, "titanic_boost.joblib")

passengers = pd.DataFrame([
    {"pclass": 1, "age": 28, "sibsp": 0, "parch": 0, "fare": 85.0, "sex_female": True, "sex_male": False, "embarked_C": True, "embarked_Q": False, "embarked_S": False},
    {"pclass": 3, "age": 35, "sibsp": 0, "parch": 0, "fare": 7.8, "sex_female": False, "sex_male": True, "embarked_C": False, "embarked_Q": False, "embarked_S": True},
    {"pclass": 2, "age": 8, "sibsp": 1, "parch": 1, "fare": 26.0, "sex_female": True, "sex_male": False, "embarked_C": False, "embarked_Q": False, "embarked_S": True}
]).reindex(columns=X.columns, fill_value=0)

preds = best_model.predict(passengers)
for i, p in enumerate(preds, 1):
    print(f"Passenger {i} survived: {int(p)}")
