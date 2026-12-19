"""
Load 'recharge_churn.csv', one-hot encode plan_type, and split 75/25 with stratify=y and random_state=42. Run RandomizedSearchCV on RandomForestClassifier(random_state=42) over n_estimators (100, 200, 300), max_depth (4, 6, 8, None) and min_samples_leaf (1, 3, 5) with n_iter=10, cv=3, scoring='f1' and random_state=42. Print the best parameters and score. Hint: if you missed the last session, generate 4,000 subscribers with about 15% churn first.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("recharge_churn.csv")
X = pd.get_dummies(df.drop(columns=["user_id", "churned"]), columns=["plan_type"])
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [1, 3, 5]
}

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring="f1",
    random_state=42
)
search.fit(X_train, y_train)

print("Best params:", search.best_params_)
print(f"Best CV F1: {search.best_score_:.4f}")
