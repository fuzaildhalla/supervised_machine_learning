"""
Build a Pipeline of StandardScaler and SVC(random_state=42) and run GridSearchCV with C in 0.5, 1, 5 and gamma in 'scale', 0.05, using cv=3 and scoring='f1'. Save the cv_results_ columns for params, mean_test_score and rank_test_score as 'svm_grid_results.csv'. Constraint: do not look at the test set during tuning.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


df = pd.read_csv("recharge_churn.csv")
X = pd.get_dummies(df.drop(columns=["user_id", "churned"]), columns=["plan_type"])
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(random_state=42))
])

param_grid = {
    "svc__C": [0.5, 1, 5],
    "svc__gamma": ["scale", 0.05]
}

grid = GridSearchCV(pipe, param_grid=param_grid, cv=3, scoring="f1")
grid.fit(X_train, y_train)

results = pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "rank_test_score"]]
results.to_csv("svm_grid_results.csv", index=False)
print(results)
