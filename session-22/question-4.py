"""
Build an imbalanced-learn Pipeline of SMOTE(random_state=42) and a random forest, and tune it with GridSearchCV (n_estimators 100 or 200, max_depth 6 or 10, cv=StratifiedKFold(5), scoring='roc_auc'). Compare its test ROC-AUC with the two earlier models in this notebook, and save the best overall as 'nbfc_final_model.joblib'.
"""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


data = np.load("nbfc_train_test.npz")
X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)

pipe = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("rf", RandomForestClassifier(random_state=42))
])

param_grid = {
    "rf__n_estimators": [100, 200],
    "rf__max_depth": [6, 10]
}

grid = GridSearchCV(
    pipe,
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=5),
    scoring="roc_auc"
)
grid.fit(X_train, y_train)

candidates = [
    ("LogisticRegression", lr),
    ("RandomForest", rf),
    ("SMOTE_RF_Grid", grid.best_estimator_)
]

best_auc = -1
best_name = None
best_model = None
for name, model in candidates:
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name} test ROC-AUC: {auc:.4f}")
    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_model = model

print("Best GridSearch params:", grid.best_params_)
print(f"Saved best model: {best_name} (ROC-AUC: {best_auc:.4f})")
joblib.dump(best_model, "nbfc_final_model.joblib")
