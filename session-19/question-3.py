"""
Train the tuned random forest in three ways: as it is, with class_weight='balanced', and with SMOTE(random_state=42) from imbalanced-learn applied to the training rows only. Save 'imbalance_compare.csv' with test precision, recall and F1 for all three.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE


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
best_params = search.best_params_

rf_plain = RandomForestClassifier(random_state=42, **best_params).fit(X_train, y_train)
rf_bal = RandomForestClassifier(random_state=42, class_weight="balanced", **best_params).fit(X_train, y_train)

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)
rf_smote = RandomForestClassifier(random_state=42, **best_params).fit(X_res, y_res)

rows = []
for name, model in [("Plain", rf_plain), ("Balanced", rf_bal), ("SMOTE", rf_smote)]:
    preds = model.predict(X_test)
    rows.append({
        "model": name,
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0)
    })

result = pd.DataFrame(rows)
result.to_csv("imbalance_compare.csv", index=False)
print(result)
