"""
Compare the tuned random forest and the tuned SVM by their train F1, cross-validated F1 and test F1 in 'tuning_gap.csv'. Save the one with the smaller train-to-test gap as 'churn_final.joblib', and predict churn for 3 subscribers you invent.
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score


df = pd.read_csv("recharge_churn.csv")
X = pd.get_dummies(df.drop(columns=["user_id", "churned"]), columns=["plan_type"])
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions={
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8, None],
        "min_samples_leaf": [1, 3, 5]
    },
    n_iter=10,
    cv=3,
    scoring="f1",
    random_state=42
).fit(X_train, y_train)

svm_search = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("svc", SVC(random_state=42))]),
    param_grid={"svc__C": [0.5, 1, 5], "svc__gamma": ["scale", 0.05]},
    cv=3,
    scoring="f1"
).fit(X_train, y_train)

rows = []
best_gap = float("inf")
best_name = None
best_model = None

for name, search in [("Tuned_RF", rf_search), ("Tuned_SVM", svm_search)]:
    model = search.best_estimator_
    train_f1 = f1_score(y_train, model.predict(X_train), zero_division=0)
    cv_f1 = search.best_score_
    test_f1 = f1_score(y_test, model.predict(X_test), zero_division=0)
    gap = abs(train_f1 - test_f1)
    rows.append({
        "model": name,
        "train_f1": train_f1,
        "cv_f1": cv_f1,
        "test_f1": test_f1,
        "gap": gap
    })
    if gap < best_gap:
        best_gap = gap
        best_name = name
        best_model = model

result = pd.DataFrame(rows)
result.to_csv("tuning_gap.csv", index=False)
print(result)
print(f"Saved {best_name} (gap: {best_gap:.4f})")

joblib.dump(best_model, "churn_final.joblib")

subs = pd.DataFrame([
    {"tenure_months": 3, "monthly_recharge_inr": 199, "data_gb_used": 10, "complaints_last_90d": 5, "plan_type": "Prepaid_Basic"},
    {"tenure_months": 24, "monthly_recharge_inr": 499, "data_gb_used": 28, "complaints_last_90d": 1, "plan_type": "Prepaid_Plus"},
    {"tenure_months": 48, "monthly_recharge_inr": 799, "data_gb_used": 45, "complaints_last_90d": 0, "plan_type": "Postpaid"}
])
subs_enc = pd.get_dummies(subs, columns=["plan_type"]).reindex(columns=X.columns, fill_value=0)
preds = best_model.predict(subs_enc)
for i, p in enumerate(preds, 1):
    print(f"Subscriber {i} churn prediction: {int(p)}")
