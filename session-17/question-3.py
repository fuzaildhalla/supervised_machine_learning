"""
Build a baseline with DummyClassifier(strategy='prior'), which always predicts the majority class. Print its accuracy, recall, ROC-AUC and log_loss next to the two models. Constraint: use predict_proba outputs, not hard labels, for the ROC-AUC and log loss.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, log_loss


df = pd.read_csv("upi_fraud.csv")
feature_cols = ["amount_inr", "hour", "is_new_payee", "device_changed", "txns_last_hour", "city_mismatch"]
X = df[feature_cols]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = [
    ("DummyClassifier", DummyClassifier(strategy="prior").fit(X_train, y_train), X_test),
    ("LogisticRegression", LogisticRegression(max_iter=1000).fit(X_train_s, y_train), X_test_s),
    ("RandomForest", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(X_train, y_train), X_test)
]

rows = []
for name, model, Xte in models:
    preds = model.predict(Xte)
    probs = model.predict_proba(Xte)[:, 1]
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, preds),
        "recall": recall_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probs),
        "log_loss": log_loss(y_test, probs)
    })

print(pd.DataFrame(rows).to_string(index=False))
