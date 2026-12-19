"""
Save 'fraud_eval_summary.csv' with one row for each of the dummy baseline, logistic regression and random forest, and the columns accuracy, recall, roc_auc, pr_auc and log_loss. Add a column named best_for that names the metric on which each model ranks first.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, average_precision_score, log_loss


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
        "pr_auc": average_precision_score(y_test, probs),
        "log_loss": log_loss(y_test, probs)
    })

summary = pd.DataFrame(rows)
winners = {name: [] for name in summary["model"]}

for col in ["accuracy", "recall", "roc_auc", "pr_auc"]:
    best_val = summary[col].max()
    for _, row in summary[summary[col] == best_val].iterrows():
        winners[row["model"]].append(col)

best_ll = summary["log_loss"].min()
for _, row in summary[summary["log_loss"] == best_ll].iterrows():
    winners[row["model"]].append("log_loss")

summary["best_for"] = [", ".join(winners[m]) if winners[m] else "none" for m in summary["model"]]
summary.to_csv("fraud_eval_summary.csv", index=False)
print(summary)
