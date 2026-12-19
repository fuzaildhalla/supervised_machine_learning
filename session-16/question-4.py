"""
Check manual_metrics against accuracy_score, precision_score, recall_score and f1_score for both models with np.isclose. Save a two-row table 'fraud_metrics.csv' with model, tn, fp, fn, tp, accuracy, precision, recall and f1. Run Restart & Run All before submitting.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def manual_metrics(tn, fp, fn, tp):
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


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

lr = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(X_train, y_train)

rows = []
for name, preds in [("LogisticRegression", lr.predict(X_test_s)), ("RandomForest", rf.predict(X_test))]:
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    m_acc, m_prec, m_rec, m_f1 = manual_metrics(tn, fp, fn, tp)
    s_acc = accuracy_score(y_test, preds)
    s_prec = precision_score(y_test, preds, zero_division=0)
    s_rec = recall_score(y_test, preds, zero_division=0)
    s_f1 = f1_score(y_test, preds, zero_division=0)
    print(
        f"{name} matches -> acc:{np.isclose(m_acc, s_acc)}, "
        f"prec:{np.isclose(m_prec, s_prec)}, rec:{np.isclose(m_rec, s_rec)}, f1:{np.isclose(m_f1, s_f1)}"
    )
    rows.append({
        "model": name,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": m_acc,
        "precision": m_prec,
        "recall": m_rec,
        "f1": m_f1
    })

result = pd.DataFrame(rows)
result.to_csv("fraud_metrics.csv", index=False)
print(result)
