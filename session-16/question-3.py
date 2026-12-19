"""
Write a function manual_metrics(tn, fp, fn, tp) that returns accuracy, precision, recall and F1 using only Python arithmetic, and apply it to both models' confusion_matrix(...).ravel() values. Constraint: do not call any scoring function from sklearn.metrics in this task, apart from confusion_matrix.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix


def manual_metrics(tn, fp, fn, tp):
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


if __name__ == "__main__":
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

    for name, preds in [("LogisticRegression", lr.predict(X_test_s)), ("RandomForest", rf.predict(X_test))]:
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        acc, prec, rec, f1 = manual_metrics(tn, fp, fn, tp)
        print(f"{name}: TN={tn}, FP={fp}, FN={fn}, TP={tp} | acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1:.4f}")
