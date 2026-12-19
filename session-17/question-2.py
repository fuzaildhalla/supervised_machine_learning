"""
Plot both models' precision-recall curves from precision_recall_curve, put average_precision_score in each legend entry, and draw a horizontal line at the fraud rate of the test set as the no-skill baseline. Save the figure as 'fraud_pr.png'.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score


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

lr_probs = lr.predict_proba(X_test_s)[:, 1]
rf_probs = rf.predict_proba(X_test)[:, 1]
baseline = y_test.mean()

plt.figure(figsize=(8, 5))
for name, probs in [("LogisticRegression", lr_probs), ("RandomForest", rf_probs)]:
    prec, rec, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    plt.plot(rec, prec, linewidth=2, label=f"{name} (AP = {ap:.4f})")

plt.axhline(baseline, linestyle="--", color="gray", label=f"No-skill ({baseline:.4f})")
plt.title("Precision-Recall Curves - UPI Fraud Detection")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()
plt.savefig("fraud_pr.png")
plt.close()
