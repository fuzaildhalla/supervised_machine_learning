"""
Split 75/25 with stratify=y and random_state=42. Train LogisticRegression(max_iter=1000) on scaled features and RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42). Save a figure 'upi_confusion.png' with both confusion matrices as heatmaps, with TN, FP, FN and TP written in the cells.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix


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

lr_cm = confusion_matrix(y_test, lr.predict(X_test_s))
rf_cm = confusion_matrix(y_test, rf.predict(X_test))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, title, cm in [(axes[0], "Logistic Regression", lr_cm), (axes[1], "Random Forest", rf_cm)]:
    im = ax.imshow(cm, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center", color=color, fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["Actual 0", "Actual 1"])
    ax.set_title(title)

plt.tight_layout()
plt.savefig("upi_confusion.png")
plt.close()
