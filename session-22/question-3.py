"""
Train LogisticRegression(max_iter=1000) and RandomForestClassifier(n_estimators=200, random_state=42) on the prepared arrays. Plot both ROC curves with ROC-AUC in the legend as 'nbfc_roc.png', and save the five most important forest features, with their names and importances, as 'top_risk_factors.csv'.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score


data = np.load("nbfc_train_test.npz")
X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

raw_df = pd.read_csv("nbfc_loans_raw.csv")
num_cols = ["age", "monthly_income_inr", "loan_amount_inr", "tenure_months", "city_tier", "existing_emis", "credit_score"]
cat_names = [f"employment_type_{c}" for c in sorted(raw_df["employment_type"].unique())]
feature_names = num_cols + cat_names

lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)

plt.figure(figsize=(8, 5))
for name, model in [("LogisticRegression", lr), ("RandomForest", rf)]:
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.4f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
plt.title("ROC Curves - NBFC Loan Default")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("nbfc_roc.png")
plt.close()

top5 = pd.DataFrame({
    "feature": feature_names,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False).head(5)
top5.to_csv("top_risk_factors.csv", index=False)
print(top5)
