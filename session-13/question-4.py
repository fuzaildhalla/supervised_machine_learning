"""
Refit the best combination and draw a bar chart of its feature_importances_ in 'tiffin_importance.png'. Save the model as 'tiffin_late_rf.joblib' and predict the late probability for 3 orders you invent. Constraint: choose the best combination by OOB score, not test accuracy.
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("tiffin_orders.csv")
X = pd.get_dummies(df.drop(columns=["late"]), columns=["area"])
y = df["late"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

best_oob = -1
best_params = None
for n_est in [10, 50, 100, 200]:
    for depth in [3, 5, 8, None]:
        rf = RandomForestClassifier(
            n_estimators=n_est, max_depth=depth, oob_score=True, random_state=42
        )
        rf.fit(X_train, y_train)
        if rf.oob_score_ > best_oob:
            best_oob = rf.oob_score_
            best_params = (n_est, depth)

best_rf = RandomForestClassifier(
    n_estimators=best_params[0], max_depth=best_params[1], oob_score=True, random_state=42
)
best_rf.fit(X_train, y_train)
print(f"Best by OOB: n_estimators={best_params[0]}, max_depth={best_params[1]}, oob_score={best_oob:.4f}")

imp = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(9, 5))
plt.bar(imp.index, imp.values)
plt.xticks(rotation=30, ha="right")
plt.title("Random Forest Feature Importances (Tiffin Late Prediction)")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("tiffin_importance.png")
plt.close()

joblib.dump(best_rf, "tiffin_late_rf.joblib")

new_orders = pd.DataFrame([
    {"distance_km": 1.5, "hour": 12, "rain": 0, "kitchen_queue": 2, "area": "Navrangpura"},
    {"distance_km": 6.5, "hour": 19, "rain": 0, "kitchen_queue": 8, "area": "Satellite"},
    {"distance_km": 11.0, "hour": 20, "rain": 1, "kitchen_queue": 14, "area": "Bopal"}
])
new_orders_enc = pd.get_dummies(new_orders, columns=["area"]).reindex(columns=X.columns, fill_value=0)
probs = best_rf.predict_proba(new_orders_enc)[:, 1]
for i, p in enumerate(probs, 1):
    print(f"Order {i} late probability: {p:.4f}")
