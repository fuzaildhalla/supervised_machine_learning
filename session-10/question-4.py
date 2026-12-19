"""
Add a result_band column (Fail, Pass, or Distinction when passed is 1 and previous_mock_score is 75 or more), and train a multi-class LogisticRegression on the three features with the same split settings. Print its test accuracy, classes_, and the predict_proba rows for 3 students you invent, then save the model as 'band_model.joblib'.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("coaching_results.csv")
df["result_band"] = np.where(
    df["passed"] == 0,
    "Fail",
    np.where(df["previous_mock_score"] >= 75, "Distinction", "Pass")
)

features = ["study_hours", "attendance_pct", "previous_mock_score"]
X = df[features]
y = df["result_band"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Test accuracy: {acc:.4f}")
print("classes_:", model.classes_)

new_students = pd.DataFrame([
    {"study_hours": 5, "attendance_pct": 55, "previous_mock_score": 40},
    {"study_hours": 15, "attendance_pct": 80, "previous_mock_score": 65},
    {"study_hours": 25, "attendance_pct": 95, "previous_mock_score": 88}
])
print("predict_proba for 3 students:")
print(model.predict_proba(new_students))

joblib.dump(model, "band_model.joblib")
