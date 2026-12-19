"""
Build a class `ThresholdModel` with `fit(X, y)` and `predict(X)` that learns, from data, the best cut-off for one column by trying 100 `np.linspace` thresholds in both directions. Train on the first 210 rows, test on the last 90, and report both columns' accuracy next to the rule's accuracy on the same 90. Constraint: no scikit-learn.
"""

import numpy as np
import pandas as pd
from q4_predict_rule import predict_rule


class ThresholdModel:
    def __init__(self):
        self.threshold = None
        self.direction = None

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        thresholds = np.linspace(X.min(), X.max(), 100)
        best_acc = -1

        for t in thresholds:
            for direction in ["<=", ">="]:
                if direction == "<=":
                    preds = (X <= t).astype(int)
                else:
                    preds = (X >= t).astype(int)

                acc = np.mean(preds == y)
                if acc > best_acc:
                    best_acc = acc
                    self.threshold = float(t)
                    self.direction = direction

    def predict(self, X):
        X = np.array(X)
        if self.direction == "<=":
            return (X <= self.threshold).astype(int)
        else:
            return (X >= self.threshold).astype(int)


if __name__ == "__main__":
    df = pd.read_csv("fest_registrations.csv")
    train_df = df.iloc[:210]
    test_df = df.iloc[210:]

    y_train = train_df["attended"].to_numpy()
    y_test = test_df["attended"].to_numpy()

    for col in ["hostel_distance_km", "reg_days_before"]:
        model = ThresholdModel()
        model.fit(train_df[col], y_train)
        preds = model.predict(test_df[col])
        acc = np.mean(preds == y_test)
        print(f"{col} accuracy: {acc:.4f} (threshold {model.direction} {model.threshold:.2f})")

    rule_preds = np.array([predict_rule(row) for _, row in test_df.iterrows()])
    rule_acc = np.mean(rule_preds == y_test)
    print(f"Rule accuracy (last 90): {rule_acc:.4f}")
