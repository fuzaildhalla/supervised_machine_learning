"""
Write a hand-coded rule `predict_rule(row)` in the traditional-programming style: predict attended = 1 when hostel_distance_km is below 5. Compute its accuracy on all 300 rows using plain Python or NumPy, and print 5 students the rule gets wrong.
"""

import numpy as np
import pandas as pd


def predict_rule(row):
    if row["hostel_distance_km"] < 5:
        return 1
    else:
        return 0


if __name__ == "__main__":
    df = pd.read_csv("fest_registrations.csv")
    predictions = np.array([predict_rule(row) for _, row in df.iterrows()])
    actual = df["attended"].to_numpy()
    accuracy = np.mean(predictions == actual)
    print(f"Rule accuracy: {accuracy:.4f}")
    wrong = df[predictions != actual].copy()
    wrong["predicted"] = predictions[predictions != actual]
    print(wrong.head(5))
