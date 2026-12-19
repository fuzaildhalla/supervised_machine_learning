"""
Organise the ML workflow as functions `load_data`, `preprocess`, `train`, `evaluate` and `save_model` in 'fest_pipeline.py', 
saving the best model to 'fest_model.json'. Then write 'predict_attendance.py', 
which loads that file and prints predictions for 3 students: (2 km, 3 days), (7 km, 10 days) and (12 km, 25 days).
"""

import json
import numpy as np
import pandas as pd
from q1_threshold_model import ThresholdModel 


def load_data(filepath="fest_registrations.csv"):
    return pd.read_csv(filepath)


def preprocess(df):
    train_df = df.iloc[:210]
    test_df = df.iloc[210:]
    return train_df, test_df


def train(train_df):
    y_train = train_df["attended"].to_numpy()
    models = {}
    for col in ["hostel_distance_km", "reg_days_before"]:
        model = ThresholdModel()
        model.fit(train_df[col], y_train)
        models[col] = model
    return models


def evaluate(models, test_df):
    y_test = test_df["attended"].to_numpy()
    best_feature = None
    best_model = None
    best_acc = -1

    for col, model in models.items():
        preds = model.predict(test_df[col])
        acc = float(np.mean(preds == y_test))
        print(f"{col} accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_feature = col
            best_model = model

    return best_feature, best_model, best_acc


def save_model(feature, model, filepath="fest_model.json"):
    data = {
        "feature": feature,
        "threshold": model.threshold,
        "direction": model.direction
    }
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    df = load_data()
    train_df, test_df = preprocess(df)
    models = train(train_df)
    best_feature, best_model, best_acc = evaluate(models, test_df)
    save_model(best_feature, best_model)
    print(f"Saved best model: {best_feature} (accuracy: {best_acc:.4f})")
