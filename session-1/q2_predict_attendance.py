"""
Organise the ML workflow as functions `load_data`, `preprocess`, `train`, `evaluate` and `save_model` in 'fest_pipeline.py', saving the best model to 'fest_model.json'. Then write 'predict_attendance.py', which loads that file and prints predictions for 3 students: (2 km, 3 days), (7 km, 10 days) and (12 km, 25 days).
"""

import json


with open("fest_model.json", "r") as f:
    model_data = json.load(f)

feature = model_data["feature"]
threshold = model_data["threshold"]
direction = model_data["direction"]

students = [
    {"hostel_distance_km": 2, "reg_days_before": 3},
    {"hostel_distance_km": 7, "reg_days_before": 10},
    {"hostel_distance_km": 12, "reg_days_before": 25},
]

for student in students:
    value = student[feature]
    if direction == "<=":
        prediction = 1 if value <= threshold else 0
    else:
        prediction = 1 if value >= threshold else 0
    print(f"({student['hostel_distance_km']} km, {student['reg_days_before']} days) -> attended: {prediction}")
