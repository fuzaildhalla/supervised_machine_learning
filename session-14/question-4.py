"""
Split 20% of the training rows off as validation. Loop C over 0.1, 1 and 10 and gamma over 'scale', 0.01 and 0.1 for the 'rbf' kernel, and save the validation accuracy of all 9 pairs in 'svm_grid.csv'. Refit the best pair on the full training set, and report test accuracy once. Constraint: do not use GridSearchCV.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


data = load_breast_cancer()
X_train_full, X_test, y_train_full, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

rows = []
best_acc = -1
best_pair = None
for c_val in [0.1, 1, 10]:
    for gamma in ["scale", 0.01, 0.1]:
        svc = SVC(kernel="rbf", C=c_val, gamma=gamma)
        svc.fit(X_train_s, y_train)
        acc = accuracy_score(y_val, svc.predict(X_val_s))
        rows.append({
            "C": c_val,
            "gamma": str(gamma),
            "val_accuracy": acc
        })
        if acc > best_acc:
            best_acc = acc
            best_pair = (c_val, gamma)

grid_df = pd.DataFrame(rows)
grid_df.to_csv("svm_grid.csv", index=False)
print(grid_df)

full_scaler = StandardScaler()
X_train_full_s = full_scaler.fit_transform(X_train_full)
X_test_s = full_scaler.transform(X_test)

best_svc = SVC(kernel="rbf", C=best_pair[0], gamma=best_pair[1])
best_svc.fit(X_train_full_s, y_train_full)
test_acc = accuracy_score(y_test, best_svc.predict(X_test_s))
print(f"Best pair: C={best_pair[0]}, gamma={best_pair[1]}, val_acc={best_acc:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
