"""
Train SVC with kernel 'linear', 'rbf' and 'poly' (degree=3) on the scaled data from the same split. Save 'kernel_compare.csv' with train accuracy, test accuracy, number of support vectors (n_support_) and training time for each kernel.
"""

import time
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

rows = []
for kernel in ["linear", "rbf", "poly"]:
    svc = SVC(kernel=kernel, degree=3) if kernel == "poly" else SVC(kernel=kernel)
    start = time.perf_counter()
    svc.fit(X_train_s, y_train)
    elapsed = time.perf_counter() - start
    rows.append({
        "kernel": kernel,
        "train_accuracy": accuracy_score(y_train, svc.predict(X_train_s)),
        "test_accuracy": accuracy_score(y_test, svc.predict(X_test_s)),
        "n_support_": str(svc.n_support_.tolist()),
        "total_support_vectors": int(svc.n_support_.sum()),
        "train_time_sec": elapsed
    })

result = pd.DataFrame(rows)
result.to_csv("kernel_compare.csv", index=False)
print(result)
