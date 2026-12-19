"""
Train GaussianNB and MultinomialNB on the unscaled digits pixels, and save 'digit_model_compare.csv' with train accuracy, test accuracy and fit-plus-predict time (time.perf_counter) for those two and for your best KNN. Constraint: MultinomialNB cannot take negative values, so do not feed it the scaled data.
"""

import time
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


digits = load_digits()
X_train_full, X_test, y_train_full, y_test = train_test_split(
    digits.data, digits.target, test_size=0.25, stratify=digits.target, random_state=42
)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
)
val_scaler = StandardScaler()
X_tr_s = val_scaler.fit_transform(X_tr)
X_val_s = val_scaler.transform(X_val)

best_acc = -1
best_pair = None
for metric in ["euclidean", "manhattan"]:
    for k in range(1, 21):
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric).fit(X_tr_s, y_tr)
        acc = accuracy_score(y_val, knn.predict(X_val_s))
        if acc > best_acc:
            best_acc = acc
            best_pair = (k, metric)

full_scaler = StandardScaler()
X_train_s = full_scaler.fit_transform(X_train_full)
X_test_s = full_scaler.transform(X_test)

entries = [
    ("GaussianNB", GaussianNB(), X_train_full, X_test),
    ("MultinomialNB", MultinomialNB(), X_train_full, X_test),
    (f"Best KNN (k={best_pair[0]}, {best_pair[1]})", KNeighborsClassifier(n_neighbors=best_pair[0], metric=best_pair[1]), X_train_s, X_test_s)
]

rows = []
for name, model, Xtr, Xte in entries:
    start = time.perf_counter()
    model.fit(Xtr, y_train_full)
    train_pred = model.predict(Xtr)
    test_pred = model.predict(Xte)
    elapsed = time.perf_counter() - start
    rows.append({
        "model": name,
        "train_accuracy": accuracy_score(y_train_full, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "fit_predict_time_sec": elapsed
    })

result = pd.DataFrame(rows)
result.to_csv("digit_model_compare.csv", index=False)
print(result)
