"""
Hold out 20% of the training rows as a validation set. For k from 1 to 20 and for the 'euclidean' and 'manhattan' metrics, record validation accuracy and plot both curves in 'k_vs_accuracy.png'. Pick the best pair and report its test accuracy once.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


digits = load_digits()
X_train_full, X_test, y_train_full, y_test = train_test_split(
    digits.data, digits.target, test_size=0.25, stratify=digits.target, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

k_values = list(range(1, 21))
results = {}
best_acc = -1
best_pair = None

for metric in ["euclidean", "manhattan"]:
    accs = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
        knn.fit(X_train_s, y_train)
        acc = accuracy_score(y_val, knn.predict(X_val_s))
        accs.append(acc)
        if acc > best_acc:
            best_acc = acc
            best_pair = (k, metric)
    results[metric] = accs

plt.figure(figsize=(8, 5))
for metric, accs in results.items():
    plt.plot(k_values, accs, marker="o", label=metric)
plt.xticks(k_values)
plt.title("Validation Accuracy vs k (Euclidean vs Manhattan)")
plt.xlabel("k")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("k_vs_accuracy.png")
plt.close()

full_scaler = StandardScaler()
X_train_full_s = full_scaler.fit_transform(X_train_full)
X_test_s = full_scaler.transform(X_test)

best_knn = KNeighborsClassifier(n_neighbors=best_pair[0], metric=best_pair[1])
best_knn.fit(X_train_full_s, y_train_full)
test_acc = accuracy_score(y_test, best_knn.predict(X_test_s))
print(f"Best pair: k={best_pair[0]}, metric={best_pair[1]}, val_acc={best_acc:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
