"""
Train GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42) and use staged_predict to compute train and test accuracy after each tree. Plot both curves in 'gb_staged_accuracy.png' and mark the tree count where test accuracy peaks with a vertical line.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("titanic_ready.csv")
X = df.drop(columns=["survived"])
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)
gb.fit(X_train, y_train)

train_accs = [accuracy_score(y_train, pred) for pred in gb.staged_predict(X_train)]
test_accs = [accuracy_score(y_test, pred) for pred in gb.staged_predict(X_test)]
trees = np.arange(1, 201)

best_tree = int(np.argmax(test_accs)) + 1
print(f"Peak test accuracy: {max(test_accs):.4f} at tree count {best_tree}")

plt.figure(figsize=(9, 5))
plt.plot(trees, train_accs, label="Train Accuracy")
plt.plot(trees, test_accs, label="Test Accuracy")
plt.axvline(best_tree, color="red", linestyle="--", label=f"Peak (n={best_tree})")
plt.title("Gradient Boosting Staged Accuracy")
plt.xlabel("Number of Trees")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("gb_staged_accuracy.png")
plt.close()
