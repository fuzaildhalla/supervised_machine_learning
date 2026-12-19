"""
Compare criterion='gini' and criterion='entropy' for max_depth from 1 to 6 on the same split. Save the test accuracy of all 12 trees in 'gini_vs_entropy.csv' and plot both criteria as two lines against depth in 'gini_vs_entropy.png'.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


df = sns.load_dataset("penguins").dropna()
X = pd.get_dummies(df.drop(columns=["species"]), columns=["island", "sex"])
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

rows = []
for criterion in ["gini", "entropy"]:
    for depth in range(1, 7):
        model = DecisionTreeClassifier(criterion=criterion, max_depth=depth, random_state=42)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        rows.append({
            "criterion": criterion,
            "max_depth": depth,
            "test_accuracy": acc
        })

result = pd.DataFrame(rows)
result.to_csv("gini_vs_entropy.csv", index=False)
print(result)

plt.figure(figsize=(8, 5))
for criterion in ["gini", "entropy"]:
    sub = result[result["criterion"] == criterion]
    plt.plot(sub["max_depth"], sub["test_accuracy"], marker="o", label=criterion)
plt.xticks(range(1, 7))
plt.title("Gini vs Entropy Test Accuracy by Max Depth")
plt.xlabel("Max Depth")
plt.ylabel("Test Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("gini_vs_entropy.png")
plt.close()
