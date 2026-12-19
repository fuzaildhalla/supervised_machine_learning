"""
Prune the tree with max_depth=4 and min_samples_leaf=5, then print leaf count and test accuracy before and after pruning. Draw a bar chart of the pruned tree's feature_importances_ in 'tree_importance.png', and save the model as 'penguin_tree.joblib'.
"""

import joblib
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

full_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
pruned_tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42).fit(X_train, y_train)

print(f"Before pruning -> leaves: {full_tree.get_n_leaves()}, test_acc: {accuracy_score(y_test, full_tree.predict(X_test)):.4f}")
print(f"After pruning  -> leaves: {pruned_tree.get_n_leaves()}, test_acc: {accuracy_score(y_test, pruned_tree.predict(X_test)):.4f}")

imp = pd.Series(pruned_tree.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(9, 5))
plt.bar(imp.index, imp.values)
plt.xticks(rotation=30, ha="right")
plt.title("Pruned Decision Tree Feature Importances")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("tree_importance.png")
plt.close()

joblib.dump(pruned_tree, "penguin_tree.joblib")
