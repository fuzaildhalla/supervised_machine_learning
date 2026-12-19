"""
Train a tree with max_depth=3 on the same split, draw it with plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True) at figsize=(16, 8), and save it as 'penguin_tree.png'. Also print its decision rules as text with export_text, and its test accuracy.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score


df = sns.load_dataset("penguins").dropna()
X = pd.get_dummies(df.drop(columns=["species"]), columns=["island", "sex"])
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

plt.figure(figsize=(16, 8))
plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True)
plt.tight_layout()
plt.savefig("penguin_tree.png")
plt.close()

print(export_text(model, feature_names=list(X.columns)))
print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
