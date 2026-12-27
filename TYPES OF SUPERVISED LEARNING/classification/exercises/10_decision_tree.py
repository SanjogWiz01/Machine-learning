"""Exercise 10: train a decision tree and inspect its feature importances."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

dataset = load_iris()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# max_depth limits how specific the tree's rules can become.
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)

print("Test accuracy:", round(tree.score(X_test, y_test), 3))
print("\nFeature importances:")
for name, importance in sorted(
    zip(dataset.feature_names, tree.feature_importances_),
    key=lambda pair: pair[1],
    reverse=True,
):
    print(f"  {name}: {importance:.3f}")

print("\nDecision rules:")
print(export_text(tree, feature_names=list(dataset.feature_names)))
