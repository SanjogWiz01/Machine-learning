"""Exercise 27: estimate feature importance by shuffling test features."""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

dataset = load_wine()
X, y = dataset.data, dataset.target
feature_names = dataset.feature_names
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Shuffle one feature at a time on held-out rows and measure score drop.
result = permutation_importance(
    model, X_test, y_test, n_repeats=10, random_state=42, scoring="accuracy"
)

order = np.argsort(result.importances_mean)[::-1]
print(f"Baseline test accuracy (unshuffled): {model.score(X_test, y_test):.3f}\n")
print("Top 5 features by permutation importance on the test set:")
for idx in order[:5]:
    mean_drop = result.importances_mean[idx]
    spread = result.importances_std[idx]
    print(
        f"  {feature_names[idx]:25s} accuracy drop: "
        f"{mean_drop:.3f} +/- {spread:.3f}"
    )

print("\nBuilt-in impurity importance top 3 (computed during training):")
tree_order = np.argsort(model.feature_importances_)[::-1]
for idx in tree_order[:3]:
    print(
        f"  {feature_names[idx]:25s} importance: "
        f"{model.feature_importances_[idx]:.3f}"
    )
