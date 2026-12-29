"""Exercise 33: compare extremely randomized trees with random forests."""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

dataset = load_wine()
X, y = dataset.data, dataset.target

# ExtraTrees draws random thresholds per feature instead of searching the best.
models = {
    "RandomForest (best split)": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),
    "ExtraTrees (random split)": ExtraTreesClassifier(
        n_estimators=200, random_state=42
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    # Fit on all rows afterwards only to inspect descriptive importances.
    model.fit(X, y)
    top3 = np.argsort(model.feature_importances_)[::-1][:3]
    top_names = [dataset.feature_names[i] for i in top3]
    print(
        f"{name}: CV accuracy = "
        f"{scores.mean():.3f} +/- {scores.std():.3f}"
    )
    print(f"   top 3 feature importances: {top_names}")

print("\nExtraTrees adds extra randomness at each split, which can reduce variance")
print("further when many features or thresholds are noisy.")
