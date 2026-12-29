"""Exercise 28: compare one-vs-rest and multinomial multiclass logistic regression."""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_wine()
X, y = dataset.data, dataset.target
print("Classes:", dataset.target_names, "counts:", np.bincount(y))

models = {
    "multinomial": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
    ]),
    "one-vs-rest": Pipeline([
        ("scale", StandardScaler()),
        (
            "clf",
            OneVsRestClassifier(
                LogisticRegression(max_iter=2_000, random_state=42)
            ),
        ),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(
        f"{name:>12} 5-fold CV accuracy: "
        f"{scores.mean():.3f} +/- {scores.std():.3f}"
    )

# Fit on one split to inspect probability outputs for a few test samples.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
for model in models.values():
    model.fit(X_train, y_train)

print("\nFirst 3 true test labels:", dataset.target_names[y_test[:3]])
for name, model in models.items():
    proba = model.predict_proba(X_test[:3])
    print(f"\n{name} probabilities (columns = {list(dataset.target_names)}):")
    print(proba.round(3))
    print("Row sums:", proba.sum(axis=1).round(4))
