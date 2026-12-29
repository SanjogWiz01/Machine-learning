"""Exercise 22: handle missing numeric values without leaking test data."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data.copy(), dataset.target

# Randomly hide 5% of feature values to simulate missing sensor readings.
rng = np.random.default_rng(42)
X[rng.random(X.shape) < 0.05] = np.nan

keep_rows = ~np.isnan(X).any(axis=1)
print(f"Rows with at least one missing value: {len(y) - keep_rows.sum()} of {len(y)}")


def make_model():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
    ])


# Fitting the imputer inside cross-validation learns medians from training
# folds only, never from validation rows.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_imputed = cross_val_score(make_model(), X, y, cv=cv, scoring="accuracy")

# For comparison, drop incomplete rows (then imputation has nothing to fill).
X_complete, y_complete = X[keep_rows], y[keep_rows]
scores_dropped = cross_val_score(
    make_model(), X_complete, y_complete, cv=cv, scoring="accuracy"
)

print(
    f"Impute medians inside CV (all {len(y)} rows): "
    f"{scores_imputed.mean():.3f} +/- {scores_imputed.std():.3f}"
)
print(
    f"Drop incomplete rows ({keep_rows.sum()} rows kept): "
    f"{scores_dropped.mean():.3f} +/- {scores_dropped.std():.3f}"
)
