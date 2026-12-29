"""Exercise 23: trace training and validation scores across C values."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
])

# C is inverse regularization strength: small C = strong regularization.
C_values = np.logspace(-3, 2, 6)
train_scores, val_scores = validation_curve(
    pipeline,
    X,
    y,
    param_name="clf__C",
    param_range=C_values,
    cv=5,
    scoring="accuracy",
)

print("   C value | train mean | CV mean | gap (train - CV)")
print("-" * 48)
for C, tr, va in zip(C_values, train_scores, val_scores):
    tr_mean, va_mean = tr.mean(), va.mean()
    print(f"{C:9.3f} |    {tr_mean:.3f}   |  {va_mean:.3f}  |  {tr_mean - va_mean:+.3f}")

best_C = C_values[val_scores.mean(axis=1).argmax()]
print(f"\nBest CV mean comes from C = {best_C:g} (from the tested grid).")
