"""Exercise 24: read a precision-recall curve on imbalanced data."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Only 8% of examples belong to the positive class (label 1).
X, y = make_classification(
    n_samples=2_000,
    n_features=20,
    n_informative=5,
    n_redundant=2,
    weights=[0.92, 0.08],
    flip_y=0.03,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42)
)
model.fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_test, scores)
ap = average_precision_score(y_test, scores)
no_skill = y_test.mean()

print(f"Positive-class share in test set (no-skill baseline): {no_skill:.3f}")
print(f"Average precision (summary of PR curve area): {ap:.3f}")
print(
    f"Curve lengths -> precision: {len(precision)}, "
    f"recall: {len(recall)}, thresholds: {len(thresholds)}"
)

print("\nSelected points along the curve:")
indices = np.linspace(0, len(thresholds) - 1, 5, dtype=int)
for i in indices:
    print(
        f"  threshold={thresholds[i]:.3f} -> "
        f"precision={precision[i]:.3f}, recall={recall[i]:.3f}"
    )
