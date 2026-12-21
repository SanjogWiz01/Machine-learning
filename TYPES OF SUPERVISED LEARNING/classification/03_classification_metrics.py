"""Understand common classification metrics with a small binary example."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Load numeric measurements and their two diagnosis classes.
dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

# Separate final test data before training or tuning the model.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=10, stratify=y
)

# Scaling is inside the pipeline so each training fold learns its own scaler.
model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2_000, random_state=10)
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Accuracy is the fraction of all predictions that are correct.
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))

# For class 0, precision asks: of the rows predicted as class 0, how many
# really were class 0? Recall asks: of the true class 0 rows, how many did we
# find? The positive label choice should match the real problem's priority.
positive_class = 0
print("Precision for class 0:", round(
    precision_score(y_test, y_pred, pos_label=positive_class), 3
))
print("Recall for class 0:", round(
    recall_score(y_test, y_pred, pos_label=positive_class), 3
))
print("F1 for class 0:", round(
    f1_score(y_test, y_pred, pos_label=positive_class), 3
))

# The matrix layout is [[true 0 predicted 0, true 0 predicted 1],
#                       [true 1 predicted 0, true 1 predicted 1]].
print("\nConfusion matrix (true rows, predicted columns):")
print(confusion_matrix(y_test, y_pred))
print("\nPer-class report:")
print(classification_report(y_test, y_pred, target_names=dataset.target_names))

# Cross-validation estimates performance across several training/validation
# folds. It is often more stable than relying on one validation split.
fold_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
print("5-fold macro-F1 scores:", fold_scores.round(3))
print("Mean macro-F1:", round(fold_scores.mean(), 3))

# Accuracy can hide poor results when classes are imbalanced. Look at per-class
# precision/recall, the confusion matrix, and the cost of each type of error.
