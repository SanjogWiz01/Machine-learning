# Model Evaluation and Selection Guide

A model is only as trustworthy as the way you evaluate it. Use this guide after the basics in `classification_cheatsheet.md` and alongside `exercises/`.

## 1. Pick the right metric before fitting

| Goal / situation | Metric to start with | Watch out for |
| --- | --- | --- |
| Balanced classes, all errors cost the same | Accuracy | Hides poor performance on rare classes |
| Rare positive class, false alarms are costly | Precision | High precision can hide many missed positives |
| Rare positive class, missed cases are costly | Recall | High recall can come from predicting positive almost everywhere |
| Need a balance of precision and recall | F1 (or F-beta for a custom balance) | Ignores true negatives and probability quality |
| Comparing ranking across thresholds | ROC AUC | Can look optimistic on very imbalanced data |
| Very imbalanced data | Precision-recall AUC, balanced accuracy | Choose `pos_label` deliberately and verify it |
| Care about reliable probabilities | Log loss, Brier score, calibration curve | Accuracy alone says nothing about calibration |

Always check class counts first and compare against a `DummyClassifier` baseline.

## 2. Keep a held-out test set untouched

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

- Use `X_train` and `y_train` for cross-validation and hyperparameter search.
- Touch `X_test` and `y_test` **once**, at the end, to estimate real-world performance.
- Never pick hyperparameters because they improved the test score — that turns the test set into training data.

## 3. Put all learning steps inside a pipeline

Any step that learns from data (scaling, imputation, feature selection, PCA, encoding) must be fitted only on the training fold. `Pipeline` re-fits those steps inside each cross-validation split automatically.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("select", SelectKBest(f_classif, k=10)),
    ("clf", LogisticRegression(max_iter=1_000)),
])
```

Address a step's hyperparameter with double underscores, such as `clf__C=0.5` or `select__k=20`.

## 4. Use stratified cross-validation

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` keeps class proportions similar in every fold.
- Report the mean **and** standard deviation of fold scores, not just one number.
- Use `RepeatedStratifiedKFold` when the dataset is small and fold luck matters.

## 5. Tune only a few hyperparameters that matter

- **Logistic regression:** `C` (inverse regularization strength; smaller means stronger regularization) and `class_weight`.
- **SVM:** `C` and `gamma` (for `kernel="rbf"`).
- **Trees / forests / boosting:** `max_depth`, `min_samples_leaf`, `n_estimators`, and `learning_rate`.
- Start with `GridSearchCV` over a small coarse grid, then narrow it. Use `RandomizedSearchCV` when the search space is large.

## 6. Thresholds and ensembles

- `predict()` usually uses a 0.5 probability cutoff for class 1, which is arbitrary for imbalanced problems. Compare thresholds with `predict_proba` (or `decision_function`) and `precision_recall_curve`.
- Soft voting averages class probabilities and usually beats hard voting when base models output well-calibrated probabilities.
- Stacking learns how to combine base models with a meta-model trained on out-of-fold predictions.

## Final checklist

1. Checked `X.shape`, missing values, and class balance.
2. Held out a stratified test set before any tuning.
3. Used `DummyClassifier` as a baseline.
4. Put preprocessing and feature selection inside a `Pipeline`.
5. Reported a metric that matches the real cost of errors.
6. Scored the test set once and saved the whole pipeline for inference.
