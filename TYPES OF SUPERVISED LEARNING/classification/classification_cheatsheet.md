# Supervised Classification Cheatsheet

## Classification in one minute

- **Supervised learning:** learn from examples that already have answers.
- **Classification:** predict a category, such as spam/not spam or a species.
- **Feature (`X`):** an input measurement used for a prediction.
- **Label/target (`y`):** the category the model should predict.
- **Training data:** examples used to fit the model.
- **Test data:** held-back examples used for a final performance check.
- **Binary classification:** two possible classes. **Multiclass:** more than two.

## Basic scikit-learn pattern

```python
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# X must be a 2D table and y a 1D array of labels.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Put preprocessing and the classifier together to prevent data leakage.
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Test accuracy:", model.score(X_test, y_test))
```

`stratify=y` keeps class proportions similar in the split. A fixed `random_state` makes the split reproducible. Feature scaling matters especially for distance-based algorithms such as KNN.

## Common classification algorithms

| Algorithm | Basic idea | Often useful when |
| --- | --- | --- |
| Logistic regression | Learns class probabilities from a linear boundary | You want a strong, simple baseline |
| K-nearest neighbors | Votes among nearby labelled examples | Data is modest and distance is meaningful |
| Decision tree | Splits data with a sequence of feature rules | You want readable decision rules |
| Random forest | Combines many decision trees | You want a robust tree-based model |
| Support vector machine | Finds a boundary with a wide margin | Data is moderate and scaling is handled |
| Naive Bayes | Uses class probabilities with simplifying assumptions | Text and high-dimensional count features |

## Evaluation metrics

| Metric | Meaning | Watch for |
| --- | --- | --- |
| Accuracy | Correct predictions divided by all predictions | Can mislead when classes are imbalanced |
| Precision | Of predicted positives, fraction that are truly positive | High precision means fewer false positives |
| Recall | Of true positives, fraction found | High recall means fewer false negatives |
| F1 | Harmonic mean of precision and recall | Useful when balancing those two measures |
| Confusion matrix | Counts correct and incorrect predictions by class | Check which errors matter most |

For binary labels, the confusion matrix is typically displayed as true rows and predicted columns: `[[TN, FP], [FN, TP]]`. Check the library's class order before interpreting it.

## Safe workflow

1. Define the prediction target and understand what each row represents.
2. Separate features from labels; remove identifiers or information unavailable at prediction time.
3. Split into training and test data. Use stratification when class balance matters.
4. Fit preprocessing only on training data. A scikit-learn pipeline helps.
5. Train a baseline model, then use validation or cross-validation to compare choices.
6. Evaluate once on the held-back test set with metrics that match the problem.
7. Inspect errors and class balance; accuracy alone may hide a weak class.

## Frequent mistakes

- Passing one feature as a 1D array where scikit-learn expects a 2D `X` table.
- Including the target column inside `X` (target leakage).
- Scaling the full dataset before splitting (test information leaks into preprocessing).
- Tuning repeatedly against the test set, making it act like training data.
- Treating a class number such as `0` as a continuous numeric quantity.
- Reporting only accuracy for imbalanced data.
