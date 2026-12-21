# K-Nearest Neighbors (KNN) Cheatsheet

## How KNN classifies

1. Keep labelled training examples in feature space.
2. For a new row, measure its distance to each training row.
3. Find the `k` closest rows.
4. Predict the most common label among those neighbors (majority vote).

For two numeric features, Euclidean distance is:

```text
distance = sqrt((x1 - x2)^2 + (y1 - y2)^2)
```

## Minimal example

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Scaling is important because the model compares distances.
knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)
knn.fit(X_train, y_train)
labels = knn.predict(X_new)  # X_new has same columns/order as X_train.
```

## Choosing `k`

- Small `k`: flexible boundary, sensitive to noise, can overfit.
- Large `k`: smoother boundary, can miss local patterns, can underfit.
- Try sensible values using validation data or cross-validation.
- Keep the test set for the final evaluation after choosing settings.
- Odd `k` can reduce ties in binary classification, but does not solve every tie.

## Important settings

| Setting | Meaning |
| --- | --- |
| `n_neighbors` | Number of neighbors to vote |
| `weights="uniform"` | Every neighbor has equal vote weight |
| `weights="distance"` | Closer neighbors have greater vote weight |
| `metric` | Distance definition; Euclidean is a common default |

## Practical checks

- Standardize or otherwise scale numeric features using a training-only pipeline.
- Encode categorical features appropriately; a raw category code may imply a false distance/order.
- Remove irrelevant features: every feature can affect distance.
- Make sure `k` does not exceed the number of training rows.
- KNN can be slow or memory-heavy for very large training sets.
- KNN does not learn a compact formula; it compares new examples with stored data.
- `predict_proba` reports neighbor-vote proportions (or weighted proportions), not necessarily calibrated real-world probabilities.
