# Machine Learning Notes from Our Chat

## 1. K-Nearest Neighbors (KNN) Classification

KNN is a supervised classification algorithm. It predicts a label using the labels of nearby training examples.

### Prepare features and target
```python
from sklearn.neighbors import KNeighborsClassifier

y = churn_df["churn"].values
X = churn_df[["account_length", "customer_service_calls"]].values

knn = KNeighborsClassifier(n_neighbors=6)
knn.fit(X, y)
```

- `X`: input features in a 2D array, shape `(n_samples, n_features)`.
- `y`: target labels, generally a 1D array.
- Use `n_neighbors=6`, not `knn=6`.
- Python distinguishes uppercase `X` from lowercase `x`.

### Predict new labels
```python
y_pred = knn.predict(X_new)
print("Predictions: {}".format(y_pred))
```
`X_new` should have the same feature columns, in the same order, as `X`.

## 2. Train/Test Split and Evaluation

```python
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X = churn_df.drop("churn", axis=1).values
y = churn_df["churn"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print(knn.score(X_test, y_test))
```

- `test_size=0.2`: reserve 20% for testing (example choice).
- `random_state=42`: make random splitting reproducible (example choice).
- `stratify=y`: aim to preserve class proportions in both sets.
- `fit(X_train, y_train)`: train on training data.
- `score(X_test, y_test)`: evaluate classification accuracy using held-out data.

**Practical note:** KNN uses distances, so feature scaling often matters. Real workflows should fit a scaler using training data only. Also, `drop('churn')` assumes all remaining columns can be used as numeric model inputs; categorical columns may need encoding.

## 3. Compare KNN Models for Different Neighbor Counts

The exercise specifically requests neighbors from 1 through 12 (inclusive).

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

neighbors = np.arange(1, 13)
train_accuracies = {}
test_accuracies = {}

for neighbor in neighbors:
    knn = KNeighborsClassifier(n_neighbors=neighbor)
    knn.fit(X_train, y_train)
    train_accuracies[neighbor] = knn.score(X_train, y_train)
    test_accuracies[neighbor] = knn.score(X_test, y_test)

print(neighbors, '\n', train_accuracies, '\n', test_accuracies)
```

- `np.arange(1, 13)` includes 1 and excludes 13.
- A small K can overfit; a very large K can underfit.
- Compare accuracy across choices of K. For proper model selection, prefer a validation set or cross-validation, then use the test set for final assessment.

### Plot KNN accuracies
```python
import matplotlib.pyplot as plt

plt.title("KNN: Varying Number of Neighbors")
plt.plot(neighbors, list(train_accuracies.values()), label="Training Accuracy")
plt.plot(neighbors, list(test_accuracies.values()), label="Testing Accuracy")
plt.legend()
plt.xlabel("Number of Neighbors")
plt.ylabel("Accuracy")
plt.show()
```

## 4. Simple Linear Regression: Advertising and Sales

The `sales_df` dataset includes columns `tv`, `radio`, `social_media`, and `sales`. We use `radio` to predict `sales`.

### Create feature and target arrays
```python
import numpy as np

X = sales_df["radio"].values
y = sales_df["sales"].values
X = X.reshape(-1, 1)
print(X.shape, y.shape)
```

- `X.reshape(-1, 1)` makes a one-column 2D feature matrix.
- `y` stays a 1D target array.

### Fit and predict
```python
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.fit(X, y)
predictions = reg.predict(X)
print(predictions[:5])
```

- `LinearRegression()` creates the model.
- `fit(X, y)` finds a fitted linear relationship.
- `predict(X)` obtains predicted numerical sales values.
- `predictions[:5]` displays the first five predictions.
- These are predictions on the same samples used to fit the model, not an unbiased measure of performance on unseen data.

### Plot actual points and regression line
```python
import matplotlib.pyplot as plt

plt.scatter(X, y, color="blue")
plt.plot(X, predictions, color="red")
plt.xlabel("Radio Expenditure ($)")
plt.ylabel("Sales ($)")
plt.show()
```

The blue scatter points show actual sales; the red line shows fitted predictions. When using `plt.plot` with arbitrary X order, sort X and predictions together so the line does not zigzag:
```python
order = np.argsort(X[:, 0])
plt.scatter(X[:, 0], y, color="blue")
plt.plot(X[order, 0], predictions[order], color="red")
plt.xlabel("Radio Expenditure ($)")
plt.ylabel("Sales ($)")
plt.show()
```

## 5. Quick Reference

| Code | Meaning |
| --- | --- |
| `.values` | Convert a pandas column/selection to a NumPy array |
| `.reshape(-1, 1)` | Convert a single feature to 2D |
| `.fit(X, y)` | Fit/train the model |
| `.predict(X_new)` | Make predictions |
| `.score(X_test, y_test)` | Classification accuracy for classifiers; R-squared for linear regression |
| `np.arange(1, 13)` | Integers 1 through 12 |
| `plt.scatter()` | Plot actual points |
| `plt.plot()` | Plot lines |
| `plt.show()` | Display the graph |

## 6. Common Mistakes Fixed in This Chat

1. `from.sklearn.neighbors` -> `from sklearn.neighbors`.
2. `KNeighborsClassifier(knn=6)` -> `KNeighborsClassifier(n_neighbors=6)`.
3. `knn.fit(x, y)` -> `knn.fit(X, y)` when the variable is uppercase X.
4. `x_new.predict()` -> `knn.predict(X_new)`.
5. Printing an undefined `values` -> print `y_pred`.
6. `np.arange(1, 12)` excludes 12; use `np.arange(1, 13)` to include 12.
7. `X = radio` (without a defined `radio`) -> `X = sales_df["radio"].values`.

---
These notes collect the code corrections and explanations covered in this chat, with a few practical warnings added for real projects.
