"""Exercise 09: see how scaling changes a distance-based model's score."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

unscaled = KNeighborsClassifier(n_neighbors=5)
unscaled.fit(X_train, y_train)

scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
scaled.fit(X_train, y_train)

print("Feature ranges: min", X.min(axis=0).round(2)[:4], "max", X.max(axis=0).round(2)[:4])
print("KNN without scaling:", round(unscaled.score(X_test, y_test), 3))
print("KNN with scaling:", round(scaled.score(X_test, y_test), 3))
