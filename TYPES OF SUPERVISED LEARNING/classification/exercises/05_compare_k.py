"""Exercise 05: choose K for KNN using cross-validation, not the test set."""

from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_iris()
X, y = dataset.data, dataset.target

for k in range(1, 16, 2):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    scores = cross_val_score(model, X, y, cv=5)
    print(f"k={k:2d}  mean CV accuracy={scores.mean():.3f}  std={scores.std():.3f}")
