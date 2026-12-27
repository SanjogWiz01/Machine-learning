"""Exercise 04: combine scaling and KNN in one scikit-learn pipeline."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_iris()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# The scaler is fitted on each training fold only, inside the pipeline.
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)

print("Test accuracy:", round(model.score(X_test, y_test), 3))
print("Predictions for first three test rows:",
      dataset.target_names[model.predict(X_test[:3])])
