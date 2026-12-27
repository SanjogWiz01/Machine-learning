"""Exercise 17: save a fitted pipeline and load it back for later use."""

from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

dataset = load_iris()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=42))
model.fit(X_train, y_train)

model_path = Path(__file__).with_name("iris_model.joblib")
joblib.dump(model, model_path)
loaded_model = joblib.load(model_path)

print("Saved model to:", model_path.name)
print("Original accuracy:", round(model.score(X_test, y_test), 3))
print("Reloaded accuracy:", round(loaded_model.score(X_test, y_test), 3))
