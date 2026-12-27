"""Exercise 03: create a baseline before trying a real classifier."""

from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# A dummy classifier predicts using simple rules, ignoring the features.
# Any real model should clearly beat this score to be worth using.
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

print("Baseline accuracy:", round(baseline.score(X_test, y_test), 3))
print("Most common training class:", dataset.target_names[baseline.class_prior_.argmax()])
