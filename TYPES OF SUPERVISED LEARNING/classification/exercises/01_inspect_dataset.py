"""Exercise 01: inspect a classification dataset before modelling."""

from sklearn.datasets import load_iris

dataset = load_iris()
X, y = dataset.data, dataset.target

print("Feature names:", dataset.feature_names)
print("Class names:", dataset.target_names)
print("X shape (samples, features):", X.shape)
print("y shape (samples,):", y.shape)

# Class balance tells us whether accuracy alone would be a fair metric.
for class_number, class_name in enumerate(dataset.target_names):
    count = (y == class_number).sum()
    print(f"Class {class_number} ({class_name}): {count} examples")

print("\nFirst row of X:", X[0].round(2))
print("Label of first row:", dataset.target_names[y[0]])
