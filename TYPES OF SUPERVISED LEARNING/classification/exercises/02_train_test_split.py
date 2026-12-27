"""Exercise 02: split features and labels into training and test sets."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

# random_state makes the split repeatable; stratify keeps class proportions
# similar in both splits.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Full data:", X.shape, "->", len(y), "labels")
print("Train:", X_train.shape, "->", len(y_train), "labels")
print("Test:", X_test.shape, "->", len(y_test), "labels")

for name, labels in [("full", y), ("train", y_train), ("test", y_test)]:
    positive_rate = labels.mean()
    print(f"Positive-class share in {name}: {positive_rate:.3f}")
