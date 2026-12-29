"""Exercise 29: train incrementally with partial_fit and SGDClassifier."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Simulate a dataset too large to hold in memory at once with mini-batches.
X, y = make_classification(
    n_samples=4_000,
    n_features=20,
    n_informative=8,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
# max_iter=1 makes each partial_fit call do a single pass over the batch.
model = SGDClassifier(loss="log_loss", max_iter=1, random_state=42)
classes = np.unique(y)  # partial_fit needs every possible label on first call.

batches = np.array_split(np.arange(len(y_train)), 6)
print("Batch | Train rows seen so far | Held-out test accuracy")
print("-" * 52)

rows_seen = 0
for batch_number, indices in enumerate(batches, start=1):
    X_batch, y_batch = X_train[indices], y_train[indices]

    # partial_fit updates both scaler statistics and model weights in place.
    scaler.partial_fit(X_batch)
    X_scaled = scaler.transform(X_batch)
    model.partial_fit(X_scaled, y_batch, classes=classes)

    rows_seen += len(indices)
    test_acc = accuracy_score(y_test, model.predict(scaler.transform(X_test)))
    print(f"  {batch_number}   |         {rows_seen:4d}           |         {test_acc:.3f}")
