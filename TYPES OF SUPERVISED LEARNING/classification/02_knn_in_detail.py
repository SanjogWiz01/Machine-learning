"""K-nearest neighbors (KNN): distance, voting, scaling, and model checking."""

# KNN is supervised because the training examples already have known labels.
# It is an instance-based method: it keeps examples and compares new rows to them.
from collections import Counter

import numpy as np
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def explain_distance_and_vote():
    """Work through a tiny example so the KNN prediction is visible."""
    # Each point has two numeric features, here called feature_1 and feature_2.
    # The label is a category: 0 or 1.
    X_toy = np.array([[1.0, 1.0], [1.5, 1.0], [4.0, 4.0], [4.5, 4.0]])
    y_toy = np.array([0, 0, 1, 1])
    new_point = np.array([2.0, 1.5])
    k = 3

    # Euclidean distance measures straight-line distance in the feature space.
    # For two features: sqrt((x1-x2)^2 + (y1-y2)^2).
    distances = np.sqrt(((X_toy - new_point) ** 2).sum(axis=1))
    closest_indices = np.argsort(distances)[:k]  # Indices of k nearest training rows.
    neighbor_labels = y_toy[closest_indices]
    vote_counts = Counter(neighbor_labels)
    predicted_label = vote_counts.most_common(1)[0][0]

    print("=== A hand-worked KNN vote ===")
    print("New point:", new_point)
    for index in closest_indices:
        print(
            f"training point {X_toy[index]} | label={y_toy[index]} "
            f"| distance={distances[index]:.3f}"
        )
    print("Neighbor labels:", neighbor_labels)
    print("Vote counts:", dict(vote_counts))
    print("Predicted class:", predicted_label)
    print("Explanation: the majority label among the three closest rows wins.\n")


def train_real_knn_example():
    """Train and compare KNN models on a reproducible two-class dataset."""
    # make_moons creates two curved groups, each with a class label.
    X, y = make_moons(n_samples=500, noise=0.25, random_state=42)

    # The test rows are held back until evaluation. Stratification preserves
    # the approximate proportion of each class in both partitions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print("=== KNN on a two-feature dataset ===")
    print("Training rows:", len(X_train), " Test rows:", len(X_test))

    # KNN relies on distances. If one feature has a much larger numeric range,
    # it can dominate the distance. StandardScaler puts features on comparable
    # scales; the pipeline fits it only on training data.
    for k in (1, 3, 5, 11, 25):
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k, weights="uniform"),
        )
        model.fit(X_train, y_train)
        train_accuracy = model.score(X_train, y_train)
        test_predictions = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, test_predictions)
        print(
            f"k={k:>2} | training accuracy={train_accuracy:.3f} "
            f"| test accuracy={test_accuracy:.3f}"
        )

    # Select k using validation or cross-validation in a real project.
    # Do not repeatedly tune on the test set: save it for the final check.


def predict_one_new_example():
    """Show the exact shape expected when predicting one new example."""
    X, y = make_moons(n_samples=300, noise=0.2, random_state=7)
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    model.fit(X, y)

    # A model expects a 2D table even when there is only one row: [[x1, x2]].
    one_new_row = np.array([[0.2, 0.8]])
    label = model.predict(one_new_row)[0]
    probabilities = model.predict_proba(one_new_row)[0]
    print("\nOne new row:", one_new_row[0])
    print("Predicted label:", label)
    print("Neighbor-vote proportions by class:", probabilities.round(3))


if __name__ == "__main__":
    explain_distance_and_vote()
    train_real_knn_example()
    predict_one_new_example()

# KNN reminders:
# - Small k can follow noise closely (overfit); large k can blur class borders.
# - k must be positive and no larger than the training sample count.
# - An even k can create a tie in a two-class problem; odd k can reduce that risk.
# - Distance-based KNN is usually unsuitable for raw text or unencoded categories.
# - Prediction can be slower on large datasets because many distances are checked.
