"""Exercise 13: evaluate classifiers when one class is much rarer."""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Generate an imbalanced binary dataset (~9% positive examples).
X, y = make_classification(
    n_samples=2_000, weights=[0.91, 0.09], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

regular = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000))
weighted = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2_000, class_weight="balanced"),
)

for name, model in [("regular", regular), ("balanced", weighted)]:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"{name:8s}  accuracy={model.score(X_test, y_test):.3f}"
          f"  balanced accuracy={balanced_accuracy_score(y_test, predictions):.3f}"
          f"  recall={recall_score(y_test, predictions):.3f}")
