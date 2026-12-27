"""Exercise 06: train a scaled logistic regression classifier."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# StandardScaler helps gradient-based solvers converge on features with
# very different ranges.
model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42)
)
model.fit(X_train, y_train)

print("Test accuracy:", round(model.score(X_test, y_test), 3))
probabilities = model.predict_proba(X_test[:3])
print("First three predicted probabilities [benign, malignant]:")
print(probabilities.round(3))
