"""Exercise 07: go beyond accuracy with precision, recall, and F1."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42)
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Here class 1 means malignant, so recall is about not missing a diagnosis.
print("Precision (class 1):", round(precision_score(y_test, y_pred), 3))
print("Recall (class 1):", round(recall_score(y_test, y_pred), 3))
print("\nReport:")
print(classification_report(y_test, y_pred, target_names=dataset.target_names))
