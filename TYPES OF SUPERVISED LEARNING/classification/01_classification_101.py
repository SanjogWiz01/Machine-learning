"""Classification 101: train a first supervised classification model."""

# A feature is an input measurement. A label is the answer/category to predict.
# This example uses measurements of breast cancer cells to predict a diagnosis.
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Load a small dataset that ships with scikit-learn, so no file download is needed.
dataset = load_breast_cancer()
X = dataset.data  # X is a 2D table: rows are examples, columns are features.
y = dataset.target  # y is the known class number for each row in X.

print("Feature table shape:", X.shape)
print("Target names:", dataset.target_names)
print("First example's first five features:", X[0, :5])
print("First example's label:", dataset.target_names[y[0]])

# Keep some examples aside so we can evaluate on data not used for training.
# stratify=y keeps the class proportions similar in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

# A pipeline first standardizes feature scales, then fits logistic regression.
# Scaling is learned from the training split only, avoiding test-data leakage.
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2_000, random_state=42),
)
model.fit(X_train, y_train)  # Learn a relationship between features and labels.

# Predict labels for unseen test rows and compare with their known answers.
y_pred = model.predict(X_test)
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 3))

# Rows in the confusion matrix are true labels; columns are predicted labels.
print("\nConfusion matrix (true rows, predicted columns):")
print(confusion_matrix(y_test, y_pred))

# The report gives per-class precision, recall, and F1 in addition to accuracy.
print("\nDetailed report:")
print(classification_report(y_test, y_pred, target_names=dataset.target_names))

# predict_proba returns a probability-like score for each possible class.
probabilities = model.predict_proba(X_test[:3])
for row_number, (predicted_number, class_probabilities) in enumerate(
    zip(y_pred[:3], probabilities), start=1
):
    predicted_name = dataset.target_names[predicted_number]
    print(f"Example {row_number}: predicted {predicted_name}")
    print("  class probabilities:", class_probabilities.round(3))

# Remember: a high test score is evidence about this split, not a guarantee for
# every future population. Keep a realistic, representative test set in practice.
