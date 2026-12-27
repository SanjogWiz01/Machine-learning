"""Exercise 08: read a confusion matrix and count each kind of error."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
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

matrix = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = matrix.ravel()
print("Confusion matrix (rows = true, columns = predicted):")
print(matrix)
print("True negatives:", tn, " False positives:", fp)
print("False negatives:", fn, " True positives:", tp)

# Optional plot; requires matplotlib.
try:
    import matplotlib.pyplot as plt

    ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=dataset.target_names
    ).plot(cmap="Blues")
    plt.title("Breast cancer classifier confusion matrix")
    plt.tight_layout()
    plt.show()
except ImportError:
    print("Install matplotlib to display the confusion matrix plot.")
