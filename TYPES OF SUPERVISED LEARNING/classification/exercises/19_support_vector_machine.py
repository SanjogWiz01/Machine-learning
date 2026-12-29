"""Exercise 19: compare linear and RBF support vector machines."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SVM margins depend on distances, so scaling belongs inside the pipeline.
for kernel in ("linear", "rbf"):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("svm", SVC(kernel=kernel, C=1.0, gamma="scale", random_state=42)),
    ])
    model.fit(X_train, y_train)
    n_support = int(model.named_steps["svm"].support_.size)
    print(
        f"{kernel:>6} kernel -> test accuracy: {model.score(X_test, y_test):.3f}, "
        f"support vectors: {n_support}"
    )
