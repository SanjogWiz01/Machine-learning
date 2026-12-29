"""Exercise 20: add polynomial features for a curved decision boundary."""

from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Two interleaving half-moons cannot be separated well by one straight line.
X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

models = {
    "linear": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42)
    ),
    "degree-2 polynomial": Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
    ]),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(
        f"{name:>20} -> train: {model.score(X_train, y_train):.3f}, "
        f"test: {model.score(X_test, y_test):.3f}"
    )
