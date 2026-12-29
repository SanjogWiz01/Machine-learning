"""Exercise 20: compare polynomial degrees on a curved decision boundary."""

from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Two interleaving half-moons run in parallel curves, so a simple parabola
# (degree 2) still misses part of the bend while degree 3 can follow it.
X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

for degree in (1, 2, 3):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    n_features = model.named_steps["poly"].n_output_features_
    print(
        f"degree={degree} ({n_features} features) -> "
        f"train: {model.score(X_train, y_train):.3f}, "
        f"test: {model.score(X_test, y_test):.3f}"
    )
