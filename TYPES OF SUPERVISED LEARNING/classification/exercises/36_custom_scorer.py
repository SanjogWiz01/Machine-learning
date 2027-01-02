"""Exercise 36: optimize a custom F-beta scorer with GridSearchCV."""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# F2 weights recall (beta=2 -> beta**2 = 4) more heavily than precision.
f2_scorer = make_scorer(fbeta_score, beta=2)

X, y = make_classification(
    n_samples=2_000,
    n_features=20,
    n_informative=6,
    weights=[0.88, 0.12],
    flip_y=0.03,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
])
param_grid = {
    "clf__C": [0.01, 0.1, 1.0],
    "clf__class_weight": [None, "balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipeline, param_grid, scoring=f2_scorer, cv=cv)
search.fit(X_train, y_train)

default = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
]).fit(X_train, y_train)

print("Best parameters for F2:", search.best_params_)
print(f"Best CV F2 score: {search.best_score_:.3f}\n")

models = (
    ("default (C=1, no weights)", default),
    ("tuned for F2", search.best_estimator_),
)
for name, model in models:
    pred = model.predict(X_test)
    print(
        f"{name:>26}: test F2={fbeta_score(y_test, pred, beta=2):.3f}, "
        f"precision={precision_score(y_test, pred):.3f}, "
        f"recall={recall_score(y_test, pred):.3f}"
    )
