"""Exercise 31: stack base models with a meta-learner."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

# Every preprocessing step stays inside its base-model pipeline.
base_estimators = [
    ("lr", Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
    ])),
    ("knn", Pipeline([
        ("scale", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ])),
    ("tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
]

stack = StackingClassifier(
    estimators=base_estimators,
    # The meta-model is trained on out-of-fold predictions from base models.
    final_estimator=LogisticRegression(max_iter=1_000, random_state=42),
    cv=5,
)

candidates = {
    "logistic regression": base_estimators[0][1],
    "knn": base_estimators[1][1],
    "decision tree": base_estimators[2][1],
    "stacking ensemble": stack,
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in candidates.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"{name:>22}: {scores.mean():.3f} +/- {scores.std():.3f}")

print("\nOut-of-fold training prevents the meta-model from memorising base outputs.")
