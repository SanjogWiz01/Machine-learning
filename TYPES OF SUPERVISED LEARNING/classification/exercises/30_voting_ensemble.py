"""Exercise 30: combine models with hard and soft voting ensembles."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

# Preprocessing pipelines live inside each estimator, so CV never leaks.
lr = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2_000, random_state=42)),
])
knn = Pipeline([
    ("scale", StandardScaler()),
    ("clf", KNeighborsClassifier(n_neighbors=5)),
])
tree = DecisionTreeClassifier(max_depth=5, random_state=42)

base_estimators = [("lr", lr), ("knn", knn), ("tree", tree)]
candidates = {
    "logistic regression": lr,
    "knn": knn,
    "decision tree": tree,
    "hard voting": VotingClassifier(estimators=base_estimators, voting="hard"),
    "soft voting": VotingClassifier(estimators=base_estimators, voting="soft"),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in candidates.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"{name:>22}: {scores.mean():.3f} +/- {scores.std():.3f}")

print("\nHard voting counts majority labels; soft voting averages probabilities.")
