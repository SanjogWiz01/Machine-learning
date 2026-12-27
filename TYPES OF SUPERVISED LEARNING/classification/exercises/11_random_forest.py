"""Exercise 11: compare a random forest with a single decision tree."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

models = {
    "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random forest": RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42, n_jobs=-1
    ),
}

# Trees do not need feature scaling, so no StandardScaler is used here.
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{name}: mean CV accuracy={scores.mean():.3f} (std={scores.std():.3f})")
