"""Exercise 32: compare gradient boosting with bagging and a single tree."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

models = {
    "single decision tree": DecisionTreeClassifier(random_state=42),
    "random forest (bagging)": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),
    "gradient boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"{name:>26}: {scores.mean():.3f} +/- {scores.std():.3f}")

print("\nBagging trains trees independently to reduce variance; boosting builds")
print("shallow trees sequentially, with each tree correcting earlier errors.")
