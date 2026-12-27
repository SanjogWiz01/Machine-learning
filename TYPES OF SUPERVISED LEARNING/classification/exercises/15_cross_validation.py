"""Exercise 15: compare cross-validation scores with a single train/test split."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))

# One split gives a single estimate that can change with random_state.
for seed in [0, 1, 2]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    model.fit(X_train, y_train)
    print(f"Single split (seed={seed}): {model.score(X_test, y_test):.3f}")

# StratifiedKFold keeps class balance in every fold and uses all rows for testing.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv)
print("\n5-fold scores:", scores.round(3))
print("Mean:", round(scores.mean(), 3), "Std:", round(scores.std(), 3))
