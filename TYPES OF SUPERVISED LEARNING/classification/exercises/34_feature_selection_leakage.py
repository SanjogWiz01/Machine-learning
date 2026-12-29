"""Exercise 34: see how preprocessing outside CV causes data leakage."""

from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Hard problem: only 3 of the 200 features carry real signal.
X, y = make_classification(
    n_samples=150,
    n_features=200,
    n_informative=3,
    n_redundant=0,
    flip_y=0.05,
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# LEAKY: choosing features on ALL rows lets validation labels influence which
# columns survive before cross-validation even starts.
X_selected_leaky = SelectKBest(f_classif, k=5).fit_transform(X, y)
leaky_scores = cross_val_score(
    LinearSVC(random_state=42), X_selected_leaky, y, cv=cv
)

# SAFE: feature selection happens inside each training fold only.
safe_pipeline = Pipeline([
    ("select", SelectKBest(f_classif, k=5)),
    ("clf", LinearSVC(random_state=42)),
])
safe_scores = cross_val_score(safe_pipeline, X, y, cv=cv)

print("Hard dataset: 150 rows, 200 features, only 3 informative\n")
print(
    f"Leaky (SelectKBest on all rows, then CV): "
    f"{leaky_scores.mean():.3f} +/- {leaky_scores.std():.3f}"
)
print(
    f"Safe  (SelectKBest inside Pipeline):     "
    f"{safe_scores.mean():.3f} +/- {safe_scores.std():.3f}"
)
print("\nOnly the pipeline score estimates performance on unseen data.")
