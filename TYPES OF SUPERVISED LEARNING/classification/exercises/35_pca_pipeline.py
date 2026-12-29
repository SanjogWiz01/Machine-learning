"""Exercise 35: combine PCA and classification inside one pipeline."""

from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# load_digits has 64 pixel features (8x8 images) that correlate strongly.
dataset = load_digits()
X, y = dataset.data, dataset.target

pipelines = {
    "all 64 features": Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ]),
    "PCA (95% variance) + KNN": Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ]),
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
for name, pipeline in pipelines.items():
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    # Fit once afterwards to report how many components PCA chose.
    pipeline.fit(X, y)
    kept = pipeline.named_steps.get("pca")
    n_kept = kept.n_components_ if kept is not None else X.shape[1]
    print(
        f"{name:>25}: kept {n_kept:2d} features | "
        f"CV accuracy {scores.mean():.3f} +/- {scores.std():.3f}"
    )

print("\nPCA inside the pipeline learns basis directions on training folds only.")
