"""Exercise 25: move the decision threshold to trade precision for recall."""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=2_000,
    n_features=20,
    n_informative=6,
    weights=[0.9, 0.1],
    flip_y=0.02,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42)
)
model.fit(X_train, y_train)
positive_proba = model.predict_proba(X_test)[:, 1]

# predict() uses 0.5 by default, but you can apply any cutoff yourself.
print("Threshold | Prec. (cls 1) | Recall (cls 1) | F1 (cls 1) | Predicted positives")
print("-" * 76)
for threshold in (0.3, 0.5, 0.7):
    y_pred = (positive_proba >= threshold).astype(int)
    print(
        f"   {threshold:.2f}   |     {precision_score(y_test, y_pred):.3f}      |"
        f"      {recall_score(y_test, y_pred):.3f}      |"
        f"    {f1_score(y_test, y_pred):.3f}   |"
        f"     {y_pred.sum():3d} / {len(y_test)}"
    )
