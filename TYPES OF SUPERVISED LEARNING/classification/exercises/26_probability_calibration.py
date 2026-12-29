"""Exercise 26: check whether predicted probabilities are well calibrated."""

from sklearn.calibration import calibration_curve
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(
    n_samples=3_000,
    n_features=15,
    n_informative=6,
    n_redundant=2,
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = {
    "logistic regression": LogisticRegression(max_iter=2_000, random_state=42),
    "decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    brier = brier_score_loss(y_test, proba)
    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=5)
    print(f"{name}: Brier score = {brier:.3f} (lower is better)")
    for mean_pred, observed in zip(prob_pred, prob_true):
        print(
            f"  mean predicted {mean_pred:.2f} -> "
            f"observed positive rate {observed:.2f}"
        )
