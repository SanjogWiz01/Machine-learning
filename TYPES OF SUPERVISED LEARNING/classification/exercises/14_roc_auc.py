"""Exercise 14: measure ranking quality with ROC AUC."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2_000, random_state=42)
)
model.fit(X_train, y_train)

# predict_proba gives the probability of each class; column 1 is class 1.
scores = model.predict_proba(X_test)[:, 1]
print("ROC AUC:", round(roc_auc_score(y_test, scores), 3))

fpr, tpr, _ = roc_curve(y_test, scores)
print("False-positive rates at a few thresholds:", fpr[:: len(fpr) // 5][:6].round(3))
print("Corresponding true-positive rates:", tpr[:: len(tpr) // 5][:6].round(3))
