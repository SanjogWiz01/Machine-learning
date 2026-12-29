"""Exercise 21: preprocess numeric and categorical columns differently."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Small mixed-type table with missing values in both numeric and text columns.
df = pd.DataFrame({
    "age": [25, 45, None, 35, 52, 29, None, 41, 33, 60, 28, 48],
    "income": [40, 80, 65, None, 110, 45, 55, 90, 50, 120, 38, 85],
    "city": ["Kathmandu", "Pokhara", "Kathmandu", np.nan, "Pokhara", "Lalitpur",
             "Kathmandu", np.nan, "Lalitpur", "Pokhara", "Kathmandu", "Pokhara"],
    "bought": [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1],
})
X = df.drop(columns="bought")
y = df["bought"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

# Each column type gets only the transformations it needs.
preprocess = ColumnTransformer([
    ("num", numeric_pipe, ["age", "income"]),
    ("cat", categorical_pipe, ["city"]),
])
model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1_000, random_state=42)),
])
model.fit(X_train, y_train)

print("Transformed feature names:", list(model.named_steps["prep"].get_feature_names_out()))
print("Test accuracy:", round(model.score(X_test, y_test), 3))
print("Prediction for one new customer:")
new_customer = pd.DataFrame([{"age": 30, "income": 60, "city": "Biratnagar"}])
print("  predicted class:", int(model.predict(new_customer)[0]))
print("  probabilities [class 0, class 1]:", model.predict_proba(new_customer).round(3)[0])
