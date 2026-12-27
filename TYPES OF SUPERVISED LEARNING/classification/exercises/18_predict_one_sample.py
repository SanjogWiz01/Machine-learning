"""Exercise 18: make a prediction for one new example with the correct shape."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

dataset = load_iris()
X, y = dataset.data, dataset.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=42))
model.fit(X_train, y_train)

# scikit-learn expects a 2D array: one row, four features -> shape (1, 4).
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])
print("Input shape:", new_flower.shape)
predicted_number = model.predict(new_flower)[0]
print("Predicted species:", dataset.target_names[predicted_number])
print("Class probabilities:", model.predict_proba(new_flower).round(3))
