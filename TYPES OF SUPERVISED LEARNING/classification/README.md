# Classification 101 with Python

This folder is a beginner-friendly guide to **classification**, a type of supervised machine learning. Each Python lesson is a complete script and uses comments to explain what each section does.

## Learning path

1. `01_classification_101.py` introduces labels, features, splitting data, training a model, and making predictions.
2. `02_knn_in_detail.py` explains K-nearest neighbors (KNN), distance, voting, scaling, choosing `k`, and common mistakes.
3. `03_classification_metrics.py` demonstrates accuracy, precision, recall, F1, a confusion matrix, and cross-validation.
4. `classification_cheatsheet.md` is a quick reference for the main concepts and workflow.
5. `knn_cheatsheet.md` is a focused KNN reference.
6. `summary.md` collects KNN, regression, and quick-reference notes.
7. `exercises/` contains 36 short practice scripts with an `answer_key.md` for suggested takeaways and a `run_all_exercises.py` script to check them all.
8. `model_evaluation_guide.md` explains how to choose metrics, avoid leakage, and tune models safely.

## Setup and run

Install the packages once:

```bash
python -m pip install scikit-learn matplotlib
```

Run a lesson from this folder:

```bash
python 01_classification_101.py
```

The lessons use datasets included with scikit-learn. There is no CSV file to download. Matplotlib is only needed for the optional KNN plot near the end of `02_knn_in_detail.py`.

## Key idea

In classification, examples have known categories (called **labels**). A model learns from examples whose labels are known, then predicts a category for new examples. For example, the input features might describe a flower and the predicted label might be its species.
