# Classification Practice Exercises

Short, runnable scripts that build on the lessons in the parent folder. Each script uses a dataset bundled with scikit-learn, so no download is needed.

## Setup

```bash
python -m pip install scikit-learn
```

Run any exercise from this folder:

```bash
python 01_inspect_dataset.py
```

## Exercises

| # | Script | Focus |
| --- | --- | --- |
| 01 | `01_inspect_dataset.py` | Inspect features, labels, and class balance |
| 02 | `02_train_test_split.py` | Stratified train/test split |
| 03 | `03_baseline_dummy.py` | Build a simple baseline before using a real model |
| 04 | `04_knn_pipeline.py` | Scale and fit KNN inside a pipeline |
| 05 | `05_compare_k.py` | Compare K values with cross-validation |
| 06 | `06_logistic_regression.py` | Fit a scaled logistic regression baseline |
| 07 | `07_metrics_report.py` | Accuracy, precision, recall, and F1 |
| 08 | `08_confusion_matrix.py` | Read a confusion matrix and its error types |
| 09 | `09_scaling_matters.py` | See why scaling matters for distance-based models |
| 10 | `10_decision_tree.py` | Train a tree and inspect its feature importances |
| 11 | `11_random_forest.py` | Compare a forest with a single tree |
| 12 | `12_naive_bayes_text.py` | Classify short text with word counts |
| 13 | `13_imbalanced_classes.py` | Handle unequal class sizes |
| 14 | `14_roc_auc.py` | ROC curve and AUC for a binary classifier |
| 15 | `15_cross_validation.py` | Why one split can be misleading |
| 16 | `16_grid_search.py` | Tune hyperparameters with cross-validation |
| 17 | `17_save_and_load_model.py` | Save a fitted model and reload it |
| 18 | `18_predict_one_sample.py` | Predict one new example with the right shape |
| 19 | `19_support_vector_machine.py` | Compare linear and RBF SVM kernels |
| 20 | `20_polynomial_features.py` | Compare polynomial degrees on curved boundaries |
| 21 | `21_column_transformer.py` | Preprocess numeric and categorical columns together |
| 22 | `22_missing_values.py` | Impute missing values inside cross-validation |
| 23 | `23_validation_curve.py` | Trace training and validation scores across C |
| 24 | `24_precision_recall_curve.py` | Precision-recall curve and average precision |
| 25 | `25_decision_threshold.py` | Move probability threshold to trade precision for recall |
| 26 | `26_probability_calibration.py` | Check probability calibration with Brier score |
| 27 | `27_permutation_importance.py` | Measure feature importance by shuffling test columns |
| 28 | `28_multiclass_ovr.py` | Compare one-vs-rest and multinomial logistic regression |
| 29 | `29_online_learning_sgd.py` | Learn incrementally from mini-batches with partial_fit |
| 30 | `30_voting_ensemble.py` | Combine models with hard and soft voting |
| 31 | `31_stacking_ensemble.py` | Stack base models with a meta-learner |
| 32 | `32_gradient_boosting.py` | Compare gradient boosting with random forests and trees |
| 33 | `33_extra_trees.py` | Compare ExtraTrees with random forests |
| 34 | `34_feature_selection_leakage.py` | Avoid feature selection leakage with pipelines |
| 35 | `35_pca_pipeline.py` | Reduce dimensionality with PCA inside a pipeline |
| 36 | `36_custom_scorer.py` | Optimize a custom F-beta score with GridSearchCV |

See `answer_key.md` for suggested takeaways after working through the scripts.

## Run all exercises at once

To run every numbered script in order and check that none crash:

```bash
python run_all_exercises.py
```

The runner exits with code `1` and prints error details if any exercise fails.
