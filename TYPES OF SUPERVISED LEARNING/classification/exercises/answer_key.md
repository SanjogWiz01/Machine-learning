# Exercise Notes and Takeaways

These are suggested observations after running each script in order.

1. **Inspect the dataset:** `X` is 2D `(samples, features)` and `y` is 1D `(samples,)`. Always check class counts before choosing a metric.
2. **Train/test split:** `stratify=y` keeps the positive-class share nearly identical across splits. Never fit preprocessing on the test rows.
3. **Baseline:** A `most_frequent` dummy on the breast cancer data scores about 0.63. A useful model must beat that.
4. **KNN pipeline:** Scaling and KNN together keep preprocessing tied to the training fold and give a high accuracy on iris.
5. **Compare K:** Very small K is noisy; very large K can smooth over real class boundaries. Pick K from cross-validation on training data.
6. **Logistic regression:** `max_iter=2_000` gives the solver room to converge on scaled features; `predict_proba` gives per-class scores.
7. **Metrics:** Precision and recall answer different questions. Class 1 is malignant here, so missed positives (false negatives) are the costly error.
8. **Confusion matrix:** Rows are true labels and columns are predictions. The off-diagonal cells show false positives (top-right) and false negatives (bottom-left).
9. **Scaling matters:** Features with large ranges dominate Euclidean distance, so unscaled KNN performs noticeably worse than scaled KNN.
10. **Decision tree:** `feature_importances_` and `export_text` make rules readable, but a single deep tree can overfit.
11. **Random forest:** Averaging many decorrelated trees usually improves cross-validation accuracy and reduces variance.
12. **Text classification:** `CountVectorizer` converts messages into word-count features; `MultinomialNB` works well with count data. With only eight messages, treat the score as a demo, not evidence of quality.
13. **Imbalanced classes:** Accuracy looks high even when the rare class is missed. `class_weight="balanced"` and balanced accuracy / recall expose the difference.
14. **ROC AUC:** AUC summarises ranking quality across thresholds and is less sensitive to class balance than accuracy.
15. **Cross-validation:** A single split's score changes with its seed; averaging across stratified folds is a more stable estimate.
16. **Grid search:** Double-underscore names address parameters inside pipeline steps. Tune on training data only, then score once on the held-out test set.
17. **Save and load:** `joblib.dump` / `joblib.load` persist the whole pipeline, including its fitted scaler, so preprocessing is not forgotten at inference time.
18. **Predict one sample:** A single sample must still be a 2D array `(1, n_features)`, matching the columns seen during training.
19. **Support vector machine:** SVMs are sensitive to feature scale, so keep `StandardScaler` in the pipeline. Only the support vectors determine the boundary; linear and RBF kernels can perform similarly on well-separated data.
20. **Polynomial features:** `PolynomialFeatures` lets linear logistic regression draw curved boundaries. On parallel `make_moons` curves, degree 2 (a single parabola) still underfits while degree 3 follows the bend much better; higher degrees also multiply the number of features and can overfit.
21. **Column transformer:** Real tables mix numeric and categorical columns. `ColumnTransformer` applies median imputation and scaling to numbers, mode imputation and one-hot encoding to categories, and `handle_unknown="ignore"` stops unseen categories from crashing at prediction time. Use `np.nan` (not Python `None`) so `SimpleImputer` recognizes missing strings.
22. **Missing values:** Deleting every row with a `NaN` can throw away much of the dataset. `SimpleImputer(strategy="median")` inside a pipeline fills gaps using medians learned from each training fold only.
23. **Validation curve:** Tracing train and cross-validation scores across a hyperparameter like `C` separates underfitting (both scores low) from overfitting (train high, CV low). Choose `C` where CV score peaks, not where training score is highest.
24. **Precision-recall curve:** With imbalanced classes, compare average precision against the positive-class rate (the no-skill baseline), not against 0.5. Notice that `precision` and `recall` arrays have one extra element compared with `thresholds`.
25. **Decision threshold:** `predict()` uses a 0.5 cutoff by default. Lowering the threshold raises recall (fewer missed positives) at the cost of precision (more false alarms). Pick a cutoff on validation data based on error costs, never on the test set.
26. **Probability calibration:** A model can be accurate yet overconfident. Calibration curves compare mean predicted probability with observed frequency, and Brier score (lower is better) measures probability error — shallow decision trees often have jumpy probabilities compared with logistic regression.
27. **Permutation importance:** Shuffling one column on held-out rows and measuring the accuracy drop shows how much the fitted model relies on that feature. Correlated features can share importance, so a low score does not always mean a feature is useless.
28. **Multiclass logistic regression:** Multinomial (softmax) models all classes together with one shared loss, while `OneVsRestClassifier` fits one binary classifier per class. Both produce probability rows that sum to 1, and in recent scikit-learn `LogisticRegression` uses multinomial by default (`multi_class` was removed in 1.8).
29. **Online learning with SGD:** `SGDClassifier.partial_fit` updates weights from one mini-batch at a time so data never has to fit in memory all at once. Pass `classes=` on the first call and set `max_iter=1` per batch; `StandardScaler.partial_fit` keeps running feature statistics online too.
30. **Voting ensembles:** Hard voting uses majority labels, while soft voting averages `predict_proba` scores (requires models that support `predict_proba`). Ensembles help most when base models are accurate but make different kinds of errors — adding a much weaker model can even pull a vote below the strongest model alone. Keep each model's scaler inside its own pipeline.
31. **Stacking ensembles:** Instead of fixed voting weights, `StackingClassifier` learns a `final_estimator` from base-model predictions. It trains the meta-model on out-of-fold predictions (`cv=5`) so base models never predict the rows the meta-model learns from.
32. **Gradient boosting:** Bagging (random forests) fits many deep trees independently to cut variance, while boosting fits shallow trees one after another, each correcting the errors of the current ensemble. `learning_rate` and `n_estimators` trade off against each other — lower learning rates usually need more trees.
33. **ExtraTrees vs random forest:** `ExtraTreesClassifier` draws random split thresholds instead of searching for the best threshold and (by default) uses the whole training sample rather than bootstrap samples. More randomness per split can reduce variance further and speeds up tree building.
34. **Feature selection leakage:** Selecting columns with `y` on the full dataset lets validation labels influence training, producing optimistic CV scores on high-dimensional noisy data (lower apparent error). Even `SelectKBest` or PCA must go inside a `Pipeline` so cross-validation refits them per fold.
35. **PCA in a pipeline:** `PCA(n_components=0.95)` keeps enough principal components to explain 95% of variance (40 of the 64 pixel columns here, with the same CV accuracy as all 64). Putting `StandardScaler` and `PCA` inside the pipeline ensures fold-specific directions are learned from training rows only.
36. **Custom scorer:** `make_scorer(fbeta_score, beta=2)` tells `GridSearchCV` to favor recall over precision according to your goal instead of default accuracy. Still confirm the chosen configuration on a held-out test set using precision, recall, and F2 together.
