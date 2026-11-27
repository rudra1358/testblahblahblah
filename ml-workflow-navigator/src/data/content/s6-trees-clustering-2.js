// Stage 6 — Ensemble learning: overview, bagging, boosting, stacking, voting, blending
export default {
  's6-ens': {
    summary: "Combine several models into one stronger model: bagging (parallel, cuts variance), boosting (sequential, cuts bias), voting, stacking and blending.",
    simple: "Ensembles are \"wisdom of the crowd\" for models. If one deep model is unstable, use bagging/Random Forest; if a simple model underfits, use boosting (Gradient Boosting, XGBoost, LightGBM, CatBoost); if you already have several good but different models, combine them with soft voting, or learn how to weight them with stacking (or blending for a quick, holdout-based version). Start with a single strong boosted model — combine models only when cross-validation shows a real gain.",
    why: "Different models make different errors. Averaging reduces random errors (variance) and sequential correction reduces systematic errors (bias), so ensembles almost always beat their best single member on tabular data.",
    related: ['ensemble-learning', 'random-forest', 'gradient-boosting', 'bias-variance-tradeoff', 'model-comparison'],
    next: ['ensemble-learning'],
    nextText: "Read the overview to see which ensemble type fits your problem.",
  },

  'ensemble-learning': {
    summary: "Training multiple models and combining their predictions so the combined model has lower variance, lower bias, or both.",
    simple: "An ensemble is a committee of models. Instead of trusting one model, you train several and combine their answers — by averaging, voting, or by training another model to combine them. The key ingredient is diversity: if all members make the same mistakes, combining them does nothing; if their mistakes differ, they cancel out.",
    why: "Every model's error can be split into bias (systematic error from too-simple assumptions), variance (sensitivity to the particular training sample) and noise. Bagging-style averaging lowers variance, boosting lowers bias, and stacking learns the best combination of diverse models. That is why winning tabular solutions are nearly always ensembles.",
    how: [
      "Bagging (Bootstrap AGGregatING): train the same algorithm on many bootstrap samples in parallel and average/vote. Reduces variance. Example: Random Forest.",
      "Boosting: train weak models sequentially, each focusing on the previous model's errors (re-weighted rows or gradients). Reduces bias (and some variance with shrinkage). Examples: AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost.",
      "Voting: train a few different algorithms independently; combine by majority vote (hard) or by averaging probabilities (soft). No learning in the combiner.",
      "Stacking: train diverse base models; produce out-of-fold predictions with cross-validation; train a meta-model on those predictions to learn how to combine them.",
      "Blending: like stacking, but the meta-model is trained on predictions for a single held-out set instead of K-fold out-of-fold predictions — simpler, wastes some data.",
      "Check diversity: correlation of members' errors should be low; compare the ensemble against the best single model with the same CV folds.",
    ],
    whenToUse: [
      "Tabular problems where accuracy matters more than simplicity",
      "A single model is unstable (high variance) — use bagging",
      "A single model underfits (high bias) — use boosting",
      "You have several good, different models (e.g. boosted trees + logistic regression + KNN) — use voting/stacking",
    ],
    whenToAvoid: [
      "Strict interpretability or regulatory constraints requiring a single transparent model",
      "Tight latency/memory budgets (every member must run at prediction time)",
      "The gain over the best single model is within CV noise — keep it simple",
    ],
    pros: [
      "Usually the most accurate approach for tabular data",
      "More robust and stable predictions",
      "Flexible: can mix any model types",
    ],
    cons: [
      "Harder to explain and debug",
      "More training and inference cost; more things to maintain in production",
      "Stacking/blending are easy to implement with data leakage",
    ],
    math: {
      formulas: [
        { label: 'Bias–variance decomposition of squared error', tex: String.raw`\mathbb{E}\big[(y-\hat f(x))^2\big] = \text{Bias}^2 + \text{Variance} + \sigma^2_{\text{noise}}` },
        { label: 'Variance of an average of B models with correlation ρ', tex: String.raw`\operatorname{Var}\Big(\tfrac1B\textstyle\sum_b \hat f_b\Big) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2` },
        { label: 'Majority vote of B independent classifiers, each correct with p > 0.5', tex: String.raw`P(\text{vote correct}) = \sum_{k > B/2} \binom{B}{k} p^k (1-p)^{B-k}` },
      ],
      symbols: [
        [String.raw`\rho`, 'correlation between members’ predictions — diversity means low ρ'],
        [String.raw`\sigma^2`, 'variance of a single member'],
        ['p', 'accuracy of each independent voter'],
      ],
      notes: "With 25 independent voters each 60% accurate, majority voting is right about 85% of the time — but only if their errors are independent. Real models are correlated, so gains are smaller.",
    },
    example: "A credit-card issuer predicting default tries: LightGBM (ROC-AUC 0.842), logistic regression with engineered ratios (0.821) and a KNN on behaviour embeddings (0.80). Soft voting reaches 0.846; stacking with a logistic meta-model reaches 0.851 on the same 5 folds. The team ships stacking only after confirming the +0.009 gain is consistent across folds and the extra 15 ms latency is acceptable.",
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, flip_y=0.03, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
models = {
    "Single tree": DecisionTreeClassifier(random_state=42),
    "Bagging (100 trees)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=42),
    "Boosting (GB)": GradientBoostingClassifier(n_estimators=150, random_state=42),
    "Soft voting": VotingClassifier([("rf", RandomForestClassifier(n_estimators=150, random_state=42)), ("lr", lr)], voting="soft"),
    "Stacking": StackingClassifier([("rf", RandomForestClassifier(n_estimators=150, random_state=42)), ("lr", lr)],
                                   final_estimator=LogisticRegression(), cv=5),
}
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv, scoring="roc_auc")
    print(f"{name:20s} ROC-AUC = {s.mean():.3f} ± {s.std():.3f}")`,
    output: "Prints cross-validated ROC-AUC for each approach: the single tree is lowest (≈ 0.75); bagging, boosting and stacking jump to ≈ 0.91–0.92; soft voting lands lower (≈ 0.88) because equal-weight averaging with a weaker linear model drags the forest down — combining is not automatically better, which is exactly why stacking learns the weights.",
    pitfalls: [
      "Combining near-identical models (three XGBoosts with different seeds) and expecting big gains — diversity matters",
      "Fitting a stacking/blending meta-model on in-sample base predictions (leakage)",
      "Not comparing against the best single model with the same CV splits",
      "Ignoring latency and maintenance cost of many models in production",
    ],
    related: ['bagging', 'boosting', 'stacking', 'voting', 'blending', 'random-forest', 'bias-variance-tradeoff'],
    next: ['bagging', 'boosting', 'stacking'],
    nextText: "Dive into bagging (variance) and boosting (bias) first, then stacking for combining diverse models.",
    advanced: "Diversity can be created by data (bootstrap, row/column subsampling), by algorithm (trees vs linear vs kNN), by features (different feature sets) or by hyperparameters/seeds. Negative correlation learning and Caruana's ensemble selection (greedy forward selection of models on a validation set) are further techniques used in AutoML systems such as auto-sklearn.",
  },

  'bagging': {
    summary: "Bootstrap aggregating: train the same model on many bootstrap resamples in parallel and average (regression) or vote (classification) to cut variance.",
    simple: "Bagging makes an unstable model stable. You create, say, 100 new training sets by sampling rows with replacement from the original (some rows appear twice, some not at all), train one model on each, and average their predictions. Wobbly models like deep decision trees or KNN with small k become much more reliable. BaggingClassifier and BaggingRegressor in scikit-learn wrap any estimator.",
    why: "High-variance models change a lot when the training data changes slightly. Averaging many such models trained on different resamples smooths out those fluctuations while keeping their low bias. Bagging (Breiman, 1996) is the foundation of Random Forest.",
    how: [
      "Pick a base estimator (default: a fully grown decision tree) and the number of estimators B.",
      "For b = 1..B, draw a bootstrap sample of size n (or max_samples) with replacement; optionally also sample a subset of features (max_features, bootstrap_features).",
      "Train the base estimator on each sample independently — trivially parallel (n_jobs).",
      "BaggingRegressor: average the B predictions.",
      "BaggingClassifier: average predicted probabilities (or majority vote if the base model has no predict_proba).",
      "Rows not drawn for estimator b are its out-of-bag (OOB) rows; aggregating OOB predictions gives a free validation score.",
    ],
    whenToUse: [
      "Base model has low bias but high variance (deep trees, KNN with small k, unpruned models)",
      "You want a parallel, robust ensemble with minimal tuning",
      "Bagging a non-tree model (e.g. SVM on subsamples for speed, or neural nets)",
    ],
    whenToAvoid: [
      "Base model is stable/high-bias (linear regression, Naive Bayes) — averaging adds little",
      "You need the bias reduction of boosting",
      "Trees specifically — use Random Forest, which adds feature subsampling at each split",
    ],
    pros: [
      "Reduces variance without increasing bias much",
      "Embarrassingly parallel",
      "OOB estimate for free",
      "Works with any estimator; hard to overfit by adding estimators",
    ],
    cons: [
      "Does not fix underfitting",
      "B times the training/prediction cost and memory",
      "Loses interpretability of the base model",
      "Trees remain correlated — Random Forest usually does better for trees",
    ],
    math: {
      formulas: [
        { label: 'Bagged regressor', tex: String.raw`\hat f_{\text{bag}}(x) = \frac{1}{B}\sum_{b=1}^{B} \hat f^{*b}(x)` },
        { label: 'Bagged classifier (probability averaging)', tex: String.raw`\hat p_k(x) = \frac{1}{B}\sum_{b=1}^{B} \hat p_k^{*b}(x)` },
        { label: 'Variance with correlated members', tex: String.raw`\operatorname{Var}(\hat f_{\text{bag}}) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2` },
      ],
      symbols: [
        [String.raw`\hat f^{*b}`, 'model trained on the b-th bootstrap sample'],
        ['B', 'n_estimators'],
        [String.raw`\rho`, 'correlation between bootstrap models'],
      ],
      notes: "Each bootstrap sample contains about 63.2% of the unique original rows; the remaining ~36.8% are out-of-bag for that model.",
    },
    example: "A hospital in Delhi predicts 30-day readmission with 4,000 patient records. A single deep tree's CV ROC-AUC swings between 0.66 and 0.74 across folds. BaggingClassifier with 200 trees gives 0.78 ± 0.01 — stable enough for clinicians to trust. A BaggingRegressor around KNN predicts length of stay (days).",
    code: String.raw`from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold

X, y = make_classification(n_samples=2000, n_features=20, n_informative=6, flip_y=0.05, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
tree = DecisionTreeClassifier(random_state=42)
bag = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=200, max_samples=0.8,
                        oob_score=True, n_jobs=-1, random_state=42)
for name, m in [("Single tree", tree), ("Bagged trees", bag)]:
    s = cross_val_score(m, X, y, cv=cv, scoring="roc_auc")
    print(f"{name:13s} ROC-AUC = {s.mean():.3f}  (fold std {s.std():.3f})")
bag.fit(X, y)
print(f"OOB accuracy: {bag.oob_score_:.3f}")

Xr, yr = make_regression(n_samples=1500, n_features=8, noise=15, random_state=42)
knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3))
bagknn = BaggingRegressor(estimator=knn, n_estimators=50, max_samples=0.7, random_state=42)
for name, m in [("KNN", knn), ("Bagged KNN", bagknn)]:
    rmse = -cross_val_score(m, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
    print(f"{name:11s} CV RMSE = {rmse:.1f}")`,
    output: "Shows bagged trees with much higher ROC-AUC (≈ 0.93 vs ≈ 0.80) and smaller fold-to-fold spread than one tree, an OOB accuracy consistent with CV, and a lower RMSE for bagged KNN than plain KNN with k=3.",
    pitfalls: [
      "Bagging a stable model and expecting a big improvement",
      "Using the old `base_estimator` argument (renamed to `estimator`)",
      "Forgetting to put scaling inside the base pipeline when bagging distance-based models",
    ],
    related: ['random-forest', 'extra-trees', 'boosting', 'ensemble-learning', 'bias-variance-tradeoff', 'decision-tree'],
    next: ['random-forest', 'boosting'],
    nextText: "For trees, Random Forest is bagging plus feature randomness; if your model underfits, try boosting instead.",
    advanced: "Variants: Pasting (sampling without replacement, bootstrap=False), Random Subspaces (bootstrap_features=True, sample features only), Random Patches (both). Bagging also helps unstable selection procedures (e.g. bagged Lasso = stability selection).",
    mathConcepts: ['bias-variance-tradeoff', 'variance-std', 'covariance', 'probability-distributions'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Average many copies of one model trained on bootstrap resamples to reduce variance.',
      dataTypes: 'Whatever the base estimator accepts',
      dataRequirements: 'Hundreds of rows upwards; benefit grows with base-model instability',
      scaling: 'not-needed',
      scalingNote: 'Bagging itself is scale-free; scale only if the base estimator needs it (KNN, SVM) — put the scaler inside the base pipeline.',
      assumptions: ['Base model has low bias / high variance', 'Rows i.i.d. (bootstrap assumes exchangeable rows)'],
      hyperparams: [
        ['estimator', 'Base model; unstable models benefit most.'],
        ['n_estimators', 'More = lower variance, more cost; no overfitting from more estimators.'],
        ['max_samples', 'Fraction of rows per estimator. Lower → more diversity but weaker members.'],
        ['max_features', 'Fraction of features per estimator (random subspaces).'],
        ['bootstrap / bootstrap_features', 'Sample rows/features with replacement or not.'],
        ['oob_score', 'Compute out-of-bag validation score.'],
      ],
      complexity: 'B × base-model cost, parallel; prediction B × base prediction',
      overfitting: 'Low — reduces the variance of the base model',
      evaluation: 'K-fold CV (or OOB score) with the task metric; compare fold std against the single model',
      trainSpeed: 3, predictSpeed: 3, interpretability: 2,
      library: 'sklearn.ensemble.BaggingClassifier / BaggingRegressor',
    },
  },

  'boosting': {
    summary: "Ensemble that trains weak learners sequentially, each one correcting the errors of the combined model so far — mainly reduces bias.",
    simple: "Boosting builds a strong model from many weak ones by learning from mistakes. Model 1 makes predictions; model 2 focuses on the rows model 1 got wrong; model 3 on what is still wrong, and so on. The final prediction is a weighted sum of all of them. AdaBoost does this by re-weighting rows; gradient boosting (and XGBoost, LightGBM, CatBoost) does it by fitting each new tree to the gradient of the loss.",
    why: "Simple models (stumps, shallow trees) underfit: high bias. Boosting adds them up in a stage-wise fashion so the ensemble can represent complex functions, achieving low bias. With shrinkage (learning rate) and subsampling it also controls variance, which is why boosted trees are the strongest general-purpose tabular models.",
    how: [
      "Start with a simple prediction (constant, or uniform row weights).",
      "Fit a weak learner to what the current ensemble gets wrong: re-weighted rows (AdaBoost) or pseudo-residuals = negative gradients (gradient boosting).",
      "Decide how much this learner counts: α_m from its error (AdaBoost) or a learning rate ν times an optimal step (gradient boosting).",
      "Add it to the ensemble: F_m = F_{m-1} + ν·h_m.",
      "Repeat for M rounds; monitor a validation set and stop early when it stops improving.",
      "Predict with the weighted sum (regression) or pass the sum through sigmoid/softmax (classification).",
    ],
    whenToUse: [
      "Tabular classification/regression where you want the best accuracy",
      "Base models underfit (high bias)",
      "Data is reasonably clean, with enough rows to estimate many small corrections",
    ],
    whenToAvoid: [
      "Very noisy labels (boosting chases noise, especially AdaBoost)",
      "Training must be fully parallel across learners",
      "Extremely small data where a regularised linear model is safer",
    ],
    pros: [
      "Top accuracy on tabular data",
      "Flexible losses (log-loss, squared, absolute, quantile, ranking, Poisson)",
      "Feature importance and SHAP support; native missing/categorical handling in modern libraries",
    ],
    cons: [
      "Sequential training; more sensitive to hyperparameters than bagging",
      "Can overfit if too many rounds with a high learning rate",
      "Less interpretable than a single model",
    ],
    math: {
      formulas: [
        { label: 'Forward stage-wise additive model', tex: String.raw`F_M(x) = F_0(x) + \sum_{m=1}^{M} \nu\, h_m(x)` },
        { label: 'Stage-wise fitting (gradient view)', tex: String.raw`h_m = \arg\min_h \sum_{i=1}^{n}\big(r_{im} - h(x_i)\big)^2,\quad r_{im} = -\frac{\partial L(y_i, F_{m-1}(x_i))}{\partial F_{m-1}(x_i)}` },
        { label: 'AdaBoost (exponential loss)', tex: String.raw`L(y, F) = e^{-yF},\qquad w_i \propto e^{-y_i F_{m-1}(x_i)}` },
      ],
      symbols: [
        [String.raw`\nu`, 'learning rate (shrinkage)'],
        ['h_m', 'weak learner at round m'],
        ['r_{im}', 'pseudo-residual of row i at round m'],
      ],
      notes: "Bagging averages independent models (variance ↓); boosting adds dependent models stage-wise (bias ↓). Shrinkage ν < 1 plus subsampling gives boosting its variance control.",
    },
    example: "A two-wheeler insurer predicting claim probability compares a depth-3 tree (AUC 0.70, clearly underfitting) with gradient boosting of 400 depth-3 trees at learning rate 0.05 (AUC 0.81). The validation curve shows AUC rising until ~350 rounds and then flattening — early stopping picks 360 trees.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

X, y = make_classification(n_samples=4000, n_features=20, n_informative=10, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

stump = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr)
print(f"Single stump AUC: {roc_auc_score(y_val, stump.predict_proba(X_val)[:, 1]):.3f}")

gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=3, random_state=42).fit(X_tr, y_tr)
aucs = [roc_auc_score(y_val, p[:, 1]) for p in gb.staged_predict_proba(X_val)]
for m in [1, 10, 50, 150, 300]:
    print(f"Gradient boosting after {m:3d} trees: validation AUC = {aucs[m - 1]:.3f}")
print(f"Best number of trees on validation: {int(np.argmax(aucs)) + 1}")

ada = AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=42).fit(X_tr, y_tr)
print(f"AdaBoost (300 stumps) AUC: {roc_auc_score(y_val, ada.predict_proba(X_val)[:, 1]):.3f}")`,
    output: "Shows a single stump around AUC 0.7, then gradient boosting climbing steadily (≈ 0.80 → 0.97) as trees are added — bias reduction in action — the round with the best validation AUC, and AdaBoost's AUC for comparison.",
    pitfalls: [
      "Choosing the number of rounds on the test set",
      "Using strong base learners (deep trees) with a high learning rate — fast overfitting",
      "Assuming boosting is robust to label noise like bagging is",
    ],
    related: ['gradient-boosting', 'adaboost', 'xgboost', 'lightgbm', 'catboost', 'hist-gradient-boosting', 'bagging', 'bias-variance-tradeoff'],
    next: ['gradient-boosting', 'xgboost', 'lightgbm'],
    nextText: "Learn gradient boosting in depth, then pick a production library: XGBoost, LightGBM or CatBoost.",
    advanced: "Boosting can be seen as functional gradient descent (Mason et al., Friedman). Modern libraries use second-order (Newton) steps with hessians, explicit regularisation of tree complexity, and column/row subsampling. The margin theory (Schapire et al.) explains why AdaBoost's test error can keep falling after training error hits zero.",
    mathConcepts: ['gradient-descent', 'gradients', 'loss-functions', 'learning-rate', 'bias-variance-tradeoff', 'empirical-risk-minimization'],
    algo: {
      tasks: ['classification', 'regression', 'ranking'],
      family: 'ensemble',
      principle: 'Add weak learners sequentially, each fitted to the current ensemble’s errors (weights or gradients), shrunk by a learning rate.',
      dataTypes: 'Numerical; categoricals via encoding or native support (LightGBM, CatBoost, HistGB)',
      dataRequirements: 'Hundreds of rows upwards; shines on 10k+ rows',
      scaling: 'not-needed',
      scalingNote: 'Standard boosting uses tree base learners that split on per-feature thresholds, so scale is irrelevant.',
      assumptions: ['Differentiable loss (gradient boosting)', 'Labels not dominated by noise', 'Weak learner better than chance'],
      hyperparams: [
        ['n_estimators', 'Rounds; choose by early stopping. Too many with high LR → overfit.'],
        ['learning_rate', 'Shrinkage. Lower = better generalisation, more rounds.'],
        ['base learner depth / leaves', 'Interaction order. Too shallow → underfit; too deep → overfit.'],
        ['subsample / colsample', 'Stochastic boosting regularisation.'],
      ],
      complexity: 'Sequential: M × weak-learner cost; prediction O(M · depth)',
      overfitting: 'Moderate; controlled with learning rate, depth, subsampling and early stopping',
      evaluation: 'Validation curve over rounds + K-fold CV with ROC-AUC/log loss or RMSE/MAE',
      trainSpeed: 3, predictSpeed: 4, interpretability: 2,
      library: 'sklearn.ensemble.GradientBoosting* / HistGradientBoosting* / AdaBoost*; xgboost; lightgbm; catboost',
    },
  },

  'stacking': {
    summary: "Train diverse base models, feed their cross-validated (out-of-fold) predictions to a meta-model that learns how best to combine them.",
    simple: "Stacking lets a model decide how much to trust each of your other models. You train several different base models (say LightGBM, logistic regression and KNN). Then, using cross-validation, you collect each base model's predictions on rows it did not see during training. A simple meta-model (often logistic or ridge regression) learns from those predictions which model to trust and when. StackingClassifier and StackingRegressor in scikit-learn do this for you.",
    why: "Voting gives every model a fixed, equal say. But one model may be better on some regions and another elsewhere, or one may be systematically over-confident. A learned combiner can exploit that. The catch is leakage: if the meta-model were trained on base predictions for rows the base models were trained on, it would learn to trust over-fitted models. Out-of-fold predictions fix that.",
    how: [
      "Choose diverse base estimators (different algorithm families or feature views).",
      "Split training data into K folds. For each fold, train every base model on the other K−1 folds and predict the held-out fold — this is cross_val_predict.",
      "Stack these out-of-fold predictions (probabilities for classifiers via stack_method='auto'/'predict_proba') into a new feature matrix of shape n × (number of models).",
      "Train the final_estimator (meta-model) on that matrix with the true labels; passthrough=True also gives it the original features.",
      "Refit each base model on the FULL training data for use at prediction time.",
      "To predict: get base predictions on new rows, feed them to the meta-model.",
      "Evaluate the whole stack with an outer cross-validation (the inner cv is part of fitting).",
    ],
    whenToUse: [
      "You have several strong, diverse models with comparable accuracy",
      "Competitions or high-value problems where a +0.5–1% gain matters",
      "Base models clearly excel on different subsets of the data",
    ],
    whenToAvoid: [
      "Base models are highly correlated (e.g. three gradient-boosting libraries with similar settings)",
      "Small data — the extra layer adds variance and the CV cost is high",
      "Latency, explainability or maintenance constraints",
    ],
    pros: [
      "Often beats the best single model and simple voting",
      "Learns weights automatically; can model when to trust which model",
      "scikit-learn handles out-of-fold logic correctly",
    ],
    cons: [
      "K+1 fits per base model: expensive",
      "Complex to deploy, monitor and explain",
      "Easy to leak if implemented by hand incorrectly",
      "Gains are often small and must be verified with outer CV",
    ],
    math: {
      formulas: [
        { label: 'Out-of-fold base prediction for row i in fold k', tex: String.raw`z_{ij} = \hat f_j^{(-k)}(x_i),\qquad i \in \text{fold } k` },
        { label: 'Meta-model trained on stacked predictions', tex: String.raw`\hat g = \arg\min_g \sum_{i=1}^{n} L\big(y_i,\ g(z_{i1},\dots,z_{iJ})\big)` },
        { label: 'Final prediction', tex: String.raw`\hat y(x) = \hat g\big(\hat f_1(x), \dots, \hat f_J(x)\big)` },
      ],
      symbols: [
        [String.raw`\hat f_j^{(-k)}`, 'base model j trained without fold k'],
        ['J', 'number of base models'],
        [String.raw`\hat g`, 'meta-model (final_estimator)'],
      ],
      notes: "Because z_ij comes from a model that never saw row i, the meta-model sees realistic, test-like base predictions — this is exactly what cross_val_predict provides.",
    },
    example: "A used-car marketplace in Bengaluru predicts resale price (₹) for 60,000 listings. LightGBM (RMSE ₹58k), a Ridge model on log-price with engineered age/km features (₹71k) and a KNN on similar listings (₹69k) are stacked with a RidgeCV meta-model: RMSE ₹54k. The meta-model weights show LightGBM dominates but KNN helps on rare luxury models.",
    code: String.raw`from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.ensemble import StackingClassifier, StackingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold

X, y = load_breast_cancer(return_X_y=True)
base = [
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))),
]
stack = StackingClassifier(estimators=base, final_estimator=LogisticRegression(),
                           cv=5, stack_method="predict_proba", n_jobs=-1)
outer = StratifiedKFold(5, shuffle=True, random_state=42)   # outer CV evaluates the whole stack
for name, m in base + [("STACK", stack)]:
    s = cross_val_score(m, X, y, cv=outer, scoring="roc_auc")
    print(f"{name:5s} ROC-AUC = {s.mean():.4f}")

stack.fit(X, y)
print("Meta-model weights (rf, lr, knn):", stack.final_estimator_.coef_.round(2))

Xr, yr = make_regression(n_samples=1000, n_features=10, noise=20, random_state=42)
sreg = StackingRegressor([("rf", RandomForestRegressor(n_estimators=100, random_state=42)),
                          ("svr", make_pipeline(StandardScaler(), SVR(C=100)))],
                         final_estimator=RidgeCV(), cv=5)
rmse = -cross_val_score(sreg, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"StackingRegressor CV RMSE: {rmse:.1f}")`,
    output: "Prints outer-CV ROC-AUC of each base model and of the stack (≈ 0.99, at least as good as the best base model), the meta-model's learned weights on each base model's probability, and the CV RMSE of a StackingRegressor.",
    pitfalls: [
      "Hand-rolled stacking that trains the meta-model on in-sample base predictions (severe leakage, over-trusts overfit models)",
      "Using a complex meta-model (deep boosting) — a simple linear/logistic meta-model is usually best",
      "Reporting the inner-CV score as the final score — evaluate the stack with an outer CV or a held-out test set",
      "Fitting preprocessing outside the base pipelines (leaks across folds)",
    ],
    related: ['blending', 'voting', 'ensemble-learning', 'cross-validation', 'data-leakage', 'nested-cv'],
    next: ['model-comparison', 'cv-scores'],
    nextText: "Compare the stack with its best base model across the same folds and check the gain is significant.",
    advanced: "With time-series data, out-of-fold predictions must come from forward-chaining splits (TimeSeriesSplit), which scikit-learn's StackingClassifier does not support directly — generate OOF predictions manually. Multi-level stacks (stacks of stacks) were popular in Kaggle but rarely justified in production. `passthrough=True` lets the meta-model use original features to learn region-dependent weights.",
    mathConcepts: ['loss-functions', 'empirical-risk-minimization', 'bias-variance-tradeoff', 'overfitting'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'A meta-model learns to combine base models using their out-of-fold (cross_val_predict) predictions.',
      dataTypes: 'Whatever the base estimators accept',
      dataRequirements: 'Medium to large data (thousands of rows+) so out-of-fold predictions are reliable',
      scaling: 'not-needed',
      scalingNote: 'Stacking itself needs no scaling; scale inside each base pipeline that requires it (SVM, KNN, linear).',
      assumptions: ['Base models are diverse', 'Out-of-fold predictions resemble test-time predictions (i.i.d. folds)'],
      hyperparams: [
        ['estimators', 'List of diverse base models.'],
        ['final_estimator', 'Meta-model; keep it simple (LogisticRegression / RidgeCV).'],
        ['cv', 'Folds for out-of-fold predictions. Too few → noisy meta-features; more → slower.'],
        ['stack_method', "'auto' / 'predict_proba' / 'decision_function' / 'predict'."],
        ['passthrough', 'Also give original features to the meta-model.'],
      ],
      complexity: 'Roughly (K + 1) × sum of base-model costs + meta-model; prediction = sum of base predictions',
      overfitting: 'Moderate: meta-model can overfit with few rows or many correlated base models',
      evaluation: 'Outer K-fold CV or held-out test set comparing the stack to the best base model',
      trainSpeed: 1, predictSpeed: 2, interpretability: 1,
      library: 'sklearn.ensemble.StackingClassifier / StackingRegressor',
    },
  },

  'voting': {
    summary: "Combine independently trained, different models by majority vote (hard) or by averaging their predicted probabilities (soft); VotingClassifier/Regressor.",
    simple: "Voting is the simplest way to combine models: ask each model and go with the crowd. In hard voting each classifier gets one vote and the majority class wins. In soft voting you average the predicted probabilities and pick the class with the highest average, so confident models count more. VotingRegressor simply averages numeric predictions. You can also give better models bigger weights.",
    why: "Training one model per family (trees, linear, distance-based) gives errors that are partly independent. Averaging them reduces variance and smooths out each model's quirks without the cost and leakage risk of stacking.",
    how: [
      "Train several different models on the same training data (VotingClassifier fits them for you).",
      "Hard voting: each model predicts a class; output the most common class (ties broken by order).",
      "Soft voting: average the predict_proba outputs (optionally weighted) and take the argmax — requires every model to output probabilities.",
      "VotingRegressor: average (or weighted-average) the predictions.",
      "Choose weights by cross-validation if one model is clearly stronger; otherwise use equal weights.",
    ],
    whenToUse: [
      "You already have a few good, diverse models with similar performance",
      "A quick, low-risk ensemble with no meta-model to overfit",
      "Small data where stacking's extra layer is too noisy",
    ],
    whenToAvoid: [
      "One model is much better than the others — voting can drag it down",
      "Models are near-duplicates (no diversity)",
      "Hard voting when probabilities are available — soft voting is usually better",
    ],
    pros: [
      "Simple, transparent combination; no extra training layer",
      "Reduces variance; robust",
      "Weights are easy to explain to stakeholders",
    ],
    cons: [
      "Fixed weights cannot adapt to where each model is good",
      "Soft voting needs reasonably calibrated probabilities",
      "Inference cost of all members",
    ],
    math: {
      formulas: [
        { label: 'Hard voting', tex: String.raw`\hat y = \operatorname{mode}\{h_1(x), \dots, h_J(x)\}` },
        { label: 'Soft (weighted) voting', tex: String.raw`\hat y = \arg\max_k \sum_{j=1}^{J} w_j\, \hat p_{jk}(x)` },
        { label: 'Voting regressor', tex: String.raw`\hat y = \frac{\sum_j w_j \hat f_j(x)}{\sum_j w_j}` },
      ],
      symbols: [
        ['h_j', 'class predicted by model j'],
        [String.raw`\hat p_{jk}`, 'probability of class k from model j'],
        ['w_j', 'weight of model j'],
      ],
      notes: "Soft voting uses confidence information, so a model that is 95% sure counts more than one that is 51% sure — usually better than hard voting when probabilities are calibrated.",
    },
    example: "An HR-analytics team predicting employee attrition has Random Forest (F1 0.61), logistic regression (0.58) and SVC (0.59). Soft voting with weights [2, 1, 1] reaches F1 0.64 and is easy to explain to HR: \"three models vote, the forest counts double\".",
    code: String.raw`from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import VotingClassifier, VotingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold

X, y = make_classification(n_samples=1500, n_features=20, n_informative=8, flip_y=0.05, random_state=42)
members = [
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("svc", make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))),
]
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, m in members + [("hard vote", VotingClassifier(members, voting="hard")),
                          ("soft vote", VotingClassifier(members, voting="soft", weights=[2, 1, 1]))]:
    print(f"{name:9s} F1 = {cross_val_score(m, X, y, cv=cv, scoring='f1').mean():.3f}")

Xr, yr = make_regression(n_samples=1000, n_features=10, noise=20, random_state=42)
vr = VotingRegressor([("rf", RandomForestRegressor(n_estimators=100, random_state=42)), ("ridge", Ridge())])
print(f"VotingRegressor CV RMSE: {-cross_val_score(vr, Xr, yr, cv=5, scoring='neg_root_mean_squared_error').mean():.1f}")`,
    output: "Prints cross-validated F1 for each member and for hard and soft voting. Here the Random Forest (≈ 0.87) is still slightly better than the soft vote (≈ 0.86) because the logistic member is much weaker (≈ 0.74) — a realistic reminder to verify voting gains with CV and to down-weight or drop weak members. Also prints the CV RMSE of a VotingRegressor.",
    pitfalls: [
      "Soft voting with uncalibrated probabilities (e.g. SVC without probability=True, or wildly over-confident models)",
      "Including a weak model with equal weight — it can lower the ensemble score",
      "Tuning weights on the test set",
    ],
    related: ['stacking', 'blending', 'ensemble-learning', 'model-calibration', 'random-forest', 'logistic-regression'],
    next: ['stacking', 'model-comparison'],
    nextText: "If fixed weights are not enough, let a meta-model learn them with stacking; confirm gains with model comparison.",
    advanced: "Averaging probabilities is a special case of stacking with a fixed linear meta-model. Rank-averaging (average the ranks of scores) is a robust alternative when members' probability scales differ, common for AUC-optimised competitions.",
    mathConcepts: ['probability-distributions', 'central-tendency', 'bias-variance-tradeoff', 'variance-std'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Combine independently trained different models by majority vote or (weighted) average of probabilities/predictions.',
      dataTypes: 'Whatever the member estimators accept',
      dataRequirements: 'Any size; members should be individually decent',
      scaling: 'not-needed',
      scalingNote: 'The voter does not use features directly; scale inside the pipelines of members that need it.',
      assumptions: ['Members are diverse and individually better than chance', 'Soft voting: probabilities are roughly calibrated'],
      hyperparams: [
        ['estimators', 'The member models.'],
        ['voting', "'hard' (majority) or 'soft' (average probabilities)."],
        ['weights', 'Relative importance per member; tune with CV.'],
      ],
      complexity: 'Sum of member costs (parallel with n_jobs); prediction = sum of member predictions',
      overfitting: 'Low — no extra learned layer beyond optional weights',
      evaluation: 'K-fold CV comparing the voter with each member on the same folds',
      trainSpeed: 3, predictSpeed: 3, interpretability: 2,
      library: 'sklearn.ensemble.VotingClassifier / VotingRegressor',
    },
  },

  'blending': {
    summary: "A simpler stacking: base models train on one part of the data, a meta-model learns to combine their predictions on a separate holdout set.",
    simple: "Blending is stacking without cross-validation. You split the training data into two parts. Base models are trained on part A and predict part B (the blend set). The meta-model is then trained on those part-B predictions. Because the base models never saw part B, there is no leakage — but each model learns from less data.",
    why: "Stacking with K-fold out-of-fold predictions is expensive (K+1 fits per base model) and fiddly for custom pipelines or time series. Blending needs just one extra holdout, is easy to implement by hand and is naturally leak-free if the split is done correctly.",
    how: [
      "Split the data: train (e.g. 60%), blend/holdout (20%) and test (20%) — use a time split if data is temporal.",
      "Train each base model on the train part only.",
      "Predict the blend set with every base model → a small matrix of meta-features.",
      "Train the meta-model (logistic/linear regression) on blend-set meta-features and true labels.",
      "Optionally retrain base models on train + blend for final use (keeping the meta-model as is — a slight distribution mismatch to be aware of).",
      "Evaluate the whole pipeline on the untouched test set.",
    ],
    whenToUse: [
      "Large datasets where a 10–20% holdout is plenty",
      "Time-series or grouped data where a single forward holdout is the natural validation",
      "Quick prototypes with heterogeneous models/tools that are hard to wrap in StackingClassifier",
    ],
    whenToAvoid: [
      "Small data — the meta-model is trained on too few rows and base models lose training data",
      "When StackingClassifier/Regressor is easy to use (better use of data)",
    ],
    pros: [
      "Simple and fast — one fit per base model",
      "Leak-free by construction when the holdout is kept separate",
      "Works naturally with time-ordered holdouts",
    ],
    cons: [
      "Wastes data: base models do not train on the blend set, meta-model sees only the blend set",
      "Meta-model is noisier than with full out-of-fold predictions",
      "Results depend on one particular split",
    ],
    math: {
      formulas: [
        { label: 'Meta-features on the blend set', tex: String.raw`z_{ij} = \hat f_j^{\text{train}}(x_i),\qquad i \in \mathcal{D}_{\text{blend}}` },
        { label: 'Meta-model', tex: String.raw`\hat g = \arg\min_g \sum_{i\in\mathcal{D}_{\text{blend}}} L\big(y_i, g(z_{i1},\dots,z_{iJ})\big)` },
      ],
      symbols: [
        [String.raw`\mathcal{D}_{\text{blend}}`, 'holdout (blend) set unseen by base models'],
        [String.raw`\hat f_j^{\text{train}}`, 'base model j trained on the train part only'],
      ],
      notes: "Stacking uses every training row as a meta-training row (via K folds); blending uses only the holdout rows — a bias-for-simplicity trade.",
    },
    example: "A ride-hailing company forecasts surge-zone demand with 30M rows. Base models (LightGBM, a linear model with Fourier features, a seasonal-naive baseline) are trained on Jan–Sep, predict October (blend set), and a ridge meta-model learns weights on October. November is the untouched test month — a natural, leak-free, time-respecting blend.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

X, y = make_classification(n_samples=5000, n_features=20, n_informative=8, random_state=42)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_blend, y_train, y_blend = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)

bases = {
    "rf": RandomForestClassifier(n_estimators=200, random_state=42),
    "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
}
Z_blend, Z_test = [], []
for name, m in bases.items():
    m.fit(X_train, y_train)                          # base models never see the blend set
    Z_blend.append(m.predict_proba(X_blend)[:, 1])
    Z_test.append(m.predict_proba(X_test)[:, 1])
    print(f"{name:3s} test AUC = {roc_auc_score(y_test, Z_test[-1]):.3f}")
Z_blend, Z_test = np.column_stack(Z_blend), np.column_stack(Z_test)

meta = LogisticRegression().fit(Z_blend, y_blend)    # meta-model learns on the holdout only
print(f"Blend test AUC = {roc_auc_score(y_test, meta.predict_proba(Z_test)[:, 1]):.3f}")
print("Meta weights (rf, lr, knn):", meta.coef_.round(2))`,
    output: "Prints each base model's test AUC, the blended model's test AUC (typically matching or slightly above the best base model), and the learned meta-model weights.",
    pitfalls: [
      "Training base models on the blend set too, then fitting the meta-model on their in-sample predictions — leakage",
      "Evaluating on the blend set instead of a separate test set",
      "Random blend split on time-series data — use a later time period",
    ],
    related: ['stacking', 'voting', 'ensemble-learning', 'train-val-test-split', 'data-leakage', 'time-based-split'],
    next: ['model-comparison', 'stacking'],
    nextText: "Compare the blend with the best single model on the test set; switch to full stacking if data is limited.",
    advanced: "The term comes from the Netflix Prize, where teams blended hundreds of models on a 'probe' holdout set. A common hybrid: produce out-of-fold predictions on the training set for some models (stacking) and holdout predictions for expensive models (blending).",
    mathConcepts: ['loss-functions', 'empirical-risk-minimization', 'overfitting', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Fit a meta-model on base-model predictions for a holdout set that the base models never trained on.',
      dataTypes: 'Whatever the base models accept',
      dataRequirements: 'Large datasets (the blend set must itself be big enough to train the meta-model)',
      scaling: 'not-needed',
      scalingNote: 'Scale only inside base pipelines that need it; the meta-features are already probabilities/predictions.',
      assumptions: ['Blend set is representative of future data', 'Base models are diverse'],
      hyperparams: [
        ['blend set size', 'Too small → noisy meta-model; too large → weaker base models. 10–25% typical.'],
        ['meta-model', 'Keep it simple and regularised.'],
        ['base models', 'Diverse families or feature sets.'],
      ],
      complexity: 'One fit per base model + meta-model fit',
      overfitting: 'Low–moderate; meta-model can overfit a small blend set',
      evaluation: 'Untouched test set (or forward-in-time period) comparing blend vs best single model',
      trainSpeed: 3, predictSpeed: 2, interpretability: 2,
      library: 'Manual (numpy + any estimators); no dedicated sklearn class',
    },
  },
};
