// Stage 6 — Tree models & boosting (Classifier + Regressor variants)
export default {
  's6-clf-trees': {
    summary: "Decision trees and tree ensembles (bagging and boosting) — the default, strongest family for non-linear tabular data.",
    simple: "Tree models split the data with simple yes/no questions such as \"income > ₹50,000?\". One tree is easy to read but unstable; forests average many trees to cut variance, and boosting adds small trees one after another to fix the previous errors. Start with a Random Forest as a robust baseline, then try a gradient-boosting library (HistGradientBoosting, LightGBM, XGBoost, or CatBoost when you have many categorical columns) for the best accuracy. Use a single Decision Tree only when you must explain every rule.",
    why: "Most business datasets are tables with mixed numeric and categorical columns, non-linear effects and interactions. Trees capture these automatically, need no scaling and handle outliers well, which is why boosted trees win most tabular competitions.",
    whenToUse: ["Tabular data with non-linear relationships and interactions", "Mixed feature types, skewed distributions, outliers", "You want strong accuracy with little preprocessing"],
    whenToAvoid: ["Raw images, audio or long text (use deep learning or text features first)", "You must extrapolate beyond the training range (e.g. future prices far above history)"],
    related: ['decision-tree', 'random-forest', 'gradient-boosting', 'xgboost', 'lightgbm', 'catboost', 'ensemble-learning'],
    next: ['random-forest', 'hyperparameter-tuning'],
    nextText: "Fit a Random Forest baseline first, then tune a boosting model and compare with cross-validation.",
  },

  'decision-tree': {
    summary: "A flowchart of if/else feature splits learned from data; DecisionTreeClassifier predicts classes and DecisionTreeRegressor predicts numbers.",
    simple: "A decision tree plays a game of \"20 questions\" with your data. At each step it asks the single yes/no question (e.g. \"monthly_charges > ₹799?\") that best separates the rows, then repeats inside each branch until the groups are pure enough. To predict, a new row walks down the questions to a leaf: for classification the leaf returns the majority class (and class proportions as probabilities); for regression it returns the average target of the training rows in that leaf.",
    why: "Linear models assume a straight-line relationship. Trees discover thresholds and interactions automatically (\"young AND prepaid customers churn\"), work on raw unscaled features, and produce rules a business user can read. They are also the building block of Random Forest, Extra Trees and all gradient-boosting libraries, so understanding one tree explains the whole family.",
    how: [
      "Start with all training rows in a single root node.",
      "For every feature and every candidate threshold, split the rows into left (≤ threshold) and right (> threshold).",
      "Score each split by how much it reduces impurity: Gini or entropy for classification, squared error (variance) for regression.",
      "Pick the split with the largest impurity decrease (information gain) — this is a greedy, one-step-ahead choice.",
      "Recurse on each child until a stopping rule fires: max_depth reached, fewer than min_samples_split rows, or a leaf already pure.",
      "Each leaf stores its prediction: class counts (classifier) or the mean target (regressor).",
      "Optionally prune: cost-complexity pruning (ccp_alpha) removes branches whose accuracy gain is not worth their extra leaves.",
      "Predict by sending a row down the tree — only depth-many comparisons, so prediction is very fast.",
    ],
    whenToUse: [
      "You need a model whose logic can be printed as rules for auditors, doctors or loan officers",
      "Quick exploratory model to discover important thresholds and interactions",
      "Small-to-medium tabular data with mixed feature types and no time for preprocessing",
      "As a building block to understand (or debug) forests and boosting",
    ],
    whenToAvoid: [
      "You need top accuracy — a single tree is almost always beaten by Random Forest or boosting",
      "Smooth relationships (a tree approximates a straight line with a staircase)",
      "Extrapolation: predictions are capped at values seen in training",
      "Very small data where tiny changes reshuffle the whole tree (high variance)",
    ],
    pros: [
      "Highly interpretable when shallow (depth ≤ 4): you can draw or print it",
      "No feature scaling, no linearity assumption; robust to outliers in the inputs",
      "Captures interactions and non-linear thresholds automatically",
      "Handles both classification and regression, and multi-output targets",
      "Fast to train and extremely fast to predict",
    ],
    cons: [
      "High variance: a slightly different sample can produce a completely different tree",
      "Overfits easily if grown to full depth (memorises noise)",
      "Axis-parallel splits struggle with diagonal boundaries",
      "Greedy splitting is not globally optimal",
      "Biased towards features with many possible split points (e.g. IDs, high-cardinality codes)",
    ],
    math: {
      formulas: [
        { label: 'Gini impurity of a node', tex: String.raw`G = 1 - \sum_{k=1}^{K} p_k^2` },
        { label: 'Entropy of a node', tex: String.raw`H = -\sum_{k=1}^{K} p_k \log_2 p_k` },
        { label: 'Information gain (impurity decrease) of a split', tex: String.raw`\Delta I = I(\text{parent}) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R)` },
        { label: 'Regression: variance (MSE) reduction', tex: String.raw`\Delta = \operatorname{MSE}(\text{parent}) - \frac{n_L}{n}\operatorname{MSE}(L) - \frac{n_R}{n}\operatorname{MSE}(R),\quad \operatorname{MSE}(S)=\frac{1}{|S|}\sum_{i\in S}(y_i-\bar y_S)^2` },
        { label: 'Cost-complexity pruning', tex: String.raw`R_\alpha(T) = R(T) + \alpha\,|T_{\text{leaves}}|` },
      ],
      symbols: [
        ['p_k', 'fraction of rows of class k in the node'],
        ['n_L, n_R', 'rows going to the left / right child; n = n_L + n_R'],
        [String.raw`\bar y_S`, 'mean target in node S (the regression leaf prediction)'],
        [String.raw`R(T)`, 'training error of tree T'],
        [String.raw`\alpha`, 'ccp_alpha: price paid per extra leaf'],
      ],
      notes: "Gini and entropy are both 0 for a pure node and largest when classes are evenly mixed (Gini 0.5, entropy 1 bit for two classes). In practice they choose almost the same splits; Gini is slightly faster because it avoids the logarithm.",
    },
    example: "A telecom operator in Pune wants a churn rule its call-centre staff can follow. A depth-3 DecisionTreeClassifier on 50,000 customers finds: \"contract = monthly AND tenure < 6 months AND complaints ≥ 2 → 68% churn\". The rules are printed and used directly as a retention script. Separately, a DecisionTreeRegressor predicts monthly data usage (GB) to size plans — useful for explaining tiers even though a Random Forest later gives lower RMSE.",
    code: String.raw`from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, mean_squared_error

# --- Classification ---
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {"max_depth": [2, 3, 4, 6, None], "min_samples_leaf": [1, 5, 20], "criterion": ["gini", "entropy"]},
    cv=5, scoring="roc_auc")
grid.fit(X_tr, y_tr)
clf = grid.best_estimator_
print("Best params:", grid.best_params_)
print(f"Test ROC-AUC: {roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]):.3f}")
print(export_text(clf, feature_names=list(X.columns), max_depth=2))

# --- Regression ---
Xr, yr = load_diabetes(return_X_y=True)
for depth in [2, 4, None]:
    reg = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=10, random_state=42)
    rmse = -cross_val_score(reg, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
    print(f"Regressor max_depth={depth}: CV RMSE = {rmse:.1f}")`,
    output: "Prints the best depth/leaf/criterion chosen by 5-fold CV (typically max_depth 4–6), a test ROC-AUC around 0.93–0.96, the top two levels of the tree as readable rules, and CV RMSE for three regressor depths (≈ 58–65) showing that limiting depth/leaf size matters.",
    pitfalls: [
      "Leaving max_depth=None and min_samples_leaf=1 — the tree memorises training data (100% train accuracy, poor test score)",
      "Reading too much into one tree's structure; re-train on a bootstrap sample and it can change completely",
      "Trusting impurity-based feature_importances_ for high-cardinality features — prefer permutation importance",
      "Label-encoding a nominal category with many levels creates fake order; OK for trees in practice but check with one-hot/target encoding",
      "Expecting probabilities to be calibrated — leaf proportions are coarse; calibrate if you need real probabilities",
    ],
    related: ['random-forest', 'extra-trees', 'gradient-boosting', 'information-gain', 'tree-feature-importance', 'model-transparency', 'overfitting'],
    next: ['random-forest', 'hyperparameter-tuning'],
    nextText: "If one tree is too unstable or inaccurate, average many of them (Random Forest); tune depth and leaf size with cross-validation.",
    advanced: "scikit-learn implements an optimised CART (binary splits only). Since v1.3 trees support missing values natively: at each split the missing rows are sent to whichever side gives the better gain. Sorting features costs O(n log n) per feature per level, so training is roughly O(p · n log n · depth). For multi-class problems the leaf stores class frequencies, so predict_proba gives piecewise-constant probabilities. Minimal cost-complexity pruning path: `clf.cost_complexity_pruning_path(X, y)` returns candidate alphas you can cross-validate.",
    mathConcepts: ['loss-functions', 'variance-std', 'conditional-probability', 'overfitting', 'model-complexity', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'tree',
      principle: 'Recursively split the feature space with the threshold that most reduces impurity (Gini/entropy/MSE).',
      dataTypes: 'Numerical and ordinal directly; nominal categories via ordinal/one-hot encoding; missing values supported in sklearn ≥ 1.3',
      dataRequirements: 'Works from a few hundred rows; more data reduces variance',
      scaling: 'not-needed',
      scalingNote: 'Splits compare one feature against a threshold, so any monotonic rescaling (standardising, log) leaves the chosen splits and predictions unchanged.',
      assumptions: ['No distributional assumptions', 'Target can be approximated by piecewise-constant regions', 'Rows are independent (for honest validation)'],
      hyperparams: [
        ['max_depth', 'Maximum levels. Too low → underfits (too few rules); too high/None → memorises noise.'],
        ['min_samples_leaf', 'Minimum rows per leaf. Too low (1) → noisy leaves; too high → coarse, underfit predictions.'],
        ['min_samples_split', 'Minimum rows needed to split a node; similar regularising effect to min_samples_leaf.'],
        ['criterion', 'gini / entropy / log_loss (classifier); squared_error / absolute_error / poisson (regressor).'],
        ['max_features', 'Features examined per split; lowering it adds randomness (used by forests).'],
        ['ccp_alpha', 'Pruning strength. 0 → no pruning; too high → tree collapses to a stump.'],
        ['class_weight', "'balanced' upweights the minority class for imbalanced data."],
      ],
      complexity: 'Training ≈ O(p · n log n · depth); prediction O(depth) per row',
      overfitting: 'High when unpruned — control with max_depth, min_samples_leaf and ccp_alpha',
      evaluation: 'Classifier: ROC-AUC / F1 with stratified K-fold; Regressor: RMSE / MAE with K-fold; compare train vs validation scores',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.tree.DecisionTreeClassifier / DecisionTreeRegressor',
    },
  },

  'random-forest': {
    summary: "Bagging of decorrelated decision trees: each tree sees a bootstrap sample and random feature subsets; predictions are averaged or voted.",
    simple: "A Random Forest asks hundreds of slightly different decision trees and takes the majority vote (classification) or the average (regression). Each tree is trained on a random resample of the rows and, at every split, may only look at a random handful of features. Because the trees make different mistakes, averaging cancels much of the noise — giving a model that is accurate, stable and very hard to badly misconfigure.",
    why: "A single deep tree has low bias but very high variance. Averaging B independent estimators with variance σ² gives variance σ²/B, but trees trained on the same data are correlated. Random Forest reduces that correlation with feature subsampling, so averaging works much better than plain bagging of trees.",
    how: [
      "Choose the number of trees B (n_estimators, e.g. 300).",
      "For each tree, draw a bootstrap sample: n rows sampled with replacement (~63% unique rows; the rest are 'out-of-bag').",
      "Grow a deep decision tree on that sample; at every split, consider only a random subset of max_features features (√p for classification is a common default).",
      "Do not prune — individual trees are deliberately low-bias, high-variance.",
      "RandomForestClassifier: average the trees' predicted class probabilities and pick the highest (soft vote).",
      "RandomForestRegressor: average the trees' numeric predictions.",
      "Optionally use the out-of-bag rows of each tree to get a free validation score (oob_score=True).",
    ],
    whenToUse: [
      "Strong first baseline for almost any tabular classification or regression problem",
      "Little time for tuning — defaults are usually good",
      "Noisy data with outliers and many irrelevant features",
      "You want built-in feature importance and an OOB estimate of performance",
    ],
    whenToAvoid: [
      "Extremely large datasets where model size/latency matters (hundreds of deep trees can be hundreds of MB)",
      "You need the last 1–3% of accuracy — tuned gradient boosting usually wins",
      "Extrapolation outside the training range (e.g. trend forecasting)",
      "Very high-dimensional sparse data like TF-IDF text (linear models do better and faster)",
    ],
    pros: [
      "Excellent accuracy with almost no tuning; hard to overfit by adding more trees",
      "No scaling needed; robust to outliers and irrelevant features",
      "Trees train in parallel (n_jobs=-1)",
      "Out-of-bag score gives validation for free",
      "Provides feature importance; works for classification, regression and multi-output",
    ],
    cons: [
      "Much less interpretable than one tree",
      "Large memory footprint and slower prediction than a single tree or linear model",
      "Impurity-based importance is biased towards high-cardinality / continuous features",
      "Usually slightly less accurate than well-tuned boosting",
      "Probabilities tend to be pulled towards 0.5 (under-confident); calibrate if needed",
    ],
    math: {
      formulas: [
        { label: 'Regression prediction (average of B trees)', tex: String.raw`\hat f(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)` },
        { label: 'Classification (average of class probabilities)', tex: String.raw`\hat p_k(x) = \frac{1}{B}\sum_{b=1}^{B} p_k^{(b)}(x),\qquad \hat y = \arg\max_k \hat p_k(x)` },
        { label: 'Variance of an average of correlated trees', tex: String.raw`\operatorname{Var}\big(\hat f\big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2` },
        { label: 'Probability a row is out-of-bag', tex: String.raw`\left(1-\tfrac{1}{n}\right)^n \approx e^{-1} \approx 0.368` },
      ],
      symbols: [
        ['B', 'number of trees (n_estimators)'],
        ['T_b', 'the b-th tree'],
        [String.raw`\rho`, 'correlation between two trees’ predictions'],
        [String.raw`\sigma^2`, 'variance of a single tree'],
      ],
      notes: "The variance formula explains the design: more trees kill the second term, while random feature subsets (max_features) lower ρ and therefore the first term, which more trees cannot remove.",
    },
    example: "An NBFC in Mumbai predicts loan default from 35 features (income, CIBIL score, EMI-to-income ratio, city tier, past delays). A RandomForestClassifier with 500 trees and class_weight='balanced' reaches ROC-AUC 0.86 out of the box and OOB score agrees with 5-fold CV. A RandomForestRegressor on the same data estimates the expected recovery amount (₹) on defaulted loans for provisioning.",
    code: String.raw`from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.inspection import permutation_importance

# --- Classification: imbalanced default prediction ---
X, y = make_classification(n_samples=3000, n_features=20, n_informative=8,
                           weights=[0.85, 0.15], random_state=42)
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                            class_weight="balanced", oob_score=True, n_jobs=-1, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
auc = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc")
print(f"CV ROC-AUC: {auc.mean():.3f} ± {auc.std():.3f}")
rf.fit(X, y)
print(f"OOB accuracy: {rf.oob_score_:.3f}")
imp = permutation_importance(rf, X, y, n_repeats=5, random_state=42, n_jobs=-1)
print("Top-3 features by permutation importance:", imp.importances_mean.argsort()[::-1][:3])

# --- Regression ---
Xr, yr = make_regression(n_samples=2000, n_features=15, noise=20, random_state=42)
rfr = RandomForestRegressor(n_estimators=200, max_features=0.5, n_jobs=-1, random_state=42)
rmse = -cross_val_score(rfr, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"Regressor CV RMSE: {rmse:.1f}")`,
    output: "Prints a cross-validated ROC-AUC around 0.94 ± 0.015, an OOB accuracy close to the CV estimate, the indices of the three most important features, and the regressor's cross-validated RMSE.",
    pitfalls: [
      "Tuning n_estimators as if it could overfit — more trees only cost time; tune max_features and min_samples_leaf instead",
      "Using impurity feature_importances_ to make business claims; use permutation importance or SHAP",
      "Shipping a 2 GB forest of unlimited-depth trees to a latency-sensitive API — cap depth/leaf size",
      "Forgetting class_weight or threshold tuning on imbalanced data",
      "Relying on OOB score when rows are grouped or time-ordered — use group/time-based CV instead",
    ],
    related: ['decision-tree', 'extra-trees', 'bagging', 'gradient-boosting', 'permutation-importance', 'tree-feature-importance', 'isolation-forest', 'random-survival-forest'],
    next: ['hyperparameter-tuning', 'roc-auc', 'feature-importance'],
    nextText: "Tune max_features and min_samples_leaf with random search, evaluate with ROC-AUC/F1 (or RMSE), then inspect feature importance.",
    advanced: "Breiman's original RF uses max_features = √p for classification and p/3 for regression; scikit-learn's regressor default is 1.0 (all features — i.e. plain bagging), so try 0.3–0.6. `max_samples` (e.g. 0.5) trains each tree on a smaller bootstrap, speeding up training and adding diversity. Quantile Regression Forests (not in sklearn) keep all leaf targets to predict intervals. Random forests are consistent but cannot extrapolate: predictions are always weighted averages of training targets.",
    mathConcepts: ['bias-variance-tradeoff', 'variance-std', 'covariance', 'overfitting', 'probability-distributions'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Average many deep trees trained on bootstrap samples with random feature subsets to reduce variance.',
      dataTypes: 'Numerical; categorical via ordinal or one-hot encoding; missing values supported in recent sklearn',
      dataRequirements: 'From a few hundred rows up to millions (memory grows with data)',
      scaling: 'not-needed',
      scalingNote: 'Built from decision trees, which split on per-feature thresholds — monotonic rescaling does not change any split.',
      assumptions: ['No distributional assumptions', 'Rows independent and identically distributed (for OOB/CV to be honest)'],
      hyperparams: [
        ['n_estimators', 'Number of trees. Too low → noisy, unstable predictions; higher only costs time/memory (200–1000 typical).'],
        ['max_features', 'Features tried per split. Too low → weak, very random trees (bias ↑); too high → correlated trees (variance ↑).'],
        ['min_samples_leaf', 'Rows per leaf. 1 → deep noisy trees; larger → smoother, smaller model.'],
        ['max_depth', 'Caps tree depth; mostly used to limit model size and latency.'],
        ['max_samples', 'Bootstrap size fraction; smaller = faster and more diverse trees.'],
        ['class_weight', "'balanced' / 'balanced_subsample' for imbalanced classes."],
      ],
      complexity: 'Training ≈ O(B · √p · n log n · depth), parallel across trees; prediction O(B · depth)',
      overfitting: 'Low–moderate: adding trees never overfits, but very deep trees on tiny noisy data can',
      evaluation: 'ROC-AUC / F1 / log loss (classifier) or RMSE / MAE (regressor) with (stratified) K-fold; OOB score as a quick check',
      trainSpeed: 3, predictSpeed: 3, interpretability: 2,
      library: 'sklearn.ensemble.RandomForestClassifier / RandomForestRegressor',
    },
  },

  'extra-trees': {
    summary: "Extremely Randomized Trees: like Random Forest but split thresholds are drawn at random, giving faster training and even lower variance.",
    simple: "Extra Trees is a Random Forest that adds one more dose of randomness. Instead of searching for the best threshold for each candidate feature, it picks a random threshold for each one and then keeps the best of those random splits. Each tree becomes a bit worse on its own, but the forest of them is smoother, less overfit and noticeably faster to train.",
    why: "Searching every threshold is the most expensive part of building a tree, and it also lets trees chase noise. Random thresholds remove that cost and further decorrelate trees, so averaging reduces variance more — useful on noisy data or when training time matters.",
    how: [
      "Choose the number of trees B.",
      "By default each tree uses the full training set (bootstrap=False) — the randomness comes from the splits instead.",
      "At each node, pick a random subset of max_features features.",
      "For each of those features draw ONE threshold uniformly between the feature's min and max in the node.",
      "Score these random candidate splits with Gini/entropy (ExtraTreesClassifier) or squared error (ExtraTreesRegressor) and keep the best.",
      "Grow until leaves are pure or min_samples_leaf is reached.",
      "Average probabilities (classifier) or predictions (regressor) across trees.",
    ],
    whenToUse: [
      "Noisy tabular data where Random Forest still overfits",
      "Training time matters and you have many continuous features",
      "As a diverse member of a voting or stacking ensemble next to RF and boosting",
    ],
    whenToAvoid: [
      "Many irrelevant features — random thresholds on noise features dilute the signal more than RF",
      "You need interpretability",
      "Purely categorical/one-hot data where random thresholds give little benefit",
    ],
    pros: [
      "Faster training than Random Forest (no threshold search)",
      "Lower variance; smoother decision boundaries",
      "No scaling, robust to outliers, parallel",
      "Often matches or beats RF on noisy continuous data",
    ],
    cons: [
      "Slightly higher bias — individual trees are weaker",
      "Larger trees (more nodes) than RF, so models can be bigger",
      "No OOB score unless bootstrap=True",
      "Less interpretable than a single tree",
    ],
    math: {
      formulas: [
        { label: 'Random threshold for feature j in node S', tex: String.raw`t_j \sim \mathcal{U}\big(\min_{i\in S} x_{ij},\ \max_{i\in S} x_{ij}\big)` },
        { label: 'Chosen split (best among random candidates)', tex: String.raw`(j^*, t^*) = \arg\max_{j \in \mathcal{F}} \Delta I(j, t_j)` },
        { label: 'Ensemble prediction', tex: String.raw`\hat f(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)` },
      ],
      symbols: [
        [String.raw`\mathcal{F}`, 'random subset of max_features features'],
        [String.raw`\Delta I`, 'impurity decrease (Gini/entropy or MSE)'],
        [String.raw`\mathcal{U}`, 'uniform distribution'],
      ],
      notes: "Compared with Random Forest, Extra Trees trades a small increase in bias for a larger decrease in variance — the bias-variance trade-off in action.",
    },
    example: "A solar-energy company in Rajasthan predicts hourly panel output (kWh) from 12 noisy sensor readings (irradiance, dust index, temperature). ExtraTreesRegressor trains in half the time of Random Forest and lowers validation RMSE by 4% because the sensor noise no longer drives exact split points. ExtraTreesClassifier is used to flag panels needing cleaning.",
    code: String.raw`from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import cross_val_score
import time

X, y = make_classification(n_samples=3000, n_features=20, n_informative=10, flip_y=0.05, random_state=42)
et = ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=42)
f1 = cross_val_score(et, X, y, cv=5, scoring="f1")
print(f"ExtraTreesClassifier CV F1: {f1.mean():.3f}")

Xr, yr = make_regression(n_samples=3000, n_features=12, noise=25, random_state=42)
for name, model in [("ExtraTrees", ExtraTreesRegressor(n_estimators=200, n_jobs=-1, random_state=42)),
                    ("RandomForest", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42))]:
    t0 = time.time()
    rmse = -cross_val_score(model, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
    print(f"{name:12s} CV RMSE = {rmse:.1f}  ({time.time() - t0:.1f}s)")`,
    output: "Prints the classifier's cross-validated F1 (≈ 0.90) and a side-by-side of Extra Trees vs Random Forest regressors: similar or lower RMSE for Extra Trees, with noticeably shorter training time.",
    pitfalls: [
      "Assuming OOB is available — set bootstrap=True and oob_score=True if you want it",
      "Using it with many pure-noise features without feature selection",
      "Comparing with RF using different max_features defaults (regressor default is 1.0 for both)",
    ],
    related: ['random-forest', 'decision-tree', 'bagging', 'bias-variance-tradeoff', 'voting', 'tree-feature-importance'],
    next: ['hyperparameter-tuning', 'model-comparison'],
    nextText: "Compare against Random Forest and boosting with the same CV folds, then tune max_features and min_samples_leaf.",
    advanced: "Geurts, Ernst & Wehenkel (2006) show that with max_features = 1 (totally randomized trees) the model's structure is independent of the target, giving a kernel-like smoother. Extra Trees' smoother, piecewise-continuous behaviour makes it a popular base for uncertainty estimation and for the embedding `RandomTreesEmbedding`.",
    mathConcepts: ['bias-variance-tradeoff', 'uniform-distribution', 'variance-std', 'overfitting'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Average many trees whose split thresholds are chosen at random, trading slight bias for lower variance and speed.',
      dataTypes: 'Numerical (best on continuous features); categorical after encoding',
      dataRequirements: 'Hundreds to millions of rows',
      scaling: 'not-needed',
      scalingNote: 'Thresholds are drawn within each feature’s own min–max range, so rescaling a feature rescales its thresholds identically — splits are unchanged.',
      assumptions: ['No distributional assumptions', 'Most features carry some signal (random splits on noise features waste depth)'],
      hyperparams: [
        ['n_estimators', 'Number of trees; more is more stable, only costs time.'],
        ['max_features', 'Candidate features per split. Too low → very random, high bias; too high → less diversity.'],
        ['min_samples_leaf', 'Too low → large noisy trees; too high → underfits.'],
        ['bootstrap', 'False by default; True adds row sampling and enables OOB.'],
        ['max_depth', 'Limits tree size/memory.'],
      ],
      complexity: 'Training ≈ O(B · max_features · n · depth) — no sorting, faster than RF; prediction O(B · depth)',
      overfitting: 'Low; generally lower variance than Random Forest',
      evaluation: 'Same as Random Forest: ROC-AUC / F1 or RMSE / MAE with K-fold CV',
      trainSpeed: 4, predictSpeed: 3, interpretability: 2,
      library: 'sklearn.ensemble.ExtraTreesClassifier / ExtraTreesRegressor',
    },
  },

  'gradient-boosting': {
    summary: "Builds shallow trees one after another, each fitting the gradient (residual errors) of the current model; GradientBoostingClassifier/Regressor.",
    simple: "Gradient boosting is a team of small decision trees that learn in sequence. The first tree makes a rough guess; the second tree looks only at what the first got wrong and tries to correct it; the third corrects what is still wrong, and so on. Each correction is shrunk by a learning rate so the model improves slowly and carefully. For regression the trees literally fit the residuals (actual − predicted); for classification they fit the gradient of the log-loss.",
    why: "Bagging (Random Forest) reduces variance but cannot fix bias. Boosting attacks bias: by adding many weak learners that each fix the remaining error, it builds a very flexible model. Framing this as gradient descent in function space lets one algorithm work with any differentiable loss — squared error, absolute error, Huber, quantile, log-loss.",
    how: [
      "Initialise with a constant: the mean of y (regression) or the log-odds of the positive class (classification).",
      "Compute pseudo-residuals for each row: the negative gradient of the loss w.r.t. the current prediction (for squared error, simply y − ŷ).",
      "Fit a small regression tree (depth 3–5) to these pseudo-residuals.",
      "For each leaf compute the optimal output value (e.g. the mean residual, or a Newton step for log-loss).",
      "Update the model: F_m(x) = F_{m-1}(x) + learning_rate × tree_m(x).",
      "Repeat for n_estimators rounds, optionally using a random subsample of rows each round (stochastic gradient boosting).",
      "Classifier: convert the final score to a probability with the sigmoid (binary) or softmax (multi-class, one tree per class per round).",
      "Use a validation set / n_iter_no_change for early stopping to pick the number of rounds.",
    ],
    whenToUse: [
      "Small-to-medium tabular data (< ~100k rows) where accuracy matters",
      "You need a custom loss: huber, quantile (prediction intervals), absolute error",
      "Learning the concept of boosting before moving to XGBoost/LightGBM",
    ],
    whenToAvoid: [
      "Large data (> 100k rows) — use HistGradientBoosting, LightGBM or XGBoost, which are 10–100× faster",
      "Very noisy labels with little data (boosting can chase noise)",
      "Strict latency budget with hundreds of trees and no option to compile the model",
    ],
    pros: [
      "Usually more accurate than Random Forest on tabular data",
      "Flexible loss functions including quantile regression",
      "No scaling; handles mixed feature types and interactions",
      "Shallow trees keep each step simple; feature importance available",
    ],
    cons: [
      "Sequential — cannot parallelise across trees; slow on big data in this exact-split implementation",
      "More hyperparameters and more sensitive to them than Random Forest",
      "Can overfit if too many rounds with a high learning rate",
      "No native missing-value or categorical support in the classic sklearn class",
    ],
    math: {
      formulas: [
        { label: 'Additive model', tex: String.raw`F_m(x) = F_{m-1}(x) + \nu\, h_m(x)` },
        { label: 'Initial model', tex: String.raw`F_0(x) = \arg\min_{c} \sum_{i=1}^{n} L(y_i, c)` },
        { label: 'Pseudo-residuals (negative gradient)', tex: String.raw`r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F=F_{m-1}}` },
        { label: 'Squared-error case', tex: String.raw`L = \tfrac12 (y - F)^2 \ \Rightarrow\ r_{im} = y_i - F_{m-1}(x_i)` },
        { label: 'Binary log-loss case', tex: String.raw`r_{im} = y_i - \sigma\big(F_{m-1}(x_i)\big),\qquad \sigma(z)=\frac{1}{1+e^{-z}}` },
      ],
      symbols: [
        [String.raw`\nu`, 'learning rate (shrinkage), 0 < ν ≤ 1'],
        ['h_m', 'the regression tree fitted at round m'],
        ['L', 'differentiable loss (squared error, log-loss, huber, quantile…)'],
        [String.raw`\sigma`, 'sigmoid function turning scores into probabilities'],
      ],
      notes: "Each round is one step of gradient descent, but the step is taken in the space of functions: the tree h_m approximates the negative gradient direction, and ν is the step size.",
    },
    example: "A food-delivery company in Bengaluru predicts delivery time (minutes) from distance, restaurant prep time, rain, hour and rider load for 40,000 orders. GradientBoostingRegressor with loss='quantile', alpha=0.9 gives the 90th-percentile ETA shown to customers, while a squared-error model gives the expected time. GradientBoostingClassifier predicts whether an order will be late by more than 15 minutes.",
    code: String.raw`from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, mean_absolute_error

# --- Classification with early stopping ---
X, y = make_classification(n_samples=3000, n_features=20, n_informative=8, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
gbc = GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=3, subsample=0.8,
                                 validation_fraction=0.1, n_iter_no_change=10, random_state=42)
gbc.fit(X_tr, y_tr)
print(f"Trees used after early stopping: {gbc.n_estimators_}")
print(f"Test ROC-AUC: {roc_auc_score(y_te, gbc.predict_proba(X_te)[:, 1]):.3f}")

# --- Regression: mean and 90th-percentile models ---
Xr, yr = make_regression(n_samples=2000, n_features=10, noise=15, random_state=42)
gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
rmse = -cross_val_score(gbr, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"Regressor CV RMSE: {rmse:.1f}")
q90 = GradientBoostingRegressor(loss="quantile", alpha=0.9, n_estimators=200, max_depth=3, random_state=42)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, random_state=42)
q90.fit(Xr_tr, yr_tr)
print(f"Share of test targets below the 90% quantile prediction: {(yr_te <= q90.predict(Xr_te)).mean():.2f}")`,
    output: "Prints how many trees were kept by early stopping (fewer than 300), a test ROC-AUC around 0.95, the regressor's CV RMSE, and a coverage of roughly 0.85–0.90 for the quantile model (quantile models are only approximately calibrated — always check coverage on held-out data).",
    pitfalls: [
      "Raising learning_rate to save time — it usually costs accuracy; lower rate + more trees + early stopping is the standard recipe",
      "Using deep trees (depth 8+) — boosting works best with weak learners (depth 3–6)",
      "Tuning n_estimators without early stopping and overfitting the validation set",
      "Using the classic GradientBoosting* on 1M rows — switch to HistGradientBoosting",
    ],
    related: ['boosting', 'hist-gradient-boosting', 'xgboost', 'lightgbm', 'adaboost', 'random-forest', 'quantile-regression', 'ml-forecasting'],
    next: ['hyperparameter-tuning', 'hist-gradient-boosting'],
    nextText: "Tune learning_rate, max_depth and subsample with early stopping; move to HistGradientBoosting or LightGBM for larger data.",
    advanced: "Friedman's (2001) TreeBoost refits each leaf's value with a line search specific to the loss (for log-loss, a one-step Newton update Σr / Σp(1−p)). Stochastic gradient boosting (subsample < 1) adds bagging-style variance reduction and acts as regularisation. Multi-class uses K trees per round (one per class) with a softmax — so 100 rounds on 10 classes is 1000 trees.",
    mathConcepts: ['gradient-descent', 'gradients', 'partial-derivatives', 'loss-functions', 'learning-rate', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Sequentially add shallow trees fitted to the negative gradient of the loss, shrunk by a learning rate.',
      dataTypes: 'Numerical; categorical after encoding; no native missing-value support in the classic class',
      dataRequirements: 'Best for up to ~100k rows with this implementation',
      scaling: 'not-needed',
      scalingNote: 'Base learners are regression trees using per-feature thresholds, so feature scale is irrelevant.',
      assumptions: ['Loss is differentiable', 'Rows independent; labels not dominated by noise'],
      hyperparams: [
        ['n_estimators', 'Boosting rounds. Too few → underfit; too many (without early stopping) → overfit.'],
        ['learning_rate', 'Shrinkage ν. Too high → overfits quickly, unstable; too low → needs many rounds.'],
        ['max_depth', 'Tree depth (interaction order). Too low (1) → no interactions; too high → overfits.'],
        ['subsample', 'Row fraction per round (< 1 = stochastic GB). Too low → noisy; 0.5–0.9 regularises.'],
        ['min_samples_leaf', 'Smooths leaf values; higher = more regularisation.'],
        ['loss', "squared_error, absolute_error, huber, quantile (regressor); log_loss, exponential (classifier)."],
        ['n_iter_no_change', 'Enables early stopping on an internal validation split.'],
      ],
      complexity: 'Training ≈ O(M · p · n log n) sequential; prediction O(M · depth)',
      overfitting: 'Moderate–high without early stopping; controlled by learning rate, depth and subsample',
      evaluation: 'Classifier: ROC-AUC / log loss; Regressor: RMSE / MAE; K-fold CV plus a validation curve over n_estimators',
      trainSpeed: 2, predictSpeed: 4, interpretability: 2,
      library: 'sklearn.ensemble.GradientBoostingClassifier / GradientBoostingRegressor',
    },
  },

  'hist-gradient-boosting': {
    summary: "scikit-learn's fast, LightGBM-style gradient boosting: bins features into ≤255 histogram buckets, handles missing values and categories natively.",
    simple: "HistGradientBoosting is gradient boosting made fast. Before training, every numeric feature is chopped into at most 255 bins (like a histogram). Finding the best split then means scanning 255 bins instead of every unique value, which makes it tens of times faster on large data. It also understands missing values and categorical columns without extra preprocessing, and it does early stopping automatically on big datasets.",
    why: "Classic GradientBoosting sorts all values of every feature at every node — too slow beyond ~100k rows. Histogram binning (popularised by LightGBM) cuts that cost to O(n) per feature with almost no loss in accuracy, bringing modern boosting into scikit-learn with no extra dependency.",
    how: [
      "Bin each feature into at most max_bins (255) quantile-based buckets; missing values get their own bin.",
      "Initialise predictions with a constant (mean or log-odds).",
      "Each round, compute gradients (and hessians) of the loss for every row.",
      "Build a histogram of summed gradients/hessians per bin for each feature; a child's histogram = parent − sibling (cheap subtraction trick).",
      "Scan bins to find the split with the highest gain; for missing values try sending them left and right and keep the better.",
      "For categorical features (categorical_features='from_dtype' or a mask), sort categories by gradient statistics and split into two category sets.",
      "Grow the tree leaf-wise up to max_leaf_nodes (default 31); add it with learning_rate shrinkage.",
      "Stop early when the validation score stops improving (default on for > 10,000 rows).",
    ],
    whenToUse: [
      "Medium-to-large tabular data (10k – 10M rows) inside a pure scikit-learn stack",
      "Data with missing values you'd rather not impute",
      "Categorical features with moderate cardinality (< 255 levels)",
      "You want XGBoost/LightGBM-level accuracy without extra libraries",
    ],
    whenToAvoid: [
      "Tiny datasets (< 1,000 rows) — binning overhead and early stopping are less useful; classic GB or RF are fine",
      "Categories with more than 255 levels (encode them first or use CatBoost)",
      "You need GPU training or advanced features like custom objectives (use XGBoost/LightGBM)",
    ],
    pros: [
      "Very fast; multi-threaded with OpenMP",
      "Native missing-value support and native categorical splits",
      "Built-in early stopping, L2 regularisation, monotonic and interaction constraints",
      "Integrates with Pipelines, GridSearchCV, permutation importance",
    ],
    cons: [
      "No feature_importances_ attribute (use permutation importance or SHAP)",
      "Fewer knobs than LightGBM/XGBoost (no column subsampling per tree before v1.4, no GPU)",
      "Categorical cardinality limited to max_bins",
      "Binning slightly coarsens very precise numeric thresholds",
    ],
    math: {
      formulas: [
        { label: 'Additive model', tex: String.raw`F_m(x) = F_{m-1}(x) + \nu\, h_m(x)` },
        { label: 'Split gain from bin histograms (second-order)', tex: String.raw`\text{Gain} = \frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}` },
        { label: 'Leaf value', tex: String.raw`w = -\frac{G}{H + \lambda}` },
        { label: 'Histogram subtraction trick', tex: String.raw`\text{hist}(\text{right child}) = \text{hist}(\text{parent}) - \text{hist}(\text{left child})` },
      ],
      symbols: [
        ['G, H', 'sums of first-order gradients and second-order hessians of the loss in a node'],
        [String.raw`\lambda`, 'l2_regularization'],
        [String.raw`\nu`, 'learning_rate'],
      ],
      notes: "Because statistics are aggregated per bin, finding a split costs O(bins) per feature instead of O(n log n).",
    },
    example: "An e-commerce marketplace in Hyderabad predicts whether a cash-on-delivery order will be returned (RTO) using 2 million orders with pincode-tier, category, order value (₹), device and many missing customer-history fields. HistGradientBoostingClassifier trains in under a minute, handles missing history natively and treats 'category' as categorical, reaching PR-AUC 0.41 vs 0.33 for logistic regression. HistGradientBoostingRegressor predicts the logistics cost per order.",
    code: String.raw`import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_regression
from threadpoolctl import threadpool_limits
threadpool_limits(1)   # demo only: keeps OpenMP from oversubscribing a busy CPU; remove to use all cores

rng = np.random.default_rng(42)
n = 8000
df = pd.DataFrame({
    "order_value": rng.gamma(2, 600, n),
    "past_returns": rng.poisson(1, n).astype(float),
    "category": pd.Categorical(rng.choice(["fashion", "electronics", "grocery", "books"], n)),
    "tier": pd.Categorical(rng.choice(["tier1", "tier2", "tier3"], n)),
})
df.loc[rng.random(n) < 0.2, "past_returns"] = np.nan          # missing history
logit = 0.0008 * df.order_value + 0.6 * df.past_returns.fillna(1) + (df.category == "fashion") * 1.0 - 2.5
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

clf = HistGradientBoostingClassifier(categorical_features="from_dtype", learning_rate=0.1,
                                     max_leaf_nodes=31, l2_regularization=1.0,
                                     early_stopping=True, random_state=42)
auc = cross_val_score(clf, df, y, cv=5, scoring="roc_auc")
print(f"Classifier CV ROC-AUC: {auc.mean():.3f}")

Xr, yr = make_regression(n_samples=5000, n_features=10, noise=10, random_state=42)
reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=42)
rmse = -cross_val_score(reg, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"Regressor CV RMSE: {rmse:.1f}")`,
    output: "Prints a cross-validated ROC-AUC (≈ 0.75) on the synthetic return-prediction data — no imputation or one-hot encoding needed — and the regressor's CV RMSE.",
    pitfalls: [
      "Passing string columns without marking them categorical — use pandas 'category' dtype with categorical_features='from_dtype'",
      "Forgetting that early stopping turns on automatically above 10k rows, so max_iter is an upper bound",
      "Looking for feature_importances_ — compute permutation importance instead",
      "Encoding categories with > 255 levels as categorical (raises an error)",
    ],
    related: ['gradient-boosting', 'lightgbm', 'xgboost', 'native-categorical-support', 'missing-indicator', 'permutation-importance'],
    next: ['hyperparameter-tuning', 'permutation-importance'],
    nextText: "Tune learning_rate, max_leaf_nodes, min_samples_leaf and l2_regularization; explain with permutation importance or SHAP.",
    advanced: "Supports `monotonic_cst` (e.g. price ↑ ⇒ demand ↓ enforced), `interaction_cst` to restrict which features may interact, `class_weight`, and Poisson/gamma/quantile losses for the regressor. Internally it is nearly the same algorithm as LightGBM: leaf-wise growth limited by max_leaf_nodes, gradient/hessian histograms and the subtraction trick.",
    mathConcepts: ['gradient-descent', 'gradients', 'hessian', 'loss-functions', 'l2-regularization', 'learning-rate'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Gradient boosting on histogram-binned features with second-order leaf values and native NaN/categorical handling.',
      dataTypes: 'Numerical, categorical (≤ 255 levels, native), missing values native',
      dataRequirements: 'Shines from ~10k rows to millions',
      scaling: 'not-needed',
      scalingNote: 'Features are converted into quantile bins, which depend only on the order of values — scaling changes nothing.',
      assumptions: ['Differentiable loss', 'Rows independent for honest validation'],
      hyperparams: [
        ['max_iter', 'Boosting rounds (upper bound with early stopping).'],
        ['learning_rate', 'Shrinkage. Too high → overfits; too low → many rounds needed.'],
        ['max_leaf_nodes', 'Leaves per tree (default 31). Too low → underfits; too high → overfits.'],
        ['min_samples_leaf', 'Default 20; raise for noisy data.'],
        ['l2_regularization', 'λ in leaf values; higher = smoother.'],
        ['max_bins', 'Up to 255; fewer bins = faster, coarser splits.'],
        ['categorical_features', "Which columns are categorical ('from_dtype' or mask)."],
      ],
      complexity: 'Training ≈ O(M · n · p) (binning removes the log factor); prediction O(M · depth)',
      overfitting: 'Moderate; controlled by early stopping, min_samples_leaf and l2_regularization',
      evaluation: 'ROC-AUC / PR-AUC / log loss or RMSE / MAE with K-fold CV',
      trainSpeed: 4, predictSpeed: 4, interpretability: 2,
      library: 'sklearn.ensemble.HistGradientBoostingClassifier / HistGradientBoostingRegressor',
    },
  },

  'adaboost': {
    summary: "Adaptive Boosting: trains weak learners in sequence, increasing the weight of misclassified rows so later learners focus on the hard cases.",
    simple: "AdaBoost trains a series of very simple models — usually one-split trees called \"stumps\". After each stump, rows it got wrong get a bigger weight, so the next stump pays more attention to them. Each stump also gets a say proportional to how accurate it was. The final prediction is a weighted vote of all stumps (classification) or a weighted median of regressors (AdaBoostRegressor).",
    why: "It was the first practical boosting algorithm (1995) and showed that combining many \"slightly better than random\" models can produce a strong one. It is simple, has few hyperparameters and gives an intuitive picture of boosting, which later gradient boosting generalised.",
    how: [
      "Give every training row the same weight w_i = 1/n.",
      "Train a weak learner (default: depth-1 tree) on the weighted data.",
      "Compute its weighted error rate ε_m = sum of weights of misclassified rows.",
      "Compute the learner's say α_m = learning_rate × log((1 − ε_m)/ε_m) (+ log(K−1) for K classes in SAMME).",
      "Increase the weights of misclassified rows by multiplying by exp(α_m); renormalise so weights sum to 1.",
      "Repeat for n_estimators rounds.",
      "AdaBoostClassifier predicts the class with the highest weighted vote Σ α_m [h_m(x) = k].",
      "AdaBoostRegressor (AdaBoost.R2) reweights rows by their relative error and predicts a weighted median of the regressors.",
    ],
    whenToUse: [
      "Clean, low-noise data where a simple boosted model is enough",
      "Teaching / understanding boosting",
      "Boosting a custom weak learner that supports sample_weight",
    ],
    whenToAvoid: [
      "Noisy labels or many outliers — exponential re-weighting makes AdaBoost obsess over them",
      "Large-scale tabular competitions — gradient boosting libraries are more accurate and faster",
      "Strong class imbalance without care (weights interact with imbalance)",
    ],
    pros: [
      "Simple; few hyperparameters (n_estimators, learning_rate, base estimator)",
      "Often resists overfitting surprisingly well on clean data",
      "Works with any classifier supporting sample weights",
      "Stumps give a readable additive model with feature importance",
    ],
    cons: [
      "Very sensitive to label noise and outliers",
      "Sequential — no parallel training",
      "Usually less accurate than gradient boosting",
      "Exponential loss is not robust; probabilities are poorly calibrated",
    ],
    math: {
      formulas: [
        { label: 'Weighted error of learner m', tex: String.raw`\varepsilon_m = \sum_{i=1}^{n} w_i\,\mathbb{1}\big[h_m(x_i)\ne y_i\big]` },
        { label: 'Learner weight (SAMME, K classes)', tex: String.raw`\alpha_m = \nu\left(\ln\frac{1-\varepsilon_m}{\varepsilon_m} + \ln(K-1)\right)` },
        { label: 'Sample weight update', tex: String.raw`w_i \leftarrow \frac{w_i \exp\!\big(\alpha_m\,\mathbb{1}[h_m(x_i)\ne y_i]\big)}{Z_m}` },
        { label: 'Final classifier', tex: String.raw`H(x) = \arg\max_k \sum_{m=1}^{M} \alpha_m\,\mathbb{1}\big[h_m(x)=k\big]` },
        { label: 'Equivalent loss (binary, y ∈ {−1,+1})', tex: String.raw`L = \sum_i \exp\big(-y_i F(x_i)\big)` },
      ],
      symbols: [
        ['w_i', 'weight of training row i'],
        [String.raw`\alpha_m`, 'say (vote weight) of learner m'],
        [String.raw`\nu`, 'learning_rate'],
        ['Z_m', 'normaliser so weights sum to 1'],
        ['K', 'number of classes (K = 2 gives the classic AdaBoost α)'],
      ],
      notes: "AdaBoost is gradient boosting with the exponential loss. A row misclassified with high confidence gets an exponentially large weight — the reason for its sensitivity to noisy labels.",
    },
    example: "A bank's cheque-clearing team classifies scanned cheques as 'needs manual review' using 15 clean, engineered features (signature match score, amount mismatch, MICR quality). With well-curated labels, AdaBoostClassifier on 200 stumps gives 94% accuracy and the stumps act as a ranked checklist. AdaBoostRegressor estimates manual-review minutes per cheque for staffing.",
    code: String.raw`from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for lr in [0.1, 0.5, 1.0]:
    ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                             n_estimators=200, learning_rate=lr, random_state=42)
    acc = cross_val_score(ada, X, y, cv=cv, scoring="accuracy")
    print(f"AdaBoostClassifier lr={lr}: CV accuracy = {acc.mean():.3f}")

Xr, yr = make_regression(n_samples=1500, n_features=8, noise=10, random_state=42)
adar = AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3), n_estimators=150,
                         learning_rate=0.5, loss="linear", random_state=42)
rmse = -cross_val_score(adar, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"AdaBoostRegressor CV RMSE: {rmse:.1f}")`,
    output: "Prints cross-validated accuracy (≈ 0.96–0.97) for three learning rates, showing the trade-off between shrinkage and number of stumps, plus the regressor's CV RMSE.",
    pitfalls: [
      "Using it on noisy labels (crowd-sourced, ambiguous) — check for label errors first",
      "Base learners that are too strong (deep trees) — AdaBoost then overfits quickly",
      "Using the deprecated algorithm='SAMME.R' / base_estimator argument names from older tutorials",
    ],
    related: ['boosting', 'gradient-boosting', 'decision-tree', 'xgboost', 'class-weighting', 'ensemble-learning'],
    next: ['hyperparameter-tuning', 'gradient-boosting'],
    nextText: "Tune n_estimators and learning_rate together; if noise hurts, switch to gradient boosting with a robust loss.",
    advanced: "Friedman, Hastie & Tibshirani (2000) showed AdaBoost is forward stagewise additive modelling under exponential loss, and the population minimiser F(x) = ½ log(P(y=1|x)/P(y=−1|x)) — half the log-odds. SAMME extends it to multi-class; the + ln(K−1) term ensures a learner only needs to beat random guessing (1/K accuracy).",
    mathConcepts: ['loss-functions', 'probability-distributions', 'bias-variance-tradeoff', 'empirical-risk-minimization'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'ensemble',
      principle: 'Reweight misclassified rows after each weak learner and combine learners by accuracy-weighted vote.',
      dataTypes: 'Numerical; categorical after encoding',
      dataRequirements: 'Small to medium clean datasets',
      scaling: 'not-needed',
      scalingNote: 'Default weak learners are decision stumps, which split on thresholds and ignore feature scale (scale only if you plug in a distance- or gradient-based base learner).',
      assumptions: ['Labels are mostly correct (low noise)', 'Weak learner is better than random guessing'],
      hyperparams: [
        ['n_estimators', 'Number of weak learners. Too few → underfit; too many with high LR → can overfit noise.'],
        ['learning_rate', 'Shrinks each α. Lower → needs more estimators but generalises better.'],
        ['estimator', 'Weak learner (default depth-1 tree). Deeper = stronger learners, more overfitting.'],
        ['loss (regressor)', "linear / square / exponential — how relative errors map to weights."],
      ],
      complexity: 'Training O(M · cost of weak learner) sequential; prediction O(M)',
      overfitting: 'Low on clean data; high when labels are noisy',
      evaluation: 'Accuracy / F1 / ROC-AUC (classifier) or RMSE (regressor) with stratified K-fold',
      trainSpeed: 3, predictSpeed: 4, interpretability: 3,
      library: 'sklearn.ensemble.AdaBoostClassifier / AdaBoostRegressor',
    },
  },

  'xgboost': {
    summary: "eXtreme Gradient Boosting: regularised second-order gradient boosting with level-wise trees, sparsity-aware splits and fast parallel/GPU training.",
    simple: "XGBoost is a carefully engineered version of gradient boosting. Like any booster it adds trees that correct previous errors, but it uses both the slope (gradient) and the curvature (hessian) of the loss to choose splits and leaf values, adds penalties that discourage complex trees, learns where to send missing values, and runs in parallel on CPU or GPU. XGBClassifier and XGBRegressor follow the scikit-learn API, so they drop into Pipelines and GridSearchCV.",
    why: "Plain gradient boosting overfits easily and was slow. XGBoost (2016) added an explicit regularised objective, a Newton-style split gain, column subsampling and systems tricks (cache-aware histograms, sparsity handling). It dominated Kaggle tabular competitions and is still an industry default.",
    how: [
      "Start with base_score (mean / log-odds).",
      "Each round, compute gradient g_i and hessian h_i of the loss for every row at the current prediction.",
      "Grow a tree level-wise (depth-wise, all nodes at a depth are split) up to max_depth using tree_method='hist' bins.",
      "For each candidate split compute the regularised gain from summed G and H in left/right children; skip splits whose gain < gamma.",
      "Missing values: learn a default direction per split — try sending NaNs left and right and keep the better.",
      "Leaf weight w = −G/(H + λ), possibly with L1 shrinkage (alpha).",
      "Add the tree scaled by learning_rate (eta); apply row (subsample) and column (colsample_bytree) sampling for diversity.",
      "Monitor an eval_set and stop when the metric stops improving (early_stopping_rounds).",
    ],
    whenToUse: [
      "Medium-to-large tabular data where you want top accuracy and mature tooling",
      "Need for GPU training, custom objectives, monotonic constraints, ranking (rank:ndcg) or survival objectives",
      "Sparse inputs (one-hot, TF-IDF) — sparsity-aware split finding is efficient",
    ],
    whenToAvoid: [
      "Tiny datasets (< 500 rows) — high-capacity model, easy to overfit; try linear models or RF",
      "Many high-cardinality categorical columns and no time for encoding (CatBoost is easier)",
      "When interpretability by humans must be exact (use a single tree or linear model)",
    ],
    pros: [
      "State-of-the-art accuracy on tabular data",
      "Strong built-in regularisation (λ, α, γ, min_child_weight)",
      "Native missing-value handling; experimental native categoricals (enable_categorical)",
      "Fast: histogram method, multi-threaded, GPU (device='cuda'), distributed",
      "Rich objectives: regression, binary, multi-class, ranking, Poisson, Tweedie, survival",
    ],
    cons: [
      "Many hyperparameters; needs tuning to beat defaults",
      "Level-wise growth can be slower than LightGBM on very large data",
      "Can overfit small data",
      "Less interpretable; requires SHAP for explanations",
    ],
    math: {
      formulas: [
        { label: 'Regularised objective at round t', tex: String.raw`\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\big(y_i,\ \hat y_i^{(t-1)} + f_t(x_i)\big) + \Omega(f_t),\qquad \Omega(f) = \gamma T + \tfrac12\lambda\sum_{j=1}^{T} w_j^2` },
        { label: 'Second-order Taylor approximation', tex: String.raw`\mathcal{L}^{(t)} \approx \sum_{i}\Big[g_i f_t(x_i) + \tfrac12 h_i f_t(x_i)^2\Big] + \Omega(f_t)` },
        { label: 'Optimal leaf weight', tex: String.raw`w_j^{*} = -\frac{G_j}{H_j + \lambda}` },
        { label: 'Split gain', tex: String.raw`\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma` },
      ],
      symbols: [
        ['g_i, h_i', 'first and second derivative of the loss for row i'],
        ['G_j, H_j', 'sums of g and h over rows in leaf j'],
        ['T', 'number of leaves'],
        [String.raw`\lambda`, 'reg_lambda (L2 on leaf weights)'],
        [String.raw`\gamma`, 'gamma / min_split_loss: minimum gain to make a split'],
      ],
      notes: "For log-loss, g = p − y and h = p(1 − p). min_child_weight is a lower bound on H in a child — for log-loss it effectively requires enough uncertain rows in a leaf.",
    },
    example: "A UPI payments company flags fraudulent transactions among 5 million records (0.2% fraud) with features such as amount (₹), merchant category, device age, velocity in the last hour, and many NaNs for new users. XGBClassifier with scale_pos_weight≈500, max_depth=6 and early stopping on PR-AUC reaches PR-AUC 0.62, catching 70% of fraud at 1% review rate. XGBRegressor predicts the chargeback amount to prioritise investigations.",
    code: String.raw`import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import average_precision_score

X, y = make_classification(n_samples=6000, n_features=20, n_informative=8,
                           weights=[0.95, 0.05], flip_y=0, class_sep=1.5, random_state=42)
X[np.random.default_rng(42).random(X.shape) < 0.05] = np.nan    # missing values are fine
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42)

clf = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                    colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=1,
                    scale_pos_weight=(y_fit == 0).sum() / (y_fit == 1).sum(),
                    tree_method="hist", eval_metric="aucpr", early_stopping_rounds=30,
                    n_jobs=1, random_state=42, verbosity=0)   # n_jobs=-1 on your own machine
clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print(f"Best iteration: {clf.best_iteration}")
print(f"Test PR-AUC: {average_precision_score(y_te, clf.predict_proba(X_te)[:, 1]):.3f}")

Xr, yr = make_regression(n_samples=3000, n_features=10, noise=10, random_state=42)
reg = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, n_jobs=1, random_state=42, verbosity=0)
rmse = -cross_val_score(reg, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"XGBRegressor CV RMSE: {rmse:.1f}")`,
    output: "Prints the early-stopping best iteration, a test PR-AUC far above the 0.05 base rate (≈ 0.6–0.7) despite 5% missing values, and the regressor's CV RMSE.",
    pitfalls: [
      "Using the test set as eval_set for early stopping — that leaks; carve a separate validation split",
      "Setting learning_rate high with no early stopping",
      "Label-encoding nominal categories without thinking; use one-hot, target encoding or enable_categorical with 'category' dtype",
      "Optimising accuracy on imbalanced data — use aucpr/logloss and scale_pos_weight or threshold tuning",
      "Forgetting that predict() uses all trees unless early stopping set best_iteration (newer versions handle this automatically)",
    ],
    related: ['lightgbm', 'catboost', 'gradient-boosting', 'hist-gradient-boosting', 'shap', 'optuna', 'lambdamart', 'class-weighting'],
    next: ['hyperparameter-tuning', 'optuna', 'shap'],
    nextText: "Tune depth, learning rate, subsampling and regularisation (Optuna works well), then explain predictions with SHAP.",
    advanced: "XGBoost vs LightGBM vs CatBoost: XGBoost grows trees level-wise (balanced, more regularised, predictable latency); LightGBM grows leaf-wise (deeper, faster, can overfit small data) with GOSS and exclusive feature bundling; CatBoost uses symmetric (oblivious) trees, ordered boosting and ordered target statistics for categoricals. XGBoost's `grow_policy='lossguide'` with max_leaves mimics leaf-wise growth. Exact split finding (tree_method='exact') is available but slow; 'hist' is the default since 2.0.",
    mathConcepts: ['gradients', 'hessian', 'derivatives', 'loss-functions', 'l2-regularization', 'l1-regularization', 'learning-rate'],
    algo: {
      tasks: ['classification', 'regression', 'ranking'],
      family: 'ensemble',
      principle: 'Second-order gradient boosting with a regularised objective (γ·leaves + λ·weights²) and level-wise histogram trees.',
      dataTypes: 'Numerical, sparse, missing values native; categoricals via encoding or enable_categorical',
      dataRequirements: 'Thousands to billions of rows; risk of overfitting below ~1k rows',
      scaling: 'not-needed',
      scalingNote: 'Splits are thresholds on histogram bins of each feature, so scaling has no effect on trees.',
      assumptions: ['Twice-differentiable loss', 'Rows independent (or use group/time-aware CV)'],
      hyperparams: [
        ['n_estimators + early_stopping_rounds', 'Number of trees; let early stopping pick it.'],
        ['learning_rate (eta)', 'Too high → overfit/unstable; too low → slow, many trees. 0.01–0.1 typical.'],
        ['max_depth', 'Default 6. Too low → misses interactions; too high → overfits.'],
        ['min_child_weight', 'Min hessian sum per child. Higher → more conservative.'],
        ['gamma', 'Minimum gain to split; higher → fewer splits.'],
        ['subsample / colsample_bytree', 'Row/column sampling (0.6–0.9) for regularisation.'],
        ['reg_lambda / reg_alpha', 'L2 / L1 penalties on leaf weights.'],
        ['scale_pos_weight', 'neg/pos ratio for imbalanced binary problems.'],
      ],
      complexity: 'Training ≈ O(M · n · p) with hist (parallel over features); prediction O(M · depth)',
      overfitting: 'Moderate; strong regularisation and early stopping available',
      evaluation: 'Use eval_set + early stopping, then K-fold CV with ROC-AUC/PR-AUC/log loss (classifier) or RMSE/MAE (regressor)',
      trainSpeed: 4, predictSpeed: 4, interpretability: 2,
      library: 'xgboost.XGBClassifier / XGBRegressor / XGBRanker',
    },
  },

  'lightgbm': {
    summary: "Microsoft's fast gradient boosting: leaf-wise tree growth, histogram binning, GOSS sampling and feature bundling for very large tabular data.",
    simple: "LightGBM is gradient boosting built for speed and scale. Instead of growing each tree level by level, it always splits the single leaf that reduces the loss the most (leaf-wise), so it reaches high accuracy with fewer splits. Combined with histogram bins, sampling tricks and native categorical support, it trains on millions of rows in seconds to minutes. LGBMClassifier and LGBMRegressor follow the scikit-learn API.",
    why: "Even XGBoost became slow on tens of millions of rows and thousands of features. LightGBM (2017) introduced leaf-wise growth, Gradient-based One-Side Sampling (keep rows with large gradients, sample the rest) and Exclusive Feature Bundling (merge mutually exclusive sparse features), cutting training time dramatically with equal or better accuracy.",
    how: [
      "Bin every feature into up to max_bin (255) histogram buckets.",
      "Initialise predictions; each round compute gradients and hessians.",
      "Build gradient/hessian histograms per feature for the current leaves (child = parent − sibling trick).",
      "Leaf-wise growth: among ALL current leaves, split the one with the highest gain; repeat until num_leaves is reached (or max_depth / min_child_samples blocks it).",
      "Categorical features: sort categories by gradient statistics and find the best partition into two groups.",
      "Optional GOSS: keep the top-a% rows by gradient magnitude, randomly sample b% of the rest and up-weight them.",
      "Optional EFB: bundle sparse features that are rarely non-zero together to reduce feature count.",
      "Shrink each tree by learning_rate; stop early on a validation set via callbacks.",
    ],
    whenToUse: [
      "Large tabular datasets (100k – 100M rows) or many features",
      "Fast iteration / tight training budgets; frequent retraining",
      "Categorical features with moderate cardinality via pandas 'category' dtype",
      "Ranking (lambdarank) and forecasting with lag features",
    ],
    whenToAvoid: [
      "Small datasets (< ~5k rows) without strong regularisation — leaf-wise trees overfit",
      "Very high-cardinality categoricals with few rows per level (CatBoost or target encoding is safer)",
      "Need for perfectly reproducible results across thread counts without setting deterministic=True",
    ],
    pros: [
      "Usually the fastest of the big three on CPU; low memory",
      "Leaf-wise growth gives high accuracy per tree",
      "Native categorical and missing-value handling",
      "Rich objectives (binary, multiclass, regression, quantile, Tweedie, lambdarank)",
    ],
    cons: [
      "Overfits small data unless num_leaves, min_child_samples and regularisation are tuned",
      "num_leaves and max_depth interact (num_leaves ≤ 2^max_depth)",
      "Native categorical splits can overfit on high-cardinality columns",
      "Verbose warnings by default (set verbose=-1)",
    ],
    math: {
      formulas: [
        { label: 'Additive model', tex: String.raw`F_m(x) = F_{m-1}(x) + \nu\, h_m(x)` },
        { label: 'Leaf-wise choice: split the leaf with maximum gain', tex: String.raw`\ell^{*} = \arg\max_{\ell \in \text{leaves}} \ \max_{\text{split}} \text{Gain}(\ell, \text{split})` },
        { label: 'Split gain (with L2 λ)', tex: String.raw`\text{Gain} = \frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}` },
        { label: 'GOSS re-weighting of sampled small-gradient rows', tex: String.raw`\text{weight} = \frac{1-a}{b}` },
      ],
      symbols: [
        [String.raw`\nu`, 'learning_rate'],
        ['G, H', 'sums of gradients and hessians in a child'],
        ['a', 'fraction of large-gradient rows kept (top_rate)'],
        ['b', 'fraction of small-gradient rows sampled (other_rate)'],
      ],
      notes: "Leaf-wise growth reduces loss faster than level-wise for the same number of leaves but creates deep, unbalanced trees — so num_leaves (not max_depth) is the main capacity knob.",
    },
    example: "A quick-commerce platform forecasts demand for 8,000 SKUs × 300 dark stores daily (≈ 20M rows) with lag, rolling-mean, weather and festival (Diwali, Eid) features. LGBMRegressor with objective='tweedie' trains in about 4 minutes vs 25 for classic boosting and lowers WAPE by 6%. LGBMClassifier predicts whether a SKU will stock out tomorrow.",
    code: String.raw`import numpy as np, pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.datasets import make_regression

rng = np.random.default_rng(42)
n = 10000
df = pd.DataFrame({
    "price": rng.uniform(20, 500, n),
    "discount_pct": rng.uniform(0, 40, n),
    "store_tier": pd.Categorical(rng.choice(["metro", "tier2", "tier3"], n)),
    "category": pd.Categorical(rng.choice(["dairy", "snacks", "staples", "beverages", "personal"], n)),
})
logit = -0.004 * df.price + 0.05 * df.discount_pct + (df.category == "dairy") * 1.2 - 0.5
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)   # 1 = stock-out tomorrow

X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42)
clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                     n_jobs=1, random_state=42, verbose=-1)   # n_jobs=-1 on your own machine
clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="auc",
        callbacks=[early_stopping(30, verbose=False)])
print(f"Best iteration: {clf.best_iteration_}")
print(f"Test ROC-AUC: {roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]):.3f}")

Xr, yr = make_regression(n_samples=5000, n_features=10, noise=10, random_state=42)
reg = LGBMRegressor(n_estimators=200, learning_rate=0.1, num_leaves=31, n_jobs=1, random_state=42, verbose=-1)
rmse = -cross_val_score(reg, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
print(f"LGBMRegressor CV RMSE: {rmse:.1f}")`,
    output: "Prints the best boosting iteration chosen by early stopping, a test ROC-AUC (≈ 0.75) on the synthetic stock-out data using native categorical columns, and the regressor's CV RMSE.",
    pitfalls: [
      "Large num_leaves on small data — the #1 cause of LightGBM overfitting",
      "Setting max_depth without lowering num_leaves (num_leaves should be < 2^max_depth)",
      "Passing object/string columns — convert to pandas 'category' dtype",
      "Forgetting subsample_freq=1, without which subsample (bagging_fraction) has no effect",
      "Early-stopping on the test set (leakage)",
    ],
    related: ['xgboost', 'catboost', 'hist-gradient-boosting', 'gradient-boosting', 'ml-forecasting', 'lambdamart', 'native-categorical-support', 'optuna'],
    next: ['hyperparameter-tuning', 'optuna', 'shap'],
    nextText: "Tune num_leaves, min_child_samples, learning_rate and subsampling with Optuna; explain with SHAP (TreeExplainer is fast for LightGBM).",
    advanced: "Choosing between the big three: LightGBM — fastest on large CPU workloads, leaf-wise, great for big data and ranking; XGBoost — most mature ecosystem, level-wise default, strong GPU/distributed support, robust defaults; CatBoost — best out-of-the-box on many categorical features and small/medium data thanks to ordered boosting, slower training but fast inference with symmetric trees. Differences in accuracy after tuning are often < 1%; pick by data shape and team tooling.",
    mathConcepts: ['gradients', 'hessian', 'loss-functions', 'learning-rate', 'l2-regularization', 'overfitting'],
    algo: {
      tasks: ['classification', 'regression', 'ranking'],
      family: 'ensemble',
      principle: 'Histogram gradient boosting that grows trees leaf-wise (best leaf first) with GOSS sampling and feature bundling.',
      dataTypes: 'Numerical, categorical (pandas category, native), missing values native, sparse',
      dataRequirements: 'Best from ~10k rows to hundreds of millions',
      scaling: 'not-needed',
      scalingNote: 'Features are bucketed into histogram bins by value order; trees split on bin boundaries, so feature scale does not matter.',
      assumptions: ['Twice-differentiable loss', 'Enough rows per leaf (min_child_samples) to avoid noisy splits'],
      hyperparams: [
        ['num_leaves', 'Main capacity knob (default 31). Too low → underfit; too high → overfit.'],
        ['min_child_samples', 'Min rows per leaf (default 20). Raise for noisy/small data.'],
        ['learning_rate', '0.01–0.1; lower needs more trees.'],
        ['n_estimators + early_stopping', 'Rounds; choose via validation.'],
        ['max_depth', 'Optional cap (−1 = none) to limit leaf-wise depth.'],
        ['subsample (+ subsample_freq) / colsample_bytree', 'Row/feature sampling for speed and regularisation.'],
        ['reg_alpha / reg_lambda', 'L1 / L2 on leaf weights.'],
        ['cat_smooth / max_cat_to_onehot', 'Regularise native categorical splits.'],
      ],
      complexity: 'Training ≈ O(M · n · p) but with GOSS/EFB effective n, p shrink; prediction O(M · depth)',
      overfitting: 'Moderate–high on small data (leaf-wise); low on large data with tuned num_leaves',
      evaluation: 'Early stopping on a validation split, then K-fold CV; ROC-AUC / PR-AUC / log loss or RMSE / MAE / WAPE',
      trainSpeed: 5, predictSpeed: 4, interpretability: 2,
      library: 'lightgbm.LGBMClassifier / LGBMRegressor / LGBMRanker',
    },
  },

  'catboost': {
    summary: "Yandex's gradient boosting with native categorical handling (ordered target statistics), ordered boosting and symmetric trees — strong defaults.",
    simple: "CatBoost is gradient boosting that is especially good with categorical columns like city, product brand or bank branch. You simply tell it which columns are categorical; it converts them into numbers internally using a leak-free form of target encoding. It also uses \"ordered boosting\" to avoid a subtle form of overfitting, and builds balanced (symmetric) trees that are fast at prediction time. Its default settings are often already very good.",
    why: "Target encoding a category with the mean target is powerful but leaks: each row's own label influences its encoding, making training scores look better than reality (target leakage). Standard gradient boosting has a similar bias because residuals are computed by a model that has seen the same rows. CatBoost fixes both with random permutations: each row is encoded and its residual computed using only rows that come before it in the permutation.",
    how: [
      "Declare categorical columns with cat_features (strings are fine, no manual encoding).",
      "Draw random permutations of the training rows.",
      "Ordered target statistics: for each row, encode its category as (sum of targets of earlier rows with the same category + prior) / (count + 1) — the row's own label is never used.",
      "Automatically build combinations of categorical features (e.g. city × device) greedily during training.",
      "Ordered boosting: compute each row's gradient with a model trained on preceding rows only, removing prediction shift.",
      "Grow symmetric (oblivious) trees: the same split condition is used on every node at a given depth, giving balanced trees of depth `depth` (default 6).",
      "Leaf values use gradient/Newton steps with L2 regularisation (l2_leaf_reg); shrink by learning_rate.",
      "Use eval_set with early stopping (use_best_model=True) to choose the number of iterations.",
    ],
    whenToUse: [
      "Many categorical features, especially high-cardinality ones (city, merchant ID, SKU)",
      "Small-to-medium datasets where target-encoding leakage would hurt",
      "You want strong results with minimal tuning",
      "Low-latency inference (symmetric trees evaluate very quickly)",
    ],
    whenToAvoid: [
      "Purely numeric huge datasets where training speed is critical (LightGBM is usually faster)",
      "Environments where an extra heavy dependency is not allowed",
      "When you need full control over encoding logic for regulatory reasons",
    ],
    pros: [
      "Best-in-class native categorical handling without leakage",
      "Excellent default hyperparameters; less tuning",
      "Ordered boosting reduces overfitting on small data",
      "Symmetric trees → fast, compact prediction; GPU support",
      "Built-in feature importance, SHAP values and missing-value handling",
    ],
    cons: [
      "Slower training on CPU than LightGBM, especially with many categorical combinations",
      "Larger memory use during training",
      "Symmetric trees are less flexible per tree (more trees may be needed)",
      "Fewer community examples than XGBoost/LightGBM",
    ],
    math: {
      formulas: [
        { label: 'Ordered target statistic for row i with category c', tex: String.raw`\hat x_i = \frac{\sum_{j:\ \sigma(j)<\sigma(i),\ x_j=c} y_j + a\,P}{\sum_{j:\ \sigma(j)<\sigma(i),\ x_j=c} 1 + a}` },
        { label: 'Additive model', tex: String.raw`F_m(x) = F_{m-1}(x) + \nu\, h_m(x)` },
        { label: 'Oblivious tree with depth d (same split per level)', tex: String.raw`h(x) = w_{\,b_1(x)\,b_2(x)\cdots b_d(x)},\qquad b_k(x) = \mathbb{1}[x_{j_k} > t_k]` },
      ],
      symbols: [
        [String.raw`\sigma`, 'a random permutation of training rows'],
        ['P', 'prior (e.g. global mean of the target)'],
        ['a', 'prior weight (smoothing)'],
        ['b_k', 'binary outcome of the k-th level split; together they index one of 2^d leaves'],
      ],
      notes: "Because only rows earlier in the permutation are used, the encoding of row i never contains y_i — the same idea as computing out-of-fold target encodings.",
    },
    example: "An insurance company in Chennai predicts motor-claim fraud from 120,000 claims with categorical columns like garage ID (3,000 levels), RTO code, car model, surveyor ID and policy channel. CatBoostClassifier with cat_features set and default parameters reaches ROC-AUC 0.89, beating one-hot + XGBoost (0.85) with no encoding code. CatBoostRegressor predicts claim amount (₹) for reserving.",
    code: String.raw`import numpy as np, pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import roc_auc_score, mean_squared_error

rng = np.random.default_rng(42)
n = 6000
garages = [f"G{i}" for i in range(100)]
fraud_garages = set(rng.choice(garages, 10, replace=False))
df = pd.DataFrame({
    "garage_id": rng.choice(garages, n),
    "car_model": rng.choice(["Swift", "Creta", "Nexon", "City", "i20"], n),
    "channel": rng.choice(["agent", "online", "bank"], n),
    "claim_amount": rng.gamma(2, 25000, n),
    "policy_age_days": rng.integers(1, 1500, n),
})
logit = (df.garage_id.isin(fraud_garages) * 3.0 + (df.policy_age_days < 60) * 2.0
         + 0.00001 * df.claim_amount - 3.5)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
cat_cols = ["garage_id", "car_model", "channel"]

X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42)
clf = CatBoostClassifier(iterations=300, learning_rate=0.08, depth=6, l2_leaf_reg=3,
                         cat_features=cat_cols, eval_metric="AUC", early_stopping_rounds=40,
                         random_seed=42, verbose=0)
clf.fit(X_fit, y_fit, eval_set=(X_val, y_val), use_best_model=True)
print(f"Best iteration: {clf.get_best_iteration()}")
print(f"Test ROC-AUC: {roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]):.3f}")
print(dict(zip(df.columns, np.round(clf.get_feature_importance(), 1))))

# Regressor: predict claim amount from the other columns (manual K-fold loop)
Xr, yr = df.drop(columns="claim_amount"), df.claim_amount
rmses = []
for tr, te in KFold(3, shuffle=True, random_state=42).split(Xr):
    reg = CatBoostRegressor(iterations=200, depth=4, cat_features=cat_cols, random_seed=42, verbose=0)
    reg.fit(Xr.iloc[tr], yr.iloc[tr])
    rmses.append(mean_squared_error(yr.iloc[te], reg.predict(Xr.iloc[te])) ** 0.5)
print(f"CatBoostRegressor CV RMSE: ₹{np.mean(rmses):,.0f}")`,
    output: "Prints the best iteration, a test ROC-AUC (≈ 0.8) driven by the high-cardinality garage_id learnt without manual encoding, feature importances with garage_id clearly on top, and a CV RMSE for the regressor (near the spread of claim amounts, since the synthetic amounts are pure noise).",
    pitfalls: [
      "One-hot or label-encoding categoricals before CatBoost — you lose its main advantage; pass raw columns in cat_features",
      "Categorical columns with NaN — fill with a string like 'missing' (CatBoost requires non-null categorical values)",
      "Forgetting verbose=0 and flooding logs",
      "Passing a CatBoost model with cat_features to cross_val_score/GridSearchCV can fail on sklearn's clone check in some versions — use a manual KFold loop or CatBoost's own cv()",
      "Comparing training time with LightGBM without noting CatBoost's default iterations=1000",
    ],
    related: ['lightgbm', 'xgboost', 'target-encoding', 'native-categorical-support', 'high-cardinality-handling', 'gradient-boosting', 'shap'],
    next: ['hyperparameter-tuning', 'shap'],
    nextText: "Tune depth, learning_rate and l2_leaf_reg (defaults are often close), then explain with built-in SHAP values.",
    advanced: "CatBoost's prediction shift paper (Prokhorenkova et al., 2018) shows that classic boosting's residuals are biased because the same rows train the model and compute gradients. Ordered boosting keeps several supporting models trained on prefixes of permutations; boosting_type='Plain' disables it for speed on large data. Oblivious trees act as lookup tables indexed by d bits, which also regularises and enables very fast SIMD inference.",
    mathConcepts: ['gradients', 'loss-functions', 'l2-regularization', 'conditional-probability', 'overfitting', 'learning-rate'],
    algo: {
      tasks: ['classification', 'regression', 'ranking'],
      family: 'ensemble',
      principle: 'Gradient boosting with ordered boosting, leak-free ordered target statistics for categoricals and symmetric trees.',
      dataTypes: 'Numerical, raw categorical strings (native, high-cardinality OK), text and embeddings; missing numeric values native',
      dataRequirements: 'Works well from ~1k rows; scales to millions (GPU recommended for very large data)',
      scaling: 'not-needed',
      scalingNote: 'Numeric features are quantised into borders (bins) and trees split on thresholds, so scaling has no effect.',
      assumptions: ['Rows independent (or supply a time order via has_time=True)', 'Differentiable loss'],
      hyperparams: [
        ['iterations + early_stopping_rounds', 'Number of trees; default 1000, choose via validation.'],
        ['learning_rate', 'Auto-chosen if unset; lower = more trees, better generalisation.'],
        ['depth', 'Symmetric tree depth (default 6). Too low → underfit; > 10 → slow, overfit.'],
        ['l2_leaf_reg', 'L2 on leaf values (default 3). Higher = smoother.'],
        ['cat_features', 'Columns to treat as categorical.'],
        ['one_hot_max_size', 'Categories with ≤ this many levels are one-hot encoded instead.'],
        ['auto_class_weights', "'Balanced' for imbalanced classification."],
      ],
      complexity: 'Training ≈ O(M · n · p) plus categorical statistics; prediction O(M · depth), very fast',
      overfitting: 'Low–moderate thanks to ordered boosting and symmetric trees',
      evaluation: 'eval_set + early stopping, then K-fold CV with ROC-AUC / log loss or RMSE / MAE',
      trainSpeed: 3, predictSpeed: 5, interpretability: 2,
      library: 'catboost.CatBoostClassifier / CatBoostRegressor / CatBoostRanker',
    },
  },
};
