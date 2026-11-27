// Stage 6 overview, algorithm-selection decisions, groups, and the linear regression family.
export default {
  // ───────────────────────────── Stage 6 ─────────────────────────────
  s6: {
    summary: 'Choose which learning algorithm(s) to try, based on the task, the data and the business constraints — then shortlist 2–4 candidates.',
    simple: "By now you have clean, prepared data and a train/test split. Stage 6 is where you pick the model family that will learn the pattern. There is no single best algorithm: a linear model, a tree ensemble and a kernel method each make different assumptions about how the inputs relate to the target. You start with a simple baseline, shortlist a few sensible candidates, and let cross-validation decide.",
    why: "The algorithm decides what kinds of patterns can be learned (straight lines, thresholds, similarities), how much data you need, how fast training and prediction are, and how easy the result is to explain to a business stakeholder. Picking blindly wastes compute time, or worse, ships a model that is accurate but cannot be explained to a regulator, or explainable but too weak to be useful. A structured choice keeps the search small and defensible.",
    how: [
      "Restate the task type from Stage 1: regression (a number), classification (a category), clustering, dimensionality reduction, or a special type (ranking, forecasting, anomaly detection, recommendation…).",
      "List the hard constraints: must it be explainable (credit, healthcare)? Is there a latency budget (e.g. < 50 ms per prediction)? How much training data and compute do you have?",
      "Look at the data shape: number of rows n, number of features p, feature types (numeric, categorical, text counts), missing values, outliers, class imbalance.",
      "Fit a trivial baseline (mean / most-frequent class) and a simple linear model (Linear/Ridge regression or Logistic Regression) — this is the bar every other model must beat.",
      "Shortlist 2–4 candidates that suit the data: e.g. a linear model, a gradient-boosted tree model, and a kernel/instance method if the data is small and smooth.",
      "Check each candidate's preprocessing needs (scaling for linear/kernel/KNN models; encoding for categoricals) and wrap everything in a scikit-learn Pipeline so no information leaks from the test set.",
      "Compare candidates with the same cross-validation folds and the same metric that matches the business goal.",
      "Pick the winner by weighing score, stability across folds, speed and interpretability — then move on to tuning (Stage 8) and evaluation (Stage 9).",
    ],
    whenToUse: ['Every supervised or unsupervised project, after data preparation and splitting and before training/tuning'],
    example: "A Bengaluru lending start-up wants to predict whether a loan applicant will default within 12 months. It is binary classification with 80,000 rows and 35 mostly numeric features, and RBI guidelines require reasons for each rejection. The team fits a most-frequent-class baseline (accuracy 91% but zero recall on defaulters), a Logistic Regression (ROC-AUC 0.78) and LightGBM (ROC-AUC 0.84). They ship LightGBM with SHAP explanations, but keep the logistic model as a transparent benchmark for the risk committee.",
    pitfalls: [
      "Jumping straight to the most complex model without a baseline — you cannot tell whether the complexity is earning its keep.",
      "Comparing models on different splits or different metrics.",
      "Choosing by test-set score alone and then reporting that same score (optimistic bias) — select with CV, report on the untouched test set.",
      "Ignoring deployment constraints (latency, memory, explainability) until after the model is chosen.",
    ],
    related: ['baseline-model', 'cross-validation', 'model-comparison', 'sklearn-pipeline', 'bias-variance-tradeoff'],
    next: ['s7', 's8'],
    nextText: 'Review the maths behind your shortlisted algorithms in Stage 7 if needed, then train and tune them in Stage 8.',
  },

  'dec-task-family': {
    summary: 'Decide which family of algorithms to browse: regression, classification, clustering, dimensionality reduction, ensembles, or another problem type.',
    simple: "Before picking a specific algorithm, ask what kind of answer you want. A number (price, demand) means regression. A category (fraud / not fraud) means classification. No labels, but you want natural groups, means clustering. Too many columns to handle or visualise means dimensionality reduction. Ensembles combine several models, and 'other' covers ranking, forecasting, anomaly detection, recommendation and more.",
    why: "Each family solves a different mathematical problem with different loss functions and metrics. Browsing the wrong family wastes time — a clustering algorithm cannot predict a labelled target, and a regression model's output is meaningless for a yes/no decision unless you threshold it deliberately.",
    how: [
      "Do you have a labelled target column? If no → Clustering (find groups), Dimensionality reduction (compress/visualise), or Other (anomaly detection, association rules).",
      "If yes, is the target a continuous number (₹ revenue, minutes, kg)? → Regression.",
      "Is the target a category or yes/no (churn, fraud, product type)? → Classification. Probabilities of a class are still classification.",
      "Is the target ordered in time and you must predict future values from past values? → Other problem types → Time-series forecasting.",
      "Is the goal to order items for a user (search results, feed) or recommend products? → Other problem types → Ranking / Recommendation.",
      "Already have several decent models and want the last few points of accuracy? → Ensembles (bagging, boosting, stacking, voting).",
      "Many correlated features, or you need a 2-D picture of the data, or compression before another model? → Dimensionality reduction.",
    ],
    example: "An e-commerce company has four requests. (1) 'How many units of each SKU will sell next week?' — a number over time → Other → forecasting (or regression with lag features). (2) 'Will this order be returned?' → Classification. (3) 'Which groups of customers behave alike?' (no labels) → Clustering. (4) 'Show the 300 product-embedding features in a 2-D map' → Dimensionality reduction.",
    pitfalls: [
      "Treating an ID-like number (pincode, product code) as a regression target.",
      "Using regression for a 1–5 star rating when the business only acts on 'unhappy vs happy' — classification may fit the decision better.",
      "Using random K-Fold on time-ordered data just because the task 'looks like' regression.",
    ],
    related: ['dec-problem-type', 'target-variable-definition', 's6-reg', 's6-clf', 's6-clu', 's6-dr'],
    next: ['s6-reg', 's6-clf'],
  },

  's6-reg': {
    summary: 'Algorithms that predict a continuous number — prices, demand, durations, amounts.',
    simple: "Regression models learn a function from inputs to a number. Start with a linear model as a baseline; switch to robust losses if outliers dominate, boosted trees for most real non-linear tabular data, and kernel/instance methods when the data is small and the relationship is smooth.",
    why: "Most business forecasting questions — 'how much', 'how many', 'how long' — are regression problems.",
    related: ['dec-reg-algo', 'rmse', 'mae', 'r2', 'residual-analysis'],
    next: ['dec-reg-algo'],
  },

  'dec-reg-algo': {
    summary: 'Pick a regression family: linear baseline, robust/quantile, tree ensembles, or kernel & instance-based methods.',
    simple: "Always start with a linear baseline — it is fast, explainable and tells you how much a fancier model adds. Then ask: are outliers wrecking the fit, or do I need prediction ranges? Use robust or quantile regression. Is the data tabular with non-linear effects and interactions? Use boosted trees (the usual winner). Is the data small and the relationship smooth? Try SVR, KNN or Gaussian Processes.",
    why: "Each family encodes a different assumption about the shape of the relationship and the noise. Matching the family to the data gives better accuracy with less tuning, and avoids, for example, running a Gaussian Process on 2 million rows.",
    how: [
      "Always fit a linear model first (Linear/Ridge regression on scaled features). Note its CV RMSE and look at the residual plot.",
      "Do a handful of extreme values or a heavy-tailed target dominate the error? Or does the business need the 90th percentile instead of the mean (e.g. delivery-time promises)? → Robust & quantile regression.",
      "Are the residuals curved, do features interact (e.g. discount works only on weekends), are there many categorical columns or missing values? → Trees & ensembles (LightGBM / XGBoost / CatBoost / Random Forest).",
      "Is the dataset small (hundreds to a few thousand rows), mostly numeric, and the relationship smooth? Do you want uncertainty estimates? → Kernel & instance-based (SVR, KNN, Gaussian Process).",
      "Need a clear coefficient story for stakeholders? Stay with the linear family and add engineered features (logs, interactions, polynomial terms).",
      "Whatever you choose, compare against the linear baseline on the same CV folds.",
    ],
    example: "A Pune real-estate portal predicts flat prices from 18 features on 12,000 listings. Ridge gives CV RMSE ₹9.8 lakh, and the residual plot curves upward for large flats. A few luxury penthouses at ₹15+ crore distort the fit. The team tries Huber regression (RMSE ₹9.1 lakh, much better on typical flats) and LightGBM on log-price (₹6.2 lakh). They ship LightGBM, and keep Huber as an explainable benchmark for the sales team.",
    pitfalls: [
      "Skipping the linear baseline — without it, '0.85 R²' from a boosted model has no reference point.",
      "Using a kernel method on hundreds of thousands of rows (training cost grows roughly with n² to n³).",
      "Reaching for robust regression when the 'outliers' are actually data-entry errors that should be fixed in cleaning.",
    ],
    related: ['s6-reg-linear', 's6-reg-robust', 's6-reg-trees', 's6-reg-kernel', 'baseline-model', 'residual-analysis'],
    next: ['s6-reg-linear', 's6-reg-trees'],
  },

  's6-reg-linear': {
    summary: 'Linear regression and its regularized variants — the fast, interpretable baseline for any regression problem.',
    simple: "All these models predict a weighted sum of the features. Use plain (multiple) linear regression when there are few, uncorrelated features; Ridge when features are many or correlated; Lasso when you want automatic feature selection; Elastic Net when you want selection but features come in correlated groups. Polynomial regression adds curves; Bayesian Ridge adds uncertainty and auto-tunes the penalty.",
    why: "Linear models train in milliseconds, give one readable coefficient per feature, and are the yardstick every other regression model must beat.",
    related: ['ridge-regression', 'lasso-regression', 'elastic-net', 'coefficients-interpretation'],
    next: ['multiple-linear-regression', 'ridge-regression'],
  },

  's6-reg-robust': {
    summary: 'Regression models whose loss is not dominated by outliers, plus quantile regression for predicting percentiles instead of the mean.',
    simple: "Squared error punishes a residual of 100 ten thousand times more than a residual of 1, so a few extreme points can drag a normal linear fit. Use Huber as the default robust choice. Use Quantile regression when you need a percentile, like 'delivery within X minutes 90% of the time'. RANSAC handles a large share of gross outliers, and Theil-Sen suits small, low-dimensional data.",
    why: "Real data (sensor glitches, fraud, luxury items) often has heavy tails, and many business decisions need ranges rather than averages.",
    related: ['huber-regression', 'quantile-regression', 'robust-methods', 'iqr-method'],
    next: ['huber-regression', 'quantile-regression'],
  },

  's6-reg-trees': {
    summary: 'Tree-based regressors (Decision Tree, Random Forest, gradient boosting, XGBoost, LightGBM, CatBoost) for non-linear tabular data.',
    simple: "Trees split the data with if/else rules, so they capture non-linear effects and interactions automatically and need no feature scaling. For most real tabular regression problems a gradient-boosted model (LightGBM, XGBoost, CatBoost) is the strongest choice. A Random Forest is a robust, low-tuning alternative, and a single Decision Tree is mainly for explanation.",
    why: "Business data is full of thresholds and interactions that linear models miss.",
    related: ['gradient-boosting', 'lightgbm', 'xgboost', 'random-forest', 'decision-tree'],
    next: ['lightgbm', 'random-forest'],
  },

  's6-reg-kernel': {
    summary: 'SVR, KNN regression and Gaussian Process regression — flexible methods for small-to-medium data with smooth relationships.',
    simple: "These methods predict from similarity: points that are close in feature space should have similar targets. KNN averages the neighbours, SVR fits a smooth function with a tolerance tube, and Gaussian Processes also give an uncertainty band. All need scaled features and all slow down sharply as the number of rows grows, so prefer them below roughly 10,000 rows (GPs below a few thousand).",
    why: "On small, smooth, numeric datasets they often beat trees and give smoother predictions.",
    related: ['svm', 'knn', 'gaussian-process', 'standard-scaler'],
    next: ['svm', 'gaussian-process'],
  },

  's6-clf': {
    summary: 'Algorithms that predict a category — yes/no, one of several classes — usually along with a probability.',
    simple: "Classification models learn a boundary between classes. Start with Logistic Regression as a baseline. Use Naive Bayes for text and count features, boosted trees for most non-linear tabular data, and kernel/distance methods for small, smooth datasets. Combine models via ensembles when every point of accuracy matters.",
    why: "Fraud, churn, spam, diagnosis and lead scoring are all classification problems — the most common type in industry.",
    related: ['dec-clf-algo', 'confusion-matrix', 'roc-auc', 'f1-score', 'log-loss'],
    next: ['dec-clf-algo'],
  },

  'dec-clf-algo': {
    summary: 'Pick a classification family: linear/probabilistic baseline, Naive Bayes, tree ensembles, distance/kernel methods, or an ensemble of models.',
    simple: "Start with a linear, probabilistic baseline like Logistic Regression. If your features are word counts or other counts and you need something very fast, try Naive Bayes. For ordinary tabular data with non-linear patterns, go to gradient-boosted trees. For small-to-medium numeric data where 'similar inputs → same class' makes sense, try KNN or kernel SVM. If you already have several good models, combine them.",
    why: "Algorithms differ in the shape of boundary they can draw (straight line, curves, axis-aligned boxes), in how they handle text/sparse data, in speed, and in whether they produce trustworthy probabilities. A quick structured choice prevents you from tuning the wrong model for days.",
    how: [
      "Always fit Logistic Regression (scaled features, class_weight if imbalanced) first as the baseline. Record ROC-AUC / F1 on CV.",
      "Are the features sparse counts — bag-of-words, TF-IDF, event counts — or do you need a model trained in seconds on millions of rows? → Naive Bayes family (and also try Linear SVM / Logistic Regression on TF-IDF).",
      "Is the data tabular with mixed types, missing values, thresholds and interactions (e.g. 'high amount AND new device')? → Trees & ensembles — usually the best accuracy.",
      "Is the data small-to-medium (< ~20,000 rows), numeric, with a curved but smooth boundary, or do you naturally think in terms of 'similar customers'? → Distance & kernel methods (KNN, kernel SVM, Gaussian Process).",
      "Are you competing for the last 1–2% of performance and can afford extra complexity? → Combine several models (voting, stacking).",
      "Check constraints: strict explainability favours linear models / shallow trees; low latency rules out KNN on huge data and GPs.",
    ],
    example: "A telecom operator in Hyderabad predicts monthly churn (6% churners) from 25 usage features and 3 text-complaint fields. Logistic Regression with class_weight='balanced' gives PR-AUC 0.31. A Multinomial NB on complaint TF-IDF alone gives 0.22 but trains in 1 second. LightGBM on all tabular features gives 0.44. A stacking ensemble of LightGBM plus a text logistic model reaches 0.47, so the team chooses stacking — and keeps the logistic model to explain churn drivers to marketing.",
    pitfalls: [
      "Judging models on accuracy with imbalanced classes — a 'never churn' model scores 94%.",
      "Using KNN or SVM without scaling the features.",
      "Trusting Naive Bayes probabilities as calibrated — they are often over-confident.",
    ],
    related: ['s6-clf-linear', 's6-clf-nb', 's6-clf-trees', 's6-clf-kernel', 's6-ens', 'baseline-model'],
    next: ['s6-clf-linear', 's6-clf-trees'],
  },

  's6-clf-linear': {
    summary: 'Classifiers that separate classes with a straight line / flat hyperplane: Logistic Regression, Linear SVM, LDA/QDA, Perceptron, Passive Aggressive.',
    simple: "Logistic Regression is the default — it is fast, gives probabilities, and its coefficients are interpretable. Linear SVM is great for high-dimensional text. LDA works well when classes are roughly Gaussian with a shared spread (QDA allows each class its own spread and gives curved boundaries). Perceptron and Passive Aggressive are simple online learners for streaming data.",
    why: "Linear classifiers are the standard baseline and are often good enough on high-dimensional or well-engineered features.",
    related: ['logistic-regression', 'linear-svm', 'lda', 'coefficients-interpretation'],
    next: ['logistic-regression'],
  },

  's6-clf-nb': {
    summary: 'Probabilistic classifiers using Bayes’ theorem with a “features are independent given the class” assumption — very fast, strong on text.',
    simple: "Pick the variant that matches your feature type. Gaussian NB for continuous numbers, Multinomial NB for word counts or TF-IDF, Bernoulli NB for binary present/absent features, Complement NB for imbalanced text, and Categorical NB for label-encoded categories. All train in a single pass over the data.",
    why: "Naive Bayes is an excellent quick baseline for text classification and tiny datasets.",
    related: ['naive-bayes', 'multinomial-nb', 'bayes-theorem', 'tf-idf'],
    next: ['naive-bayes'],
  },

  's6-clf-kernel': {
    summary: 'Similarity-based classifiers — KNN, linear and kernel SVMs, Gaussian Process classification — for small-to-medium numeric data.',
    simple: "These models classify by closeness. KNN asks the k most similar examples to vote, SVMs find the widest-margin boundary (with kernels for curved boundaries), and Gaussian Processes give a probabilistic, kernel-based answer. Scale the features first; prefer KNN for simplicity, RBF-SVM for accuracy on small data, and GP when you need calibrated uncertainty on very small data.",
    why: "When the boundary is curved and the data is not huge, kernel methods are accurate with few features to engineer.",
    related: ['knn', 'svm', 'kernel-svm', 'gaussian-process'],
    next: ['kernel-svm', 'knn'],
  },

  // ───────────────────────────── Linear regression family ─────────────────────────────
  'simple-linear-regression': {
    summary: 'Fits a straight line y = b₀ + b₁x between ONE input feature and a numeric target by minimizing squared error.',
    simple: "Simple linear regression draws the best straight line through a scatter plot of one feature against the target. 'Best' means the line that makes the squared vertical distances from the points to the line as small as possible. The slope tells you how much the target changes, on average, when the feature goes up by one unit.",
    why: "It is the simplest possible predictive model and the building block of all linear models. It answers questions like 'how much extra revenue does each ₹1,000 of ad spend bring?' with one interpretable number, and it is the classic way to learn about residuals, R² and fitting.",
    how: [
      "Choose one input x (e.g. ad spend) and target y (e.g. sales).",
      "Model the prediction as ŷ = b₀ + b₁·x, where b₀ is the intercept and b₁ the slope.",
      "Measure error with the sum of squared residuals Σ(yᵢ − ŷᵢ)² (Ordinary Least Squares, OLS).",
      "Solve in closed form: b₁ = cov(x, y) / var(x) and b₀ = ȳ − b₁·x̄ — no iteration needed.",
      "Predict new values by plugging x into the line.",
      "Check the fit with R², RMSE and a residual plot (residuals should look like random noise around zero).",
    ],
    whenToUse: [
      "Exploring or explaining the effect of a single driver on a target",
      "Quick sanity checks and teaching / communicating results to non-technical stakeholders",
      "When the scatter plot clearly shows a roughly straight-line trend",
    ],
    whenToAvoid: [
      "The target depends on several features (use multiple linear regression)",
      "The relationship is clearly curved (transform x, or use polynomial regression)",
      "Strong outliers are present (use Huber / RANSAC / Theil-Sen)",
    ],
    pros: [
      "Extremely simple, fast and fully interpretable (one slope, one intercept)",
      "Closed-form solution; no hyperparameters",
      "Comes with standard statistical inference (confidence intervals, p-values) via statsmodels",
    ],
    cons: [
      "Uses only one feature — usually leaves a lot of variance unexplained",
      "Only captures straight-line relationships",
      "Very sensitive to outliers because errors are squared",
      "Correlation ≠ causation: the slope can reflect a confounder",
    ],
    math: {
      formulas: [
        { label: 'Model', tex: String.raw`\hat y = b_0 + b_1 x` },
        { label: 'Objective (OLS)', tex: String.raw`\min_{b_0,b_1}\ \sum_{i=1}^{n}\left(y_i - b_0 - b_1 x_i\right)^2` },
        { label: 'Closed-form solution', tex: String.raw`b_1=\frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2},\qquad b_0=\bar y - b_1\bar x` },
      ],
      symbols: [
        ['x_i, y_i', 'feature value and true target of example i'],
        [String.raw`\hat y`, 'predicted target'],
        ['b_0', 'intercept: predicted y when x = 0'],
        ['b_1', 'slope: change in ŷ per one-unit increase in x'],
        [String.raw`\bar x, \bar y`, 'means of x and y'],
        ['n', 'number of training examples'],
      ],
      notes: 'The slope equals covariance(x, y) divided by variance(x); it is zero exactly when x and y are uncorrelated.',
    },
    example: "A D2C skincare brand in Mumbai has 52 weeks of data on Instagram ad spend (₹20k–₹2 lakh per week) and weekly orders. Simple linear regression gives orders ≈ 310 + 4.2 × (spend in ₹ thousand), with R² = 0.71. So each extra ₹1,000 of spend is associated with about 4 more orders — useful for setting next quarter's budget, as long as spend stays inside the observed range.",
    code: String.raw`import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score

rng = np.random.default_rng(42)
spend = rng.uniform(20, 200, size=52)            # weekly ad spend in ₹ thousand
orders = 310 + 4.2 * spend + rng.normal(0, 60, 52)
X = spend.reshape(-1, 1)                         # sklearn needs a 2-D feature matrix

X_train, X_test, y_train, y_test = train_test_split(X, orders, test_size=0.25, random_state=42)
model = LinearRegression().fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Intercept b0 = {model.intercept_:.1f}, slope b1 = {model.coef_[0]:.2f} orders per ₹1k")
print(f"Test RMSE = {root_mean_squared_error(y_test, pred):.1f} orders, R² = {r2_score(y_test, pred):.3f}")
print("Predicted orders at ₹150k spend:", round(model.predict([[150]])[0]))`,
    output: 'Prints an intercept near 310–330 and a slope near 4, a test RMSE of roughly 35–60 orders, an R² above 0.9, and the predicted orders for ₹150k of spend.',
    pitfalls: [
      "Extrapolating far beyond the training range of x (the line will happily predict nonsense).",
      "Reading the slope as causal when another factor (seasonality, festivals) drives both x and y.",
      "Passing a 1-D array to sklearn — use X.reshape(-1, 1).",
    ],
    related: ['multiple-linear-regression', 'correlation-analysis', 'scatter-plots', 'residual-analysis', 'r2'],
    next: ['multiple-linear-regression', 'r2'],
    nextText: 'Add more features with multiple linear regression, and learn to judge the fit with R² and residuals.',
    mathConcepts: ['loss-functions', 'covariance', 'variance-std', 'derivatives'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Fit the straight line through one feature that minimizes the sum of squared errors.',
      dataTypes: 'One numeric feature and a numeric target',
      dataRequirements: 'Works from ~20–30 points; more points give tighter estimates',
      scaling: 'not-needed',
      scalingNote: 'Scaling changes the slope units but not the predictions; there is no penalty term.',
      assumptions: ['Linear relationship', 'Independent errors', 'Constant error variance (homoscedasticity)', 'Errors roughly normal (for confidence intervals/p-values)'],
      hyperparams: [['fit_intercept', 'Whether to learn b₀; leave True unless the line must pass through the origin']],
      complexity: 'Training O(n); prediction O(1)',
      overfitting: 'Very low — it usually underfits rather than overfits',
      evaluation: 'RMSE / MAE / R² on a hold-out set; residual vs. fitted plot',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.linear_model.LinearRegression',
    },
  },

  'multiple-linear-regression': {
    summary: 'Predicts a numeric target as a weighted sum of many features, ŷ = b₀ + w₁x₁ + … + wₚxₚ, fitted by ordinary least squares.',
    simple: "Multiple linear regression extends the straight line to many inputs. Each feature gets its own weight (coefficient), which says how much the prediction changes when that feature increases by one unit while all the other features stay the same. It is the standard first model for any regression problem.",
    why: "Real targets depend on several drivers at once. Multiple regression measures each driver's effect while controlling for the others, and gives a fast, transparent baseline to compare complex models against.",
    how: [
      "Stack the features into a matrix X (n rows × p columns) and the targets into a vector y.",
      "Model the prediction ŷ = Xw + b — a dot product of each row with the weight vector, plus an intercept.",
      "Choose w and b to minimize the sum of squared residuals (OLS).",
      "The solution is the 'normal equation' w = (XᵀX)⁻¹Xᵀy; scikit-learn computes it with a numerically stable least-squares solver (SVD / QR).",
      "Interpret each coefficient as the effect of a one-unit change in that feature, holding the others fixed.",
      "Evaluate with cross-validated RMSE/MAE/R², and check residual plots and multicollinearity (VIF).",
    ],
    whenToUse: [
      "First baseline for any regression problem",
      "You need to explain the effect of each driver (pricing, marketing mix, cost models)",
      "Relationships are roughly linear (possibly after log transforms) and features are not heavily correlated",
      "n is comfortably larger than p",
    ],
    whenToAvoid: [
      "Features are many or strongly correlated — coefficients become unstable (use Ridge / Elastic Net)",
      "p is close to or larger than n (OLS has no unique solution; use regularization)",
      "Strong non-linearity or interactions you cannot engineer by hand (use trees)",
      "Heavy outliers (use robust regression)",
    ],
    pros: [
      "Fast, closed-form, no hyperparameters to tune",
      "Coefficients are directly interpretable and come with confidence intervals (statsmodels)",
      "Low variance; hard to overfit when n ≫ p",
      "Works well after good feature engineering (logs, interactions, dummies)",
    ],
    cons: [
      "Assumes additive linear effects",
      "Coefficients blow up and flip sign under multicollinearity",
      "Sensitive to outliers",
      "Overfits when p is large relative to n",
    ],
    math: {
      formulas: [
        { label: 'Model', tex: String.raw`\hat y = b + \sum_{j=1}^{p} w_j x_j = Xw + b` },
        { label: 'Objective (OLS)', tex: String.raw`\min_{w,b}\ \lVert y - Xw - b \rVert_2^2` },
        { label: 'Normal equation', tex: String.raw`\hat w = (X^\top X)^{-1} X^\top y` },
      ],
      symbols: [
        ['X', 'n × p feature matrix (one row per example)'],
        ['y', 'vector of true targets'],
        ['w_j', 'coefficient of feature j'],
        ['b', 'intercept'],
        [String.raw`\lVert\cdot\rVert_2^2`, 'sum of squares'],
        [String.raw`X^\top`, 'transpose of X'],
      ],
      notes: 'If two features are (nearly) perfectly correlated, XᵀX is (nearly) singular and its inverse explodes — the root cause of unstable OLS coefficients.',
    },
    example: "A Chennai quick-commerce company predicts delivery time (minutes) from distance (km), number of items, rain flag, rider experience (months) and hour-of-day dummies on 40,000 orders. The model shows +3.1 min per km, +0.4 min per item and +6.5 min when raining, with CV RMSE of 4.8 minutes. Ops managers use these coefficients directly to set rain surcharges.",
    code: String.raw`import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, r2_score

X, y = load_diabetes(return_X_y=True, as_frame=True)   # 442 patients, 10 numeric features
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling is optional for OLS, but standardized coefficients are comparable in size
model = make_pipeline(StandardScaler(), LinearRegression())
cv_rmse = -cross_val_score(model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error")
print(f"CV RMSE: {cv_rmse.mean():.1f} ± {cv_rmse.std():.1f}")

model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"Test RMSE: {root_mean_squared_error(y_test, pred):.1f}, R²: {r2_score(y_test, pred):.3f}")
coefs = pd.Series(model[-1].coef_, index=X.columns).sort_values(key=abs, ascending=False)
print("Standardized coefficients:")
print(coefs.round(1).head(5))`,
    output: 'Prints a 5-fold CV RMSE around 55 ± 3, a test RMSE around 53 with R² ≈ 0.45, and the five largest standardized coefficients (s1, s5, bmi, …).',
    pitfalls: [
      "Interpreting raw coefficient sizes across features with different units — standardize first for comparison.",
      "Including all one-hot dummies plus an intercept in statsmodels (the dummy-variable trap); sklearn's solver tolerates it, but the coefficients become hard to read.",
      "Ignoring multicollinearity: a coefficient with the 'wrong' sign is often a VIF problem, not a business insight.",
      "Leaving skewed targets (income, price) untransformed — try log(y).",
    ],
    related: ['simple-linear-regression', 'ridge-regression', 'multicollinearity', 'vif', 'coefficients-interpretation', 'residual-analysis'],
    next: ['ridge-regression', 'residual-analysis'],
    nextText: 'If coefficients look unstable or there are many features, move to Ridge; always inspect the residuals.',
    mathConcepts: ['matrix-multiplication', 'transpose', 'matrix-inverse', 'loss-functions', 'partial-derivatives'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Weighted sum of features with weights chosen to minimize squared error (ordinary least squares).',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'Rule of thumb: at least 10–20 rows per feature',
      scaling: 'not-needed',
      scalingNote: 'Predictions are unchanged by scaling; standardize only if you want comparable coefficient sizes or plan to add regularization.',
      assumptions: ['Linear, additive relationship', 'Independent errors', 'Homoscedasticity (constant error variance)', 'Little multicollinearity', 'Normal errors (for inference only)'],
      hyperparams: [['fit_intercept', 'Learn the intercept b (almost always True)'], ['positive', 'Force all coefficients ≥ 0 (useful for marketing-mix models)']],
      complexity: 'Training O(n·p² + p³); prediction O(p)',
      overfitting: 'Low when n ≫ p; high when p approaches n or with many noisy features',
      evaluation: 'CV RMSE / MAE / R² (adjusted R² for comparing feature sets); residual plots; VIF',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.linear_model.LinearRegression (statsmodels.api.OLS for p-values)',
    },
  },

  'polynomial-regression': {
    summary: 'Linear regression on polynomial features (x, x², x³, x₁·x₂ …) so a linear model can fit curves and interactions.',
    simple: "Polynomial regression is still linear regression, but you first create new columns such as x² and x·z. The model stays linear in its weights, yet the prediction can now bend. The degree controls how wiggly the curve can be: degree 2 gives a parabola, while a high degree gives a curve that can chase every noisy point.",
    why: "Many relationships curve — fuel use vs. speed, sales vs. price, yield vs. fertilizer (rising, then falling). Polynomial terms let a fast, interpretable linear model capture this without switching to a black-box model.",
    how: [
      "Choose a degree d (usually 2 or 3).",
      "Use PolynomialFeatures to generate all powers and products of the features up to degree d.",
      "Scale the expanded features (x³ can be enormous next to x).",
      "Fit a linear model — preferably Ridge, because polynomial columns are highly correlated.",
      "Choose d (and alpha) by cross-validation: training error always falls as d grows, but validation error forms a U-shape.",
    ],
    whenToUse: [
      "A clear curved trend in residual or scatter plots, with few input features",
      "You want a smooth, closed-form curve that is still explainable (e.g. an optimum price point)",
      "Physical / economic relationships known to be quadratic",
    ],
    whenToAvoid: [
      "Many features — the number of terms explodes (p = 50 at degree 3 gives over 23,000 columns)",
      "Predictions far outside the training range (polynomials shoot to ±∞)",
      "Complex non-linearity with thresholds — trees handle it better",
    ],
    pros: [
      "Captures curvature and interactions with a linear, fast solver",
      "Coefficients still interpretable at low degree",
      "Easy to combine with Ridge/Lasso for control",
    ],
    cons: [
      "Feature count grows combinatorially with degree",
      "High degrees overfit badly and behave wildly at the edges",
      "Expanded features are strongly correlated (needs regularization and scaling)",
    ],
    math: {
      formulas: [
        { label: 'Degree-d model (one feature)', tex: String.raw`\hat y = b + w_1 x + w_2 x^2 + \dots + w_d x^d` },
        { label: 'Number of terms (p features, degree d)', tex: String.raw`\binom{p+d}{d}` },
      ],
      symbols: [
        ['d', 'polynomial degree'],
        ['w_k', 'coefficient of the k-th power / interaction term'],
        ['p', 'number of original features'],
      ],
      notes: 'The model is linear in the weights w, so ordinary least squares (or Ridge) still applies.',
    },
    example: "An electric-scooter maker models battery range (km) against cruising speed. Range peaks near 28 km/h and falls at both lower speeds (motor inefficiency) and higher speeds (drag). A degree-2 polynomial gives range ≈ 42 + 3.1·v − 0.055·v², with CV RMSE 2.1 km versus 6.8 km for a straight line. Marketing uses the peak to advertise 'up to 86 km at 28 km/h'.",
    code: String.raw`import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
speed = rng.uniform(5, 55, 40).reshape(-1, 1)          # only 40 test rides
rng_km = 42 + 3.1 * speed[:, 0] - 0.055 * speed[:, 0] ** 2 + rng.normal(0, 2, 40)

for degree in [1, 2, 3, 8, 15]:
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False),
                          StandardScaler(), LinearRegression())
    rmse = -cross_val_score(model, speed, rng_km, cv=5,
                            scoring="neg_root_mean_squared_error").mean()
    print(f"degree={degree:2d}  CV RMSE={rmse:.2f} km")`,
    output: 'Prints CV RMSE per degree: about 9.6 km for the straight line, about 1.5 km at degree 2–3, then rising again (≈1.8 km at degree 8, ≈2.1 km at degree 15) as the unregularized curve starts fitting noise.',
    pitfalls: [
      "Fitting PolynomialFeatures on the whole dataset before splitting is harmless, but scaling must still happen inside the pipeline.",
      "Choosing the degree by training error — it always prefers the highest degree.",
      "Forgetting that interaction_only=True exists when you only want x₁·x₂-style terms.",
    ],
    related: ['polynomial-features', 'interaction-features', 'ridge-regression', 'overfitting', 'validation-curves'],
    next: ['validation-curves', 'ridge-regression'],
    nextText: 'Use a validation curve over the degree, and regularize the expanded features with Ridge.',
    mathConcepts: ['model-complexity', 'overfitting', 'bias-variance-tradeoff', 'loss-functions'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Expand features into powers and products, then fit a linear model on the expanded set.',
      dataTypes: 'Numerical features (few of them)',
      dataRequirements: 'Needs noticeably more rows than expanded terms; works on hundreds of rows for degree 2–3 with few features',
      scaling: 'required',
      scalingNote: 'Powers of unscaled features differ by orders of magnitude, which hurts numerical stability and any penalty term.',
      assumptions: ['Target is a smooth polynomial function of the inputs', 'Same error assumptions as linear regression'],
      hyperparams: [
        ['degree', 'Too low → underfits the curve; too high → wild oscillation and overfitting. Usually 2–3.'],
        ['interaction_only', 'Keep only cross terms (x₁·x₂), no pure powers'],
        ['alpha (of the Ridge step)', 'Controls the wiggliness of high-degree fits'],
      ],
      complexity: 'Training O(n·m² + m³) with m = C(p+d, d) expanded features; prediction O(m)',
      overfitting: 'Grows quickly with degree; control with CV-chosen degree and Ridge',
      evaluation: 'CV RMSE vs. degree (validation curve); residual plot; check behaviour at range edges',
      trainSpeed: 4, predictSpeed: 5, interpretability: 3,
      library: 'sklearn.preprocessing.PolynomialFeatures + sklearn.linear_model.LinearRegression / Ridge',
    },
  },

  'ridge-regression': {
    summary: 'Linear regression with an L2 penalty that shrinks coefficients to reduce overfitting and handle correlated features.',
    simple: "Ridge is ordinary linear regression with a 'spending limit' on the coefficients. Besides fitting the data, the model pays a price for every large coefficient, so it prefers many small, shared weights over a few huge ones. One knob, alpha, sets how strict the limit is: alpha = 0 is plain linear regression, and a very large alpha squeezes all coefficients towards zero.",
    why: String.raw`**What regularization means:** adding a penalty to the loss that discourages overly complex models, trading a little bias for a large drop in variance. **What happens without it:** plain least squares chooses whatever coefficients fit the training rows best. With many or correlated features (e.g. 'price incl. GST' and 'price excl. GST'), many very different coefficient combinations fit almost equally well. OLS then picks extreme values like +950 and −940 that cancel on the training data but explode on new data. When $p \ge n$, OLS has no unique answer at all. **What Ridge does:** the L2 penalty makes huge coefficients expensive. Correlated features end up sharing the weight, the solution becomes unique and stable, and test error usually drops.`,
    how: [
      "Start from the linear model ŷ = w·x + b.",
      "Add the penalty α·Σwⱼ² (squared L2 norm of the weights) to the squared-error loss. The intercept b is not penalized.",
      "Minimizing the sum means trading training error against coefficient size: a weight only grows if it reduces the error enough to pay for its penalty.",
      "How L2 shrinks: the gradient of the penalty is 2αwⱼ, a pull towards zero proportional to the weight's size. Big weights get pulled hard, small ones gently, so weights shrink smoothly but almost never become exactly zero (unlike Lasso).",
      "Geometrically, the solution is the best least-squares fit inside a circle (sphere) of allowed weight sizes. A bigger alpha means a smaller sphere.",
      "Closed form: w = (XᵀX + αI)⁻¹Xᵀy. Adding αI to the diagonal makes the matrix always invertible — that is why Ridge cures multicollinearity.",
      "Alpha too small (→ 0): you are back to OLS, with high variance and unstable, possibly huge coefficients under multicollinearity. Alpha too large: all weights are crushed towards 0 and predictions approach the mean of y (underfitting).",
      "Standardize features first (the penalty treats all weights equally), then choose alpha by cross-validation over a log-spaced grid (e.g. 10⁻³ … 10³) using RidgeCV or GridSearchCV.",
    ],
    whenToUse: [
      "Many features that are correlated (multicollinearity), e.g. marketing channels, sensor readings, lagged values",
      "p is large relative to n, or even p > n",
      "You believe most features contribute a little, rather than a few contributing a lot",
      "You want a stable, fast, interpretable baseline that beats plain OLS",
    ],
    whenToAvoid: [
      "You need automatic feature selection / a sparse model (use Lasso or Elastic Net)",
      "Strongly non-linear relationships or interactions (use trees, or add features)",
      "Heavy outliers in the target (use Huber regression)",
    ],
    pros: [
      "Stable coefficients under multicollinearity; always has a unique solution",
      "Usually lower test error than OLS (better bias–variance trade-off)",
      "Closed form and very fast; RidgeCV tunes alpha almost for free (efficient leave-one-out)",
      "Keeps all features, so coefficients remain interpretable as shrunken effects",
    ],
    cons: [
      "Does not set coefficients to exactly zero — no feature selection",
      "Requires feature scaling",
      "Still a linear model",
      "Coefficients are biased towards zero, so standard p-values no longer apply",
    ],
    math: {
      formulas: [
        { label: 'Objective', tex: String.raw`\min_{w,b}\ \sum_{i=1}^{n}(y_i-\hat y_i)^2+\alpha\sum_{j=1}^{p}w_j^2` },
        { label: 'Closed form', tex: String.raw`\hat w=(X^\top X+\alpha I)^{-1}X^\top y` },
        { label: 'Comparison: Lasso and Elastic Net penalties', tex: String.raw`\text{Lasso: }\alpha\sum_j |w_j| \qquad \text{EN: }\alpha\Big(\rho\sum_j|w_j|+\tfrac{1-\rho}{2}\sum_j w_j^2\Big)` },
      ],
      symbols: [
        [String.raw`\alpha`, 'regularization strength (≥ 0); 0 = plain linear regression'],
        ['w_j', 'coefficient of feature j'],
        [String.raw`\hat y_i`, 'prediction for example i'],
        ['I', 'identity matrix'],
        [String.raw`\rho`, 'Elastic Net mix (l1_ratio): 1 = Lasso, 0 = Ridge'],
      ],
      notes: 'Adding αI makes XᵀX invertible even when features are perfectly correlated. In SVD terms, Ridge shrinks each direction of the data by d²/(d² + α), so low-variance (noisy) directions are shrunk most.',
    },
    example: "A retail chain predicts weekly store sales (₹ lakh) from 40 features: price, discounts, TV/digital/print spend, footfall, weather and festival flags — many of them correlated (TV and digital campaigns usually run together). OLS gives TV spend a coefficient of −3.2 and digital +5.9 (nonsense). Ridge with CV-chosen alpha = 12 gives +0.9 and +1.1, and test RMSE falls from ₹4.6 lakh to ₹3.9 lakh. Ridge vs Lasso vs Elastic Net: Lasso would drop one of the two channels (unstable choice between correlated twins), Elastic Net keeps both but can drop truly useless features, and Ridge keeps everything with shared weight.",
    code: String.raw`import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import root_mean_squared_error, r2_score

# 40 features built from 8 hidden drivers -> groups of 5 almost-identical "twin" features
rng = np.random.default_rng(42)
Z = rng.normal(size=(80, 8))
X = np.repeat(Z, 5, axis=1) + 0.05 * rng.normal(size=(80, 40))
y = Z @ rng.normal(3, 1, 8) + rng.normal(0, 3, 80)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 1) Baseline: no regularization
ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
print(f"OLS   test RMSE={root_mean_squared_error(y_test, ols.predict(X_test)):.2f}  "
      f"max |coef|={np.abs(ols[-1].coef_).max():.1f}")

# 2) Ridge tuned with GridSearchCV (scaler inside the pipeline -> no leakage)
pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])
grid = {"ridge__alpha": np.logspace(-3, 3, 25)}
search = GridSearchCV(pipe, grid, cv=5, scoring="neg_root_mean_squared_error").fit(X_train, y_train)
best = search.best_estimator_
pred = best.predict(X_test)
print(f"Best alpha: {search.best_params_['ridge__alpha']:.3g}")
print(f"Ridge test RMSE={root_mean_squared_error(y_test, pred):.2f}  R²={r2_score(y_test, pred):.3f}  "
      f"max |coef|={np.abs(best[-1].coef_).max():.1f}")

# 3) Same thing, faster: RidgeCV uses efficient leave-one-out CV
rcv = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(X_train, y_train)
print(f"RidgeCV chose alpha={rcv[-1].alpha_:.3g}")

# 4) How alpha shrinks the coefficients
for a in [0.001, 1, 100, 10000]:
    w = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X_train, y_train)[-1].coef_
    print(f"alpha={a:>8}: ||w||2={np.linalg.norm(w):8.2f}  coefficients exactly 0: {(w == 0).sum()}")`,
    output: 'Prints the OLS test RMSE (≈4.5) with a largest coefficient around 27 (twin features cancelling each other), then the CV-chosen alpha with a lower Ridge test RMSE (≈3.3) and a largest coefficient near 1, the alpha chosen by RidgeCV, and a table where the coefficient norm shrinks steadily as alpha grows while the count of exactly-zero coefficients stays 0.',
    pitfalls: [
      "Forgetting to scale features — the penalty then punishes features measured in small units (lakhs vs rupees) more.",
      "Fitting the scaler on all data before CV — put it inside the Pipeline.",
      "Searching alpha on a linear grid (1, 2, 3 …) — use a log grid, because good values span orders of magnitude.",
      "Reading Ridge coefficients as unbiased effect sizes — they are deliberately shrunk.",
      "Expecting Ridge to remove useless features — it only shrinks them.",
    ],
    related: ['lasso-regression', 'elastic-net', 'l2-regularization', 'multicollinearity', 'bias-variance-tradeoff', 'standard-scaler'],
    next: ['hyperparameter-tuning', 'rmse'],
    nextText: 'Tune alpha with cross-validation, then evaluate with RMSE/MAE on the test set.',
    mathConcepts: ['l2-regularization', 'matrix-inverse', 'norms', 'loss-functions', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Least squares plus a penalty on the squared size of the coefficients (L2), which shrinks them smoothly towards zero.',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'Works from ~100 rows; handles p > n',
      scaling: 'required',
      scalingNote: 'The penalty treats all coefficients equally, so features must share a scale (StandardScaler).',
      assumptions: ['Linear relationship', 'Independent errors', 'Roughly constant error variance', 'Many small effects rather than a few large ones'],
      hyperparams: [
        ['alpha', 'Regularization strength. Too small → OLS behaviour, unstable/huge coefficients, overfitting. Too large → all coefficients ≈ 0, predictions ≈ mean (underfitting). Search 10⁻³…10³ on a log grid.'],
        ['solver', "'auto' is fine; 'sag'/'saga' for very large n, 'cholesky' for the fast closed form"],
        ['fit_intercept', 'Intercept is learned and never penalized'],
      ],
      complexity: 'Training O(n·p² + p³); prediction O(p)',
      overfitting: 'Low with a CV-tuned alpha; high only when alpha is near 0 with many correlated features',
      evaluation: 'RMSE / MAE / R² with K-Fold CV; inspect residuals and the coefficient path vs alpha',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.linear_model.Ridge / RidgeCV',
    },
  },

  'lasso-regression': {
    summary: 'Linear regression with an L1 penalty that shrinks coefficients and sets many exactly to zero — built-in feature selection.',
    simple: "Lasso is like Ridge, but the penalty is the sum of absolute coefficient values instead of squared values. That small change has a big effect: Lasso pushes unhelpful coefficients all the way to zero, so the final model uses only a subset of features. The bigger alpha is, the fewer features survive.",
    why: "When you have dozens or hundreds of candidate features but suspect only a few really matter, OLS overfits and Ridge keeps everything. Lasso gives a sparse, easier-to-explain model and performs feature selection and fitting in one step. It is the standard tool for problems like 'which 10 of these 200 KPIs actually drive revenue?'.",
    how: [
      "Start from least squares and add the penalty α·Σ|wⱼ| (the L1 norm).",
      "The L1 penalty pulls every non-zero weight towards zero with the same constant force α, no matter how small the weight is. Ridge's pull weakens as the weight gets small, but Lasso's does not, so weak features are pushed exactly to zero.",
      "Geometrically, the allowed region is a diamond with corners on the axes. The best-fit contour usually touches a corner, where some weights are exactly 0.",
      "There is no closed form (|w| is not differentiable at 0). scikit-learn uses coordinate descent: update one weight at a time with a 'soft-threshold' — if its correlation with the current residual is weaker than α, it is set to 0.",
      "As alpha increases from 0, features drop out one by one (the 'Lasso path'). LassoCV finds the alpha with the best CV error.",
      "Alpha too small → almost OLS with every feature kept (overfits). Alpha too large → every coefficient becomes 0 and the model predicts the mean.",
      "Among highly correlated features, Lasso tends to pick one arbitrarily and zero the others, and the choice can flip between data samples (use Elastic Net if this matters).",
    ],
    whenToUse: [
      "Many features, and you expect only a few to matter (sparse truth)",
      "You need a compact, explainable model or want to cut data-collection cost by dropping features",
      "As an embedded feature-selection step before another model",
      "p > n situations (genomics, wide marketing data), keeping in mind that Lasso selects at most n features",
    ],
    whenToAvoid: [
      "Groups of strongly correlated features that should be kept together (use Elastic Net or Ridge)",
      "Most features contribute a little (Ridge usually predicts better)",
      "You need stable, reproducible feature selection across data refreshes without checks",
    ],
    pros: [
      "Automatic feature selection — produces sparse, readable models",
      "Handles p > n",
      "Fast coordinate-descent solver; LassoCV tunes alpha efficiently along the path",
      "Reduces overfitting like Ridge",
    ],
    cons: [
      "Unstable choice among correlated features",
      "Selects at most n features when p > n",
      "Shrinks the surviving coefficients too, biasing large effects downward",
      "Requires scaling; a linear model only",
    ],
    math: {
      formulas: [
        { label: 'Objective (scikit-learn form)', tex: String.raw`\min_{w,b}\ \frac{1}{2n}\sum_{i=1}^{n}(y_i-\hat y_i)^2+\alpha\sum_{j=1}^{p}|w_j|` },
        { label: 'Soft-thresholding update (standardized features)', tex: String.raw`w_j \leftarrow \operatorname{sign}(z_j)\,\max(|z_j|-\alpha,\ 0)` },
      ],
      symbols: [
        [String.raw`\alpha`, 'regularization strength; larger → more coefficients exactly 0'],
        ['|w_j|', 'absolute value of coefficient j (L1 norm term)'],
        ['z_j', 'correlation of feature j with the current partial residual'],
        ['n', 'number of rows (sklearn scales the loss by 1/2n, so alpha values differ from Ridge)'],
      ],
      notes: 'The constant-size pull of the L1 penalty is what creates exact zeros; Ridge’s pull 2αwⱼ fades as wⱼ → 0, so Ridge never reaches zero.',
    },
    example: "A fintech app has 180 behavioural features (screen views, session counts, notification opens…) to predict next-month transaction value per user (₹). LassoCV keeps 23 features, with a CV RMSE of ₹1,140 versus ₹1,190 for Ridge using all 180. The product team now tracks only those 23 signals in their dashboard, cutting event-logging cost by 60%.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV, Lasso
from sklearn.metrics import root_mean_squared_error

# 100 features, only 10 truly informative
X, y = make_regression(n_samples=300, n_features=100, n_informative=10,
                       noise=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42, max_iter=5000))
lasso.fit(X_train, y_train)
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(X_train, y_train)

coef = lasso[-1].coef_
print(f"LassoCV alpha = {lasso[-1].alpha_:.3f}")
print(f"Non-zero coefficients: {np.sum(coef != 0)} of {coef.size}")
print(f"Lasso test RMSE = {root_mean_squared_error(y_test, lasso.predict(X_test)):.2f}")
print(f"Ridge test RMSE = {root_mean_squared_error(y_test, ridge.predict(X_test)):.2f}")

# Effect of alpha on sparsity
for a in [0.01, 1, 10, 100]:
    w = make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=5000)).fit(X_train, y_train)[-1].coef_
    print(f"alpha={a:>6}: features kept = {np.sum(w != 0)}")`,
    output: 'Prints the CV-chosen alpha, roughly 20–30 non-zero coefficients out of 100, a Lasso test RMSE clearly lower than Ridge on this sparse problem, and a table where the number of kept features falls from ~100 to 0 as alpha grows.',
    pitfalls: [
      "Not scaling features, so the selection favours features in large units.",
      "Treating the selected subset as 'the true drivers' — with correlated features it is one of several equally good subsets; check stability with bootstrap resampling.",
      "ConvergenceWarning at small alpha — raise max_iter or tol.",
      "Comparing alpha values between Lasso and Ridge — they are on different scales.",
    ],
    related: ['ridge-regression', 'elastic-net', 'l1-regularization', 'lasso-feature-selection', 'multicollinearity', 'standard-scaler'],
    next: ['hyperparameter-tuning', 'rmse'],
    nextText: 'Tune alpha with LassoCV or GridSearchCV, then evaluate on the hold-out set and check which features survived.',
    mathConcepts: ['l1-regularization', 'norms', 'loss-functions', 'bias-variance-tradeoff', 'gradient-based-optimization'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Least squares plus a penalty on the absolute size of the coefficients (L1), which drives weak coefficients exactly to zero.',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'Works from ~100 rows; good for wide data (p ≫ n)',
      scaling: 'required',
      scalingNote: 'The L1 penalty treats all coefficients equally; without scaling the feature selection depends on units.',
      assumptions: ['Linear relationship', 'Only a few features truly matter (sparsity)', 'Features not too strongly correlated (for stable selection)'],
      hyperparams: [
        ['alpha', 'Too small → nearly OLS, keeps everything, overfits. Too large → all coefficients 0. Tune on a log scale with LassoCV.'],
        ['max_iter / tol', 'Coordinate-descent stopping criteria; raise max_iter if you see ConvergenceWarning'],
        ['selection', "'cyclic' (default) or 'random' (faster on large p)"],
      ],
      complexity: 'Training roughly O(n·p) per coordinate-descent pass × number of passes; prediction O(non-zero p)',
      overfitting: 'Low with tuned alpha; selection itself can overfit if chosen on the test set',
      evaluation: 'CV RMSE / MAE / R²; number and stability of selected features; residual plot',
      trainSpeed: 4, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.linear_model.Lasso / LassoCV',
    },
  },

  'elastic-net': {
    summary: 'Linear regression combining L1 (Lasso) and L2 (Ridge) penalties — sparse like Lasso, stable with correlated features like Ridge.',
    simple: "Elastic Net blends Ridge and Lasso. A mixing knob (l1_ratio) decides how much of each penalty to use: 1 is pure Lasso and 0 is pure Ridge. With a mix such as 0.5, it can still drop useless features to zero, but when several features are correlated it keeps them together and shares the weight, instead of arbitrarily picking one.",
    why: "Lasso alone is unstable with groups of correlated features and can select at most n features. Ridge alone never selects. Real datasets — marketing channels, sensor arrays, gene expression, financial ratios — often have both many irrelevant features and correlated groups. Elastic Net handles both situations.",
    how: [
      "Add both penalties to the squared-error loss: α·[ρ·Σ|wⱼ| + (1−ρ)/2·Σwⱼ²], where ρ = l1_ratio.",
      "The L1 part creates exact zeros (feature selection); the L2 part makes the problem strictly convex and spreads weight across correlated features (the 'grouping effect').",
      "Solve with coordinate descent (as in Lasso), with a soft-threshold that is also divided by (1 + L2 term).",
      "Tune two hyperparameters: alpha (overall strength) and l1_ratio (the mix). ElasticNetCV searches alpha along a path for each l1_ratio in a list like [0.1, 0.5, 0.7, 0.9, 0.95, 1].",
      "Alpha too small → close to OLS and overfits; too large → everything 0. l1_ratio near 1 → Lasso-like sparsity and instability; near 0 → Ridge-like with no selection.",
      "Ridge vs Lasso vs Elastic Net: choose Ridge when you expect many small effects, Lasso when you expect few strong, fairly independent effects, and Elastic Net when you expect few strong effects that come in correlated groups — or when you are unsure, since it includes the other two as special cases.",
    ],
    whenToUse: [
      "Many features with correlated groups, and you still want some feature selection",
      "p ≫ n (Elastic Net can select more than n features, unlike Lasso)",
      "You cannot decide between Ridge and Lasso — let CV choose l1_ratio",
    ],
    whenToAvoid: [
      "Small, clean feature sets where OLS/Ridge is already stable",
      "Non-linear problems (trees, kernels)",
      "You cannot afford a 2-D hyperparameter search (rarely a real constraint)",
    ],
    pros: [
      "Feature selection plus stability under correlation (grouping effect)",
      "Generalizes Ridge and Lasso — CV can recover either",
      "Fast coordinate descent; ElasticNetCV handles tuning",
    ],
    cons: [
      "Two hyperparameters to tune",
      "Double shrinkage can over-shrink large coefficients",
      "Requires scaling; still linear",
    ],
    math: {
      formulas: [
        { label: 'Objective (scikit-learn form)', tex: String.raw`\min_{w,b}\ \frac{1}{2n}\lVert y-Xw-b\rVert_2^2+\alpha\rho\lVert w\rVert_1+\frac{\alpha(1-\rho)}{2}\lVert w\rVert_2^2` },
      ],
      symbols: [
        [String.raw`\alpha`, 'overall regularization strength'],
        [String.raw`\rho`, 'l1_ratio in [0, 1]: 1 = Lasso, 0 = Ridge'],
        [String.raw`\lVert w\rVert_1`, 'sum of absolute coefficients (creates zeros)'],
        [String.raw`\lVert w\rVert_2^2`, 'sum of squared coefficients (stabilizes, groups correlated features)'],
      ],
      notes: 'With ρ < 1 the objective is strictly convex, so the solution is unique even with perfectly correlated features.',
    },
    example: "An FMCG company models monthly sales of a shampoo brand across 120 districts using 90 features: TV GRPs per channel, digital spend per platform, distributor promotions and price indices — channels move in correlated groups. Lasso keeps only 'Star Plus GRP' from the TV group and changes its choice when the data is refreshed. Elastic Net (l1_ratio = 0.5) keeps all 6 TV channels with similar weights, drops 41 irrelevant features, and reaches the best CV RMSE (₹2.3 lakh vs ₹2.5 lakh for Lasso).",
    code: String.raw`import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV, LassoCV
from sklearn.metrics import root_mean_squared_error, r2_score

# 10 groups of 5 correlated features (like TV channels) + 30 pure-noise features.
# Only the first 3 groups (15 features) truly drive the target.
rng = np.random.default_rng(42)
Z = rng.normal(size=(200, 10))
X = np.hstack([np.repeat(Z, 5, axis=1) + 0.3 * rng.normal(size=(200, 50)),
               rng.normal(size=(200, 30))])
w_true = np.zeros(80); w_true[:15] = 3
y = X @ w_true + rng.normal(0, 5, 200)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

enet = make_pipeline(StandardScaler(),
                     ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
                                  cv=5, max_iter=10000, random_state=42))
enet.fit(X_train, y_train)
m = enet[-1]
pred = enet.predict(X_test)
print(f"Best l1_ratio={m.l1_ratio_}, alpha={m.alpha_:.4f}")
print(f"Non-zero coefficients: {np.sum(m.coef_ != 0)} / {m.coef_.size} "
      f"(true drivers kept: {np.sum(m.coef_[:15] != 0)} / 15)")
print(f"Elastic Net test RMSE={root_mean_squared_error(y_test, pred):.2f}, R²={r2_score(y_test, pred):.3f}")

lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=10000, random_state=42)).fit(X_train, y_train)
print(f"Lasso       test RMSE={root_mean_squared_error(y_test, lasso.predict(X_test)):.2f}, "
      f"non-zero={np.sum(lasso[-1].coef_ != 0)}")`,
    output: 'Prints the CV-selected mix (l1_ratio ≈ 0.7) and alpha, about 46 of 80 non-zero coefficients including all 15 true drivers, then test RMSE ≈ 6.5 for Elastic Net and ≈ 6.2 for Lasso with fewer features kept. Accuracy is similar here; the benefit of Elastic Net is that whole correlated groups are kept with shared weights instead of one arbitrary member.',
    pitfalls: [
      "Confusing names: sklearn's alpha is the overall strength and l1_ratio the mix; in glmnet (R) these are called lambda and alpha.",
      "Using l1_ratio = 0 in ElasticNetCV (inefficient — use RidgeCV instead).",
      "Not scaling features.",
      "Reporting the CV-chosen hyperparameters' CV score as the final performance — evaluate on the test set.",
    ],
    related: ['ridge-regression', 'lasso-regression', 'l1-regularization', 'l2-regularization', 'multicollinearity', 'grid-search'],
    next: ['hyperparameter-tuning', 'rmse'],
    nextText: 'Tune alpha and l1_ratio together with ElasticNetCV or a grid search, then evaluate RMSE/MAE on the test set.',
    mathConcepts: ['l1-regularization', 'l2-regularization', 'norms', 'loss-functions', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Least squares with a weighted mix of L1 and L2 penalties: sparse selection plus stability for correlated groups.',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'Works from ~100 rows; designed for wide, correlated data',
      scaling: 'required',
      scalingNote: 'Both penalties treat coefficients equally; features must be on a common scale.',
      assumptions: ['Linear relationship', 'Sparse effects, possibly in correlated groups', 'Independent errors'],
      hyperparams: [
        ['alpha', 'Overall strength. Too small → overfits like OLS; too large → all zero.'],
        ['l1_ratio', 'Mix between L1 and L2. Near 1 → Lasso (sparse, unstable with correlation); near 0 → Ridge (no selection). Try [0.1, 0.5, 0.7, 0.9, 0.95, 1].'],
        ['max_iter', 'Increase if coordinate descent does not converge'],
      ],
      complexity: 'Training O(n·p) per coordinate-descent pass × passes × grid size; prediction O(p)',
      overfitting: 'Low with tuned alpha and l1_ratio',
      evaluation: 'CV RMSE / MAE / R²; stability of selected features across folds',
      trainSpeed: 4, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.ElasticNet / ElasticNetCV',
    },
  },

  'bayesian-ridge': {
    summary: 'A Bayesian version of Ridge that learns the regularization strength from the data and returns a predictive standard deviation with each prediction.',
    simple: "Bayesian Ridge treats the coefficients as uncertain quantities with a 'prior belief' that they are small — the same idea as Ridge's penalty. Instead of you tuning alpha, it estimates both the noise level and the prior strength directly from the data. Each prediction comes with an uncertainty, e.g. '₹42,000 ± ₹3,500'.",
    why: "Ridge needs cross-validation to pick alpha, and it gives only a point estimate. On small datasets, CV is noisy and decision-makers often need to know how sure the model is. Bayesian Ridge solves both: automatic regularization (no grid search) and error bars.",
    how: [
      "Assume y = Xw + noise, with Gaussian noise of precision α (precision = 1/variance).",
      "Put a Gaussian prior on the weights, w ~ N(0, λ⁻¹I): before seeing data, small weights are more likely. This is exactly Ridge's L2 penalty with strength λ/α.",
      "Combine prior and data with Bayes' theorem to get a Gaussian posterior over w (its mean is a Ridge solution).",
      "Estimate α and λ by maximizing the marginal likelihood ('evidence'), iterating until they stop changing — this is the automatic tuning step.",
      "Predict with the posterior mean; return_std=True also gives a predictive standard deviation that combines noise and coefficient uncertainty.",
    ],
    whenToUse: [
      "Small or medium datasets where CV for alpha is noisy",
      "You need prediction intervals / uncertainty with a linear model",
      "A robust, tuning-free linear baseline",
    ],
    whenToAvoid: [
      "You need sparse feature selection (use Lasso, or ARDRegression)",
      "Non-linear relationships (consider Gaussian Processes)",
      "Noise is clearly non-Gaussian or heteroscedastic (intervals will be wrong)",
    ],
    pros: [
      "No alpha grid search — regularization is learned",
      "Gives predictive uncertainty",
      "Stable on small data and with correlated features",
      "As fast as Ridge for moderate p",
    ],
    cons: [
      "Gaussian assumptions; intervals unreliable if violated",
      "Usually no more accurate than a well-tuned RidgeCV",
      "Slower than Ridge when p is very large (p × p matrix operations per iteration)",
    ],
    math: {
      formulas: [
        { label: 'Likelihood and prior', tex: String.raw`p(y\mid X,w,\alpha)=\mathcal N(y\mid Xw,\ \alpha^{-1}I),\qquad p(w\mid\lambda)=\mathcal N(w\mid 0,\ \lambda^{-1}I)` },
        { label: 'Posterior mean (a Ridge solution)', tex: String.raw`\mu_w=\alpha\,\Sigma_w X^\top y,\qquad \Sigma_w=(\alpha X^\top X+\lambda I)^{-1}` },
        { label: 'Predictive variance', tex: String.raw`\sigma^2(x)=\alpha^{-1}+x^\top\Sigma_w x` },
      ],
      symbols: [
        [String.raw`\alpha`, 'noise precision (1 / noise variance), learned'],
        [String.raw`\lambda`, 'weight precision — prior strength, learned (λ/α plays the role of Ridge alpha)'],
        [String.raw`\Sigma_w`, 'posterior covariance of the weights'],
        [String.raw`\mathcal N`, 'Gaussian (normal) distribution'],
      ],
      notes: 'Careful: in sklearn’s BayesianRidge, alpha_ is the noise precision and lambda_ the weight precision — the opposite of Ridge’s naming intuition.',
    },
    example: "A small Ayurvedic clinic chain with only 140 months of branch data predicts monthly revenue from staff count, footfall and local marketing spend. Bayesian Ridge forecasts a new branch at ₹6.8 lakh ± ₹0.9 lakh (1 standard deviation), so the CFO plans for the ₹5 lakh pessimistic case — no CV grid needed on such a small sample.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import root_mean_squared_error

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = make_pipeline(StandardScaler(), BayesianRidge())
cv = -cross_val_score(model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error")
print(f"CV RMSE: {cv.mean():.1f}")

model.fit(X_train, y_train)
br = model[-1]
print(f"Learned noise precision alpha_={br.alpha_:.5f}, weight precision lambda_={br.lambda_:.5f}")
print(f"Equivalent Ridge alpha = lambda_/alpha_ = {br.lambda_ / br.alpha_:.2f}")

mean, std = model.predict(X_test, return_std=True)
print(f"Test RMSE: {root_mean_squared_error(y_test, mean):.1f}")
inside = np.mean(np.abs(y_test - mean) <= 1.96 * std)
print(f"Share of test targets inside the 95% interval: {inside:.0%}")
print(f"First prediction: {mean[0]:.0f} ± {1.96 * std[0]:.0f}")`,
    output: 'Prints a CV RMSE around 55, the learned precisions and the equivalent Ridge alpha, a test RMSE around 53, the share of test points inside the 95% interval (close to 95%), and one prediction with its interval.',
    pitfalls: [
      "Mixing up sklearn's alpha_ (noise precision) with Ridge's alpha (penalty).",
      "Treating the intervals as reliable when residuals are skewed or heteroscedastic — check coverage on a test set.",
      "Forgetting to scale features (the prior is the same for all weights).",
    ],
    related: ['ridge-regression', 'gaussian-process', 'map-estimation', 'bayes-theorem', 'confidence-intervals'],
    next: ['rmse', 'residual-analysis'],
    nextText: 'Evaluate point accuracy with RMSE and check that the uncertainty intervals have the coverage they claim.',
    mathConcepts: ['bayes-theorem', 'map-estimation', 'normal-distribution', 'l2-regularization', 'matrix-inverse'],
    algo: {
      tasks: ['regression'],
      family: 'probabilistic',
      principle: 'Ridge regression derived from a Gaussian prior on the weights, with noise and prior strength estimated by maximizing the evidence.',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'Shines on small data (tens to thousands of rows); fine for larger n with moderate p',
      scaling: 'required',
      scalingNote: 'One shared prior for all weights assumes features are on comparable scales.',
      assumptions: ['Linear relationship', 'Gaussian, constant-variance noise', 'Gaussian prior on weights (small effects)'],
      hyperparams: [
        ['max_iter / tol', 'Iterations for the evidence maximization (defaults are usually fine)'],
        ['alpha_1, alpha_2, lambda_1, lambda_2', 'Gamma hyper-priors on the precisions; defaults are nearly uninformative — rarely changed'],
        ['compute_score', 'Track the log marginal likelihood per iteration (diagnostics)'],
      ],
      complexity: 'Training O(n·p² + p³) per iteration (few iterations); prediction O(p), or O(p²) with std',
      overfitting: 'Low — regularization strength is learned automatically',
      evaluation: 'CV RMSE / MAE / R²; interval coverage on the test set',
      trainSpeed: 4, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.BayesianRidge',
    },
  },
};
