// Stage 7 — Regularization & model complexity: L1, L2, bias-variance, under/overfitting, complexity.
export default {
  's7-regularization': {
    summary: 'Why a model that fits training data perfectly can still fail, and the tools (penalties, simpler models, more data) that keep it honest.',
    simple: 'A model can be too simple to capture the pattern (underfitting) or so flexible it memorises noise (overfitting). Regularization adds a "keep it simple" pressure — like L1 and L2 penalties on the weights — so the model generalizes to new data. The bias-variance tradeoff is the theory that ties these ideas together.',
  },

  'l1-regularization': {
    summary: 'Adds the sum of absolute weights, λΣ|w|, to the loss — shrinks weights and drives many exactly to zero, giving automatic feature selection.',
    simple: 'L1 regularization charges the model a fee for every unit of weight it uses, the same fee whether the weight is big or small. Weak features are not worth the fee, so their weights are set to exactly zero and they drop out. The result is a sparse model that only uses the features that really matter — this is what Lasso regression does.',
    why: 'With many features, ordinary least squares spreads weight over all of them, including noise, and overfits. The L1 penalty both reduces variance (smaller weights) and performs feature selection, producing simpler, more interpretable models — useful when you suspect only a few of many features are relevant.',
    how: [
      String.raw`Add the penalty to the cost: $J(w)=\text{Loss}(w)+\lambda\sum_j|w_j|$. In sklearn's Lasso the strength is called alpha; in LogisticRegression the inverse strength is C = 1/λ.`,
      'Geometric intuition: minimizing loss subject to Σ|wⱼ| ≤ t restricts w to a diamond (a square rotated 45° in 2-D). The elliptical loss contours usually first touch the diamond at a corner — and at a corner some coordinates are exactly 0.',
      String.raw`Algebraic intuition: the L1 gradient is the constant $\lambda\,\text{sign}(w_j)$; it keeps pushing with the same force even when $w_j$ is tiny, so small weights get pushed all the way to 0.`,
      String.raw`Solvers use coordinate descent with soft-thresholding: $w_j\leftarrow\text{sign}(\rho_j)\max(|\rho_j|-\lambda,0)$ (|w| is not differentiable at 0, so plain gradient descent is not used).`,
      'Increase λ → more zeros (sparser model, more bias); decrease λ → closer to ordinary least squares. Tune λ with cross-validation (LassoCV).',
      'Always standardize features first; otherwise the penalty unfairly targets features measured in small units.',
    ],
    whenToUse: [
      'Lasso regression and Lasso-based feature selection (SelectFromModel with Lasso).',
      'LogisticRegression(penalty="l1", solver="liblinear" or "saga") for sparse classifiers; LinearSVC(penalty="l1").',
      'Elastic Net combines L1 with L2.',
      'High-dimensional data (p close to or larger than n) where you expect only a few relevant features.',
    ],
    whenToAvoid: [
      'Limitation: with groups of correlated features, L1 picks one somewhat arbitrarily and drops the others — use Elastic Net.',
      'Limitation: selected features can change between bootstrap samples (unstable selection).',
      'Limitation: if p > n, Lasso selects at most n features.',
      'Misconception: a zero coefficient proves the feature is useless — it may be redundant with a kept, correlated feature.',
    ],
    pros: [
      'Produces sparse, interpretable models.',
      'Built-in feature selection.',
      'Convex: a unique optimal objective value and efficient solvers.',
    ],
    cons: [
      'Unstable with correlated features.',
      'Biases large coefficients toward zero too.',
      'Non-differentiable at 0, needs special solvers.',
    ],
    math: {
      formulas: [
        { label: 'L1-regularized objective (Lasso)', tex: String.raw`\min_w\ \frac{1}{2n}\lVert y-Xw\rVert_2^2+\lambda\lVert w\rVert_1,\qquad\lVert w\rVert_1=\sum_{j=1}^{p}|w_j|` },
        { label: 'Constrained (geometric) form', tex: String.raw`\min_w\ \lVert y-Xw\rVert_2^2\quad\text{s.t.}\quad\sum_j|w_j|\le t` },
        { label: 'Soft-thresholding operator', tex: String.raw`S_\lambda(\rho)=\operatorname{sign}(\rho)\,\max(|\rho|-\lambda,\ 0)` },
      ],
      symbols: [
        [String.raw`\lambda`, 'regularization strength (sklearn: alpha)'],
        [String.raw`\lVert w\rVert_1`, 'L1 norm: sum of absolute weights'],
        ['t', 'budget for the total absolute weight (larger t ↔ smaller λ)'],
      ],
      notes: 'The 1/(2n) scaling matches sklearn\'s Lasso. In a Bayesian view, L1 corresponds to a Laplace prior on the weights (MAP estimation).',
    },
    example: 'A telecom churn team has 300 engineered features from usage logs. Lasso with cross-validated alpha keeps 24 non-zero coefficients; the business can read and act on those 24 drivers, and validation RMSE is better than the 300-feature OLS model.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, LinearRegression, LassoCV
from sklearn.preprocessing import StandardScaler

# 50 features, only 5 truly informative
X, y = make_regression(n_samples=200, n_features=50, n_informative=5, noise=10, random_state=42)
X = StandardScaler().fit_transform(X)

print("OLS non-zero coefs:", np.sum(np.abs(LinearRegression().fit(X, y).coef_) > 1e-6))
for alpha in [0.01, 0.1, 1, 5, 20]:
    coef = Lasso(alpha=alpha, max_iter=10_000).fit(X, y).coef_
    print(f"alpha={alpha:<5} non-zero coefs={np.sum(coef != 0):2d}  largest |coef|={np.abs(coef).max():6.1f}")

cv = LassoCV(cv=5, random_state=42).fit(X, y)
print(f"LassoCV best alpha={cv.alpha_:.3f}, kept features: {np.flatnonzero(cv.coef_)}")

# soft-thresholding by hand
rho = np.array([-3.0, -0.5, 0.2, 1.5])
print("soft-threshold(rho, 1.0):", np.sign(rho) * np.maximum(np.abs(rho) - 1.0, 0))`,
    output: 'OLS uses all 50 coefficients; as alpha grows, Lasso keeps fewer and fewer non-zero coefficients; LassoCV picks an alpha that keeps roughly the 5 informative features (plus perhaps a few small extras); soft-thresholding maps [−3, −0.5, 0.2, 1.5] to [−2, 0, 0, 0.5].',
    pitfalls: [
      'Not scaling features before applying the penalty.',
      'Interpreting which of two correlated features was kept as meaningful.',
      'Tuning alpha on the test set instead of with cross-validation.',
      'Penalizing the intercept (sklearn correctly does not).',
    ],
    related: ['lasso-regression', 'lasso-feature-selection', 'elastic-net', 'l2-regularization', 'norms', 'logistic-regression', 'map-estimation', 'overfitting'],
    next: ['l2-regularization', 'lasso-regression'],
    nextText: 'Compare with L2, which shrinks without zeroing, then see L1 in action in Lasso regression.',
  },

  'l2-regularization': {
    summary: 'Adds the sum of squared weights, λΣw², to the loss — shrinks all weights smoothly toward zero, stabilising models with many or correlated features.',
    simple: 'L2 regularization charges a fee that grows with the square of each weight, so big weights are very expensive and small ones are almost free. The model therefore spreads influence across features and keeps every weight moderate, but rarely sets any exactly to zero. This is what Ridge regression does, and it is on by default in sklearn\'s LogisticRegression.',
    why: 'Large weights make a model very sensitive to small changes in the inputs — a sign of overfitting, especially with correlated features where OLS weights can blow up in opposite directions. L2 keeps weights small, reduces variance, makes the problem numerically stable (XᵀX + λI is always invertible) and still has a closed-form solution.',
    how: [
      String.raw`Add the penalty: $J(w)=\text{Loss}(w)+\lambda\sum_j w_j^2$. sklearn Ridge calls λ alpha; LogisticRegression and SVC use C = 1/λ (smaller C = stronger L2).`,
      'Geometric intuition: the constraint Σwⱼ² ≤ t is a circle (sphere). It has no corners, so the loss contours touch it at a point where usually no coordinate is exactly 0 — weights shrink but stay non-zero.',
      String.raw`Gradient view: the penalty adds $2\lambda w_j$ to the gradient, a force proportional to the weight — strong on big weights, vanishing on small ones. In gradient descent this is "weight decay": $w\leftarrow(1-2\eta\lambda)w-\eta\nabla\text{Loss}$.`,
      String.raw`Closed form for linear regression: $\hat w=(X^\top X+\lambda I)^{-1}X^\top y$.`,
      'Tune λ by cross-validation (RidgeCV, LogisticRegressionCV); standardize features first.',
    ],
    whenToUse: [
      'Ridge regression; LogisticRegression (penalty="l2" is the default, strength via C); linear and kernel SVMs (C).',
      'Many correlated features (multicollinearity) where OLS coefficients are unstable.',
      'p close to or larger than n, where OLS has no unique solution.',
      'Neural networks as weight decay (see AdamW); XGBoost/LightGBM leaf weights (reg_lambda).',
    ],
    whenToAvoid: [
      'Limitation: does not perform feature selection — every feature stays in the model (use L1/Elastic Net for sparsity).',
      'Limitation: requires feature scaling to treat features fairly.',
      'Misconception: L2 and weight decay are identical in every optimizer — true for SGD, not for Adam (hence AdamW).',
    ],
    pros: [
      'Smooth, differentiable, convex; closed-form solution for linear regression.',
      'Handles multicollinearity gracefully.',
      'Usually improves generalization with little tuning.',
    ],
    cons: [
      'Keeps all features — less interpretable than a sparse model.',
      'Shrinks important large coefficients too (adds bias).',
      'λ must be tuned.',
    ],
    math: {
      formulas: [
        { label: 'L2-regularized objective (Ridge)', tex: String.raw`\min_w\ \lVert y-Xw\rVert_2^2+\lambda\lVert w\rVert_2^2,\qquad\lVert w\rVert_2^2=\sum_{j=1}^{p}w_j^2` },
        { label: 'Closed-form solution', tex: String.raw`\hat w_{\text{ridge}}=(X^\top X+\lambda I)^{-1}X^\top y` },
        { label: 'Gradient step = weight decay', tex: String.raw`w\leftarrow w-\eta\big(\nabla\text{Loss}(w)+2\lambda w\big)=(1-2\eta\lambda)\,w-\eta\nabla\text{Loss}(w)` },
      ],
      symbols: [
        [String.raw`\lambda`, 'regularization strength (sklearn Ridge: alpha; LogisticRegression: 1/C)'],
        [String.raw`\lVert w\rVert_2^2`, 'squared L2 norm of the weights'],
        ['I', 'identity matrix'],
      ],
      notes: 'In a Bayesian view, L2 corresponds to a Gaussian prior on the weights; the Ridge solution is the MAP estimate.',
    },
    example: 'A real-estate model uses floor area in m², in ft² and number of rooms — strongly correlated. OLS gives +900 for m² and −80 for ft², which makes no sense. Ridge with alpha = 10 spreads the effect into sensible positive weights and lowers cross-validated RMSE.',
    code: String.raw`import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
n = 60
area = rng.normal(100, 20, n)
X = np.c_[area, area * 10.76 + rng.normal(0, 1, n), area / 25 + rng.normal(0, 0.3, n)]  # m2, ft2, rooms
X = (X - X.mean(0)) / X.std(0)
y = 3 * area + rng.normal(0, 15, n)

print("OLS coefs   :", LinearRegression().fit(X, y).coef_.round(1))
for alpha in [0.1, 1, 10, 100]:
    model = Ridge(alpha=alpha).fit(X, y)
    cv = -cross_val_score(Ridge(alpha=alpha), X, y, cv=5, scoring="neg_root_mean_squared_error").mean()
    print(f"alpha={alpha:<5} coefs={model.coef_.round(1)}  ||w||={np.linalg.norm(model.coef_):6.1f}  CV RMSE={cv:.1f}")

# closed form check
lam = 10.0
w = np.linalg.solve(X.T @ X + lam * np.eye(3), X.T @ (y - y.mean()))
print("closed form (alpha=10):", w.round(1))`,
    output: 'OLS gives large, opposite-signed coefficients for the two near-identical area features; as alpha increases Ridge shrinks the weight norm and spreads the effect into similar positive weights; the closed-form solution matches Ridge(alpha=10) exactly.',
    pitfalls: [
      'Forgetting that in LogisticRegression and SVC a smaller C means more regularization.',
      'Skipping standardization so the penalty hits features unequally.',
      'Expecting L2 to remove irrelevant features.',
    ],
    related: ['ridge-regression', 'logistic-regression', 'l1-regularization', 'elastic-net', 'multicollinearity', 'svm', 'adamw', 'map-estimation'],
    next: ['bias-variance-tradeoff', 'ridge-regression'],
    nextText: 'The bias-variance tradeoff explains why adding a penalty can lower test error.',
  },

  'bias-variance-tradeoff': {
    summary: 'Expected test error = bias² + variance + irreducible noise; simple models err by bias, flexible ones by variance, and the best model balances the two.',
    simple: 'Imagine training the same kind of model on many different samples of data. Bias is how far the average prediction is from the truth — a too-simple model is wrong in the same way every time. Variance is how much predictions jump around between samples — a too-flexible model chases the noise of each sample. Making a model more flexible lowers bias but raises variance; the sweet spot minimises their sum.',
    why: 'It is the theoretical explanation for underfitting and overfitting, and it tells you what to do: high bias → more features or a more flexible model; high variance → more data, regularization, simpler model or ensembling (bagging reduces variance, boosting reduces bias).',
    how: [
      String.raw`Assume $y=f(x)+\varepsilon$ with noise variance $\sigma^2$, and a model $\hat f$ trained on a random training set.`,
      String.raw`Bias: $\mathbb{E}[\hat f(x)]-f(x)$ — systematic error of the average model.`,
      String.raw`Variance: $\mathbb{E}\big[(\hat f(x)-\mathbb{E}[\hat f(x)])^2\big]$ — how much the model changes with the training sample.`,
      String.raw`Decomposition of expected squared error: bias² + variance + $\sigma^2$. The noise term cannot be reduced by any model.`,
      'As complexity rises (polynomial degree, tree depth, fewer neighbours in KNN, smaller λ): bias falls, variance rises, test error traces a U-shape.',
      'Diagnose in practice with learning and validation curves: high train and val error → bias; low train but high val error → variance.',
    ],
    whenToUse: [
      'Choosing hyperparameters that control flexibility: max_depth, k in KNN, alpha/C, polynomial degree, number of boosting rounds.',
      'Understanding ensembles: random forests/bagging average away variance; boosting reduces bias step by step.',
      'Reading learning curves and deciding whether more data will help.',
    ],
    whenToAvoid: [
      'Limitation: the clean decomposition is for squared error; for 0-1 loss it is more complicated.',
      'Limitation: you cannot compute bias and variance on real data (you only have one sample); you infer them from curves.',
      'Misconception: complexity must always be traded off — very large over-parameterized models can show "double descent" where test error falls again.',
    ],
    pros: [
      'Unifies underfitting, overfitting, regularization and ensembling in one framework.',
      'Gives actionable diagnoses.',
      'Exact formula for squared error.',
    ],
    cons: [
      'Not directly measurable on a single dataset.',
      'Simplifies modern deep-learning behaviour.',
    ],
    math: {
      formulas: [
        { label: 'Bias-variance decomposition', tex: String.raw`\mathbb{E}\big[(y-\hat f(x))^2\big]=\underbrace{\big(\mathbb{E}[\hat f(x)]-f(x)\big)^2}_{\text{bias}^2}+\underbrace{\mathbb{E}\big[(\hat f(x)-\mathbb{E}[\hat f(x)])^2\big]}_{\text{variance}}+\underbrace{\sigma^2}_{\text{noise}}` },
      ],
      symbols: [
        ['f(x)', 'true underlying function'],
        [String.raw`\hat f(x)`, 'model trained on a random training set'],
        [String.raw`\mathbb{E}`, 'expectation over training sets (and noise)'],
        [String.raw`\sigma^2`, 'irreducible noise variance'],
      ],
      notes: 'Bagging averages B models: if they were independent, variance would drop by a factor B while bias stays the same.',
    },
    example: 'A pricing team compares a linear model (stable but consistently off on luxury homes — high bias) and a deep decision tree (great on training data but predictions swing wildly with each retrain — high variance). A random forest averages many deep trees, keeping the low bias while cutting the variance, and wins on validation RMSE.',
    code: String.raw`import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
f = lambda x: np.sin(2 * x)
sigma = 0.3
x_test = np.linspace(-1.4, 1.4, 50).reshape(-1, 1)

print("degree   bias^2   variance   noise   total(expected MSE)")
for degree in [1, 3, 5, 10]:
    preds = []
    for _ in range(200):                       # 200 different training sets
        x = rng.uniform(-1.5, 1.5, (40, 1))
        y = f(x[:, 0]) + rng.normal(0, sigma, 40)
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(x, y)
        preds.append(model.predict(x_test))
    preds = np.array(preds)
    bias2 = np.mean((preds.mean(0) - f(x_test[:, 0])) ** 2)
    var = np.mean(preds.var(0))
    print(f"{degree:6d} {bias2:8.3f} {var:10.3f} {sigma**2:7.3f} {bias2 + var + sigma**2:10.3f}")`,
    output: 'Degree 1: bias² ≈ 0.14 dominates (underfit, total ≈ 0.24). Degrees 3 and 5: bias² near 0 and variance ≈ 0.01, total ≈ 0.10 — close to the 0.09 noise floor. Degree 10: variance explodes (≈2, from wild swings near the edges), so total error rises again — the U-shape.',
    pitfalls: [
      'Adding data to fix a high-bias model — it will not help much.',
      'Adding model complexity to fix a high-variance model — it makes things worse.',
      'Confusing statistical bias here with fairness bias or the intercept "bias" term.',
    ],
    related: ['underfitting', 'overfitting', 'model-complexity', 'bias-variance-diagnosis', 'learning-curves', 'random-forest', 'bagging', 'boosting'],
    next: ['bias-variance-diagnosis', 'learning-curves'],
    nextText: 'Apply the theory: diagnose bias vs variance on your own model with learning curves.',
  },

  'underfitting': {
    summary: 'The model is too simple to capture the real pattern: error is high on both training and validation data (high bias).',
    simple: 'An underfit model has not learned enough — like fitting a straight line to data that clearly curves. It does badly even on the data it was trained on, so it will certainly do badly on new data. The fix is to give the model more capacity or better features, not more data.',
    why: 'Recognising underfitting stops you wasting effort on the wrong fix: collecting more data or adding regularization will not help a model that cannot represent the pattern. It points to feature engineering, a more flexible algorithm, or less regularization.',
    how: [
      'Symptom: training score is poor and validation score is similarly poor (small gap).',
      'Learning curve: both curves plateau early at a bad level and close together; more data does not improve them.',
      'Causes: model too simple (linear model on non-linear data), too strong regularization (large alpha, small C), too shallow trees, too few boosting rounds, missing informative features, training stopped too early.',
      'Fixes: add features (polynomial/interaction features, domain features), use a more flexible model (trees, boosting, kernel SVM), reduce regularization, train longer.',
      'Re-check that the gap stays small after the fix — you can overshoot into overfitting.',
    ],
    whenToUse: [
      'Diagnosing a model whose training accuracy/R² is already disappointing.',
      'Choosing between adding features/capacity versus collecting more data.',
      'Comparing against a baseline: an underfit model may barely beat a dummy predictor.',
    ],
    whenToAvoid: [
      'Misconception: low validation score always means overfitting — check the training score first.',
      'Limitation: some targets are inherently noisy; a modest score may be the irreducible-noise ceiling, not underfitting.',
      'Misconception: more data fixes everything — not for high bias.',
    ],
    pros: [
      'Easy to detect from training error alone.',
      'Clear remedies (more capacity / better features).',
    ],
    cons: [
      'Hard to separate from irreducible noise without domain knowledge.',
      'Fixing it raises the risk of overfitting.',
    ],
    math: {
      formulas: [
        { label: 'Underfitting signature', tex: String.raw`\text{Err}_{\text{train}}\approx\text{Err}_{\text{val}}\gg\text{Err}_{\text{target}}` },
      ],
      symbols: [
        [String.raw`\text{Err}_{\text{target}}`, 'acceptable error / Bayes (noise) error'],
      ],
      notes: 'In bias-variance terms: bias² dominates the expected error.',
    },
    example: 'An energy company predicts electricity demand with linear regression on temperature. Demand is U-shaped in temperature (heating in winter, cooling in summer), so R² is only 0.15 on both train and test. Adding temperature² lifts both to 0.8.',
    code: String.raw`import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
temp = rng.uniform(-5, 35, 600).reshape(-1, 1)
demand = 0.4 * (temp[:, 0] - 15) ** 2 + rng.normal(0, 10, 600)   # U-shaped demand
X_tr, X_va, y_tr, y_va = train_test_split(temp, demand, random_state=42)

for name, model in [("linear (underfits)", LinearRegression()),
                    ("quadratic features", make_pipeline(PolynomialFeatures(2), LinearRegression()))]:
    model.fit(X_tr, y_tr)
    print(f"{name:20s} train R2={model.score(X_tr, y_tr):.3f}  val R2={model.score(X_va, y_va):.3f}")`,
    output: 'The linear model has R² ≈ 0.00 on both train and validation (no gap — classic underfitting); adding a squared term raises both to ≈0.95.',
    pitfalls: [
      'Collecting more data for a high-bias model.',
      'Leaving default strong regularization in place (e.g. very small C).',
      'Stopping boosting or neural-net training too early.',
    ],
    related: ['bias-variance-tradeoff', 'overfitting', 'model-complexity', 'polynomial-features', 'learning-curves', 'simple-linear-regression', 'feature-engineering-overview'],
    next: ['overfitting', 'bias-variance-diagnosis'],
    nextText: 'Understand the opposite failure, then diagnose your own model.',
  },

  'overfitting': {
    summary: 'The model memorises noise in the training data: excellent training score, much worse validation score (high variance).',
    simple: 'An overfit model is like a student who memorised last year\'s exam answers instead of learning the subject. It scores brilliantly on the questions it has seen and badly on new ones. In ML you spot it by a big gap between training and validation performance.',
    why: 'Overfitting is the most common reason a model that looked great in a notebook disappoints in production. Detecting it requires held-out data; fixing it requires constraining the model (regularization, simpler model), more data, or averaging (ensembles).',
    how: [
      'Symptom: training error much lower than validation error — a large generalization gap.',
      'Learning curve: training score near perfect, validation score much lower; the gap narrows as more data is added.',
      'Causes: model too flexible for the amount of data (deep trees, high-degree polynomials, small k in KNN, many features with few rows), weak regularization, too many training epochs, data leakage making validation look better than reality.',
      'Fixes: more data; regularization (L1/L2, alpha, C); limit complexity (max_depth, min_samples_leaf, fewer features); early stopping; ensembling (random forest, bagging); cross-validation for honest estimates.',
      'Keep a final untouched test set: tuning hyperparameters on the validation set many times can overfit the validation set itself.',
    ],
    whenToUse: [
      'Any time training performance is much better than validation/test performance.',
      'Tuning max_depth/min_samples_leaf for decision trees, alpha/C for linear models, n_estimators + learning_rate + early stopping for boosting.',
      'High-dimensional data (many features, few rows), where overfitting is almost guaranteed without regularization.',
    ],
    whenToAvoid: [
      'Misconception: any train/val gap means overfitting — a small gap is normal; worry when it is large and validation performance is poor.',
      'Misconception: a 100% training score is always bad — random forests routinely fit training data almost perfectly and still generalize well; judge by validation score.',
      'Limitation: a validation score that is too good is often data leakage, not a great model.',
    ],
    pros: [
      'Easy to detect with a proper train/validation split or CV.',
      'Many well-understood remedies.',
    ],
    cons: [
      'Can hide behind leakage or a non-representative validation set.',
      'Repeated tuning can overfit the validation set.',
    ],
    math: {
      formulas: [
        { label: 'Generalization gap', tex: String.raw`\text{gap}=\text{Err}_{\text{val}}-\text{Err}_{\text{train}}\gg0` },
      ],
      symbols: [
        [String.raw`\text{Err}_{\text{train}}`, 'error on the data the model was fitted on'],
        [String.raw`\text{Err}_{\text{val}}`, 'error on held-out data'],
      ],
      notes: 'In bias-variance terms: variance dominates the expected error.',
    },
    example: 'A fraud team trains an unpruned decision tree on 5,000 transactions with 200 features: 100% training accuracy, 81% validation accuracy. Limiting max_depth to 6 and min_samples_leaf to 20 gives 93% training and 90% validation accuracy — a less impressive but far more useful model.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_samples=1500, n_features=30, n_informative=6, flip_y=0.1, random_state=42)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=42)

print("model                      train acc  val acc   gap")
for name, model in [
    ("tree, unlimited depth", DecisionTreeClassifier(random_state=42)),
    ("tree, max_depth=4", DecisionTreeClassifier(max_depth=4, random_state=42)),
    ("tree, min_samples_leaf=30", DecisionTreeClassifier(min_samples_leaf=30, random_state=42)),
    ("random forest (averaging)", RandomForestClassifier(n_estimators=200, random_state=42)),
]:
    model.fit(X_tr, y_tr)
    tr, va = model.score(X_tr, y_tr), model.score(X_va, y_va)
    print(f"{name:26s} {tr:9.3f} {va:8.3f} {tr - va:6.3f}")`,
    output: 'The unlimited tree scores 1.000 on training but ≈0.80 on validation (gap ≈0.20); max_depth=4 or min_samples_leaf=30 shrink the gap to ≈0.02 and improve validation to ≈0.83; the random forest also fits training data perfectly yet has the best validation accuracy (≈0.88), because averaging cuts variance.',
    pitfalls: [
      'Judging a model by training accuracy.',
      'Tuning on the test set, then reporting the test score as unbiased.',
      'Mistaking leakage (too-good validation) for a great model.',
      'Fitting scalers/encoders on the full dataset before splitting.',
    ],
    related: ['underfitting', 'bias-variance-tradeoff', 'learning-curves', 'decision-tree', 'l2-regularization', 'cross-validation', 'random-forest', 'data-leakage'],
    next: ['model-complexity', 'learning-curves'],
    nextText: 'See how complexity controls the balance, then use learning curves on your own model.',
  },

  'model-complexity': {
    summary: 'How flexible a model is — number of parameters, depth, degree, penalty strength — which controls where it sits between underfitting and overfitting.',
    simple: 'Model complexity is the model\'s capacity to bend itself to the data. A straight line has low complexity; a 15-degree polynomial or an unpruned tree has very high complexity. As complexity increases, training error keeps falling, but validation error first falls and then rises. You want the complexity at the bottom of that validation curve.',
    why: 'Almost every hyperparameter you tune is a complexity knob. Thinking of them that way tells you which direction to turn them: if the model overfits, reduce complexity; if it underfits, increase it. Validation curves make that choice data-driven.',
    how: [
      'Identify the complexity knobs: polynomial degree; max_depth, min_samples_leaf (trees); n_neighbors (KNN, small k = complex); alpha/C (regularized linear models, SVMs); gamma (RBF kernels); n_estimators and learning_rate (boosting); number of features.',
      'Plot a validation curve: training and cross-validated score versus one knob (sklearn validation_curve).',
      'Left side (low complexity): both scores low — underfitting. Right side (high complexity): training score high, validation falling — overfitting.',
      'Pick the knob value with the best validation score; prefer the simpler model when scores are within noise ("one standard error" rule).',
      'Check a learning curve at that setting to see whether more data would still help.',
    ],
    whenToUse: [
      'Every hyperparameter-tuning session: knowing which hyperparameters control complexity narrows the search.',
      'Explaining to stakeholders why the most accurate-on-training model was not chosen.',
      'Comparing model families of different flexibility (linear vs tree vs boosting).',
    ],
    whenToAvoid: [
      'Misconception: number of parameters = complexity. Regularization, early stopping and ensembling change effective complexity without changing parameter count.',
      'Limitation: over-parameterized models can show double descent, where test error decreases again past the interpolation point.',
      'Limitation: a validation curve varies one knob at a time; knobs interact (e.g. learning_rate × n_estimators).',
    ],
    pros: [
      'One mental model for all hyperparameters.',
      'Validation curves make the choice visual and data-driven.',
    ],
    cons: [
      'No single universal measure of complexity across model families.',
      'Validation curves cost one CV run per knob value.',
    ],
    math: {
      formulas: [
        { label: 'Penalized complexity (structural risk)', tex: String.raw`\hat f=\arg\min_{f}\ \hat R_n(f)+\lambda\,\Omega(f)` },
        { label: 'Example: AIC trade-off', tex: String.raw`\text{AIC}=2k-2\ln\hat L` },
      ],
      symbols: [
        [String.raw`\Omega(f)`, 'complexity measure (e.g. squared weight norm, number of leaves)'],
        ['k', 'number of fitted parameters'],
        [String.raw`\hat L`, 'maximised likelihood'],
      ],
      notes: 'Information criteria such as AIC/BIC penalise parameter count directly; in ML practice, cross-validation is the usual way to choose complexity.',
    },
    example: 'A churn analyst tunes a decision tree\'s max_depth from 1 to 20. Training accuracy rises steadily to 100%, while cross-validated accuracy peaks at depth 5 and then declines. She ships depth 5 and explains the curve to the product manager who asked why "the 100% model" was rejected.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import validation_curve, learning_curve

X, y = make_classification(n_samples=1000, n_features=20, n_informative=5, flip_y=0.1, random_state=42)

depths = [1, 2, 3, 4, 5, 6, 8, 10, 15]
train_s, val_s = validation_curve(DecisionTreeClassifier(random_state=42), X, y,
                                  param_name="max_depth", param_range=depths, cv=5)
print("Validation curve (max_depth):")
for d, tr, va in zip(depths, train_s.mean(1), val_s.mean(1)):
    print(f"  depth={d:2d}  train={tr:.3f}  cv={va:.3f}  gap={tr - va:.3f}")
best = depths[int(np.argmax(val_s.mean(1)))]
print("best depth by CV:", best)

sizes, tr_lc, va_lc = learning_curve(DecisionTreeClassifier(max_depth=best, random_state=42), X, y,
                                     train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0], cv=5)
print("Learning curve at best depth:")
for s, tr, va in zip(sizes, tr_lc.mean(1), va_lc.mean(1)):
    print(f"  n_train={s:3d}  train={tr:.3f}  cv={va:.3f}")`,
    output: 'Training accuracy climbs steadily from ≈0.71 at depth 1 to 1.000 at depth 15, while CV accuracy rises to ≈0.85 around depth 5–6 and then falls back to ≈0.80 — underfitting on the left, overfitting on the right. The learning curve at the chosen depth (6) shows CV accuracy still climbing (≈0.77 → 0.85) and the gap narrowing as training size grows — more data would still help.',
    pitfalls: [
      'Choosing complexity by training score.',
      'Picking the single best CV value when a much simpler model is statistically tied.',
      'Varying one knob while another (e.g. learning_rate) is badly set.',
    ],
    related: ['bias-variance-tradeoff', 'underfitting', 'overfitting', 'validation-curves', 'learning-curves', 'decision-tree', 'polynomial-regression', 'hyperparameter-tuning'],
    next: ['validation-curves', 'hyperparameter-tuning'],
    nextText: 'Use validation curves and systematic hyperparameter tuning to set complexity on your real model.',
  },
};
