// Stage 7 — Optimization & gradient descent (part 1): losses, ERM, gradient descent and its variants,
// learning rate, scheduling and convergence.
export default {
  's7-optim': {
    summary: 'How models actually learn: define a loss, then repeatedly nudge the parameters downhill until it stops improving.',
    simple: 'Almost every ML model is trained the same way: write down a number that measures "how wrong" the model is (the loss), then search for the parameters that make that number as small as possible. This group covers how that number is defined and the family of gradient-descent methods that do the searching. Linear models and boosting use the basics; the fancier optimizers (Adam & co.) are mainly for neural networks.',
  },

  'cost-function': {
    summary: 'A single number that scores how badly a model with given parameters fits the whole training set; training means minimizing it.',
    simple: 'A cost function turns "how good is my model?" into one number. You feed it the model\'s predictions on every training row and the true answers; it returns, for example, the average squared error. Lower is better. Training a model is literally the search for parameters that give the lowest cost.',
    why: 'A computer cannot optimize a vague goal like "predict well". It needs a precise, computable objective. The cost function is that objective: it lets an optimizer compare two parameter settings and tell which one is better, and (if it is differentiable) tells the optimizer which direction to move.',
    how: [
      String.raw`Pick a per-example loss $L(y, \hat y)$ that measures the error on one row (squared error, log loss, …).`,
      String.raw`Average (or sum) that loss over all n training rows — this average is the cost $J(\theta)$.`,
      String.raw`Optionally add a regularization penalty such as $\lambda\lVert\theta\rVert^2$ to discourage overly complex models.`,
      String.raw`Hand $J(\theta)$ to an optimizer (closed-form solution, gradient descent, coordinate descent, …) which finds the parameters θ that minimize it.`,
      'Report a separate evaluation metric on validation data — the cost you train on is not always the metric the business cares about.',
    ],
    whenToUse: [
      'Every time you call `.fit()` — sklearn minimizes a cost internally (squared error for LinearRegression, log loss for LogisticRegression, hinge for LinearSVC).',
      'Choosing the `loss=` / `criterion=` / `objective=` parameter in SGDRegressor, GradientBoosting, XGBoost or LightGBM.',
      'Reading training curves: the y-axis is usually the cost on train and validation data.',
    ],
    whenToAvoid: [
      'Misconception: "cost" and "loss" are strictly different things. Many authors use them interchangeably; the common convention is loss = one example, cost = average over the dataset (+ penalty).',
      'Misconception: the lowest training cost is the best model. A cost of 0 on training data usually means overfitting.',
      'Limitation: the cost must usually be differentiable for gradient methods — you cannot directly minimize accuracy or F1, so a smooth surrogate (log loss) is minimized instead.',
    ],
    pros: [
      'Turns learning into a well-defined optimization problem.',
      'Lets you encode business priorities (e.g. Huber or quantile loss, class weights).',
      'Comparable across iterations, so you can monitor training progress.',
    ],
    cons: [
      'A poorly chosen cost optimizes the wrong thing (e.g. MSE when outliers dominate).',
      'Training cost alone says nothing about generalization.',
      'Some costs are non-convex, so the optimizer may not find the global minimum.',
    ],
    math: {
      formulas: [
        { label: 'Cost = average loss (+ penalty)', tex: String.raw`J(\theta)=\frac{1}{n}\sum_{i=1}^{n}L\big(y_i,\ f_\theta(x_i)\big)+\lambda\,\Omega(\theta)` },
        { label: 'MSE cost for linear regression', tex: String.raw`J(w,b)=\frac{1}{n}\sum_{i=1}^{n}\big(w^\top x_i+b-y_i\big)^2` },
      ],
      symbols: [
        [String.raw`\theta`, 'all model parameters (weights w and bias b)'],
        [String.raw`f_\theta(x_i)`, 'the model\'s prediction for row i'],
        ['L', 'per-example loss function'],
        [String.raw`\lambda\,\Omega(\theta)`, 'optional regularization penalty with strength λ'],
      ],
      notes: 'Some textbooks put 1/(2n) in front of MSE so the 2 from differentiation cancels; this only rescales the cost and does not change where its minimum is.',
    },
    example: 'A logistics company predicts delivery time in minutes. With MSE cost, one parcel stuck in customs for 3 days dominates the average and drags the model. Switching to MAE or Huber cost makes the model care about the typical delivery, which is what the ops team actually plans for.',
    code: String.raw`import numpy as np
from sklearn.metrics import mean_squared_error, log_loss

# Regression: cost of two candidate lines on the same data
x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.1, 3.9, 6.2, 7.8])

def mse_cost(w, b):
    return np.mean((w * x + b - y) ** 2)

for w, b in [(1.0, 0.0), (2.0, 0.0), (1.95, 0.1)]:
    print(f"w={w:.2f}, b={b:.2f} -> MSE cost = {mse_cost(w, b):.4f}")

print("sklearn check:", round(mean_squared_error(y, 1.95 * x + 0.1), 4))

# Classification: log-loss cost of predicted probabilities
y_true = np.array([1, 0, 1, 1])
p_good = np.array([0.9, 0.1, 0.8, 0.7])
p_bad = np.array([0.6, 0.5, 0.4, 0.3])
print("log loss (good model):", round(log_loss(y_true, p_good), 4))
print("log loss (bad model): ", round(log_loss(y_true, p_bad), 4))`,
    output: 'Prints the MSE cost of three candidate lines (the w≈2 lines are far lower), an sklearn cross-check, and log loss for a confident-correct model (~0.20) versus a poor one (~0.83).',
    pitfalls: [
      'Comparing costs across datasets of different sizes when one is a sum and the other an average.',
      'Forgetting that regularized models report data loss + penalty, so the training cost is not the plain MSE.',
      'Treating the training cost as an evaluation metric; always check validation data.',
    ],
    related: ['loss-functions', 'empirical-risk-minimization', 'gradient-descent', 'mse', 'log-loss', 'multiple-linear-regression', 'logistic-regression'],
    next: ['loss-functions', 'gradient-descent'],
    nextText: 'See the menu of per-example losses, then learn how gradient descent minimizes the cost.',
  },

  'loss-functions': {
    summary: 'The per-example penalty for a wrong prediction — squared, absolute, Huber, log loss, hinge — whose choice shapes what the model learns.',
    simple: 'A loss function scores one prediction: 0 when perfect, bigger when worse. Different losses punish mistakes differently — squared error punishes big misses very hard, absolute error treats all misses linearly, log loss punishes confident wrong probabilities brutally. Picking the loss is picking what "wrong" means for your problem.',
    why: 'The model will bend itself to minimize whatever loss you give it. Squared error makes it predict the mean, absolute error the median, quantile loss a chosen percentile, log loss calibrated probabilities. Choosing the loss is how you tell the algorithm what you actually care about.',
    how: [
      String.raw`Regression: squared error $(y-\hat y)^2$ (smooth, outlier-sensitive), absolute error $|y-\hat y|$ (robust, predicts the median), Huber (squared for small errors, linear for big ones), quantile/pinball loss (predicts a percentile).`,
      String.raw`Binary classification: log loss / cross-entropy on predicted probabilities (logistic regression, boosting, neural nets) or hinge loss $\max(0, 1-y\,s)$ on a score (SVMs).`,
      String.raw`Multi-class: categorical cross-entropy $-\log p_{\text{true class}}$.`,
      'Check smoothness: gradient methods need a (sub)differentiable loss. Absolute and hinge loss have kinks, handled with subgradients.',
      'Check convexity: with a linear model, all the losses above give a convex cost — one global minimum.',
    ],
    whenToUse: [
      'Choosing `loss=` in SGDRegressor/SGDClassifier (`squared_error`, `huber`, `log_loss`, `hinge`) or GradientBoostingRegressor (`squared_error`, `absolute_error`, `huber`, `quantile`).',
      'Setting `objective` in XGBoost / LightGBM (e.g. `reg:squarederror`, `binary:logistic`, `quantile`).',
      'Understanding why HuberRegressor or QuantileRegressor behave differently from LinearRegression.',
    ],
    whenToAvoid: [
      'Misconception: the training loss must equal the evaluation metric. You often train on log loss but report ROC-AUC or F1, because those metrics are not differentiable.',
      'Limitation: squared error is heavily driven by outliers — one huge error can dominate.',
      'Limitation: hinge loss gives no probabilities; use log loss if you need calibrated probabilities.',
    ],
    pros: [
      'A small set of well-understood losses covers most tasks.',
      'Robust and quantile losses let you handle outliers or prediction intervals without changing the model.',
      'Convex losses + linear models guarantee a single global optimum.',
    ],
    cons: [
      'Wrong loss = model optimized for the wrong goal, however good the optimizer.',
      'Robust losses add hyperparameters (Huber δ, quantile τ).',
      'Non-differentiable points need subgradients or smoothing.',
    ],
    math: {
      formulas: [
        { label: 'Squared error', tex: String.raw`L(y,\hat y)=(y-\hat y)^2` },
        { label: 'Absolute error', tex: String.raw`L(y,\hat y)=|y-\hat y|` },
        { label: 'Huber loss', tex: String.raw`L_\delta(r)=\begin{cases}\tfrac12 r^2 & |r|\le\delta\\ \delta\,(|r|-\tfrac12\delta) & |r|>\delta\end{cases}` },
        { label: 'Log loss (binary cross-entropy)', tex: String.raw`L(y,p)=-\big[y\log p+(1-y)\log(1-p)\big]` },
        { label: 'Hinge loss', tex: String.raw`L(y,s)=\max(0,\ 1-y\,s),\quad y\in\{-1,+1\}` },
      ],
      symbols: [
        ['r', 'residual y − ŷ'],
        [String.raw`\delta`, 'Huber threshold between quadratic and linear regions'],
        ['p', 'predicted probability of class 1'],
        ['s', 'raw classifier score (signed distance from the boundary)'],
      ],
      notes: 'Minimizing squared error gives the conditional mean, absolute error the conditional median, and log loss the true conditional probability (if the model is flexible enough).',
    },
    example: 'An e-commerce firm forecasts demand to set stock levels. Under-stocking costs far more than over-stocking, so instead of squared error they train LightGBM with a quantile loss at τ = 0.9, which predicts the 90th percentile of demand directly.',
    code: String.raw`import numpy as np

residuals = np.array([-3.0, -1.0, -0.2, 0.0, 0.5, 1.0, 10.0])  # last one is an outlier

def squared(r): return r ** 2
def absolute(r): return np.abs(r)
def huber(r, delta=1.0):
    return np.where(np.abs(r) <= delta, 0.5 * r ** 2, delta * (np.abs(r) - 0.5 * delta))

print("residual  squared  absolute  huber")
for r in residuals:
    print(f"{r:8.1f} {squared(r):8.2f} {absolute(r):9.2f} {huber(r):6.2f}")
share = squared(residuals[-1]) / squared(residuals).sum()
print(f"Outlier share of total squared loss: {share:.0%}")

# Classification losses for a true label y=1 and different predicted probabilities
for p in [0.99, 0.7, 0.5, 0.1, 0.01]:
    print(f"p={p:.2f}  log loss = {-np.log(p):.3f}")

# Hinge loss for label +1 and different scores
for s in [2.0, 1.0, 0.5, -1.0]:
    print(f"score={s:+.1f}  hinge = {max(0.0, 1 - s):.1f}")`,
    output: 'A table comparing squared/absolute/Huber loss per residual (the outlier contributes ~90% of squared loss), log loss exploding as the probability of the true class drops to 0.01, and hinge loss being 0 once the score passes 1.',
    pitfalls: [
      'Using squared error on data with heavy outliers and blaming the model.',
      'Feeding hard 0/1 predictions into log loss — it needs probabilities and is infinite for confident mistakes.',
      'Forgetting that the loss you pick also determines what the prediction means (mean vs median vs percentile).',
    ],
    related: ['cost-function', 'huber-regression', 'quantile-regression', 'logistic-regression', 'linear-svm', 'gradient-boosting', 'log-loss', 'mse'],
    next: ['empirical-risk-minimization', 'gradient-descent'],
    nextText: 'ERM explains why averaging the loss over training data is a sensible goal; gradient descent shows how to minimize it.',
  },

  'empirical-risk-minimization': {
    summary: 'The principle behind supervised learning: since the true average loss is unknown, minimize the average loss on the training sample instead.',
    simple: 'What we really want is a model with low error on all future data — the "true risk". We cannot measure that, because we do not have future data. So we minimize the average error on the data we do have (the "empirical risk") and hope it carries over. Regularization and validation exist because that hope can fail.',
    why: 'ERM is the formal justification for "fit the training data": by the law of large numbers, the training average approximates the true expected loss when the sample is large and representative. It also explains overfitting precisely — with a very flexible model class, the empirical risk can be driven far below the true risk.',
    how: [
      String.raw`Define the true risk $R(f)=\mathbb{E}[L(Y,f(X))]$: the expected loss over the real data distribution (unknown).`,
      String.raw`Replace the expectation with the average over n training samples: the empirical risk $\hat R_n(f)$.`,
      'Choose a hypothesis class (e.g. all linear models, trees of depth ≤ 5) and pick the member with the smallest empirical risk.',
      String.raw`The gap $R(f)-\hat R_n(f)$ (generalization gap) grows with model flexibility and shrinks with more data.`,
      'Structural risk minimization: add a complexity penalty (regularization) to control that gap — this is what Ridge, Lasso and tree pruning do.',
    ],
    whenToUse: [
      'Understanding why `.fit()` minimizes average training loss in nearly every sklearn estimator.',
      'Explaining why train error is optimistic and why we hold out test data.',
      'Motivating regularization (Ridge/Lasso penalties, max_depth, min_samples_leaf) as "ERM plus a complexity term".',
    ],
    whenToAvoid: [
      'Limitation: ERM assumes training and future data come from the same distribution — it breaks under data drift.',
      'Limitation: with small n or a very flexible model, the empirical risk is a poor estimate of the true risk.',
      'Misconception: minimizing empirical risk is the goal. It is only a proxy; the goal is low true risk.',
    ],
    pros: [
      'Unifies regression, classification and many other tasks under one principle.',
      'Comes with theory (generalization bounds) linking sample size, model complexity and error.',
      'Directly motivates regularization and validation.',
    ],
    cons: [
      'Pure ERM overfits flexible models.',
      'Depends on i.i.d. and representative training data.',
      'Theoretical bounds are often too loose to use numerically.',
    ],
    math: {
      formulas: [
        { label: 'True risk', tex: String.raw`R(f)=\mathbb{E}_{(X,Y)\sim P}\big[L(Y,f(X))\big]` },
        { label: 'Empirical risk', tex: String.raw`\hat R_n(f)=\frac{1}{n}\sum_{i=1}^{n}L(y_i,f(x_i))` },
        { label: 'ERM and regularized ERM', tex: String.raw`\hat f=\arg\min_{f\in\mathcal F}\hat R_n(f)\qquad\hat f_\lambda=\arg\min_{f\in\mathcal F}\hat R_n(f)+\lambda\,\Omega(f)` },
      ],
      symbols: [
        ['P', 'unknown data-generating distribution'],
        [String.raw`\mathcal F`, 'hypothesis class (the set of models allowed)'],
        [String.raw`\Omega(f)`, 'complexity penalty'],
      ],
      notes: 'Maximum likelihood estimation is ERM with the negative log-likelihood as the loss.',
    },
    example: 'A bank trains a churn model on 2023 customers. ERM makes the model fit 2023 well; its true risk on 2025 customers is only low if 2025 customers behave like 2023 ones — which is why the bank monitors drift after deployment.',
    code: String.raw`import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(42)
def sample(n):
    x = rng.uniform(-3, 3, size=(n, 1))
    y = np.sin(x[:, 0]) + rng.normal(0, 0.3, n)
    return x, y

X_big, y_big = sample(100_000)   # stands in for the "true" distribution

print("n_train  degree  empirical_risk  true_risk  gap")
for n in [15, 200]:
    X, y = sample(n)
    for degree in [3, 12]:
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(X, y)
        emp = mean_squared_error(y, model.predict(X))
        true = mean_squared_error(y_big, model.predict(X_big))
        print(f"{n:7d} {degree:7d} {emp:15.3f} {true:10.3f} {true - emp:6.3f}")`,
    output: 'For n=15 the degree-12 model has tiny empirical risk but much larger true risk (big gap); with n=200 the gap shrinks for both degrees and the true risk approaches the noise level 0.09.',
    pitfalls: [
      'Reporting training error as model performance.',
      'Assuming more parameters always helps because empirical risk keeps falling.',
      'Ignoring distribution shift between training and deployment.',
    ],
    related: ['cost-function', 'loss-functions', 'overfitting', 'bias-variance-tradeoff', 'mle', 'generalization', 'l2-regularization'],
    next: ['gradient-descent', 'overfitting'],
    nextText: 'Learn how the empirical risk is actually minimized, then what happens when it is minimized too well.',
    advanced: 'Classical bounds (VC dimension, Rademacher complexity) say that with probability 1−δ, R(f) ≤ R̂ₙ(f) + O(√(complexity/n)). Modern over-parameterized models (deep nets, big boosted ensembles) can interpolate training data and still generalize — "double descent" — which these classical bounds do not explain well.',
  },

  'gradient-descent': {
    summary: 'Iteratively move the parameters a small step in the direction that lowers the cost fastest: θ ← θ − η∇J(θ).',
    simple: 'Imagine you are on a hillside in thick fog and want to reach the valley floor. You cannot see the valley, but you can feel which way the ground slopes under your feet. So you take a small step downhill, feel the slope again, take another step, and repeat. Gradient descent does exactly this with the cost function: the gradient tells it which way is "uphill", it steps the opposite way, and the learning rate decides how big each step is.',
    why: 'Most models have no closed-form solution, or the closed form is too expensive (inverting a huge matrix). Gradient descent only needs the gradient of the cost, works for millions of parameters, and is the engine behind logistic regression solvers, SGDRegressor/SGDClassifier, matrix factorization, and all of deep learning. Gradient boosting even applies the same idea in "function space".',
    how: [
      'Initialize the parameters θ (zeros or small random numbers).',
      'Compute predictions and the cost J(θ) on the training data.',
      'Compute the gradient ∇J(θ): the vector of partial derivatives — it points in the direction of steepest increase.',
      'Update: θ ← θ − η∇J(θ). The minus sign means "go downhill"; η (learning rate) scales the step.',
      'Repeat until converged: the cost stops decreasing by more than a tolerance, the gradient norm is near zero, or a maximum number of iterations is reached.',
      'Worked example — fit ŷ = w·x + b with MSE to x = [1, 2, 3], y = [2, 4, 6], starting at w = 0, b = 0, η = 0.1. Gradients: ∂J/∂w = (2/n)Σ(ŷ−y)x, ∂J/∂b = (2/n)Σ(ŷ−y).',
      'Iteration 1: ŷ = [0, 0, 0], errors ŷ−y = [−2, −4, −6], J = (4+16+36)/3 = 18.67. ∂J/∂w = (2/3)(−2−8−18) = −18.67, ∂J/∂b = (2/3)(−12) = −8. Update: w = 0 − 0.1·(−18.67) = 1.867, b = 0 − 0.1·(−8) = 0.800.',
      'Iteration 2: ŷ = [2.667, 4.533, 6.400], errors = [0.667, 0.533, 0.400], J = 0.296. ∂J/∂w = (2/3)(0.667+1.067+1.2) = 1.956, ∂J/∂b = (2/3)(1.6) = 1.067. Update: w = 1.867 − 0.196 = 1.671, b = 0.800 − 0.107 = 0.693.',
      'Iteration 3: ŷ = [2.364, 4.036, 5.707], J = 0.073. The cost fell 18.67 → 0.30 → 0.07; continuing, w → 2 and b → 0 (the exact line y = 2x).',
    ],
    whenToUse: [
      'Training logistic regression (sklearn solvers `sag`, `saga` are stochastic-gradient methods; `lbfgs` is a quasi-Newton relative).',
      'Linear models on large data via `SGDRegressor` / `SGDClassifier`, plus Perceptron and PassiveAggressive.',
      'Gradient boosting: each new tree is fit to the negative gradient of the loss — gradient descent in the space of functions.',
      'Matrix factorization for recommenders and every neural network (which you will meet later).',
    ],
    whenToAvoid: [
      'Limitation: on small linear-regression problems a closed form (normal equation / Ridge solver) is exact and faster.',
      'Limitation: sensitive to feature scaling — unscaled features make the cost surface a long narrow valley and progress crawls.',
      'Misconception: gradient descent always finds the global minimum. Only for convex costs (linear/logistic regression); for non-convex ones it finds a local minimum or a flat region.',
      'Limitation: needs a differentiable cost; trees themselves are not trained this way.',
    ],
    pros: [
      'Needs only first derivatives — cheap per step and memory-light.',
      'Scales to millions of parameters and (with mini-batches) to datasets that do not fit in memory.',
      'Simple to implement and to reason about; foundation for all modern optimizers.',
    ],
    cons: [
      'Learning rate must be tuned: too small is slow, too large diverges.',
      'Slow on ill-conditioned problems (very different curvature in different directions).',
      'Can get stuck at saddle points / local minima on non-convex costs.',
      'Requires feature scaling to behave well.',
    ],
    math: {
      formulas: [
        { label: 'Update rule', tex: String.raw`\theta_{t+1}=\theta_t-\eta\,\nabla_\theta J(\theta_t)` },
        { label: 'MSE gradient for linear regression', tex: String.raw`\nabla_w J=\frac{2}{n}X^\top(Xw+b-y),\qquad \frac{\partial J}{\partial b}=\frac{2}{n}\sum_{i=1}^{n}(\hat y_i-y_i)` },
        { label: 'Log-loss gradient for logistic regression', tex: String.raw`\nabla_w J=\frac{1}{n}X^\top(\sigma(Xw+b)-y)` },
      ],
      symbols: [
        [String.raw`\theta`, 'parameters being learned'],
        [String.raw`\eta`, 'learning rate (step size), e.g. 0.01'],
        [String.raw`\nabla_\theta J`, 'gradient: vector of partial derivatives of the cost'],
        [String.raw`\sigma`, 'sigmoid function 1/(1+e^(−z))'],
      ],
      notes: 'The gradient points uphill and its length shows how steep the slope is, so steps automatically get smaller as you approach a minimum where the slope flattens.',
    },
    example: 'An ad-tech company trains a click-through-rate model with logistic regression on 500 million impressions. The normal equations are impossible at that scale, so it streams the data and runs stochastic gradient descent, updating the weights after each mini-batch of impressions.',
    code: String.raw`import numpy as np

# 1) The worked example: y = 2x, start at w=0, b=0, learning rate 0.1
x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
w, b, eta = 0.0, 0.0, 0.1
for it in range(1, 4):
    y_hat = w * x + b
    err = y_hat - y
    cost = np.mean(err ** 2)
    dw, db = 2 * np.mean(err * x), 2 * np.mean(err)
    w, b = w - eta * dw, b - eta * db
    print(f"iter {it}: cost={cost:.4f}  grad=({dw:.3f}, {db:.3f})  -> w={w:.3f}, b={b:.3f}")

# 2) General vectorised gradient descent with convergence check
rng = np.random.default_rng(42)
X = rng.normal(size=(200, 3))
true_w = np.array([3.0, -2.0, 0.5])
y = X @ true_w + 4.0 + rng.normal(0, 0.1, 200)

w, b, eta, tol = np.zeros(3), 0.0, 0.1, 1e-8
prev = np.inf
for it in range(10_000):
    err = X @ w + b - y
    cost = np.mean(err ** 2)
    if prev - cost < tol:
        break
    prev = cost
    w -= eta * 2 * X.T @ err / len(y)
    b -= eta * 2 * err.mean()
print(f"converged after {it} iterations, cost={cost:.4f}")
print("learned w:", w.round(3), "b:", round(b, 3), "| true w:", true_w, "b: 4.0")`,
    output: 'Three iterations of the worked example (cost 18.67 → 0.30 → 0.07, w ≈ 1.87 → 1.67 → 1.70), then a 3-feature problem converging in about 55 iterations (cost ≈ 0.01, the noise level) to w ≈ [3, −2, 0.5], b ≈ 4.',
    pitfalls: [
      'Forgetting to scale features — the same η is then far too big for one feature and too small for another.',
      'Sign error: adding the gradient instead of subtracting it climbs uphill.',
      'Stopping after a fixed number of iterations without checking that the cost has plateaued.',
      'Comparing costs per iteration across different batch sizes without accounting for noise.',
    ],
    related: ['gradients', 'learning-rate', 'logistic-regression', 'multiple-linear-regression', 'gradient-boosting', 'stochastic-gradient-descent', 'convergence', 'gradient-based-optimization'],
    next: ['dec-gd-variant', 'learning-rate'],
    nextText: 'Decide how much data to use per step (batch, stochastic or mini-batch), then learn to set the learning rate.',
    advanced: 'For an L-smooth convex cost, gradient descent with η ≤ 1/L converges at rate O(1/t); for a μ-strongly convex cost the error shrinks geometrically by about (1 − μ/L) per step. The ratio L/μ (the condition number) explains why badly scaled features slow GD down — standardizing features reduces it.',
  },

  'dec-gd-variant': {
    summary: 'Choose how many training rows feed each gradient step: all of them (batch), one (stochastic) or a small batch (mini-batch, the default).',
    simple: 'Gradient descent needs the slope of the cost. You can measure it exactly using all rows (slow but precise), estimate it from one random row (fast but jumpy), or use a small random group like 32–256 rows (a good balance). In practice mini-batch is the default; batch is fine for small datasets; pure one-sample SGD is for streams.',
    why: 'Computing the exact gradient costs a full pass over the data for every single step. For millions of rows that is far too slow, and the data may not even fit in memory. Using a sample of rows gives a cheaper, noisy estimate of the same gradient. The choice trades accuracy of each step against how many steps you can afford.',
    how: [
      'Does the whole dataset fit comfortably in memory, and is it small (say < 100k rows)? If yes and you want smooth, deterministic progress → batch gradient descent (or simply a closed-form / L-BFGS solver).',
      'Does data arrive as a stream, or must the model update one event at a time (online learning)? → stochastic gradient descent with batch size 1 (`partial_fit` on single rows).',
      'Otherwise — large data, GPU/vectorized hardware, any neural network → mini-batch gradient descent, batch size 32–512.',
      'Memory: batch needs the full dataset per step; SGD and mini-batch only need one batch.',
      'Noise: batch has none; SGD is very noisy (good for escaping flat regions, bad for settling); mini-batch noise shrinks as about 1/√(batch size).',
      'Cost per step: batch O(n), SGD O(1), mini-batch O(B). Updates per epoch: 1, n and n/B respectively.',
      'Whatever you pick, shuffle the data and plan to decay the learning rate if steps are noisy.',
    ],
    example: 'A telecom team has three jobs. (1) A 5,000-row pricing model: batch GD (or just sklearn LinearRegression) — the data is tiny. (2) A fraud score that must adapt after every transaction: SGD with batch size 1 via SGDClassifier.partial_fit. (3) A 40-million-row churn model: mini-batches of 256 rows, which use vectorized numpy/GPU efficiently and give a stable yet cheap gradient.',
    code: String.raw`import numpy as np, time

rng = np.random.default_rng(42)
n = 20_000
X = rng.normal(size=(n, 5))
y = X @ np.array([1.5, -2.0, 0.7, 0.0, 3.0]) + rng.normal(0, 0.5, n)

def train(batch_size, eta, epochs=5):
    w = np.zeros(5)
    t0, updates = time.perf_counter(), 0
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
            w -= eta * grad
            updates += 1
    mse = np.mean((X @ w - y) ** 2)
    return mse, updates, time.perf_counter() - t0

for name, bs, eta in [("batch", n, 0.1), ("SGD (1)", 1, 0.005), ("mini-batch (64)", 64, 0.05)]:
    mse, upd, sec = train(bs, eta)
    print(f"{name:16s} updates={upd:7d}  final MSE={mse:.4f}  time={sec:.2f}s")`,
    output: 'After 5 epochs: batch makes only 5 updates and is still far from the optimum; SGD makes 100,000 updates and gets close but slowly in wall-clock time and with noise; mini-batch (64) reaches MSE ≈ 0.25 (the noise floor) quickly.',
    pitfalls: [
      'Using pure SGD on in-memory data and paying for Python-loop overhead — mini-batches vectorize.',
      'Keeping the same learning rate when changing the batch size; smaller batches usually need a smaller η.',
      'Not shuffling: batches that come from sorted data give biased gradient estimates.',
    ],
    related: ['batch-gradient-descent', 'stochastic-gradient-descent', 'mini-batch-gradient-descent', 'gradient-descent', 'online-learning', 'learning-rate'],
    next: ['mini-batch-gradient-descent', 'learning-rate'],
  },

  'batch-gradient-descent': {
    summary: 'Gradient descent that uses every training row to compute each step: exact gradient, smooth convergence, but one full data pass per update.',
    simple: 'Batch (or "full-batch") gradient descent looks at the whole training set before taking each step. The slope it measures is exact, so the cost goes down smoothly every iteration. The downside is speed: with a million rows, you must process a million rows just to move once.',
    why: 'It is the textbook form of gradient descent and the easiest to analyse: deterministic, no sampling noise, and with a suitable learning rate the cost decreases monotonically on convex problems. For small datasets that is all you need.',
    how: [
      'Compute predictions for all n rows.',
      'Compute the exact gradient: the average of per-row gradients over the full dataset.',
      'Update θ ← θ − η∇J(θ) once.',
      'One iteration = one epoch (one full pass over the data).',
      'Stop when the cost change or gradient norm falls below a tolerance.',
    ],
    whenToUse: [
      'Small to medium datasets that fit in memory (thousands to ~100k rows).',
      'When you want deterministic, reproducible, smooth training curves (teaching, debugging).',
      'As the basis of second-order-ish full-batch solvers like L-BFGS (sklearn `LogisticRegression(solver="lbfgs")`).',
    ],
    whenToAvoid: [
      'Limitation: each step costs O(n·p); for millions of rows training becomes very slow.',
      'Limitation: whole dataset must fit in memory.',
      'Misconception: exact gradients are always better. The noise in SGD often helps escape saddle points and can generalize better in deep learning.',
    ],
    pros: [
      'Exact gradient → stable, monotone decrease on convex costs with a good η.',
      'Simple stopping criteria; easy to debug.',
      'Fully vectorized — one big matrix product per step.',
    ],
    cons: [
      'Very few updates per epoch → slow on large data.',
      'Memory-hungry; cannot handle streaming data.',
      'Can stall in flat regions or saddle points because there is no noise.',
    ],
    math: {
      formulas: [
        { label: 'Full-batch update', tex: String.raw`\theta_{t+1}=\theta_t-\eta\,\frac{1}{n}\sum_{i=1}^{n}\nabla_\theta L\big(y_i,f_\theta(x_i)\big)` },
      ],
      symbols: [
        ['n', 'number of training rows (all of them used per step)'],
        [String.raw`\nabla_\theta L`, 'gradient of the loss on one row'],
      ],
      notes: 'Cost per step: O(n·p) for a linear model with p features; one update per epoch.',
    },
    example: 'A hospital analytics team fits a logistic regression on 8,000 patient records to predict readmission. The data fits easily in memory, so a full-batch solver (L-BFGS) converges in a few dozen iterations with perfectly reproducible results.',
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
n, p = 1_000, 4
X = rng.normal(size=(n, p))
true_w = np.array([2.0, -1.0, 0.5, 3.0])
y = X @ true_w + rng.normal(0, 0.3, n)

w, eta = np.zeros(p), 0.1
for epoch in range(1, 61):
    err = X @ w - y
    cost = np.mean(err ** 2)
    grad = 2 * X.T @ err / n        # exact gradient over ALL rows
    w -= eta * grad
    if epoch in (1, 2, 5, 10, 20, 40, 60):
        print(f"epoch {epoch:2d}: cost={cost:.5f}  |grad|={np.linalg.norm(grad):.5f}")
print("learned w:", w.round(3))`,
    output: 'The cost drops smoothly and monotonically (≈15 → 0.089) with the gradient norm shrinking toward 0; learned weights ≈ [2, −1, 0.5, 3].',
    pitfalls: [
      'Using batch GD on huge datasets out of habit — one update per pass is wasteful.',
      'Assuming a monotone curve proves convergence to a good model; check validation error too.',
    ],
    related: ['gradient-descent', 'stochastic-gradient-descent', 'mini-batch-gradient-descent', 'logistic-regression', 'multiple-linear-regression', 'convergence'],
    next: ['stochastic-gradient-descent', 'mini-batch-gradient-descent'],
    nextText: 'Compare with SGD and mini-batch, which trade exactness for many more cheap updates.',
  },

  'stochastic-gradient-descent': {
    summary: 'Gradient descent that updates the parameters after every single (random) training row: cheap, noisy steps that scale to huge and streaming data.',
    simple: 'Instead of reading the whole dataset before each step, SGD picks one random row, computes the gradient on just that row and steps immediately. Each step is a rough guess of the true direction, so the path zig-zags, but you take n steps per pass instead of one. On big data that gets you near the minimum much sooner.',
    why: 'Batch gradient descent is too slow when n is in the millions, and impossible when data arrives as a stream. The gradient on one random row is an unbiased estimate of the full gradient — correct on average — so many cheap noisy steps beat a few expensive exact ones.',
    how: [
      'Shuffle the training data at the start of each epoch.',
      'For each row i: compute the gradient of its loss only, ∇L(yᵢ, f(xᵢ)).',
      'Update immediately: θ ← θ − ηₜ∇L(yᵢ, f(xᵢ)).',
      'Because each gradient is noisy, the parameters keep bouncing around the minimum with a constant η; decrease ηₜ over time (e.g. ηₜ = η₀/(1 + αt)) to settle.',
      'In sklearn, `SGDRegressor` / `SGDClassifier` implement this, with `partial_fit` for streaming updates.',
    ],
    whenToUse: [
      'Very large datasets where a full pass per step is too costly.',
      'Streaming / online learning where the model must update per event (`partial_fit`).',
      'Linear models on sparse high-dimensional data, e.g. text classification with `SGDClassifier(loss="hinge")` or `loss="log_loss"`.',
      'Perceptron and Passive-Aggressive classifiers are SGD-style learners.',
    ],
    whenToAvoid: [
      'Limitation: in pure Python, one-row updates are slow — vectorized mini-batches are usually faster.',
      'Limitation: with a constant learning rate it never fully converges, it hovers near the minimum.',
      'Limitation: very sensitive to feature scaling and learning-rate schedule.',
      'Misconception: "SGD" in deep-learning libraries usually means mini-batch SGD, not batch size 1.',
    ],
    pros: [
      'O(p) cost per update, independent of dataset size.',
      'Constant memory; works on streams and out-of-core data.',
      'Noise can help escape saddle points and shallow local minima.',
    ],
    cons: [
      'Noisy, zig-zag convergence; final parameters jitter.',
      'Needs a decaying learning rate for precise convergence.',
      'Poor hardware utilization compared with mini-batches.',
    ],
    math: {
      formulas: [
        { label: 'SGD update (one random row i)', tex: String.raw`\theta_{t+1}=\theta_t-\eta_t\,\nabla_\theta L\big(y_i,f_\theta(x_i)\big),\quad i\sim\text{Uniform}\{1,\dots,n\}` },
        { label: 'Unbiased gradient estimate', tex: String.raw`\mathbb{E}_i\big[\nabla_\theta L(y_i,f_\theta(x_i))\big]=\nabla_\theta J(\theta)` },
        { label: 'Robbins–Monro conditions for convergence', tex: String.raw`\sum_t\eta_t=\infty,\qquad\sum_t\eta_t^2<\infty` },
      ],
      symbols: [
        [String.raw`\eta_t`, 'learning rate at step t (usually decaying)'],
        ['i', 'index of the randomly chosen training row'],
      ],
      notes: 'The conditions say: steps must be big enough in total to reach the minimum, but shrink fast enough that the noise dies out. ηₜ ∝ 1/t satisfies both.',
    },
    example: 'A news site personalizes headlines with a click model. Every click or non-click event updates an SGDClassifier via partial_fit, so the model adapts to breaking news within minutes without retraining on the full history.',
    code: String.raw`import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
n = 2_000
X = rng.normal(size=(n, 3))
y = X @ np.array([4.0, -3.0, 1.0]) + 2.0 + rng.normal(0, 0.5, n)

# Pure-numpy SGD: one row per update, decaying learning rate
w, b, eta0 = np.zeros(3), 0.0, 0.05
step = 0
for epoch in range(1, 6):
    for i in rng.permutation(n):
        eta = eta0 / (1 + 0.001 * step)
        err = X[i] @ w + b - y[i]
        w -= eta * 2 * err * X[i]
        b -= eta * 2 * err
        step += 1
    print(f"epoch {epoch}: full-data MSE = {np.mean((X @ w + b - y) ** 2):.4f}")
print("numpy SGD  w:", w.round(3), "b:", round(b, 3))

# The same thing with scikit-learn
sgd = make_pipeline(StandardScaler(), SGDRegressor(max_iter=1000, tol=1e-4, random_state=42))
sgd.fit(X, y)
print("sklearn SGDRegressor R^2:", round(sgd.score(X, y), 4))`,
    output: 'The full-data MSE is already near the 0.25 noise floor after the first epoch and wobbles slightly afterwards; the learned weights ≈ [4, −3, 1], b ≈ 2; SGDRegressor reaches R² ≈ 0.99.',
    pitfalls: [
      'Not scaling features — SGDRegressor documentation insists on it.',
      'Keeping a constant, large η and wondering why the loss never stops jittering.',
      'Iterating rows in the original (possibly sorted) order instead of shuffling.',
    ],
    related: ['gradient-descent', 'mini-batch-gradient-descent', 'online-learning', 'perceptron', 'passive-aggressive', 'linear-svm', 'learning-rate-scheduling', 'matrix-factorization'],
    next: ['mini-batch-gradient-descent', 'learning-rate-scheduling'],
    nextText: 'Mini-batches keep SGD\'s speed with less noise; schedules make SGD settle precisely.',
  },

  'mini-batch-gradient-descent': {
    summary: 'The practical default: compute each gradient on a small random batch (e.g. 32–512 rows) — cheaper than batch, far less noisy than single-row SGD.',
    simple: 'Mini-batch gradient descent is the middle ground. Each step uses a small random group of rows, say 64. That is enough to get a decent estimate of the downhill direction, small enough to be fast, and perfectly suited to vectorized numpy or GPU maths. Nearly all deep learning and many large-scale linear models train this way.',
    why: 'Pure SGD wastes hardware (one row at a time) and is very noisy; full batch is accurate but slow. Averaging over B rows reduces gradient noise by about √B while costing only B row-gradients, and modern CPUs/GPUs compute B rows almost as fast as one.',
    how: [
      'Choose a batch size B (powers of 2 like 32, 64, 128, 256 are conventional).',
      'Each epoch: shuffle the data, split it into ⌈n/B⌉ batches.',
      'For each batch: compute the average gradient over its B rows and update θ ← θ − η·g_batch.',
      'Track the training loss averaged over the epoch (individual batch losses are noisy) and the validation loss.',
      'Tune η together with B; a common rule of thumb is to scale η roughly in proportion to B when B changes.',
    ],
    whenToUse: [
      'Default for any gradient-trained model on data larger than a few thousand rows.',
      'All neural networks (Keras/PyTorch `batch_size`).',
      'sklearn equivalents: `MiniBatchKMeans`, `IncrementalPCA`, and feeding chunks to `partial_fit` of SGD estimators.',
    ],
    whenToAvoid: [
      'Limitation: adds a hyperparameter (batch size) that interacts with the learning rate.',
      'Limitation: very large batches lose the helpful noise and may generalize slightly worse in deep learning.',
      'Misconception: bigger batch is always better because the gradient is more accurate — beyond a point, you just make fewer updates per epoch.',
    ],
    pros: [
      'Best wall-clock speed on vectorized hardware.',
      'Much smoother than single-row SGD, while still memory-light.',
      'Some noise remains, which helps escape saddle points.',
    ],
    cons: [
      'Batch size and learning rate must be tuned together.',
      'Still needs a learning-rate schedule for precise convergence.',
      'Last batch of an epoch may be smaller (handle or drop it).',
    ],
    math: {
      formulas: [
        { label: 'Mini-batch update', tex: String.raw`\theta_{t+1}=\theta_t-\eta\,\frac{1}{B}\sum_{i\in\mathcal B_t}\nabla_\theta L\big(y_i,f_\theta(x_i)\big)` },
        { label: 'Noise shrinks with batch size', tex: String.raw`\operatorname{Var}\big[g_{\mathcal B}\big]\approx\frac{\sigma_g^2}{B}` },
      ],
      symbols: [
        [String.raw`\mathcal B_t`, 'random batch of B row indices used at step t'],
        ['B', 'batch size; B = 1 is SGD, B = n is batch GD'],
        [String.raw`\sigma_g^2`, 'variance of a single-row gradient'],
      ],
      notes: 'Batch GD and SGD are the two extremes of this one formula.',
    },
    example: 'A retailer trains a demand model on 30 million transactions. With batch size 256, one epoch is ~117k cheap vectorized updates; the loss curve is smooth enough to read, and training finishes in minutes instead of hours.',
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
n, p = 10_000, 5
X = rng.normal(size=(n, p))
true_w = rng.normal(size=p)
y = X @ true_w + rng.normal(0, 0.5, n)
opt_mse = np.mean((X @ np.linalg.lstsq(X, y, rcond=None)[0] - y) ** 2)

def minibatch_gd(B, eta, epochs=3):
    w = np.zeros(p)
    history = []
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, B):
            b = idx[s:s + B]
            w -= eta * 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
        history.append(np.mean((X @ w - y) ** 2))
    return history

print(f"optimal MSE (least squares): {opt_mse:.4f}")
for B, eta in [(1, 0.002), (16, 0.02), (64, 0.05), (512, 0.1), (n, 0.1)]:
    h = minibatch_gd(B, eta)
    print(f"B={B:6d}  updates/epoch={int(np.ceil(n / B)):6d}  MSE per epoch: " + ", ".join(f"{m:.4f}" for m in h))`,
    output: 'Batch sizes 16–512 reach the least-squares optimum (~0.25) within one epoch; B=1 also gets close but is slow in Python; full batch (B=n) is still far from the optimum after 3 updates.',
    pitfalls: [
      'Changing batch size without re-tuning the learning rate.',
      'Plotting raw per-batch losses and panicking at the noise — average per epoch.',
      'Forgetting to reshuffle every epoch.',
    ],
    related: ['stochastic-gradient-descent', 'batch-gradient-descent', 'gradient-descent', 'minibatch-kmeans', 'incremental-pca', 'online-learning', 'adam'],
    next: ['learning-rate', 'momentum'],
    nextText: 'With the batch size chosen, the next knob is the learning rate; momentum then speeds things up.',
  },

  'learning-rate': {
    summary: 'The step size η in gradient descent — the single most important optimization hyperparameter: too small crawls, too large diverges.',
    simple: 'The learning rate decides how far you move each time you step downhill. Tiny steps are safe but take forever. Huge steps overshoot the valley and can bounce higher and higher until the numbers blow up. A good learning rate is the largest one that still makes the loss go down steadily.',
    why: 'The gradient tells you the direction, not the distance. η converts slope into a step size. Its value controls training speed, stability, and (with SGD) how close you settle to the minimum. A model with a badly chosen η can look broken even though nothing else is wrong.',
    how: [
      'Too small (e.g. 1e-5): loss decreases very slowly; you run out of iterations before converging.',
      'Good: loss drops fast and then flattens.',
      'Slightly too large: loss oscillates or zig-zags but may still decrease.',
      'Too large: each step overshoots further than the last; loss grows to inf/NaN (divergence).',
      'For a quadratic cost, GD is stable only if η < 2/L, where L is the largest curvature (largest eigenvalue of the Hessian).',
      'Practical search: try a log grid (1e-4, 1e-3, 1e-2, 1e-1, 1) for a few iterations and pick the largest value whose loss decreases smoothly; or use an LR-range test.',
      'Scale features first — then one η suits all features.',
    ],
    whenToUse: [
      '`SGDRegressor` / `SGDClassifier`: `learning_rate` ("optimal", "invscaling", "constant", "adaptive") and `eta0`.',
      'Gradient boosting: `learning_rate` (shrinkage) scales each tree\'s contribution — smaller values need more trees but generalize better.',
      'Neural networks: the `lr` of every optimizer (Adam\'s default 1e-3).',
    ],
    whenToAvoid: [
      'Misconception: the boosting `learning_rate` and the GD step size are unrelated — they play the same role (step size in function space).',
      'Limitation: a single global η is a compromise when features/parameters have very different curvature; adaptive methods (AdaGrad, RMSProp, Adam) address this.',
      'Misconception: smaller is always safer. Too small wastes compute and can stall in flat regions.',
    ],
    pros: [
      'One number with an enormous effect — tuning it first gives the biggest win.',
      'Easy to diagnose from the loss curve.',
      'Schedules and adaptive optimizers build on the same concept.',
    ],
    cons: [
      'Optimal value depends on data scale, batch size, model and optimizer.',
      'Divergence can silently produce NaN parameters.',
      'Interacts with other hyperparameters (number of trees, epochs, batch size).',
    ],
    math: {
      formulas: [
        { label: 'Step', tex: String.raw`\theta_{t+1}=\theta_t-\eta\,\nabla J(\theta_t)` },
        { label: 'Stability on a quadratic', tex: String.raw`J(\theta)=\tfrac12\theta^\top H\theta\ \Rightarrow\ \theta_{t+1}=(I-\eta H)\,\theta_t,\quad\text{stable iff } \eta<\frac{2}{\lambda_{\max}(H)}` },
      ],
      symbols: [
        [String.raw`\eta`, 'learning rate'],
        ['H', 'Hessian (matrix of second derivatives, the curvature)'],
        [String.raw`\lambda_{\max}`, 'largest eigenvalue of H (steepest curvature)'],
      ],
      notes: 'Each eigen-direction is multiplied by (1 − ηλ) per step: |1 − ηλ| < 1 shrinks the error, > 1 makes it explode.',
    },
    example: 'A data scientist sees an SGDClassifier\'s training loss jump to NaN after a new feature "annual revenue in rupees" was added unscaled. The huge values made the effective step far too large. Standardizing the feature fixed it without touching η.',
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 2))
X = np.c_[np.ones(500), X]                      # bias column
y = X @ np.array([1.0, 2.0, -3.0]) + rng.normal(0, 0.2, 500)

H = 2 * X.T @ X / len(y)                        # Hessian of the MSE cost
print(f"stability limit 2/lambda_max = {2 / np.linalg.eigvalsh(H).max():.3f}\n")

for eta in [0.001, 0.01, 0.1, 0.5, 0.85, 1.1]:
    w = np.zeros(3)
    losses = []
    for it in range(50):
        err = X @ w - y
        losses.append(np.mean(err ** 2))
        w -= eta * 2 * X.T @ err / len(y)
    picks = [losses[i] for i in (0, 5, 20, 49)]
    verdict = "diverged" if losses[-1] > losses[0] else ("converged" if losses[-1] < 0.05 else "slow")
    print(f"eta={eta:<6} loss @0,5,20,49: " + "  ".join(f"{v:10.3g}" for v in picks) + f"   -> {verdict}")`,
    output: 'Prints the stability limit (≈0.88 here), then losses at iterations 0/5/20/49 for each η: 0.001 barely moves, 0.01 is slow, 0.1–0.5 converge to ≈0.04, 0.85 (just under the limit) zig-zags but still converges more slowly than 0.5, and 1.1 (above the limit) explodes to ~1e17.',
    pitfalls: [
      'Tuning η on unscaled features, then changing the scaler.',
      'Copying a learning rate from a tutorial with a different batch size or optimizer.',
      'Lowering η when the real problem is a bug in the gradient.',
    ],
    related: ['gradient-descent', 'learning-rate-scheduling', 'convergence', 'gradient-boosting', 'adam', 'hessian', 'standard-scaler'],
    next: ['learning-rate-scheduling', 'convergence'],
    nextText: 'Schedules change η during training; convergence criteria tell you when to stop.',
  },

  'learning-rate-scheduling': {
    summary: 'Changing the learning rate during training — warm-up, step decay, exponential, 1/t or cosine — to move fast early and settle precisely late.',
    simple: 'Early in training you are far from the minimum, so big steps are useful. Later, big steps make you bounce around the bottom. A schedule starts with a larger learning rate and lowers it over time, like jogging toward the valley and then walking carefully at the end. Deep-learning recipes often add a short "warm-up" where the rate starts tiny and grows first.',
    why: 'With stochastic gradients, a constant η leaves the parameters jittering in a noise ball whose size is proportional to η. Shrinking η over time shrinks that ball, and theory (Robbins–Monro) shows a decaying η is needed for SGD to converge exactly.',
    how: [
      'Step decay: multiply η by a factor (e.g. 0.1) every k epochs.',
      String.raw`Exponential decay: $\eta_t=\eta_0\,\gamma^t$ with γ slightly below 1.`,
      String.raw`Inverse-time decay: $\eta_t=\eta_0/(1+\alpha t)$ — what sklearn calls "invscaling"-style decay; satisfies SGD convergence conditions.`,
      'Cosine annealing: η follows half a cosine from η_max down to η_min over T steps.',
      'Warm-up: increase η linearly from ~0 over the first few hundred steps (helps Adam and large batches).',
      'Reduce-on-plateau: lower η when validation loss has not improved for a few epochs (sklearn SGD `learning_rate="adaptive"` does this on the training loss).',
    ],
    whenToUse: [
      'SGD-based estimators: `SGDClassifier(learning_rate="optimal" | "invscaling" | "adaptive")`, `MLPClassifier(learning_rate="adaptive")`.',
      'Any neural-network training (cosine with warm-up is a modern default).',
      'Long training runs where the loss plateaus with a constant η.',
    ],
    whenToAvoid: [
      'Limitation: adds hyperparameters (decay rate, step size, warm-up length).',
      'Limitation: decaying too early freezes progress before reaching a good region.',
      'Misconception: Adam makes schedules unnecessary — schedules still help Adam/AdamW in practice.',
      'Not relevant for closed-form solvers or tree models (except the boosting learning rate, which is usually constant).',
    ],
    pros: [
      'Faster early progress and more precise final convergence.',
      'Required for exact SGD convergence.',
      'Cheap: no extra computation per step.',
    ],
    cons: [
      'More knobs to tune.',
      'Schedule tied to a planned number of epochs (cosine/step) is awkward if you stop early.',
      'Bad schedules can look like model problems.',
    ],
    math: {
      formulas: [
        { label: 'Step decay', tex: String.raw`\eta_t=\eta_0\cdot\gamma^{\lfloor t/k\rfloor}` },
        { label: 'Inverse-time decay', tex: String.raw`\eta_t=\frac{\eta_0}{1+\alpha t}` },
        { label: 'Cosine annealing', tex: String.raw`\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi t}{T}\Big)` },
      ],
      symbols: [
        [String.raw`\eta_0`, 'initial learning rate'],
        [String.raw`\gamma`, 'decay factor (e.g. 0.1 or 0.95)'],
        ['k', 'steps/epochs between decays'],
        ['T', 'total number of steps in the schedule'],
      ],
    },
    example: 'A team training a product-image classifier with constant η sees validation loss plateau at epoch 20. Switching to cosine annealing from 1e-3 to 1e-5 over 40 epochs lowers final validation loss by 8% with the same compute.',
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
n = 5_000
X = rng.normal(size=(n, 3))
y = X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 1.0, n)
w_opt = np.linalg.lstsq(X, y, rcond=None)[0]

def schedule(kind, t, T, eta0=0.05):
    if kind == "constant":
        return eta0
    if kind == "step":
        return eta0 * 0.3 ** (t // (T // 4))
    if kind == "inverse-time":
        return eta0 / (1 + 0.002 * t)
    if kind == "cosine":
        return 0.0005 + 0.5 * (eta0 - 0.0005) * (1 + np.cos(np.pi * t / T))

T = 4 * n   # 4 epochs of single-row SGD
for kind in ["constant", "step", "inverse-time", "cosine"]:
    w, t = np.zeros(3), 0
    for epoch in range(4):
        for i in rng.permutation(n):
            eta = schedule(kind, t, T)
            w -= eta * 2 * (X[i] @ w - y[i]) * X[i]
            t += 1
    dist = np.linalg.norm(w - w_opt)
    print(f"{kind:13s} final eta={eta:.5f}  distance to optimum={dist:.4f}")`,
    output: 'With noisy single-row SGD, the constant schedule ends noticeably farther from the least-squares optimum than the decaying schedules (step, inverse-time, cosine), which all settle much closer.',
    pitfalls: [
      'Decaying η by epoch in one library and by step in another — check the unit.',
      'Combining reduce-on-plateau with early stopping using the same patience, so η never actually drops.',
      'Forgetting warm-up when using large batches with Adam.',
    ],
    related: ['learning-rate', 'stochastic-gradient-descent', 'convergence', 'adam', 'adamw', 'online-learning'],
    next: ['momentum', 'convergence'],
    nextText: 'Momentum is the next big improvement over plain SGD; convergence tells you when to stop.',
  },

  'convergence': {
    summary: 'Training has converged when further iterations no longer meaningfully reduce the cost — detected via loss change, gradient norm, or a max-iteration cap.',
    simple: 'Converging means "we have basically arrived". The loss has flattened out, the slope is almost zero, and more steps would not help. In practice you stop when the improvement per step is below a small tolerance, or when the gradient is tiny, or when you hit a maximum number of steps — whichever comes first.',
    why: 'Without a stopping rule you either stop too early (under-trained model) or waste compute. sklearn\'s `ConvergenceWarning` is this concept in action: the solver hit `max_iter` before meeting its tolerance, so the coefficients may not be optimal.',
    how: [
      String.raw`Loss-change criterion: stop when $|J_{t-1}-J_t|<\text{tol}$ (sklearn SGD uses "tol" with "n_iter_no_change").`,
      String.raw`Gradient-norm criterion: stop when $\lVert\nabla J(\theta_t)\rVert<\epsilon$ — at a minimum the gradient is zero.`,
      String.raw`Parameter-change criterion: stop when $\lVert\theta_t-\theta_{t-1}\rVert$ is tiny.`,
      'Budget: `max_iter` / number of epochs as a safety cap.',
      'Early stopping: stop when *validation* loss stops improving — a convergence criterion that also prevents overfitting.',
      'If you see ConvergenceWarning: scale features, raise `max_iter`, adjust the learning rate or regularization, or try another solver.',
    ],
    whenToUse: [
      'Setting `tol`, `max_iter`, `n_iter_no_change`, `early_stopping` in LogisticRegression, SGD*, MLP*, Lasso, ElasticNet.',
      'Choosing `n_estimators` with early stopping in gradient boosting (XGBoost/LightGBM `early_stopping_rounds`).',
      'Diagnosing ConvergenceWarning messages.',
    ],
    whenToAvoid: [
      'Misconception: converged = globally optimal. On non-convex problems you may have converged to a local minimum or a plateau.',
      'Misconception: converged = good model. A converged model can still under- or overfit.',
      'Limitation: noisy SGD losses never become exactly flat — use smoothed/epoch averages and a patience window.',
    ],
    pros: [
      'Saves compute and makes training reproducible.',
      'For convex problems, a near-zero gradient guarantees near-optimality.',
      'Early stopping doubles as regularization.',
    ],
    cons: [
      'Tolerances are scale-dependent (loss units).',
      'Plateaus can trigger premature stopping.',
      'No guarantee about generalization.',
    ],
    math: {
      formulas: [
        { label: 'Common stopping rules', tex: String.raw`|J(\theta_{t-1})-J(\theta_t)|<\text{tol}\quad\text{or}\quad\lVert\nabla J(\theta_t)\rVert_2<\epsilon\quad\text{or}\quad t\ge t_{\max}` },
        { label: 'Convex smooth rate for GD (η = 1/L)', tex: String.raw`J(\theta_t)-J(\theta^*)\le\frac{L\,\lVert\theta_0-\theta^*\rVert^2}{2t}` },
      ],
      symbols: [
        ['tol', 'tolerance on loss improvement'],
        [String.raw`\theta^*`, 'optimal parameters'],
        ['L', 'smoothness constant (max curvature)'],
      ],
      notes: 'Strongly convex problems (e.g. Ridge) converge linearly: the error shrinks by a constant factor every step.',
    },
    example: 'A credit team fitting LogisticRegression on unscaled income and age gets ConvergenceWarning with max_iter=100. Adding StandardScaler lets the same solver converge in 15 iterations with identical predictions to a 5,000-iteration unscaled run.',
    code: String.raw`import warnings
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning

# 1) Hand-written GD with three stopping rules
rng = np.random.default_rng(42)
X = rng.normal(size=(300, 2)); y = X @ np.array([1.0, -2.0]) + rng.normal(0, 0.1, 300)
w, prev = np.zeros(2), np.inf
for t in range(1, 10_001):
    err = X @ w - y; cost = np.mean(err ** 2); grad = 2 * X.T @ err / len(y)
    if np.linalg.norm(grad) < 1e-6: reason = "gradient norm < 1e-6"; break
    if prev - cost < 1e-12: reason = "loss change < 1e-12"; break
    prev = cost; w -= 0.1 * grad
else:
    reason = "max_iter reached"
print(f"stopped at iteration {t} because {reason}; cost={cost:.5f}")

# 2) sklearn ConvergenceWarning and how scaling fixes it
Xb, yb = load_breast_cancer(return_X_y=True)
for name, model in [("unscaled", LogisticRegression(max_iter=100)),
                    ("scaled", make_pipeline(StandardScaler(), LogisticRegression(max_iter=100)))]:
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        model.fit(Xb, yb)
    warned = any(issubclass(m.category, ConvergenceWarning) for m in w_list)
    n_iter = model[-1].n_iter_[0] if hasattr(model, "steps") else model.n_iter_[0]
    print(f"{name:9s} iterations used={n_iter:3d}  ConvergenceWarning={warned}")`,
    output: 'The hand-written loop stops at iteration ~80 on the loss-change rule with cost ≈ 0.01; unscaled LogisticRegression hits max_iter=100 and raises ConvergenceWarning, while the scaled pipeline converges in about 20 iterations with no warning.',
    pitfalls: [
      'Silencing ConvergenceWarning instead of fixing scaling or max_iter.',
      'Using a tolerance tuned for one loss scale on a target with a different scale.',
      'Declaring convergence from one noisy SGD batch loss.',
    ],
    related: ['gradient-descent', 'learning-rate', 'local-minima', 'saddle-points', 'logistic-regression', 'standard-scaler', 'learning-curves'],
    next: ['local-minima', 'model-fitting'],
    nextText: 'Convergence does not guarantee the best minimum — see local minima and saddle points; then apply this in model fitting.',
  },
};
