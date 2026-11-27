// Stage 6: robust & quantile regression, and linear classifiers.
export default {
  // ───────────────────────────── Robust & quantile regression ─────────────────────────────
  'huber-regression': {
    summary: 'Linear regression with the Huber loss — squared error for small residuals, absolute error for large ones — so outliers cannot dominate the fit.',
    simple: "Ordinary regression squares every error, so one wildly wrong point (a ₹5 crore typo in a ₹50 lakh dataset) can drag the whole line towards it. Huber regression treats small errors normally but counts large errors only linearly. It 'listens' to typical points and partly ignores extreme ones, while still fitting a normal linear model.",
    why: "Real data contains heavy tails and glitches: bulk orders, sensor spikes, fraud, luxury items. Removing every such point by hand is slow and risky. Huber gives an almost-OLS model on clean data and a much more stable one on contaminated data, without you deciding which points are 'bad'.",
    how: [
      "Fit a linear model ŷ = Xw + b, but score residuals r with the Huber loss instead of r².",
      "For |r| ≤ ε·σ the loss is quadratic (like OLS); beyond that it grows linearly (like absolute error), so a point's 'pull' on the line is capped.",
      "σ (the residual scale) is estimated jointly with w, so ε is unit-free: ε = 1.35 gives 95% of OLS efficiency when the noise really is Gaussian.",
      "An L2 penalty alpha·‖w‖² is also included (small by default) for stability.",
      "Optimization uses L-BFGS (a quasi-Newton gradient method); points flagged as outliers are available in model.outliers_.",
      "Smaller ε → more points treated as outliers (more robust, less efficient); larger ε → behaves like OLS.",
    ],
    whenToUse: [
      "The target has occasional extreme values that are real but should not dominate (bulk orders, rare claims)",
      "You want a robust linear baseline without manual outlier removal",
      "Residual plots of OLS show a few points with huge residuals",
    ],
    whenToAvoid: [
      "Outliers are in the features (high-leverage points) — Huber only down-weights large residuals; consider RANSAC",
      "A large share of the data (> 20–30%) is contaminated (use RANSAC)",
      "You actually care about predicting the extremes (e.g. claim severity tails)",
    ],
    pros: [
      "Robust to target outliers yet nearly as efficient as OLS on clean data",
      "Same interpretable coefficients as linear regression",
      "Fast; reports which samples it treated as outliers",
    ],
    cons: [
      "Not robust to high-leverage outliers in X",
      "Needs scaling (L2 penalty and optimizer)",
      "One more hyperparameter (epsilon); still linear",
    ],
    math: {
      formulas: [
        { label: 'Huber loss', tex: String.raw`L_\varepsilon(r)=\begin{cases}\tfrac12 r^2 & |r|\le\varepsilon\\ \varepsilon|r|-\tfrac12\varepsilon^2 & |r|>\varepsilon\end{cases}` },
        { label: 'scikit-learn objective', tex: String.raw`\min_{w,b,\sigma}\ \sum_{i=1}^{n}\Big(\sigma+H_\varepsilon\big(\tfrac{y_i-x_i^\top w-b}{\sigma}\big)\sigma\Big)+\alpha\lVert w\rVert_2^2` },
      ],
      symbols: [
        ['r', 'residual y − ŷ'],
        [String.raw`\varepsilon`, 'threshold (epsilon) where the loss switches from quadratic to linear; default 1.35'],
        [String.raw`\sigma`, 'robust scale of the residuals, learned jointly'],
        [String.raw`\alpha`, 'small L2 penalty on the weights'],
      ],
      notes: 'The derivative of the Huber loss is capped at ±ε, which is exactly why a single outlier has bounded influence.',
    },
    example: "A B2B stationery distributor in Delhi predicts order value from customer size and past purchases. 2% of orders are one-off government tenders worth 50× normal. OLS is pulled up and overpredicts small shops by ₹3,800 on average; Huber cuts median absolute error from ₹2,900 to ₹1,700 and flags the tender orders in outliers_ for separate handling.",
    code: String.raw`import numpy as np
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import median_absolute_error, mean_absolute_error

rng = np.random.default_rng(42)
X = rng.uniform(0, 10, size=(500, 2))
y = 5 + 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 1, 500)
out = rng.choice(500, 25, replace=False)          # 5% huge outliers (bulk orders)
y[out] += rng.uniform(40, 80, 25)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
huber = make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, max_iter=500)).fit(X_train, y_train)

for name, m in [("OLS", ols), ("Huber", huber)]:
    p = m.predict(X_test)
    print(f"{name:5s} coef={np.round(m[-1].coef_, 2)}  MedAE={median_absolute_error(y_test, p):.2f}  "
          f"MAE={mean_absolute_error(y_test, p):.2f}")
print("Training points flagged as outliers by Huber:", huber[-1].outliers_.sum())`,
    output: 'Prints standardized coefficients for both models — OLS is biased by the outliers (and its intercept is shifted) — then a much lower median absolute error for Huber (≈0.7 vs ≈3.4) and MAE, and roughly 100–150 training points flagged as outliers (the 5% injected ones plus some ordinary points just beyond the ε threshold).',
    pitfalls: [
      "Evaluating with RMSE on a test set full of outliers — the robust model can look worse; use MAE / median absolute error, or evaluate on clean points.",
      "Expecting robustness to bad feature values (leverage points).",
      "Forgetting to scale features; the optimizer may fail to converge (raise max_iter).",
    ],
    related: ['quantile-regression', 'ransac-regression', 'multiple-linear-regression', 'robust-methods', 'median-absolute-error', 'mae'],
    next: ['mae', 'residual-analysis'],
    nextText: 'Evaluate with outlier-resistant metrics (MAE, median absolute error) and inspect the flagged outliers.',
    mathConcepts: ['loss-functions', 'l2-regularization', 'gradient-based-optimization', 'derivatives'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Linear model fitted with a loss that is quadratic for small residuals and linear for large ones, capping each outlier’s influence.',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'From ~100 rows; tolerates a modest fraction (< ~20%) of target outliers',
      scaling: 'recommended',
      scalingNote: 'The L2 penalty and L-BFGS optimizer behave better on standardized features; epsilon itself is scale-free.',
      assumptions: ['Linear relationship', 'Outliers mainly in the target, not in features', 'Majority of points follow the model'],
      hyperparams: [
        ['epsilon', 'Too small (→1) → many points down-weighted, less efficient; too large → behaves like OLS and loses robustness. Default 1.35.'],
        ['alpha', 'L2 penalty; default 1e-4 (raise for many correlated features)'],
        ['max_iter', 'Increase if L-BFGS does not converge'],
      ],
      complexity: 'Training O(n·p) per L-BFGS iteration; prediction O(p)',
      overfitting: 'Low (linear model with small penalty)',
      evaluation: 'MAE / median absolute error with CV; residual plot; review outliers_',
      trainSpeed: 4, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.linear_model.HuberRegressor',
    },
  },

  'quantile-regression': {
    summary: 'Linear model that predicts a chosen percentile (e.g. the median or 90th percentile) of the target instead of the mean, using the pinball loss.',
    simple: "Normal regression predicts the average outcome. Quantile regression predicts 'the value that will not be exceeded q% of the time'. Fit it at q = 0.5 for the median (robust to outliers), or at 0.1 and 0.9 to get a range that should contain 80% of actual outcomes. That is ideal for promises like 'delivered within 35 minutes, 9 times out of 10'.",
    why: "Many business decisions are about risk, not averages: safety stock, delivery-time promises, SLA guarantees, loan loss buffers. The mean hides how spread out the outcomes are, and the spread often changes with the inputs (long distances are more uncertain). Quantile regression models each percentile directly, without assuming normal errors.",
    how: [
      "Choose a quantile q between 0 and 1 (0.5 = median).",
      "Use the pinball (check) loss: under-predictions cost q·|r| and over-predictions cost (1 − q)·|r|. For q = 0.9, under-predicting is 9× more expensive, so the fit moves up until about 90% of points lie below it.",
      "Add an L1 penalty alpha·‖w‖₁ (sklearn's default alpha = 1.0 — often set it to 0 or small).",
      "Solve as a linear program (solver='highs').",
      "Fit separate models for each quantile you need (e.g. 0.1, 0.5, 0.9) to build a prediction interval.",
      "Check calibration: the share of test points below the q-model should be close to q.",
    ],
    whenToUse: [
      "You need prediction intervals or a risk percentile (inventory, ETA promises, capacity planning)",
      "Error spread changes with the features (heteroscedasticity)",
      "Robust median regression on heavy-tailed targets",
    ],
    whenToAvoid: [
      "Large datasets (> ~100k rows) with the linear-programming solver — slow; use LightGBM / GradientBoosting with a quantile objective, or SGD",
      "Strongly non-linear relationships (use gradient boosting with loss='quantile')",
      "You only need the mean",
    ],
    pros: [
      "Directly models any percentile; no normality assumption",
      "Median regression is robust to target outliers",
      "Coefficients are interpretable per quantile (e.g. distance matters more at the 90th percentile)",
    ],
    cons: [
      "One model per quantile; separately fitted quantile lines can cross",
      "Linear-programming solver scales poorly to big n",
      "Default alpha = 1.0 in sklearn silently regularizes — easy to miss",
    ],
    math: {
      formulas: [
        { label: 'Pinball (quantile) loss', tex: String.raw`\rho_q(r)=\begin{cases}q\,r & r\ge 0\\ (q-1)\,r & r<0\end{cases},\quad r=y-\hat y` },
        { label: 'Objective', tex: String.raw`\min_{w,b}\ \frac1n\sum_{i=1}^{n}\rho_q\big(y_i-x_i^\top w-b\big)+\alpha\lVert w\rVert_1` },
      ],
      symbols: [
        ['q', 'target quantile in (0, 1); 0.5 = median'],
        [String.raw`\rho_q`, 'pinball loss: asymmetric absolute error'],
        [String.raw`\alpha`, 'L1 penalty strength (sklearn default 1.0)'],
      ],
      notes: 'For q = 0.5 the pinball loss is half the absolute error, so median regression = least absolute deviations (LAD).',
    },
    example: "A food-delivery platform in Kolkata predicts delivery time from distance, restaurant prep time and rain. Mean regression says 31 minutes for a 4 km order, but the 90th-percentile model says 44 minutes (and 58 when raining). The app now shows '30–45 min', and missed-promise complaints drop by 35%.",
    code: String.raw`import numpy as np
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_pinball_loss

rng = np.random.default_rng(42)
dist_km = rng.uniform(0.5, 10, 600)
# noise grows with distance -> heteroscedastic delivery times
minutes = 12 + 3 * dist_km + rng.gamma(2, 1 + 0.6 * dist_km)
X = dist_km.reshape(-1, 1)
X_train, X_test, y_train, y_test = train_test_split(X, minutes, test_size=0.3, random_state=42)

models = {}
for q in [0.1, 0.5, 0.9]:
    models[q] = make_pipeline(StandardScaler(),
                              QuantileRegressor(quantile=q, alpha=0.0, solver="highs")).fit(X_train, y_train)
    p = models[q].predict(X_test)
    print(f"q={q}: share of actuals below prediction = {np.mean(y_test <= p):.2f}, "
          f"pinball loss = {mean_pinball_loss(y_test, p, alpha=q):.2f}")

lo, hi = models[0.1].predict([[4.0]])[0], models[0.9].predict([[4.0]])[0]
print(f"4 km order: 80% interval ≈ {lo:.0f}–{hi:.0f} minutes")`,
    output: 'Prints, for q = 0.1, 0.5 and 0.9, a test-set coverage of roughly 0.09, 0.44 and 0.86 (close to the targets, with sampling noise) and the corresponding pinball loss, then an 80% delivery-time interval for a 4 km order of about 26–37 minutes.',
    pitfalls: [
      "Leaving sklearn's alpha at its default 1.0 — coefficients shrink towards zero unexpectedly.",
      "Judging a quantile model with RMSE — use the pinball loss and empirical coverage.",
      "Quantile crossing (the 0.9 line below the 0.5 line for some inputs) — sort predictions or use a model that fits quantiles jointly.",
    ],
    related: ['huber-regression', 'robust-methods', 'gradient-boosting', 'lightgbm', 'mae', 'confidence-intervals'],
    next: ['mae', 'residual-analysis'],
    nextText: 'Evaluate with pinball loss and coverage; for non-linear data, try LightGBM with a quantile objective.',
    mathConcepts: ['loss-functions', 'l1-regularization', 'central-tendency', 'probability-distributions'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Fit a linear function of the features to a chosen conditional percentile by minimizing the asymmetric pinball loss.',
      dataTypes: 'Numerical; categorical after one-hot encoding',
      dataRequirements: 'Hundreds to tens of thousands of rows with the LP solver; extreme quantiles (0.01/0.99) need much more data',
      scaling: 'recommended',
      scalingNote: 'Needed if alpha > 0 (L1 penalty); otherwise it mainly helps numerical stability and coefficient comparison.',
      assumptions: ['Each quantile is a linear function of the features', 'Independent observations'],
      hyperparams: [
        ['quantile', 'Which percentile to predict (0.5 = median; 0.1/0.9 for an 80% interval)'],
        ['alpha', 'L1 penalty. Default 1.0 is often too strong → set 0 or tune; too large → flat predictions'],
        ['solver', "'highs' (default, exact LP); others for special cases"],
      ],
      complexity: 'Training: linear program, roughly O(n²·p)-ish in practice; prediction O(p)',
      overfitting: 'Low for few features; extreme quantiles are noisy on small data',
      evaluation: 'Pinball loss (mean_pinball_loss) and empirical coverage per quantile with CV',
      trainSpeed: 3, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.QuantileRegressor (statsmodels QuantReg for inference)',
    },
  },

  'ransac-regression': {
    summary: 'RANdom SAmple Consensus: repeatedly fits a model on random small subsets and keeps the one agreed with by the most points (inliers), ignoring outliers completely.',
    simple: "RANSAC is like asking many small committees to draw a line. Each committee picks a few random points and fits a line. Then everyone counts how many of all the points lie close to that line. The line with the biggest 'consensus' wins, and it is refitted on its supporters only. Points far from it are declared outliers and ignored completely.",
    why: "When a big fraction of the data is garbage — mismatched sensor readings, scraped records with wrong units — even Huber gets pulled. RANSAC can tolerate a very high share of outliers (even close to 50%) as long as the good points share a common pattern. It is a classic in computer vision and sensor calibration.",
    how: [
      "Randomly choose a minimal subset of points (min_samples, e.g. p + 1).",
      "Fit the base estimator (LinearRegression by default) on that subset.",
      "Count inliers: points whose absolute residual is below residual_threshold (default: the median absolute deviation of y).",
      "Repeat for max_trials iterations, keeping the model with the most inliers (ties broken by score).",
      "Refit the base estimator on all inliers of the best model; inlier_mask_ tells you which points were used.",
    ],
    whenToUse: [
      "A large fraction (20–50%) of gross outliers or corrupted records",
      "Outliers in both features and target (leverage points)",
      "Calibration and geometric fitting problems (sensors, images)",
    ],
    whenToAvoid: [
      "Mostly clean data with mild noise (OLS/Ridge/Huber are more efficient)",
      "Many features — random minimal subsets rarely all land on inliers, so you need huge max_trials",
      "You need deterministic results (set random_state)",
    ],
    pros: [
      "Extremely robust — outliers get zero influence",
      "Works with any base estimator",
      "Explicit inlier/outlier labels for data cleaning",
    ],
    cons: [
      "Randomized; results vary without a fixed random_state",
      "Sensitive to residual_threshold choice",
      "Throws away information from outliers entirely",
      "Gets slow or unreliable as the number of features grows",
    ],
    math: {
      formulas: [
        { label: 'Trials needed', tex: String.raw`N=\frac{\log(1-P)}{\log\big(1-(1-e)^{s}\big)}` },
        { label: 'Inlier rule', tex: String.raw`\text{inlier}_i \iff |y_i-\hat f(x_i)|<t` },
      ],
      symbols: [
        ['N', 'number of random trials needed'],
        ['P', 'desired probability that at least one subset is outlier-free (e.g. 0.99)'],
        ['e', 'fraction of outliers in the data'],
        ['s', 'size of each random subset (min_samples)'],
        ['t', 'residual_threshold'],
      ],
      notes: 'The (1 − e)^s term explains why RANSAC struggles in high dimensions: s grows with the number of features.',
    },
    example: "A cold-chain company calibrates 2,000 truck temperature sensors against a reference thermometer. About 30% of the readings were logged with the door open and are wildly off. RANSAC recovers the true calibration line (slope 0.98, offset +0.4 °C) and labels the door-open readings, which the ops team then uses to train drivers.",
    code: String.raw`import numpy as np
from sklearn.linear_model import RANSACRegressor, LinearRegression, HuberRegressor

rng = np.random.default_rng(42)
x = rng.uniform(-5, 30, 400)                       # reference temperature °C
y = 0.98 * x + 0.4 + rng.normal(0, 0.3, 400)       # sensor reading
bad = rng.choice(400, 120, replace=False)          # 30% corrupted readings
y[bad] = rng.uniform(15, 45, 120)
X = x.reshape(-1, 1)

ols = LinearRegression().fit(X, y)
huber = HuberRegressor().fit(X, y)
ransac = RANSACRegressor(LinearRegression(), residual_threshold=1.0,
                         max_trials=200, random_state=42).fit(X, y)

print(f"OLS    slope={ols.coef_[0]:.3f} intercept={ols.intercept_:.2f}")
print(f"Huber  slope={huber.coef_[0]:.3f} intercept={huber.intercept_:.2f}")
est = ransac.estimator_
print(f"RANSAC slope={est.coef_[0]:.3f} intercept={est.intercept_:.2f}")
mask = ransac.inlier_mask_
caught = np.isin(np.where(~mask)[0], bad).mean()
print(f"Outliers flagged: {(~mask).sum()} (of which {caught:.0%} were truly corrupted)")`,
    output: 'Prints a badly biased OLS slope, a partly corrected Huber slope, and a RANSAC slope ≈ 0.98 with intercept ≈ 0.4, then the number of flagged outliers (about 120) and the share that were truly corrupted (close to 100%).',
    pitfalls: [
      "Leaving residual_threshold at its default on targets with large natural noise — too many inliers are rejected.",
      "Not fixing random_state, then wondering why results change between runs.",
      "Using RANSAC with dozens of features without raising max_trials a lot.",
    ],
    related: ['huber-regression', 'theil-sen-regression', 'robust-methods', 'invalid-records', 'z-score-method'],
    next: ['residual-analysis', 'mae'],
    nextText: 'Inspect the flagged outliers (they are often a data-quality finding), then evaluate on the inliers with MAE.',
    mathConcepts: ['loss-functions', 'probability-distributions', 'central-tendency'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Fit many models on random minimal subsets and keep the one with the largest set of inliers, then refit on those inliers.',
      dataTypes: 'Numerical (few features)',
      dataRequirements: 'Works on small data; best with few features and up to ~50% outliers',
      scaling: 'not-needed',
      scalingNote: 'With a plain LinearRegression base, scaling does not change the fit; scale if the base estimator needs it.',
      assumptions: ['Inliers follow one linear model', 'Outliers do not form a bigger consistent pattern of their own'],
      hyperparams: [
        ['residual_threshold', 'Too small → good points rejected, unstable; too large → outliers accepted. Default = MAD of y.'],
        ['min_samples', 'Points per random subset; larger = more stable per trial but fewer clean subsets'],
        ['max_trials', 'More trials → higher chance of finding a clean subset, but slower'],
      ],
      complexity: 'Training O(max_trials × cost of fitting min_samples points + n·p for scoring); prediction O(p)',
      overfitting: 'Low; the main risk is a wrong threshold',
      evaluation: 'MAE on inliers / clean hold-out set; review inlier_mask_',
      trainSpeed: 3, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.RANSACRegressor',
    },
  },

  'theil-sen-regression': {
    summary: 'Robust linear regression that uses the median of slopes computed on many subsets of points — tolerates up to ~29% outliers.',
    simple: "Theil-Sen looks at many pairs (or small groups) of points and computes the slope each one suggests. Instead of averaging those slopes, which outliers would distort, it takes their median. Medians ignore extreme values, so a few crazy points barely move the result.",
    why: "It is a robust, assumption-light alternative to OLS that does not need a threshold (unlike RANSAC) or a scale parameter (unlike Huber), and it is still efficient on clean data. It is popular for trend estimation in environmental and economic series.",
    how: [
      "In 1-D: compute the slope (yⱼ − yᵢ)/(xⱼ − xᵢ) for every pair of points.",
      "Take the median of all those slopes as the final slope; the intercept is the median of yᵢ − slope·xᵢ.",
      "In multiple dimensions, sklearn fits least squares on many subsets of size n_subsamples and takes the spatial median of the resulting coefficient vectors.",
      "If there are too many subsets, it samples max_subpopulation of them at random.",
    ],
    whenToUse: [
      "Small datasets with few features and some outliers",
      "Robust trend lines (e.g. yearly rainfall, price index trends)",
      "You want robustness without tuning a threshold",
    ],
    whenToAvoid: [
      "More than about 10 features or more than ~10,000 rows — it gets slow and loses robustness",
      "More than ~29% outliers (use RANSAC)",
      "Non-linear relationships",
    ],
    pros: [
      "No threshold to tune; high breakdown point (~29% in 2-D)",
      "Nearly as efficient as OLS on clean Gaussian data",
      "Simple, interpretable slope",
    ],
    cons: [
      "Computationally heavy (number of subsets explodes with n and p)",
      "Robustness drops as the number of features grows",
      "Randomized subsampling in multiple dimensions",
    ],
    math: {
      formulas: [
        { label: 'Slope (1-D)', tex: String.raw`\hat b_1=\operatorname{median}_{i<j}\ \frac{y_j-y_i}{x_j-x_i}` },
        { label: 'Intercept', tex: String.raw`\hat b_0=\operatorname{median}_i\,(y_i-\hat b_1 x_i)` },
      ],
      symbols: [
        [String.raw`\hat b_1`, 'estimated slope'],
        [String.raw`\hat b_0`, 'estimated intercept'],
        ['i, j', 'pairs of training points'],
      ],
      notes: 'The breakdown point (share of arbitrary outliers it survives) is about 29.3% for simple regression.',
    },
    example: "An agri-analytics start-up estimates the yearly trend in groundwater level for 600 districts from 25 years of readings each. Some years have broken-gauge readings of 0 m. Theil-Sen per district gives a trend of −0.42 m/year for a Marathwada district, while OLS (pulled by the zeros) said −1.1 m/year, which would have triggered a false 'critical' alert.",
    code: String.raw`import numpy as np
from sklearn.linear_model import TheilSenRegressor, LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
years = np.arange(2000, 2025).astype(float)
level = 30 - 0.42 * (years - 2000) + rng.normal(0, 0.5, years.size)  # metres below ground
level[[4, 11, 19]] = 0.0                       # broken-gauge readings
X = (years - 2000).reshape(-1, 1)

ols = LinearRegression().fit(X, level)
ts = TheilSenRegressor(random_state=42).fit(X, level)
print(f"OLS slope      = {ols.coef_[0]:.3f} m/year")
print(f"Theil-Sen slope = {ts.coef_[0]:.3f} m/year (true -0.42)")

for name, m in [("OLS", LinearRegression()), ("Theil-Sen", TheilSenRegressor(random_state=42))]:
    mae = -cross_val_score(m, X, level, cv=5, scoring="neg_median_absolute_error").mean()
    print(f"{name:9s} CV median abs error = {mae:.2f} m")`,
    output: 'Prints an OLS slope distorted by the three zero readings and a Theil-Sen slope close to −0.42 m/year, then a lower CV median absolute error for Theil-Sen.',
    pitfalls: [
      "Running it on large or wide data and waiting forever — subsample or switch to Huber.",
      "Assuming it is robust to any fraction of outliers — above ~29% it breaks down.",
    ],
    related: ['huber-regression', 'ransac-regression', 'simple-linear-regression', 'robust-methods'],
    next: ['mae', 'residual-analysis'],
    nextText: 'Evaluate with median absolute error and compare against OLS/Huber.',
    mathConcepts: ['central-tendency', 'loss-functions'],
    algo: {
      tasks: ['regression'],
      family: 'linear',
      principle: 'Median of slopes estimated on many subsets of points — robust because the median ignores extreme slopes.',
      dataTypes: 'Numerical, low-dimensional',
      dataRequirements: 'Small data (tens to a few thousand rows), few features',
      scaling: 'not-needed',
      scalingNote: 'Medians of least-squares fits are not affected by feature scale.',
      assumptions: ['Linear relationship', 'Less than ~29% outliers', 'Few features'],
      hyperparams: [
        ['n_subsamples', 'Points per subset: smaller → more robust but less efficient; larger → closer to OLS'],
        ['max_subpopulation', 'Cap on the number of subsets (speed vs. accuracy)'],
        ['random_state', 'Fix for reproducible subsampling'],
      ],
      complexity: 'Training O(C(n, n_subsamples)) fits (capped by max_subpopulation); prediction O(p)',
      overfitting: 'Low',
      evaluation: 'Median absolute error / MAE with CV; compare slopes with OLS',
      trainSpeed: 2, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.TheilSenRegressor',
    },
  },

  // ───────────────────────────── Linear classifiers ─────────────────────────────
  'logistic-regression': {
    summary: 'A linear CLASSIFIER (despite the name) that passes a weighted sum of features through a sigmoid to output a class probability.',
    simple: "Logistic regression computes a score for each example — a weighted sum of its features, like linear regression. It then squashes the score into a probability between 0 and 1 with the S-shaped sigmoid function. If the probability is above a threshold (0.5 by default) it predicts the positive class. Even though 'regression' is in the name, it is used for classification: spam/not spam, churn/stay, default/repay.",
    why: "You cannot use linear regression for yes/no targets: it predicts values like −0.3 or 1.7 and is badly distorted by extreme points. Logistic regression gives proper probabilities, trains fast, and its coefficients have a clean meaning (change in log-odds). That is why it is the standard baseline and is still widely deployed in credit scoring, marketing and medicine, where decisions must be explained.",
    how: [
      "Compute a linear score (the logit) z = w·x + b for each example.",
      "Convert it to a probability with the sigmoid σ(z) = 1/(1 + e^(−z)): z = 0 → 0.5, large positive z → close to 1, large negative z → close to 0.",
      "Train by minimizing log-loss (binary cross-entropy): confident wrong predictions are punished very heavily. This is the same as maximum-likelihood estimation for a Bernoulli target.",
      "Add regularization. In scikit-learn the strength is set by C = 1/λ, the INVERSE of the regularization strength: small C = strong penalty (simpler model), large C = weak penalty. The default is L2; l1_ratio > 0 adds L1 (sparse) with the 'saga' solver.",
      "There is no closed form; solvers like L-BFGS (default), liblinear or saga iterate until the gradient is near zero.",
      "Interpret coefficients: wⱼ is the change in log-odds for a one-unit increase in xⱼ, so exp(wⱼ) is the odds ratio (e.g. 1.5 → odds rise by 50%).",
      "Choose the decision threshold for the business cost: lowering it from 0.5 to 0.2 catches more positives (higher recall) at the cost of more false alarms (lower precision).",
      "Multi-class: sklearn fits a multinomial (softmax) model by default with lbfgs, or one-vs-rest with OneVsRestClassifier.",
    ],
    whenToUse: [
      "First baseline for any classification problem",
      "You need probabilities and explainable drivers (credit, insurance, healthcare, marketing)",
      "High-dimensional sparse data such as TF-IDF text",
      "Low-latency scoring on huge volumes",
    ],
    whenToAvoid: [
      "Strongly non-linear boundaries or interactions you cannot engineer (use trees / kernel SVM)",
      "Severe perfect separation without regularization (coefficients diverge)",
      "Raw, unscaled features with regularization",
    ],
    pros: [
      "Outputs well-calibrated probabilities (usually better than SVM, Naive Bayes or trees)",
      "Coefficients are interpretable as log-odds / odds ratios",
      "Very fast to train and predict; scales to millions of rows",
      "Regularization (L1/L2) controls overfitting and can select features",
    ],
    cons: [
      "Linear decision boundary in feature space",
      "Needs feature engineering for interactions and non-linearity",
      "Sensitive to multicollinearity (unstable coefficients) and outliers in features",
      "Requires scaling for regularization to be fair",
    ],
    math: {
      formulas: [
        { label: 'Sigmoid / predicted probability', tex: String.raw`P(y=1\mid x)=\sigma(z)=\frac{1}{1+e^{-z}},\qquad z=w^\top x+b` },
        { label: 'Log-odds (logit) is linear', tex: String.raw`\log\frac{P(y=1\mid x)}{1-P(y=1\mid x)}=w^\top x+b` },
        { label: 'Objective (L2, scikit-learn form)', tex: String.raw`\min_{w,b}\ \frac{1}{2}\lVert w\rVert_2^2 + C\sum_{i=1}^{n}\Big[-y_i\log p_i-(1-y_i)\log(1-p_i)\Big]` },
        { label: 'Decision rule', tex: String.raw`\hat y = \begin{cases}1 & p(x)\ge \tau\\ 0 & \text{otherwise}\end{cases}` },
      ],
      symbols: [
        ['z', 'linear score (logit)'],
        [String.raw`\sigma`, 'sigmoid function mapping any number to (0, 1)'],
        ['p_i', 'predicted probability that example i is positive'],
        ['y_i', 'true label (0 or 1)'],
        ['C', 'inverse regularization strength: small C = strong penalty'],
        [String.raw`\tau`, 'decision threshold (default 0.5)'],
        [String.raw`e^{w_j}`, 'odds ratio for a one-unit increase in feature j'],
      ],
      notes: 'The gradient of the log-loss is Σ(pᵢ − yᵢ)xᵢ — elegantly simple, and convex, so there is a single global optimum.',
    },
    example: "An NBFC scores two-wheeler loan applications on 22 features (income, EMI-to-income ratio, CIBIL score, years at address…). Logistic regression with C = 0.3 gets ROC-AUC 0.81. The coefficient on 'previous missed EMI' is 0.92, so the odds ratio is e^0.92 ≈ 2.5: such applicants have 2.5× the odds of default. Missing a defaulter costs about ₹45,000, while a false rejection costs about ₹6,000 of lost margin, so the team lowers the threshold to 0.22 to minimize expected cost — and every rejection comes with the top three contributing features.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, log_loss

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
y = 1 - y            # make 1 = malignant (the class we want to catch)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

pipe = Pipeline([("scaler", StandardScaler()),
                 ("clf", LogisticRegression(max_iter=1000))])
grid = {"clf__C": np.logspace(-3, 2, 6)}     # C = 1/lambda: small C = strong regularization
cv = StratifiedKFold(5, shuffle=True, random_state=42)
search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc").fit(X_train, y_train)
model = search.best_estimator_
print(f"Best C = {search.best_params_['clf__C']:.3g}, CV ROC-AUC = {search.best_score_:.3f}")

proba = model.predict_proba(X_test)[:, 1]
print(f"Test ROC-AUC = {roc_auc_score(y_test, proba):.3f}, log-loss = {log_loss(y_test, proba):.3f}")

# Default threshold 0.5 vs a recall-friendly threshold 0.3
for t in [0.5, 0.3]:
    print(f"--- threshold {t} ---")
    print(classification_report(y_test, (proba >= t).astype(int), digits=3))

# Coefficients as odds ratios (per 1 standard deviation, because features are scaled)
coefs = pd.Series(model[-1].coef_[0], index=X.columns)
top = coefs.abs().sort_values(ascending=False).index[:5]
print(pd.DataFrame({"log_odds": coefs[top].round(2), "odds_ratio": np.exp(coefs[top]).round(2)}))`,
    output: 'Prints the CV-selected C with CV ROC-AUC ≈ 0.99, test ROC-AUC ≈ 0.99 and a low log-loss, two classification reports showing recall for malignant cases rising when the threshold drops from 0.5 to 0.3, and a table of the five strongest features with their log-odds coefficients and odds ratios.',
    pitfalls: [
      "Thinking it is a regression model because of the name.",
      "Reading C like Ridge's alpha — it is the inverse: larger C = LESS regularization.",
      "Keeping the 0.5 threshold for imbalanced or cost-asymmetric problems — tune it on validation data.",
      "Interpreting coefficients of unscaled, correlated features as importance.",
      "Ignoring ConvergenceWarning — scale the features and/or raise max_iter.",
      "Using accuracy on imbalanced data; prefer ROC-AUC, PR-AUC, recall/precision and log-loss.",
    ],
    related: ['linear-svm', 'naive-bayes', 'log-loss', 'roc-auc', 'threshold-tuning', 'coefficients-interpretation', 'class-weighting', 'model-calibration'],
    next: ['threshold-tuning', 'roc-auc'],
    nextText: 'Tune C with cross-validation, choose the threshold from business costs, and evaluate with ROC-AUC / PR-AUC and log-loss.',
    mathConcepts: ['loss-functions', 'mle', 'bernoulli-distribution', 'l2-regularization', 'l1-regularization', 'gradient-descent'],
    algo: {
      tasks: ['classification'],
      family: 'linear',
      principle: 'Linear score turned into a probability by the sigmoid (softmax for multi-class), trained by minimizing regularized log-loss.',
      dataTypes: 'Numerical; categorical after one-hot encoding; sparse text (TF-IDF)',
      dataRequirements: 'From a few hundred rows; roughly 10+ events (minority-class examples) per feature',
      scaling: 'required',
      scalingNote: 'Regularization penalizes all coefficients equally and solvers converge faster on standardized features.',
      assumptions: ['Log-odds are a linear function of the features', 'Independent observations', 'Little multicollinearity (for stable coefficients)'],
      hyperparams: [
        ['C', 'Inverse regularization. Too small → coefficients crushed, underfits (probabilities near the base rate). Too large → weak penalty, overfits, unstable coefficients. Search 10⁻³…10² on a log grid.'],
        ['l1_ratio', '0 = L2 (default), 1 = L1 (sparse, needs saga/liblinear), between = elastic net'],
        ['class_weight', "'balanced' re-weights classes for imbalanced data"],
        ['solver / max_iter', "'lbfgs' default; 'saga' for L1/elastic net or huge data; raise max_iter if not converged"],
      ],
      complexity: 'Training O(n·p) per iteration; prediction O(p)',
      overfitting: 'Low with tuned C; higher with many features and large C',
      evaluation: 'ROC-AUC / PR-AUC, log-loss, precision/recall at the chosen threshold, calibration curve — with stratified K-Fold CV',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'sklearn.linear_model.LogisticRegression / LogisticRegressionCV',
    },
  },

  'linear-svm': {
    summary: 'Finds the straight-line (hyperplane) boundary with the widest margin between classes, using the hinge loss; excellent for high-dimensional data like text.',
    simple: "Many lines can separate two classes. A linear SVM picks the one that stays as far as possible from the nearest points of both classes — the widest 'street' between them. Only the points on or inside the street edges (the support vectors) decide where it goes. The C knob decides how much you tolerate points on the wrong side in exchange for a wider street.",
    why: "A wide margin tends to generalize well, especially when there are many features and relatively few examples (text, genomics). Linear SVMs train very fast on sparse data and are among the strongest classic text classifiers.",
    how: [
      "Compute the score f(x) = w·x + b; predict the class by its sign.",
      "The margin width is 2/‖w‖, so maximizing the margin means minimizing ‖w‖².",
      "Points that violate the margin pay the hinge loss max(0, 1 − y·f(x)): zero for correct points beyond the margin, growing linearly for violators.",
      "Minimize ½‖w‖² + C·Σ hinge. Large C → violations are expensive → narrow margin and a closer fit (risk of overfitting). Small C → wide margin with more violations allowed (more regularization).",
      "LinearSVC solves this with liblinear (fast coordinate descent), so it handles millions of sparse features.",
      "Multi-class: one-vs-rest by default.",
      "No probabilities by default — wrap in CalibratedClassifierCV if you need them; decision_function gives a confidence-like score.",
    ],
    whenToUse: [
      "Text classification on TF-IDF / bag-of-words (spam, ticket routing, sentiment)",
      "High-dimensional sparse data (p ≫ n)",
      "Large datasets where kernel SVM is too slow",
    ],
    whenToAvoid: [
      "Calibrated probabilities are essential (logistic regression is simpler)",
      "Non-linear boundaries on low-dimensional data (use kernel SVM / trees)",
      "Heavily noisy, overlapping classes where interpretability via odds is required",
    ],
    pros: [
      "Maximum-margin boundary generalizes well in high dimensions",
      "Very fast on sparse data (liblinear)",
      "Only support vectors matter — robust to points far from the boundary",
      "L1 penalty option for sparse feature selection",
    ],
    cons: [
      "No native probabilities",
      "Needs feature scaling",
      "Sensitive to the choice of C",
      "Linear boundary only",
    ],
    math: {
      formulas: [
        { label: 'Primal objective (soft margin)', tex: String.raw`\min_{w,b}\ \frac12\lVert w\rVert_2^2 + C\sum_{i=1}^{n}\max\big(0,\ 1-y_i(w^\top x_i+b)\big)` },
        { label: 'Margin width', tex: String.raw`\text{margin}=\frac{2}{\lVert w\rVert_2}` },
      ],
      symbols: [
        ['y_i', 'label encoded as −1 or +1'],
        [String.raw`w^\top x_i+b`, 'signed score; |score| ≥ 1 means outside the margin'],
        ['C', 'penalty on margin violations (inverse regularization)'],
        [String.raw`\max(0,\,1-y f(x))`, 'hinge loss'],
      ],
      notes: 'Hinge loss is zero for confidently correct points, so the solution depends only on the support vectors. Logistic regression uses the smooth log-loss instead, so every point has some influence.',
    },
    example: "A bank's customer-care team routes 1.2 lakh email tickets a month into 14 queues (card blocked, KYC, loan closure…). A LinearSVC on word and bigram TF-IDF (180,000 sparse features) trains in 8 seconds and reaches 91% macro-F1, beating Multinomial NB (85%). Auto-routing saves about 3 agent-hours per 1,000 tickets.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, roc_auc_score

# High-dimensional data: 800 rows, 300 features, 30 informative
X, y = make_classification(n_samples=800, n_features=300, n_informative=30,
                           n_redundant=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

pipe = make_pipeline(StandardScaler(), LinearSVC(max_iter=5000, random_state=42))
search = GridSearchCV(pipe, {"linearsvc__C": [1e-4, 1e-3, 1e-2, 1e-1, 1]}, cv=5, scoring="f1")
search.fit(X_train, y_train)
print(f"Best C = {search.best_params_['linearsvc__C']:.0e}, CV F1 = {search.best_score_:.3f}")
print(f"Test F1 = {f1_score(y_test, search.predict(X_test)):.3f}")

# LinearSVC has no predict_proba -> calibrate if you need probabilities
cal = CalibratedClassifierCV(search.best_estimator_, cv=3).fit(X_train, y_train)
print(f"Calibrated test ROC-AUC = {roc_auc_score(y_test, cal.predict_proba(X_test)[:, 1]):.3f}")`,
    output: 'Prints the best C (usually a small value like 1e-3 here, i.e. strong regularization for 300 mostly noisy features) with its CV F1 around 0.75–0.8, the test F1, and a ROC-AUC around 0.85–0.9 from the calibrated model.',
    pitfalls: [
      "Forgetting that C is inverse regularization (like logistic regression).",
      "Using SVC(kernel='linear') on large data — it is far slower than LinearSVC.",
      "Treating decision_function values as probabilities.",
      "Not scaling dense numeric features.",
    ],
    related: ['svm', 'kernel-svm', 'logistic-regression', 'tf-idf', 'model-calibration', 'f1-score'],
    next: ['model-calibration', 'f1-score'],
    nextText: 'Tune C, calibrate if probabilities are needed, and evaluate with F1 / ROC-AUC.',
    mathConcepts: ['loss-functions', 'norms', 'dot-product', 'l2-regularization', 'gradient-based-optimization'],
    algo: {
      tasks: ['classification'],
      family: 'linear',
      principle: 'Maximum-margin separating hyperplane trained with the hinge loss plus L2 regularization.',
      dataTypes: 'Numerical (scaled); sparse text features (TF-IDF); categorical after one-hot encoding',
      dataRequirements: 'Works from hundreds of rows; scales to millions of sparse rows',
      scaling: 'required',
      scalingNote: 'The margin is measured with Euclidean distance; unscaled features distort it (TF-IDF is already normalized).',
      assumptions: ['Classes roughly linearly separable in feature space', 'Independent observations'],
      hyperparams: [
        ['C', 'Too small → very wide margin, underfits; too large → narrow margin chasing every point, overfits. Search 10⁻⁴…10¹ on a log grid.'],
        ['penalty', "'l2' (default) or 'l1' for sparse weights"],
        ['loss', "'squared_hinge' (default) or 'hinge'"],
        ['class_weight', "'balanced' for imbalanced classes"],
      ],
      complexity: 'Training roughly O(n·p) per pass (liblinear); prediction O(p)',
      overfitting: 'Low to moderate; controlled by C',
      evaluation: 'F1 / precision / recall, ROC-AUC via decision_function or calibrated probabilities; stratified K-Fold CV',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.svm.LinearSVC (or SGDClassifier(loss="hinge") for out-of-core)',
    },
  },

  lda: {
    summary: 'Linear Discriminant Analysis: models each class as a Gaussian with a shared covariance, giving linear boundaries — also a supervised dimensionality-reduction tool.',
    simple: "LDA imagines each class as a cloud of points shaped like a bell curve, with all clouds having the same shape but different centres. A new point is assigned to the class whose cloud makes it most likely. Because the clouds share a shape, the boundaries between classes are straight lines. As a bonus, LDA can project the data onto at most (classes − 1) directions that best separate the classes — great for visualisation.",
    why: "LDA is a generative classifier with a closed-form solution, so it needs no iterative training and no tuning. It is very stable on small datasets, handles multi-class naturally, and doubles as a supervised alternative to PCA.",
    how: [
      "For each class k, estimate its prior πₖ (class share), mean μₖ, and one pooled covariance matrix Σ shared by all classes.",
      "Use Bayes' theorem: P(class k | x) ∝ πₖ · N(x; μₖ, Σ).",
      "Because Σ is shared, the quadratic terms cancel and each class gets a linear discriminant score δₖ(x); predict the class with the largest score.",
      "For dimensionality reduction: find directions that maximize between-class variance relative to within-class variance (Fisher's criterion); transform() projects onto them.",
      "With many features relative to rows, use solver='lsqr' or 'eigen' with shrinkage='auto' to stabilize Σ.",
    ],
    whenToUse: [
      "Small datasets with roughly Gaussian numeric features",
      "Multi-class problems that need a fast, tuning-free baseline",
      "Supervised 2-D/3-D visualisation or compression before another model",
      "Classes with similar spread",
    ],
    whenToAvoid: [
      "Class covariances clearly differ (use QDA)",
      "Highly non-Gaussian features, many categorical/binary features, or strong outliers",
      "Complex non-linear boundaries",
    ],
    pros: [
      "Closed form, very fast, no hyperparameters needed",
      "Stable on small samples; natural multi-class handling",
      "Gives probabilities and a supervised projection",
      "Shrinkage makes it work even when p is close to n",
    ],
    cons: [
      "Gaussian, equal-covariance assumption",
      "Linear boundaries only",
      "Sensitive to outliers (means and covariances)",
      "At most (K − 1) projection dimensions",
    ],
    math: {
      formulas: [
        { label: 'Class model', tex: String.raw`x\mid y=k\ \sim\ \mathcal N(\mu_k,\ \Sigma)` },
        { label: 'Linear discriminant score', tex: String.raw`\delta_k(x)=x^\top\Sigma^{-1}\mu_k-\tfrac12\mu_k^\top\Sigma^{-1}\mu_k+\log\pi_k` },
        { label: "Fisher's criterion (projection)", tex: String.raw`\max_{v}\ \frac{v^\top S_B v}{v^\top S_W v}` },
      ],
      symbols: [
        [String.raw`\mu_k`, 'mean vector of class k'],
        [String.raw`\Sigma`, 'covariance matrix shared by all classes'],
        [String.raw`\pi_k`, 'prior probability of class k'],
        ['S_B, S_W', 'between-class and within-class scatter matrices'],
      ],
      notes: 'When the shared-covariance assumption holds, LDA and logistic regression give the same form of boundary; LDA is more data-efficient, while logistic regression is more robust when the assumption fails.',
    },
    example: "A tea-blending company classifies leaf batches into 3 grades from 13 chemical measurements on only 180 historical batches. LDA gets 97% CV accuracy with zero tuning, and its 2-D projection plot shows the quality team exactly how the grades separate — which they now use in supplier discussions.",
    code: String.raw`from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)     # 178 samples, 13 features, 3 classes
cv = StratifiedKFold(5, shuffle=True, random_state=42)

lda = LinearDiscriminantAnalysis()
print(f"LDA CV accuracy: {cross_val_score(lda, X, y, cv=cv).mean():.3f}")

shrunk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
print(f"LDA + shrinkage CV accuracy: {cross_val_score(shrunk, X, y, cv=cv).mean():.3f}")

# Supervised dimensionality reduction: 13 features -> 2 discriminant axes
Z = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2)).fit_transform(X, y)
print("Projected shape:", Z.shape)
print("Explained variance ratio of the axes:", lda.fit(X, y).explained_variance_ratio_.round(3))`,
    output: 'Prints CV accuracy around 0.98–0.99 for plain and shrinkage LDA, the projected shape (178, 2), and how much class-separating variance each of the 2 axes explains (about 0.69 and 0.31).',
    pitfalls: [
      "Confusing Linear Discriminant Analysis with Latent Dirichlet Allocation (topic modelling) — both are called LDA.",
      "Expecting more than K − 1 components from transform().",
      "Using it on heavily skewed features without a log / power transform.",
    ],
    related: ['qda', 'logistic-regression', 'gaussian-nb', 'pca', 'dimensionality-reduction-overview'],
    next: ['accuracy', 'confusion-matrix'],
    nextText: 'Evaluate with stratified CV and a confusion matrix; compare against logistic regression and QDA.',
    mathConcepts: ['bayes-theorem', 'normal-distribution', 'covariance', 'matrix-inverse', 'eigen'],
    algo: {
      tasks: ['classification', 'dimensionality-reduction'],
      family: 'probabilistic',
      principle: 'Gaussian class-conditional densities with a shared covariance, combined by Bayes’ rule into linear boundaries.',
      dataTypes: 'Continuous numerical features',
      dataRequirements: 'Works from tens of rows per class; shrinkage helps when p is close to n',
      scaling: 'not-needed',
      scalingNote: 'The covariance matrix absorbs feature scales, so predictions are unchanged (scale only for numerical stability or shrinkage).',
      assumptions: ['Features roughly Gaussian within each class', 'Equal covariance across classes', 'No extreme outliers'],
      hyperparams: [
        ['solver', "'svd' (default, no shrinkage), 'lsqr' / 'eigen' (allow shrinkage)"],
        ['shrinkage', "None, 'auto' (Ledoit-Wolf) or 0–1; more shrinkage → more regularized covariance"],
        ['n_components', 'Projection dimensions for transform (≤ K − 1)'],
        ['priors', 'Override class priors (e.g. known real-world rates)'],
      ],
      complexity: 'Training O(n·p² + p³); prediction O(K·p)',
      overfitting: 'Low; can overfit covariance when p ≈ n (use shrinkage)',
      evaluation: 'Accuracy / balanced accuracy / log-loss with stratified CV; confusion matrix',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.discriminant_analysis.LinearDiscriminantAnalysis',
    },
  },

  qda: {
    summary: 'Quadratic Discriminant Analysis: like LDA but each class has its own covariance, producing curved (quadratic) decision boundaries.',
    simple: "QDA also models each class as a bell-shaped cloud, but every class may have its own shape — one class tight and round, another wide and stretched. Because the shapes differ, the boundaries between classes become curves (ellipses, parabolas) instead of straight lines.",
    why: "When classes truly differ in spread or correlation — for example, fraudulent transactions are far more variable than normal ones — LDA's straight boundary is too rigid. QDA captures this with a closed-form model and no iterative training.",
    how: [
      "For each class k, estimate the prior πₖ, the mean μₖ and its own covariance Σₖ.",
      "Score a new point with the Gaussian log-likelihood plus log-prior; the term x⊤Σₖ⁻¹x no longer cancels, so the boundary is quadratic.",
      "Predict the class with the highest score; probabilities come from Bayes' rule.",
      "Use reg_param to shrink each Σₖ towards a diagonal matrix when classes have few samples.",
    ],
    whenToUse: [
      "Classes with clearly different variances or correlation structures",
      "Moderate number of features and enough samples per class (≫ p)",
      "Quick curved-boundary baseline before kernel methods",
    ],
    whenToAvoid: [
      "Few samples per class relative to features — K full covariance matrices overfit",
      "Non-Gaussian or categorical features",
      "Many features (p² parameters per class)",
    ],
    pros: [
      "Curved boundaries with a closed-form fit",
      "Probabilistic outputs",
      "Fast to train and predict at moderate p",
    ],
    cons: [
      "Many parameters (K · p(p+1)/2) → overfits on small data",
      "Gaussian assumption",
      "Collinear features make covariances singular (needs reg_param)",
    ],
    math: {
      formulas: [
        { label: 'Quadratic discriminant score', tex: String.raw`\delta_k(x)=-\tfrac12\log|\Sigma_k|-\tfrac12(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)+\log\pi_k` },
      ],
      symbols: [
        [String.raw`\Sigma_k`, 'covariance matrix of class k (its own shape)'],
        [String.raw`|\Sigma_k|`, 'determinant of the covariance (overall spread)'],
        [String.raw`\mu_k,\ \pi_k`, 'class mean and prior'],
      ],
      notes: 'The term (x − μₖ)ᵀΣₖ⁻¹(x − μₖ) is the squared Mahalanobis distance to the class centre.',
    },
    example: "A payment gateway flags suspicious merchant settlements using 6 numeric features. Normal merchants form a tight cluster, while fraudulent ones are spread widely in amount and frequency. QDA reaches 0.93 ROC-AUC versus 0.86 for LDA, because its elliptical boundary wraps around the tight normal cluster.",
    code: String.raw`import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, StratifiedKFold

rng = np.random.default_rng(42)
normal = rng.multivariate_normal([0, 0], [[1, 0.2], [0.2, 1]], 600)      # tight cluster
fraud = rng.multivariate_normal([0.5, 0.5], [[9, -3], [-3, 6]], 200)     # widely spread
X = np.vstack([normal, fraud]); y = np.r_[np.zeros(600), np.ones(200)]

cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, m in [("LDA", LinearDiscriminantAnalysis()),
                ("QDA", QuadraticDiscriminantAnalysis(reg_param=0.01))]:
    auc = cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean()
    print(f"{name}: CV ROC-AUC = {auc:.3f}")`,
    output: 'Prints a CV ROC-AUC near 0.5–0.6 for LDA (the class means are almost identical, so a straight line cannot separate them) and around 0.9 for QDA, which uses the difference in spread.',
    pitfalls: [
      "Running QDA with fewer samples per class than features — covariance estimates become singular (set reg_param).",
      "Assuming curves always beat lines — check with CV against LDA / logistic regression.",
    ],
    related: ['lda', 'gaussian-nb', 'gmm', 'kernel-svm', 'roc-auc'],
    next: ['roc-auc', 'confusion-matrix'],
    nextText: 'Compare against LDA with stratified CV and check ROC-AUC.',
    mathConcepts: ['bayes-theorem', 'normal-distribution', 'covariance', 'determinant', 'matrix-inverse'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Gaussian class-conditional densities with a separate covariance per class, giving quadratic boundaries.',
      dataTypes: 'Continuous numerical features (low-to-moderate dimension)',
      dataRequirements: 'Needs many more samples per class than features (e.g. ≥ 5–10·p per class)',
      scaling: 'not-needed',
      scalingNote: 'Each class covariance absorbs feature scales.',
      assumptions: ['Gaussian features within each class', 'Enough samples to estimate each class covariance'],
      hyperparams: [
        ['reg_param', '0–1 shrinkage of class covariances. Too small → singular/overfit with few samples; too large → loses the per-class shape'],
        ['priors', 'Class prior probabilities'],
      ],
      complexity: 'Training O(n·p² + K·p³); prediction O(K·p²)',
      overfitting: 'Moderate to high on small data (many covariance parameters)',
      evaluation: 'ROC-AUC / log-loss / balanced accuracy with stratified CV',
      trainSpeed: 4, predictSpeed: 5, interpretability: 3,
      library: 'sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis',
    },
  },

  perceptron: {
    summary: 'The original single-neuron linear classifier: it updates its weights only when it misclassifies an example — fast, online, but no probabilities.',
    simple: "The perceptron goes through the examples one at a time. If it gets one wrong, it nudges the weights towards the right answer; if it gets it right, it does nothing. Repeat for a few passes. When the classes can be separated by a straight line, it is guaranteed to find a separating line eventually. It is the historical ancestor of neural networks.",
    why: "It shows the core idea of learning from mistakes with gradient-like updates, and it is a very cheap online learner for streaming, linearly separable data. In practice it is mostly a teaching tool and a building block — logistic regression or a linear SVM usually do better.",
    how: [
      "Initialize the weights w and bias b to zero.",
      "For each training example, predict ŷ = sign(w·x + b).",
      "If ŷ is wrong, update w ← w + η·y·x and b ← b + η·y (y ∈ {−1, +1}); if correct, do nothing.",
      "Repeat for several epochs (shuffling each time) until there are no mistakes or max_iter is reached.",
      "Convergence theorem: if the data is linearly separable, the number of mistakes is bounded; if not, it never settles (use early stopping or averaging).",
    ],
    whenToUse: [
      "Learning the foundations of linear classifiers and neural networks",
      "Very fast online learning on linearly separable or near-separable data",
      "Extremely large streams where each update must be trivial",
    ],
    whenToAvoid: [
      "You need probabilities or a maximum-margin boundary",
      "Noisy, non-separable data (it oscillates)",
      "Most production problems — prefer logistic regression or linear SVM",
    ],
    pros: [
      "Extremely simple and fast; supports partial_fit (online learning)",
      "No hyperparameters required in its basic form",
      "Interpretable linear weights",
    ],
    cons: [
      "No probabilities, no margin maximization",
      "Does not converge on non-separable data",
      "Result depends on example order",
      "Usually less accurate than logistic regression / SVM",
    ],
    math: {
      formulas: [
        { label: 'Prediction', tex: String.raw`\hat y=\operatorname{sign}(w^\top x+b)` },
        { label: 'Update on a mistake', tex: String.raw`w\leftarrow w+\eta\,y_i x_i,\qquad b\leftarrow b+\eta\,y_i` },
        { label: 'Perceptron loss', tex: String.raw`L=\sum_i\max\big(0,\ -y_i(w^\top x_i+b)\big)` },
      ],
      symbols: [
        ['y_i', 'true label in {−1, +1}'],
        [String.raw`\eta`, 'learning rate (eta0)'],
        ['w, b', 'weights and bias'],
      ],
      notes: 'The perceptron is stochastic gradient descent on the perceptron loss; sklearn’s Perceptron equals SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1, penalty=None).',
    },
    example: "A factory uses a perceptron on 4 sensor features to flag faulty bottle caps on a line running 600 caps/minute. The classes are almost perfectly separable, the model updates instantly with partial_fit when QC labels a new defect, and it reaches 98.7% accuracy on a hold-out shift.",
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=2000, n_features=10, n_informative=5,
                           class_sep=2.0, random_state=42)

perc = make_pipeline(StandardScaler(), Perceptron(max_iter=50, eta0=1.0, random_state=42))
logit = make_pipeline(StandardScaler(), LogisticRegression())
for name, m in [("Perceptron", perc), ("LogisticRegression", logit)]:
    print(f"{name:18s} CV accuracy = {cross_val_score(m, X, y, cv=5).mean():.3f}")

# Online learning: feed data in mini-batches
online = Perceptron(random_state=42)
for start in range(0, 1600, 200):
    online.partial_fit(X[start:start + 200], y[start:start + 200], classes=[0, 1])
print(f"Online perceptron accuracy on last 400 rows: {online.score(X[1600:], y[1600:]):.3f}")`,
    output: 'Prints CV accuracy ≈ 0.89 for the perceptron versus ≈ 0.94 for logistic regression, then the hold-out accuracy (≈ 0.8) of a perceptron trained online in batches of 200 — a reminder that its result depends on the order of updates.',
    pitfalls: [
      "Expecting predict_proba — the perceptron does not provide it.",
      "Not shuffling / not scaling the data — convergence suffers.",
      "Using it on overlapping classes and assuming it has converged.",
    ],
    related: ['passive-aggressive', 'logistic-regression', 'linear-svm', 'online-learning', 'stochastic-gradient-descent'],
    next: ['logistic-regression', 'accuracy'],
    nextText: 'For real projects, compare it with logistic regression and evaluate with accuracy / F1.',
    mathConcepts: ['stochastic-gradient-descent', 'dot-product', 'loss-functions', 'convergence'],
    algo: {
      tasks: ['classification'],
      family: 'linear',
      principle: 'Online linear classifier that adds the misclassified example to the weights (mistake-driven updates).',
      dataTypes: 'Numerical; sparse features',
      dataRequirements: 'Any size; best when classes are (nearly) linearly separable',
      scaling: 'required',
      scalingNote: 'Updates add raw feature values; unscaled features dominate the weights and slow convergence.',
      assumptions: ['Classes (nearly) linearly separable'],
      hyperparams: [
        ['max_iter', 'Epochs over the data; too few → not converged; on non-separable data more epochs do not help'],
        ['eta0', 'Learning rate (scale of updates)'],
        ['penalty / alpha', 'Optional L1/L2 regularization'],
        ['early_stopping', 'Stop when validation score stops improving'],
      ],
      complexity: 'Training O(n·p) per epoch; prediction O(p)',
      overfitting: 'Low–moderate; noisy data causes unstable weights rather than classic overfitting',
      evaluation: 'Accuracy / F1 with CV; check convergence (n_iter_)',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.Perceptron',
    },
  },

  'passive-aggressive': {
    summary: 'Online linear classifier: stays passive when an example is classified with enough margin, and makes the smallest weight change that fixes it when not.',
    simple: "Passive Aggressive learns from a stream one example at a time. If the current model already classifies the example correctly with a comfortable margin, it does nothing (passive). If not, it changes the weights just enough to classify it correctly (aggressive), and C caps how big that jump can be. It is popular for fast-changing streams like news or spam.",
    why: "With streaming data — fake-news detection, spam, click streams — you cannot retrain from scratch every minute, and patterns drift. PA updates in microseconds, adapts quickly, and is more principled than the perceptron because it uses a margin and a bounded step size.",
    how: [
      "Receive example (x, y) with y ∈ {−1, +1} and compute the hinge loss ℓ = max(0, 1 − y·w·x).",
      "If ℓ = 0 (correct with margin ≥ 1): keep w unchanged (passive).",
      "Otherwise update w ← w + τ·y·x with step τ = min(C, ℓ/‖x‖²) (PA-I). This is the smallest change that makes the loss zero, capped by C (aggressive but bounded).",
      "PA-II uses τ = ℓ / (‖x‖² + 1/(2C)), a softer cap.",
      "Train with partial_fit on mini-batches as data arrives. Note: sklearn ≥ 1.8 deprecates PassiveAggressiveClassifier in favour of SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1' or 'pa2', eta0=C).",
    ],
    whenToUse: [
      "Streaming / online classification with concept drift (spam, fake news, fraud signals)",
      "Huge sparse text streams that do not fit in memory",
      "When updates must be instant",
    ],
    whenToAvoid: [
      "Static datasets that fit in memory (batch logistic regression / LinearSVC are more accurate and stable)",
      "Very noisy labels (aggressive updates chase noise unless C is small)",
      "You need probabilities",
    ],
    pros: [
      "Very fast, constant-memory online updates",
      "Adapts quickly to drift",
      "Works well on sparse high-dimensional text",
    ],
    cons: [
      "Sensitive to label noise and example order",
      "No probabilities",
      "C needs tuning; the original class is deprecated in recent sklearn",
    ],
    math: {
      formulas: [
        { label: 'Hinge loss on one example', tex: String.raw`\ell_t=\max\big(0,\ 1-y_t\,w_t^\top x_t\big)` },
        { label: 'PA-I update', tex: String.raw`w_{t+1}=w_t+\tau_t\,y_t x_t,\qquad \tau_t=\min\Big(C,\ \frac{\ell_t}{\lVert x_t\rVert^2}\Big)` },
      ],
      symbols: [
        ['w_t', 'weights after t examples'],
        [String.raw`\ell_t`, 'hinge loss of example t'],
        [String.raw`\tau_t`, 'step size'],
        ['C', 'aggressiveness cap (sklearn: eta0 in SGDClassifier with learning_rate="pa1")'],
      ],
      notes: 'The update solves: minimize ‖w − wₜ‖² subject to zero hinge loss on the new example (with a slack term controlled by C).',
    },
    example: "A regional news aggregator classifies 50,000 incoming articles per day as 'misleading' or 'genuine' using hashed TF-IDF features. A passive-aggressive model updated every 10 minutes with fact-checker labels keeps F1 at 0.88 through election-season topic shifts, while a weekly-retrained batch model drops to 0.79 mid-week.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

X, y = make_classification(n_samples=6000, n_features=50, n_informative=20,
                           flip_y=0.05, random_state=42)
scaler = StandardScaler().fit(X[:1000])           # fit the scaler on the first batch only
X = scaler.transform(X)

# Passive-Aggressive (PA-I) via SGDClassifier — the modern replacement for PassiveAggressiveClassifier
pa = SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=0.1, random_state=42)

# Simulate a stream: train on each batch, test on the NEXT batch (prequential evaluation)
batch = 500
scores = []
for start in range(0, len(X) - batch, batch):
    Xb, yb = X[start:start + batch], y[start:start + batch]
    if start > 0:
        scores.append(f1_score(yb, pa.predict(Xb)))
    pa.partial_fit(Xb, yb, classes=[0, 1])
print("F1 on each upcoming batch:", np.round(scores, 3))
print(f"Mean streaming F1: {np.mean(scores):.3f}")`,
    output: 'Prints the F1 score on each upcoming batch of 500 examples (fluctuating around 0.67–0.75 because each noisy example can move the weights) and a mean streaming F1 of about 0.71 — compare this with a batch LinearSVC to see the price of pure online updates.',
    pitfalls: [
      "Evaluating a streaming model with random K-Fold — use test-then-train (prequential) evaluation over time.",
      "Using a large C with noisy labels — the model jumps around.",
      "Refitting the scaler on each batch differently; use a fixed scaler or features already on a stable scale (e.g. TF-IDF).",
    ],
    related: ['perceptron', 'linear-svm', 'online-learning', 'concept-drift', 'stochastic-gradient-descent'],
    next: ['online-learning', 'f1-score'],
    nextText: 'Read about online learning and evaluate with prequential F1 over time.',
    mathConcepts: ['loss-functions', 'norms', 'stochastic-gradient-descent', 'dot-product'],
    algo: {
      tasks: ['classification'],
      family: 'linear',
      principle: 'Online max-margin updates: no change when the margin is satisfied, otherwise the minimal (capped) correction.',
      dataTypes: 'Numerical; sparse/hashed text features',
      dataRequirements: 'Streams of any size; benefits from many examples',
      scaling: 'required',
      scalingNote: 'Step size depends on ‖x‖²; features must be on comparable scales.',
      assumptions: ['Approximately linear boundary', 'Labels mostly clean'],
      hyperparams: [
        ['C (eta0 with learning_rate="pa1"/"pa2")', 'Too small → learns slowly and adapts slowly to drift; too large → over-reacts to noisy examples'],
        ['loss', "'hinge' (PA-I/II classification)"],
        ['average', 'Averaging weights over time stabilizes noisy streams'],
      ],
      complexity: 'Training O(p) per example; prediction O(p)',
      overfitting: 'Moderate — mainly over-reacting to recent/noisy examples',
      evaluation: 'Prequential (test-then-train) F1 / accuracy over time; monitor drift',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.linear_model.SGDClassifier(loss="hinge", learning_rate="pa1") (PassiveAggressiveClassifier is deprecated since 1.8)',
    },
  },
};
