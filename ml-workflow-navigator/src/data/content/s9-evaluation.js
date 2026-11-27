// Stage 9 — Model Evaluation: stage overview, task decision and regression metrics.
export default {
  s9: {
    summary: 'Measure how well the trained model will perform on new data, using metrics that match the task and the business cost of mistakes.',
    simple: 'Training told you the model can learn; evaluation tells you whether it is actually good enough to use. You score the model on data it has never seen, using a metric that fits the task — an error in rupees for a price model, recall for a fraud detector, silhouette for customer segments. Then you dig into where it fails, compare it fairly against a baseline and other models, and check it treats different groups fairly. Only a model that passes these checks moves on to explanation and deployment.',
    why: 'A model that looks great on its training data can be useless in production because it memorised noise, because the metric hides the cases that matter (99% accuracy on 1% fraud), or because one lucky split flattered it. Evaluation is the stage where you replace "it seems to work" with honest numbers, uncertainty ranges and a clear link to business value. Mistakes here are expensive: a wrongly chosen metric can make you ship a model that loses money or harms customers.',
    how: [
      'Re-state the business goal and the cost of each kind of mistake (missed fraud vs blocked genuine customer, under- vs over-forecasting).',
      'Pick a primary metric that matches the task and those costs, plus 2–3 supporting metrics (e.g. PR-AUC primary; recall at a fixed precision and log loss as support).',
      'Report cross-validated scores (mean ± standard deviation) for every candidate and for a simple baseline such as a mean predictor or majority class.',
      'Choose the final model and settings using validation/CV only, then score it once on the untouched test set to estimate generalization.',
      'Do error analysis: residual plots for regression, confusion matrix and slice-wise metrics for classification, to find where and why the model fails.',
      'Check whether differences between models are statistically meaningful (paired tests across folds, McNemar on the test set) rather than noise.',
      'Evaluate fairness across sensitive groups and robustness to noise, missing values and shifted data.',
      'Translate the result into business terms (₹ saved, hours saved, customers retained) and get sign-off before moving to explainability and deployment.',
    ],
    whenToUse: ['After every training run you might ship', 'When comparing candidate models or feature sets', 'Before any deployment or stakeholder demo'],
    pitfalls: [
      'Tuning hyperparameters on the test set — it then stops being an unbiased estimate.',
      'Reporting only accuracy on an imbalanced problem.',
      'Comparing models evaluated on different splits or different preprocessing.',
      'Optimising a metric the business does not care about.',
    ],
    related: ['cross-validation', 'train-val-test-split', 'baseline-model', 'success-metrics', 'overfitting', 'threshold-tuning'],
    next: ['s10', 'dec-eval-task'],
    nextText: 'Once the model passes evaluation, explain its behaviour in stage 10 (Explainability) before deploying it.',
  },

  'dec-eval-task': {
    summary: 'Choose the metric family by the kind of output your model produces: numbers, classes, clusters or ranked lists.',
    simple: 'Every metric family answers a different question. Regression metrics ask "how far off are the numbers?", classification metrics ask "how often and how badly are the labels wrong?", clustering metrics ask "are the groups compact and well separated?", and ranking metrics ask "are the best items near the top of the list?". Look at what your model outputs and pick the matching family.',
    why: 'Using a metric from the wrong family either fails outright or silently produces nonsense — for example computing accuracy on rounded house prices, or RMSE on cluster ids. Choosing the family first narrows dozens of metrics down to a handful that make sense.',
    how: [
      'Does the model output a continuous number (price, demand, minutes)? → Regression metrics.',
      'Does it output a category or a probability of a category (fraud / not fraud, product type)? → Classification metrics. Even if you only use the probability, it is still classification.',
      'Is there no target at all and you grouped similar rows? → Clustering metrics (internal metrics if no labels, ARI/NMI if some reference labels exist).',
      'Does it output an ordered list per user or query (search results, recommendations)? → Ranking metrics such as NDCG@k, MAP, Precision@k.',
      'If the problem is a time-series forecast, it is regression — use MAE/RMSE/MAPE computed on a time-ordered hold-out.',
    ],
    example: 'A Bengaluru food-delivery app has three models: one predicts delivery time in minutes (regression → MAE), one flags orders likely to be cancelled (classification → PR-AUC and recall), and one orders restaurants on the home screen (ranking → NDCG@10). Each team picks its metric family from the model output, not from habit.',
    pitfalls: ['Treating an ordinal rating (1–5 stars) purely as classes and ignoring that predicting 4 for a 5 is better than predicting 1.', 'Judging a recommender with accuracy instead of a top-k ranking metric.'],
    related: ['dec-problem-type', 'success-metrics', 'dec-reg-metric', 'dec-clf-metric', 'ranking-metrics'],
    next: ['s9-reg', 's9-clf', 's9-clu'],
  },

  's9-reg': {
    summary: 'Metrics that measure how far numeric predictions are from the true values: MAE, MSE, RMSE, R², MAPE and friends.',
    simple: 'Regression metrics compare each predicted number with the actual number and summarise the gaps. Some report the typical error in the original units (MAE, RMSE), some as a percentage (MAPE), and some as a fraction of variance explained (R²). Most projects report one error metric in business units plus R² for context.',
    why: 'Different metrics punish different kinds of mistakes: RMSE punishes a few huge errors heavily, MAE treats all errors linearly, MAPE punishes errors on small values. Picking deliberately makes the score match what hurts the business.',
    related: ['dec-reg-metric', 'residual-analysis', 'loss-functions'],
    next: ['dec-reg-metric'],
  },

  'dec-reg-metric': {
    summary: 'Pick the regression metric by how you want errors weighted: linearly (MAE), large errors extra (RMSE), relative to a baseline (R²), in percent (MAPE) or on a log scale (RMSLE).',
    simple: 'Ask what kind of mistake hurts most and how your stakeholders think about error. If every rupee of error is equally bad and outliers should not dominate, use MAE. If one big miss is much worse than several small ones, use RMSE. If you need a unit-free "how much better than guessing the mean" score, use R². If people think in percentages and the target is never zero, use MAPE. If the target ranges from tiny to huge and you care about ratios, use RMSLE.',
    why: 'All of these are computed from the same residuals, yet they can rank two models differently. A model with many small errors and one big miss can win on MAE and lose on RMSE. Choosing the metric before training avoids cherry-picking afterwards.',
    how: [
      'Error in original units, robust to outliers → MAE: average absolute miss, easy to explain ("off by ₹1,200 on average"), not dominated by a few extreme rows.',
      'Large errors are especially bad → RMSE: squares errors before averaging, so a 10-unit miss costs 100× a 1-unit miss; use when big misses cause stock-outs, safety issues or penalties.',
      'Explain variance vs a mean baseline → R²: 1 means perfect, 0 means no better than predicting the mean, negative means worse than the mean. Good for comparing across targets, but always pair with an error in units.',
      'Stakeholders think in percentages (no zeros in target) → MAPE: average percentage error; undefined when an actual value is 0 and explodes for values near 0.',
      'Target spans orders of magnitude; under-prediction costly → RMSLE: works on log(1 + y), so it measures relative (ratio) error and punishes under-prediction slightly more than over-prediction. Target must be ≥ 0.',
      'Whatever you choose, report one supporting metric too (e.g. RMSE primary, MAE + R² supporting) and look at residual plots.',
    ],
    example: 'A Pune retail chain forecasts daily sales per store. Sales range from ₹8,000 in tiny kiosks to ₹9,00,000 in flagship stores. MAE would be dominated by flagship stores, MAPE is unstable on days a kiosk sells almost nothing, so the team picks RMSLE as the primary metric (ratio errors comparable across store sizes) and reports MAE in rupees for finance.',
    pitfalls: ['Comparing RMSE across datasets with different units or scales.', 'Using MAPE on data containing zeros or near-zero values.', 'Reporting R² alone — a high R² can still mean errors too large for the business.'],
    related: ['mae', 'rmse', 'r2', 'mape', 'rmsle', 'mse', 'business-metric-alignment'],
    next: ['mae', 'rmse', 'r2'],
  },

  mae: {
    summary: 'Mean Absolute Error: the average absolute difference between predictions and actual values, in the target’s own units.',
    simple: 'MAE answers "on average, how far off is the prediction?". You take each error, drop its sign, and average. If a delivery-time model has MAE = 4 minutes, a typical prediction is about 4 minutes away from reality. Because errors are not squared, one huge miss does not dominate the score.',
    why: 'Stakeholders need an error they can understand without statistics. MAE is in the same unit as the target (rupees, minutes, kilograms) and treats every unit of error equally, which matches many business costs that grow linearly with the size of the miss.',
    how: [
      String.raw`For each row compute the error $e_i = y_i - \hat y_i$.`,
      'Take the absolute value $|e_i|$ so over- and under-predictions do not cancel.',
      'Average the absolute errors over all n rows.',
      'Interpret in target units: lower is better, 0 is perfect.',
      'Compare against a baseline (e.g. always predicting the median) — a model is only useful if its MAE is clearly lower.',
    ],
    whenToUse: ['You want an easily explained error in original units', 'Data has outliers that should not dominate the score', 'Cost of an error grows roughly linearly with its size', 'Comparing models on the same target and dataset'],
    whenToAvoid: ['Large errors are disproportionately costly (use RMSE)', 'Comparing across targets with different scales (use a scale-free metric)', 'You need a differentiable loss for gradient training at 0 (MAE’s gradient is undefined there)'],
    pros: ['Same unit as the target — easy to explain', 'Robust to outliers compared with MSE/RMSE', 'Linear penalty matches many real costs', 'Minimised by predicting the median, a robust centre'],
    cons: ['Scale-dependent — cannot compare across different targets', 'Does not highlight rare but huge errors', 'Not smooth at zero, less convenient as a training loss'],
    math: {
      formulas: [{ label: 'Mean Absolute Error', tex: String.raw`\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}\lvert y_i-\hat y_i\rvert` }],
      symbols: [['n', 'number of rows evaluated'], ['y_i', 'actual value for row i'], [String.raw`\hat y_i`, 'predicted value for row i'], [String.raw`\lvert\cdot\rvert`, 'absolute value']],
      notes: 'The constant prediction that minimises MAE is the median of y, which is why MAE is robust to outliers.',
    },
    metric: { range: '0 to ∞ (in target units)', better: 'lower', misleading: 'Hides rare catastrophic errors (100 errors of 1 and 1 error of 100 can tie with uniform errors of ~2), and cannot be compared across targets of different scale.' },
    example: 'A kirana-store chain predicts daily sales (₹ thousands) for 5 stores: actual [100, 150, 200, 250, 300], predicted [110, 140, 210, 230, 330]. Absolute errors are 10, 10, 10, 20, 30, which sum to 80, so MAE = 80 / 5 = 16 → "we are off by about ₹16,000 per store-day".',
    code: String.raw`import numpy as np
from sklearn.metrics import mean_absolute_error

y_true = np.array([100, 150, 200, 250, 300])   # actual sales (Rs thousands)
y_pred = np.array([110, 140, 210, 230, 330])   # model predictions

manual = np.mean(np.abs(y_true - y_pred))
print("Manual MAE :", manual)
print("sklearn MAE:", mean_absolute_error(y_true, y_pred))

baseline = np.full_like(y_true, np.median(y_true))
print("Median-baseline MAE:", mean_absolute_error(y_true, baseline))`,
    output: 'Manual MAE : 16.0\nsklearn MAE: 16.0\nMedian-baseline MAE: 60.0 — the model is far better than always guessing the median.',
    pitfalls: ['Reporting MAE without a baseline, so nobody knows whether 16 is good.', 'Averaging MAE across stores of very different size and calling it one number.', 'Forgetting to invert a log-transform on the target before computing MAE.'],
    related: ['rmse', 'mse', 'median-absolute-error', 'mape', 'residual-analysis', 'baseline-model'],
    next: ['rmse', 'residual-analysis'],
    nextText: 'Compare MAE with RMSE: a big gap between them signals a few large errors worth investigating in residual analysis.',
  },

  mse: {
    summary: 'Mean Squared Error: the average of squared prediction errors — the standard training loss for regression, in squared units.',
    simple: 'MSE squares every error before averaging. Squaring makes all errors positive and makes big errors count much more than small ones: an error of 10 contributes 100, an error of 1 contributes 1. Because its unit is "rupees squared", MSE is hard to explain directly, so people usually report its square root, RMSE.',
    why: 'MSE is smooth and differentiable, which makes it the natural loss for linear regression and gradient-based training. Its minimiser is the mean, linking it directly to variance and to R².',
    how: [
      String.raw`Compute errors $e_i = y_i - \hat y_i$ for every row.`,
      'Square each error.',
      'Average the squared errors.',
      'Lower is better; take the square root (RMSE) to get back to target units for reporting.',
    ],
    whenToUse: ['As a training / optimisation loss', 'When large errors should be penalised strongly', 'Mathematical analysis (bias–variance decomposition)'],
    whenToAvoid: ['Reporting to stakeholders (squared units are meaningless to them)', 'Data with outliers you do not want to dominate', 'Comparing across targets of different scale'],
    pros: ['Smooth and differentiable everywhere', 'Strongly penalises large errors', 'Decomposes into bias² + variance + noise'],
    cons: ['Squared units — not interpretable', 'Very sensitive to outliers', 'Scale-dependent'],
    math: {
      formulas: [{ label: 'Mean Squared Error', tex: String.raw`\mathrm{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2` }],
      symbols: [['n', 'number of rows'], ['y_i', 'actual value'], [String.raw`\hat y_i`, 'predicted value']],
      notes: 'MSE = bias² + variance of the errors, so a systematic offset raises MSE even when predictions are otherwise precise.',
    },
    metric: { range: '0 to ∞ (squared target units)', better: 'lower', misleading: 'A single outlier can dominate the average, and the squared unit makes the size of the number hard to judge.' },
    example: 'Same sales data as MAE: errors 10, 10, 10, 20, 30 square to 100, 100, 100, 400, 900; their sum is 1,600, so MSE = 1,600 / 5 = 320 (₹ thousands²). Notice the single 30-unit miss contributes 900 of the 1,600.',
    code: String.raw`import numpy as np
from sklearn.metrics import mean_squared_error

y_true = np.array([100, 150, 200, 250, 300])
y_pred = np.array([110, 140, 210, 230, 330])

sq = (y_true - y_pred) ** 2
print("Squared errors:", sq)
print("Manual MSE :", sq.mean())
print("sklearn MSE:", mean_squared_error(y_true, y_pred))`,
    output: 'Squared errors: [100 100 100 400 900]\nManual MSE : 320.0\nsklearn MSE: 320.0',
    pitfalls: ['Presenting MSE to business users instead of RMSE.', 'Not noticing that one corrupted label (e.g. price entered in paise) can inflate MSE massively.'],
    related: ['rmse', 'mae', 'r2', 'loss-functions', 'bias-variance-tradeoff'],
    next: ['rmse'],
    nextText: 'Take the square root to get RMSE, which is in the target’s units and easier to communicate.',
  },

  rmse: {
    summary: 'Root Mean Squared Error: the square root of MSE — a typical error size in target units that penalises large errors more than MAE.',
    simple: 'RMSE is MSE brought back to the original units by taking a square root. It behaves like a "typical error" but leans towards the big misses: if most errors are small and a few are huge, RMSE will be noticeably larger than MAE. That gap itself is useful information.',
    why: 'Many business losses grow faster than linearly with error size — a forecast 50% too low causes stock-outs and lost customers, not just 5× the pain of 10% too low. RMSE captures that while staying in understandable units.',
    how: [
      'Compute MSE (mean of squared errors).',
      'Take the square root to return to target units.',
      'Compare with MAE: RMSE ≥ MAE always; RMSE ≈ MAE means errors are uniform, RMSE ≫ MAE means a few large errors.',
      'Compare against a baseline: predicting the mean gives RMSE equal to the standard deviation of y.',
      'Lower is better; 0 is perfect.',
    ],
    whenToUse: ['Large errors are especially costly', 'Errors are roughly normally distributed', 'You trained with MSE loss and want a matching metric', 'Comparing models on the same target'],
    whenToAvoid: ['Heavy outliers or noisy labels you do not trust (use MAE)', 'Targets spanning orders of magnitude (use RMSLE or MAPE)', 'Comparing across targets of different scale'],
    pros: ['In target units', 'Penalises large errors', 'Consistent with MSE training loss', 'Widely used and understood'],
    cons: ['Sensitive to outliers', 'Scale-dependent', 'Harder to explain than MAE ("root of the average of squares")'],
    math: {
      formulas: [{ label: 'Root Mean Squared Error', tex: String.raw`\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}` }],
      symbols: [['n', 'number of rows'], ['y_i', 'actual value'], [String.raw`\hat y_i`, 'predicted value']],
      notes: 'MAE ≤ RMSE ≤ √n · MAE. A mean-only predictor has RMSE equal to the (population) standard deviation of y.',
    },
    metric: { range: '0 to ∞ (in target units)', better: 'lower', misleading: 'Inflated by a handful of outliers, so it can make a model look worse than it is for most rows; not comparable across targets of different scale.' },
    example: 'For the sales example MSE = 320, so RMSE = √320 ≈ 17.89 (₹ thousands) versus MAE = 16. The gap is small, so errors are fairly uniform. If one store had a 100-unit miss instead of 30, MAE would rise to 30 while RMSE would jump to about 46.',
    code: String.raw`import numpy as np
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

y_true = np.array([100, 150, 200, 250, 300])
y_pred = np.array([110, 140, 210, 230, 330])

print("RMSE:", round(root_mean_squared_error(y_true, y_pred), 2))
print("MAE :", mean_absolute_error(y_true, y_pred))

y_pred_outlier = np.array([110, 140, 210, 230, 400])  # one big miss
print("With one big miss -> RMSE:", round(root_mean_squared_error(y_true, y_pred_outlier), 2),
      " MAE:", mean_absolute_error(y_true, y_pred_outlier))`,
    output: 'RMSE: 17.89\nMAE : 16.0\nWith one big miss -> RMSE: 46.26  MAE: 30.0 — RMSE reacts much more strongly to the single large error.',
    pitfalls: ['Using the removed `squared=False` argument — newer scikit-learn has `root_mean_squared_error`.', 'Averaging per-fold RMSEs vs computing RMSE on pooled predictions gives slightly different numbers; be consistent.', 'Ignoring that a few bad labels can drive the whole score.'],
    related: ['mse', 'mae', 'r2', 'rmsle', 'residual-analysis', 'variance-std'],
    next: ['r2', 'residual-analysis'],
    nextText: 'Put RMSE in context with R² and check residual plots to see where the large errors come from.',
  },

  r2: {
    summary: 'R² (coefficient of determination): the fraction of the target’s variance explained by the model compared with always predicting the mean; can be negative.',
    simple: 'R² compares your model with a lazy baseline that always predicts the average. R² = 1 means perfect predictions, R² = 0 means no better than the average, and R² below 0 means worse than just guessing the average — which really happens on a test set with a bad model. It is unit-free, so it is handy for comparing how much structure a model captures.',
    why: 'An RMSE of 17 means nothing without knowing how spread out the target is. R² normalises the error by the target’s variance, giving an intuitive "percentage of variation explained" score.',
    how: [
      'Compute the residual sum of squares $SS_{res}$ = Σ(actual − predicted)².',
      'Compute the total sum of squares $SS_{tot}$ = Σ(actual − mean of actual)² — the error of the mean baseline.',
      'R² = 1 − SS_res / SS_tot.',
      'Interpret: 0.8 means the model removes 80% of the squared error of the mean baseline.',
      'On test data R² can be negative; that is a red flag, not a bug.',
    ],
    whenToUse: ['You want a scale-free summary of fit', 'Explaining to stakeholders how much variation is captured', 'Comparing models on the same dataset', 'Linear-model diagnostics'],
    whenToAvoid: ['As the only metric — always pair with an error in units', 'Comparing across datasets whose target variance differs', 'Time series with trend, where even naive models get high R²', 'Very small test sets where it is unstable'],
    pros: ['Unit-free and intuitive', 'Built-in comparison to the mean baseline', 'Default `score` for sklearn regressors'],
    cons: ['Can look high while errors are still too large for business', 'Depends on target variance of the evaluation set', 'Always increases with more features on training data (see adjusted R²)', 'Can be negative, which confuses people expecting 0–1'],
    math: {
      formulas: [{ label: 'Coefficient of determination', tex: String.raw`R^2=1-\frac{SS_{res}}{SS_{tot}}=1-\frac{\sum_{i}(y_i-\hat y_i)^2}{\sum_{i}(y_i-\bar y)^2}` }],
      symbols: [['SS_{res}', 'residual sum of squares (model’s squared error)'], ['SS_{tot}', 'total sum of squares (squared error of predicting the mean)'], [String.raw`\bar y`, 'mean of the actual values'], [String.raw`\hat y_i`, 'prediction for row i']],
      notes: 'R² = 1 − MSE / Var(y). It is not "the square of something" on test data, which is why it can go below 0.',
    },
    metric: { range: '−∞ to 1', better: 'higher', misleading: 'High R² can coexist with unacceptable absolute errors, rises automatically with extra features on training data, and is inflated on trending time series.' },
    example: 'Sales example: actual mean = 200, so SS_tot = 100² + 50² + 0² + 50² + 100² = 25,000. SS_res = 1,600 (from MSE). R² = 1 − 1,600/25,000 = 0.936. A model that always predicts 300 would have SS_res = 75,000 and R² = 1 − 3 = −2.',
    code: String.raw`import numpy as np
from sklearn.metrics import r2_score

y_true = np.array([100, 150, 200, 250, 300])
y_pred = np.array([110, 140, 210, 230, 330])

ss_res = np.sum((y_true - y_pred) ** 2)
ss_tot = np.sum((y_true - y_true.mean()) ** 2)
print("Manual R2 :", round(1 - ss_res / ss_tot, 4))
print("sklearn R2:", round(r2_score(y_true, y_pred), 4))
print("Always predict 300 ->", r2_score(y_true, np.full(5, 300)))`,
    output: 'Manual R2 : 0.936\nsklearn R2: 0.936\nAlways predict 300 -> -2.0 (worse than predicting the mean).',
    pitfalls: ['Assuming R² is between 0 and 1 on test data.', 'Calling R² = 0.9 "90% accurate".', 'Comparing training R² of models with different numbers of features.'],
    related: ['adjusted-r2', 'explained-variance', 'rmse', 'mse', 'variance-std', 'correlation'],
    next: ['adjusted-r2', 'residual-analysis'],
    nextText: 'If you are comparing models with different numbers of features on training data, use adjusted R²; then inspect residuals.',
  },

  'adjusted-r2': {
    summary: 'R² corrected for the number of features, so adding useless predictors no longer inflates the score.',
    simple: 'Plain R² on training data never goes down when you add another feature, even a random column. Adjusted R² adds a penalty that depends on how many features (p) you used relative to how many rows (n) you have. A new feature only raises adjusted R² if it improves the fit more than chance would.',
    why: 'In classical regression modelling you often compare models with different feature sets on the same training data. Without a penalty you would always prefer the biggest model. Adjusted R² gives a fairer comparison.',
    how: [
      'Compute ordinary R² for the model.',
      'Count n (rows) and p (features, not counting the intercept).',
      'Apply adjusted R² = 1 − (1 − R²)(n − 1)/(n − p − 1).',
      'Compare models: higher adjusted R² is better; a drop after adding a feature means it was not worth it.',
      'Requires n > p + 1, otherwise the formula breaks down.',
    ],
    whenToUse: ['Comparing linear models with different numbers of predictors', 'Feature selection for interpretable regression', 'Reporting in-sample fit in statistics-style analyses'],
    whenToAvoid: ['You have a proper validation set or CV — out-of-sample R²/RMSE is a better judge', 'Non-linear models where "number of parameters" is unclear (trees, boosting)', 'p close to n'],
    pros: ['Penalises useless features', 'Easy to compute from R²', 'Standard in statsmodels summaries'],
    cons: ['Only a rough complexity correction', 'Not meaningful for flexible ML models', 'Can be negative'],
    math: {
      formulas: [{ label: 'Adjusted R²', tex: String.raw`R^2_{adj}=1-(1-R^2)\,\frac{n-1}{n-p-1}` }],
      symbols: [['R^2', 'ordinary coefficient of determination'], ['n', 'number of rows'], ['p', 'number of predictors (excluding the intercept)']],
      notes: 'Adjusted R² ≤ R² always; the gap grows as p approaches n.',
    },
    metric: { range: '−∞ to 1', better: 'higher', misleading: 'Still an in-sample measure; for flexible models it does not account for their true complexity and can favour an overfit model.' },
    example: 'A housing model on n = 100 flats in Hyderabad with p = 10 features has R² = 0.80. Adjusted R² = 1 − 0.20 × 99/89 = 1 − 0.2225 = 0.7775. Adding 10 random columns nudges R² to 0.81 but adjusted R² falls to 1 − 0.19 × 99/79 ≈ 0.762, revealing that the extra features did not help.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def adjusted_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

X, y = make_regression(n_samples=100, n_features=5, noise=30, random_state=42)
rng = np.random.default_rng(42)
X_noise = np.hstack([X, rng.normal(size=(100, 20))])   # add 20 useless columns

for name, data in [("5 real features", X), ("+20 noise features", X_noise)]:
    r2 = r2_score(y, LinearRegression().fit(data, y).predict(data))
    print(f"{name:20s} R2={r2:.4f}  adjusted R2={adjusted_r2(r2, len(y), data.shape[1]):.4f}")`,
    output: '5 real features      R2=0.9606  adjusted R2=0.9585\n+20 noise features   R2=0.9656  adjusted R2=0.9540 — R² rises with the noise columns but adjusted R² falls.',
    pitfalls: ['Using adjusted R² instead of a test set for model selection in ML.', 'Counting one-hot columns as one feature — p is the number of fitted coefficients.'],
    related: ['r2', 'multicollinearity', 'forward-selection', 'backward-elimination', 'overfitting'],
    next: ['residual-analysis', 'cv-scores'],
    nextText: 'Confirm the chosen feature set with out-of-sample CV scores and check the residuals.',
  },

  mape: {
    summary: 'Mean Absolute Percentage Error: average absolute error as a percentage of the actual value; intuitive but undefined when an actual is 0.',
    simple: 'MAPE expresses each error as a percentage of the true value and averages them: "our forecasts are off by 8% on average". Business people love it because percentages are comparable across products of different size. But if any actual value is 0, the percentage is a division by zero, and values close to 0 produce enormous percentages.',
    why: 'Absolute errors are not comparable between a product selling 10 units and one selling 10,000. A percentage puts them on the same footing and is easy to communicate in demand planning and finance.',
    how: [
      'For each row compute |actual − predicted| / |actual|.',
      'Average over all rows and multiply by 100 to get a percentage.',
      'Check that no actual value is 0 (or tiny) before trusting the result.',
      'Lower is better; MAPE of 10% means predictions are off by 10% of the actual on average.',
      'Note sklearn’s `mean_absolute_percentage_error` returns a fraction (0.08), not 8.',
    ],
    whenToUse: ['Stakeholders think in percentages', 'Target is strictly positive and not near zero', 'Comparing accuracy across items of different scale', 'Demand forecasting reports'],
    whenToAvoid: ['Target contains zeros or very small values (intermittent demand)', 'Under- and over-forecasts must be treated symmetrically', 'Targets that can be negative (profit, temperature in °C)'],
    pros: ['Scale-free and intuitive', 'Comparable across products/stores', 'Widely used in forecasting'],
    cons: ['Undefined at y = 0, explodes near 0', 'Asymmetric: over-forecasts can exceed 100%, under-forecasts cannot', 'Optimising it biases predictions downwards'],
    math: {
      formulas: [{ label: 'Mean Absolute Percentage Error', tex: String.raw`\mathrm{MAPE}=\frac{100\%}{n}\sum_{i=1}^{n}\left\lvert\frac{y_i-\hat y_i}{y_i}\right\rvert` }],
      symbols: [['n', 'number of rows'], ['y_i', 'actual value (must be non-zero)'], [String.raw`\hat y_i`, 'predicted value']],
      notes: 'An under-forecast can at most be 100% wrong (predicting 0), but an over-forecast has no upper limit, so MAPE rewards under-forecasting.',
    },
    metric: { range: '0% to ∞ (undefined if any actual is 0)', better: 'lower', misleading: 'Explodes or is undefined for actual values at or near 0, and is biased in favour of models that under-predict.' },
    example: 'Sales data: percentage errors are 10/100 = 10%, 10/150 = 6.67%, 10/200 = 5%, 20/250 = 8%, 30/300 = 10%. Average = 39.67/5 = 7.93%. If a sixth day had actual sales of ₹1 thousand and prediction 11, that day alone adds a 1,000% error and MAPE jumps to about 173%.',
    code: String.raw`import numpy as np
from sklearn.metrics import mean_absolute_percentage_error

y_true = np.array([100, 150, 200, 250, 300])
y_pred = np.array([110, 140, 210, 230, 330])

manual = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
print(f"Manual MAPE : {manual:.2f}%")
print(f"sklearn MAPE: {mean_absolute_percentage_error(y_true, y_pred) * 100:.2f}%")

y_true2 = np.append(y_true, 1)       # a day with almost no sales
y_pred2 = np.append(y_pred, 11)
print(f"With a near-zero day: {mean_absolute_percentage_error(y_true2, y_pred2) * 100:.1f}%")`,
    output: 'Manual MAPE : 7.93%\nsklearn MAPE: 7.93%\nWith a near-zero day: 173.3% — one tiny actual value wrecks the metric.',
    pitfalls: ['Forgetting sklearn returns a fraction, not a percentage.', 'Using MAPE on intermittent demand with many zero days.', 'Silently dropping zero rows to make MAPE computable, which hides errors.'],
    related: ['smape', 'mae', 'rmsle', 'time-series-forecasting', 'business-metric-alignment'],
    next: ['smape', 'business-metric-alignment'],
    nextText: 'If zeros or asymmetry are a problem, look at SMAPE or WAPE-style metrics, and confirm the metric matches the business goal.',
  },

  smape: {
    summary: 'Symmetric MAPE: percentage error relative to the average of actual and predicted magnitudes; bounded but with several competing definitions.',
    simple: 'SMAPE fixes part of MAPE’s problem by dividing the error by the average size of the actual and predicted values instead of the actual alone. This makes over- and under-forecasts more balanced and keeps the metric bounded (0–200% in the common version). It is popular in forecasting competitions.',
    why: 'MAPE is unbounded and rewards under-forecasting. Putting both actual and predicted in the denominator limits the damage of small actuals and reduces the bias.',
    how: [
      'For each row compute 2·|actual − predicted| / (|actual| + |predicted|).',
      'Average over rows and multiply by 100.',
      'Decide how to handle rows where both actual and predicted are 0 (usually define the term as 0).',
      'State which variant you use: the ×2 version ranges 0–200%; a version without the 2 ranges 0–100%.',
      'Lower is better.',
    ],
    whenToUse: ['Forecasting where MAPE is too unstable', 'Comparing to published benchmarks that use SMAPE (e.g. M3/M4 competitions)', 'Positive targets of varying scale'],
    whenToAvoid: ['When the exact definition cannot be agreed with stakeholders', 'Data with many zeros (terms jump to the 200% maximum)', 'When a simple absolute error is clearer'],
    pros: ['Bounded (0–200%)', 'More symmetric than MAPE', 'Scale-free'],
    cons: ['Several incompatible definitions in use', 'Still not truly symmetric: the same absolute error is penalised differently for over vs under forecasts', 'Not in scikit-learn — you must implement it'],
    math: {
      formulas: [
        { label: 'SMAPE (0–200% variant)', tex: String.raw`\mathrm{SMAPE}=\frac{100\%}{n}\sum_{i=1}^{n}\frac{2\,\lvert y_i-\hat y_i\rvert}{\lvert y_i\rvert+\lvert\hat y_i\rvert}` },
        { label: 'SMAPE (0–100% variant)', tex: String.raw`\mathrm{SMAPE}_{100}=\frac{100\%}{n}\sum_{i=1}^{n}\frac{\lvert y_i-\hat y_i\rvert}{\lvert y_i\rvert+\lvert\hat y_i\rvert}` },
      ],
      symbols: [['n', 'number of rows'], ['y_i', 'actual value'], [String.raw`\hat y_i`, 'predicted value']],
      notes: 'Terms where both y and ŷ are 0 are usually defined as 0. Always name the variant you report.',
    },
    metric: { range: '0% to 200% (or 0–100% for the halved variant)', better: 'lower', misleading: 'Different papers/tools use different formulas, and it is not truly symmetric: for a fixed actual, over-forecasts are penalised less than equal-sized under-forecasts.' },
    example: 'Sales data: terms are 20/210 = 9.52%, 20/290 = 6.90%, 20/410 = 4.88%, 40/480 = 8.33%, 60/630 = 9.52%. Average = 7.83% (0–200% variant). For the problematic near-zero day (actual 1, predicted 11) the term is 20/12 = 166.7% — large, but capped, unlike MAPE’s 1,000%.',
    code: String.raw`import numpy as np

def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    terms = np.where(denom == 0, 0.0, 2 * np.abs(y_true - y_pred) / np.where(denom == 0, 1, denom))
    return 100 * terms.mean()

y_true = [100, 150, 200, 250, 300]
y_pred = [110, 140, 210, 230, 330]
print(f"SMAPE: {smape(y_true, y_pred):.2f}%")
print(f"With near-zero day: {smape(y_true + [1], y_pred + [11]):.2f}%")`,
    output: 'SMAPE: 7.83%\nWith near-zero day: 34.30% — affected, but far less than MAPE’s 173%.',
    pitfalls: ['Comparing your SMAPE to a benchmark that uses the other variant.', 'Not handling the 0/0 case, producing NaN.'],
    related: ['mape', 'mae', 'time-series-forecasting', 'rmsle'],
    next: ['business-metric-alignment'],
    nextText: 'Agree the exact percentage metric with stakeholders so everybody reads the same number.',
  },

  'median-absolute-error': {
    summary: 'The median of absolute errors: a "typical" error that completely ignores how bad the worst half of predictions are.',
    simple: 'Instead of averaging absolute errors like MAE, you take their median — the middle value. Half of the predictions are closer than this number and half are further. Even if a few predictions are wildly wrong, the median barely moves, so it shows what a typical customer experiences.',
    why: 'When labels are noisy or contain outliers you do not trust, mean-based metrics are dragged around by a few rows. The median gives a very robust picture of typical performance.',
    how: [
      'Compute absolute errors |actual − predicted| for each row.',
      'Sort them and take the middle value (median).',
      'Interpret in target units: "half of our predictions are within X".',
      'Always report alongside MAE/RMSE, since the median hides the tail.',
    ],
    whenToUse: ['Noisy labels or known outliers', 'Communicating the typical experience', 'Comparing robustness of models'],
    whenToAvoid: ['Large errors matter (it ignores them entirely)', 'As the sole selection metric', 'Small evaluation sets where the median is jumpy'],
    pros: ['Extremely robust to outliers', 'Same units as target', 'Easy to explain'],
    cons: ['Ignores the tail — a model can fail badly on 49% of rows and still look good', 'Not differentiable, not usable as a training loss', 'Less statistically efficient than MAE'],
    math: {
      formulas: [{ label: 'Median Absolute Error', tex: String.raw`\mathrm{MedAE}=\operatorname{median}\left(\lvert y_1-\hat y_1\rvert,\ldots,\lvert y_n-\hat y_n\rvert\right)` }],
      symbols: [['y_i', 'actual value'], [String.raw`\hat y_i`, 'predicted value'], [String.raw`\operatorname{median}`, 'middle value of the sorted list']],
    },
    metric: { range: '0 to ∞ (in target units)', better: 'lower', misleading: 'It completely ignores how large the worst errors are, so a model with catastrophic failures on a minority of rows can score very well.' },
    example: 'Sales example absolute errors sorted: 10, 10, 10, 20, 30 → median = 10 (₹10,000), versus MAE = 16. If the worst error grew from 30 to 300, the median would still be 10 while MAE would be 70.',
    code: String.raw`import numpy as np
from sklearn.metrics import median_absolute_error, mean_absolute_error

y_true = np.array([100, 150, 200, 250, 300])
y_pred = np.array([110, 140, 210, 230, 330])
print("MedAE:", median_absolute_error(y_true, y_pred), " MAE:", mean_absolute_error(y_true, y_pred))

y_bad = np.array([110, 140, 210, 230, 600])   # one catastrophic miss
print("MedAE:", median_absolute_error(y_true, y_bad), " MAE:", mean_absolute_error(y_true, y_bad))`,
    output: 'MedAE: 10.0  MAE: 16.0\nMedAE: 10.0  MAE: 70.0 — the median ignores the catastrophic error.',
    pitfalls: ['Selecting a model purely on MedAE and missing its worst-case failures.', 'Confusing median absolute error with MAD (median absolute deviation of the data itself).'],
    related: ['mae', 'rmse', 'robust-methods', 'error-analysis'],
    next: ['error-analysis'],
    nextText: 'Look at the rows in the tail that MedAE ignores during error analysis.',
  },

  'explained-variance': {
    summary: 'Explained variance score: 1 − Var(residuals)/Var(y); like R² but blind to a constant bias in the predictions.',
    simple: 'Explained variance measures how much of the target’s spread is captured by the model, using the variance of the errors. The difference from R² is subtle: it subtracts the mean error first, so a model that is always ₹5,000 too high can still get a perfect score. When it differs from R², your model has a systematic bias.',
    why: 'Separating "does the model follow the ups and downs?" from "is it shifted?" can help diagnose problems: a high explained variance but lower R² means you could fix the model by simply correcting its offset.',
    how: [
      String.raw`Compute residuals $r_i = y_i - \hat y_i$.`,
      'Compute the variance of the residuals (this removes their mean).',
      'Divide by the variance of y and subtract from 1.',
      'Compare with R²: explained variance ≥ R², with equality only when the mean residual is 0.',
    ],
    whenToUse: ['Diagnosing whether errors come from bias (offset) or from noise', 'Alongside R² in model reports'],
    whenToAvoid: ['As the main selection metric — it ignores bias that matters to users', 'When stakeholders need errors in units'],
    pros: ['Separates bias from variance of errors', 'Unit-free', 'Available in sklearn'],
    cons: ['Rewards biased models', 'Easily confused with R²', 'Rarely meaningful on its own'],
    math: {
      formulas: [{ label: 'Explained variance', tex: String.raw`\mathrm{EV}=1-\frac{\operatorname{Var}(y-\hat y)}{\operatorname{Var}(y)}` }, { label: 'Relation to R²', tex: String.raw`R^2=\mathrm{EV}-\frac{\bar r^{\,2}}{\operatorname{Var}(y)}` }],
      symbols: [[String.raw`\operatorname{Var}`, 'population variance'], [String.raw`y-\hat y`, 'vector of residuals'], [String.raw`\bar r`, 'mean residual (systematic bias)']],
    },
    metric: { range: '−∞ to 1', better: 'higher', misleading: 'A model that is systematically too high or too low by a constant amount can still score close to 1.' },
    example: 'Sales example residuals (actual − predicted) are −10, 10, −10, 20, −30 with mean −4, so the model over-predicts by ₹4,000 on average. Var(residuals) = 304, Var(y) = 5,000, EV = 1 − 304/5,000 = 0.9392 versus R² = 0.936. The difference 16/5,000 = 0.0032 is exactly the squared bias divided by Var(y).',
    code: String.raw`import numpy as np
from sklearn.metrics import explained_variance_score, r2_score

y_true = np.array([100, 150, 200, 250, 300])
y_pred = np.array([110, 140, 210, 230, 330])
print("Explained variance:", round(explained_variance_score(y_true, y_pred), 4))
print("R2               :", round(r2_score(y_true, y_pred), 4))

shifted = y_true + 50   # perfect shape, constant bias of +50
print("Shifted -> EV:", explained_variance_score(y_true, shifted), " R2:", r2_score(y_true, shifted))`,
    output: 'Explained variance: 0.9392\nR2               : 0.936\nShifted -> EV: 1.0  R2: 0.5 — EV ignores the constant +50 bias.',
    pitfalls: ['Reporting explained variance as if it were R².', 'Missing a calibration/bias problem because EV looks perfect.'],
    related: ['r2', 'residual-analysis', 'variance-std', 'mse'],
    next: ['residual-analysis'],
    nextText: 'Check the mean residual in residual analysis to see the bias explicitly.',
  },

  msle: {
    summary: 'Mean Squared Logarithmic Error: MSE computed on log(1 + y), measuring relative error; requires non-negative targets.',
    simple: 'MSLE first transforms actual and predicted values with log(1 + value), then computes the usual MSE. On the log scale, predicting 110 for 100 is about as bad as predicting 1,100 for 1,000 — both are 10% off. So MSLE cares about ratios rather than absolute gaps, which suits targets like prices or counts that span several orders of magnitude.',
    why: 'With wide-ranging targets, plain MSE is dominated by the largest values. Logging the target makes small and large items count fairly and also penalises under-prediction a bit more than over-prediction.',
    how: [
      'Check all actual and predicted values are ≥ 0 (log(1 + y) needs y > −1, and negative predictions make no sense here).',
      'Transform: a = log(1 + y), b = log(1 + ŷ).',
      'Compute the mean of (a − b)².',
      'Take the square root to get RMSLE if you want a more readable number.',
    ],
    whenToUse: ['Non-negative targets spanning orders of magnitude', 'Relative (percentage-like) error matters', 'Under-prediction should be slightly more costly'],
    whenToAvoid: ['Targets that can be negative', 'Absolute rupee errors matter more than ratios', 'Stakeholder reporting (log units are unintuitive)'],
    pros: ['Handles wide ranges and zeros (via the +1)', 'Measures relative error', 'Smooth and differentiable'],
    cons: ['Undefined for values ≤ −1; sklearn raises an error for negatives', 'Hard to interpret', 'The +1 makes behaviour near 0 different from a true ratio'],
    math: {
      formulas: [{ label: 'Mean Squared Log Error', tex: String.raw`\mathrm{MSLE}=\frac{1}{n}\sum_{i=1}^{n}\left(\ln(1+y_i)-\ln(1+\hat y_i)\right)^2` }],
      symbols: [['n', 'number of rows'], ['y_i', 'actual value (≥ 0)'], [String.raw`\hat y_i`, 'predicted value (≥ 0)'], [String.raw`\ln`, 'natural logarithm']],
      notes: String.raw`Since $\ln(1+y)-\ln(1+\hat y)=\ln\frac{1+y}{1+\hat y}$, MSLE measures squared log-ratios.`,
    },
    metric: { range: '0 to ∞', better: 'lower', misleading: 'It hides large absolute errors on big-ticket items (a ₹10 lakh miss on a ₹1 crore house looks small) and is undefined for negative values.' },
    example: 'Two predictions: actual 100 vs predicted 110, and actual 1,000 vs 1,100. Log errors: ln(101/111) = −0.0944 and ln(1001/1101) = −0.0952, squared 0.00891 and 0.00907; MSLE ≈ 0.0090. Plain MSE would be (100 + 10,000)/2 = 5,050, dominated by the big item.',
    code: String.raw`import numpy as np
from sklearn.metrics import mean_squared_log_error, mean_squared_error

y_true = np.array([100, 1000])
y_pred = np.array([110, 1100])
manual = np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)
print("Manual MSLE :", round(manual, 5))
print("sklearn MSLE:", round(mean_squared_log_error(y_true, y_pred), 5))
print("Plain MSE   :", mean_squared_error(y_true, y_pred))`,
    output: 'Manual MSLE : 0.00899\nsklearn MSLE: 0.00899\nPlain MSE   : 5050.0',
    pitfalls: ['Feeding negative predictions from a linear model — clip at 0 or model log(1 + y) directly.', 'Comparing MSLE values to MSE values.'],
    related: ['rmsle', 'mse', 'log-transform', 'mape'],
    next: ['rmsle'],
    nextText: 'Report RMSLE, the square root, which is closer to an "average log-ratio error".',
  },

  rmsle: {
    summary: 'Root Mean Squared Log Error: √MSLE — a relative-error metric for non-negative targets spanning orders of magnitude, penalising under-prediction more.',
    simple: 'RMSLE is the square root of MSLE. Small values roughly read as a typical percentage error: RMSLE ≈ 0.1 means predictions are typically about 10% off. Because it works on log(1 + y), it treats a 10% miss on a cheap item and a 10% miss on an expensive item similarly, and it punishes predicting too low a little more than predicting too high.',
    why: 'Prices, sales and counts often range from a few to millions. RMSE on such targets only cares about the biggest items. RMSLE gives every item a fair say and suits businesses where running short (under-forecasting stock) hurts more than a small surplus.',
    how: [
      'Ensure actuals and predictions are non-negative (clip predictions at 0).',
      'Compute d_i = ln(1 + y_i) − ln(1 + ŷ_i).',
      'Average the squared differences and take the square root.',
      'Interpret: for small values, RMSLE ≈ typical relative error (0.05 ≈ 5%).',
      'Tip: training a model on log1p(y) with MSE loss directly optimises RMSLE; invert with expm1.',
    ],
    whenToUse: ['Non-negative targets with a long right tail (prices, sales, counts)', 'Relative error matters more than absolute', 'Under-prediction is costlier than over-prediction', 'Kaggle-style demand and price competitions'],
    whenToAvoid: ['Negative targets', 'Absolute monetary error is what matters', 'Audiences who need errors in plain units'],
    pros: ['Scale-robust relative error', 'Handles zeros thanks to +1', 'Asymmetric in a commonly useful direction', 'Optimised by training on log1p(y)'],
    cons: ['Requires non-negative values', 'Less intuitive than MAE/RMSE', 'Can under-weight big-ticket errors that cost real money'],
    math: {
      formulas: [{ label: 'Root Mean Squared Log Error', tex: String.raw`\mathrm{RMSLE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\ln(1+y_i)-\ln(1+\hat y_i)\right)^2}` }],
      symbols: [['n', 'number of rows'], ['y_i', 'actual value, must be ≥ 0'], [String.raw`\hat y_i`, 'predicted value, must be ≥ 0']],
      notes: 'For an actual of 100, predicting 50 gives a log error of 0.69 while predicting 150 gives 0.40 — under-prediction costs more.',
    },
    metric: { range: '0 to ∞', better: 'lower', misleading: 'Undefined for negative values; can make a model look good while it misses expensive items by large absolute amounts.' },
    example: 'A Mumbai used-car marketplace predicts prices from ₹50,000 to ₹50 lakh. For three cars, actual [2, 10, 40] and predicted [2.4, 9, 30] (₹ lakh): log errors are ln(3/3.4) = −0.125, ln(11/10) = 0.095, ln(41/31) = 0.280; squares 0.0157, 0.0091, 0.0782; mean 0.0343; RMSLE = 0.185 — roughly an 18% typical relative error.',
    code: String.raw`import numpy as np
from sklearn.metrics import root_mean_squared_log_error

y_true = np.array([2, 10, 40])        # Rs lakh
y_pred = np.array([2.4, 9, 30])
manual = np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
print("Manual RMSLE :", round(manual, 3))
print("sklearn RMSLE:", round(root_mean_squared_log_error(y_true, y_pred), 3))

print("Under by 50%:", round(root_mean_squared_log_error([100], [50]), 3),
      " Over by 50%:", round(root_mean_squared_log_error([100], [150]), 3))`,
    output: 'Manual RMSLE : 0.185\nsklearn RMSLE: 0.185\nUnder by 50%: 0.683  Over by 50%: 0.402 — under-prediction is penalised more.',
    pitfalls: ['Negative predictions from linear models cause errors — clip with `np.clip(pred, 0, None)`.', 'Training on raw y with MSE and then judging on RMSLE: the model optimises the wrong thing.', 'Reporting RMSLE without also giving an error in rupees.'],
    related: ['msle', 'log-transform', 'rmse', 'mape', 'business-metric-alignment'],
    next: ['residual-analysis', 's9-general'],
    nextText: 'Plot residuals on the log scale to see which price bands the model struggles with.',
  },
};
