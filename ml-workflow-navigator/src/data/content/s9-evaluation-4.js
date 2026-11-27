// Stage 9 — Model Evaluation: evaluation practice (CV scores, generalization, error analysis,
// residuals, model comparison, significance, business alignment, fairness, robustness).
export default {
  's9-general': {
    summary: 'Good evaluation habits beyond a single score: CV mean ± spread, test-set generalization, error and residual analysis, fair comparisons, significance, business value, fairness and robustness.',
    simple: 'A metric is only as trustworthy as the way you measured it. Evaluation practice is the checklist that turns a number into evidence: measure on unseen data, report how much it varies, look at the actual mistakes, compare against baselines on the same folds, check that differences are not luck, translate scores into money, and make sure the model is fair and robust before anyone relies on it.',
    why: 'Most real-world model failures come not from the wrong algorithm but from sloppy evaluation — leaked test data, one lucky split, a hidden failing segment or a metric that does not match the business.',
    related: ['cross-validation', 'baseline-model', 'learning-curves', 'data-leakage'],
    next: ['cv-scores', 'error-analysis'],
  },

  'cv-scores': {
    summary: 'Report cross-validated scores as mean ± standard deviation across folds, on the same folds for every model, to get a stable estimate of performance.',
    simple: 'Cross-validation trains and scores the model k times on different train/validation splits. Instead of one possibly lucky number you get k scores. Their mean is your best estimate of performance, and their standard deviation tells you how much it wobbles with the data. If two models differ by less than that wobble, you cannot really tell them apart.',
    why: 'A single train/validation split can be lucky or unlucky by several points, especially on small datasets. CV scores use all the data for validation once and expose the uncertainty, which is essential for honest model selection and tuning.',
    how: [
      'Fix a CV splitter that matches the data (StratifiedKFold for classification, GroupKFold for grouped rows, TimeSeriesSplit for time).',
      'Wrap preprocessing and model in a Pipeline so each fold fits preprocessing on its own training part only.',
      'Run `cross_validate` with your primary and supporting scorers and `return_train_score=True`.',
      'Report mean ± std for each metric, plus train vs validation means to see overfitting.',
      'Use exactly the same splitter (same `random_state`) for every model you compare.',
      'Never treat the best CV score after heavy tuning as an unbiased estimate — confirm on the test set or with nested CV.',
    ],
    whenToUse: ['Model selection and hyperparameter tuning', 'Small and medium datasets where one split is noisy', 'Comparing feature sets or preprocessing choices', 'Reporting uncertainty alongside a score'],
    whenToAvoid: ['Very large datasets where one big hold-out is already stable and CV is too slow', 'Time series with random K-Fold (use TimeSeriesSplit instead)', 'As the final reported number after tuning on the same folds (optimistic)'],
    pros: ['More stable than one split', 'Gives a spread, not just a point', 'Uses every row for validation once', 'Reveals overfitting via train vs validation scores'],
    cons: ['k times the training cost', 'Fold scores are correlated, so the std understates true uncertainty', 'Easy to leak if preprocessing is done outside the pipeline'],
    math: {
      formulas: [
        { label: 'CV estimate', tex: String.raw`\bar s=\frac{1}{k}\sum_{j=1}^{k}s_j,\qquad \mathrm{sd}=\sqrt{\frac{1}{k-1}\sum_{j=1}^{k}(s_j-\bar s)^2}` },
      ],
      symbols: [['k', 'number of folds'], ['s_j', 'score on fold j'], [String.raw`\bar s`, 'mean CV score'], ['sd', 'standard deviation across folds']],
      notes: 'Because training sets overlap between folds, the scores are not independent; treat sd as a rough indication, not a precise standard error.',
    },
    example: 'A Delhi insurer compares churn models with 5-fold stratified CV. Logistic regression scores PR-AUC 0.61 ± 0.03, gradient boosting 0.63 ± 0.04. The 0.02 gap is smaller than the fold spread, so they keep the simpler, more explainable logistic model unless a significance test says otherwise.',
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

res = cross_validate(model, X, y, cv=cv, return_train_score=True,
                     scoring=["roc_auc", "f1", "balanced_accuracy"])
for m in ["roc_auc", "f1", "balanced_accuracy"]:
    te, tr = res[f"test_{m}"], res[f"train_{m}"]
    print(f"{m:18s} val {te.mean():.3f} ± {te.std(ddof=1):.3f}   train {tr.mean():.3f}")`,
    output: 'roc_auc            val 0.995 ± 0.006   train 0.998\nf1                 val 0.979 ± 0.014   train 0.991\nbalanced_accuracy  val 0.968 ± 0.026   train 0.986 — small train/validation gaps, so little overfitting.',
    pitfalls: ['Scaling or selecting features on the full data before CV (leakage).', 'Using a different random split for each model, so differences reflect splits, not models.', 'Quoting the best tuned CV score as the expected production performance.'],
    related: ['cross-validation', 'stratified-kfold', 'nested-cv', 'sklearn-pipeline', 'model-comparison', 'statistical-significance'],
    next: ['generalization', 'model-comparison'],
    nextText: 'Confirm the CV estimate on the untouched test set to measure generalization.',
  },

  generalization: {
    summary: 'How well performance on training/validation data carries over to truly new data; measured by the gap between train, CV and test scores.',
    simple: 'Generalization is the whole point of machine learning: we want a model that works on tomorrow’s customers, not just the ones it studied. You check it by comparing scores on training data, on validation folds, and finally on a test set nobody touched during development. A big drop from train to test means overfitting; similar but low scores everywhere means underfitting.',
    why: 'Training scores are always optimistic because the model has seen those rows. Without a clean measurement of generalization you cannot tell whether a model has learned real patterns or memorised noise, and you risk deploying something that collapses in production.',
    how: [
      'Keep a test set aside from the start (and never tune on it).',
      'Compute the training score and the CV score; the difference is the generalization gap.',
      'After all choices are final, score once on the test set; it should be close to the CV score.',
      'If test ≪ CV, suspect leakage, a distribution difference between splits, or overfitting to the validation folds by heavy tuning.',
      'Use learning curves to see whether more data would close the gap.',
      'For time-dependent data, test on a later period to measure generalization to the future.',
    ],
    whenToUse: ['Before reporting any final performance number', 'Diagnosing overfitting vs underfitting', 'Deciding whether to collect more data or simplify the model'],
    whenToAvoid: ['Reusing the test set repeatedly for decisions — it then stops measuring generalization', 'Judging generalization from training scores alone'],
    pros: ['Directly answers "will it work on new data?"', 'Exposes leakage and overfitting', 'Simple to compute'],
    cons: ['A single test set can still be noisy', 'Cannot detect future drift (that needs monitoring)', 'Test data used once is "spent"'],
    math: {
      formulas: [{ label: 'Generalization gap', tex: String.raw`\text{gap}=\mathrm{score}_{\text{train}}-\mathrm{score}_{\text{test}}` }],
      symbols: [[String.raw`\mathrm{score}_{\text{train}}`, 'metric on training data'], [String.raw`\mathrm{score}_{\text{test}}`, 'metric on unseen test data (for error metrics, swap the order so the gap is positive)']],
    },
    example: 'A Hyderabad real-estate price model has training RMSE ₹3.1 lakh, CV RMSE ₹6.8 lakh and test RMSE ₹7.0 lakh. CV and test agree, so the estimate is trustworthy, but the large train–test gap shows overfitting: the team increases regularisation and reaches CV ₹6.1 lakh with a smaller gap.',
    code: String.raw`from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
cv = KFold(5, shuffle=True, random_state=42)

for depth in [None, 3]:
    m = DecisionTreeRegressor(max_depth=depth, random_state=42)
    cv_rmse = -cross_val_score(m, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error").mean()
    m.fit(X_tr, y_tr)
    tr = root_mean_squared_error(y_tr, m.predict(X_tr))
    te = root_mean_squared_error(y_te, m.predict(X_te))
    print(f"max_depth={str(depth):4s} train RMSE={tr:5.1f}  CV RMSE={cv_rmse:5.1f}  test RMSE={te:5.1f}")`,
    output: 'max_depth=None train RMSE=  0.0  CV RMSE= 80.4  test RMSE= 70.5\nmax_depth=3    train RMSE= 54.2  CV RMSE= 65.1  test RMSE= 59.6 — the unlimited tree memorises training data (huge gap); the shallow tree generalizes better.',
    pitfalls: ['Peeking at the test set during feature engineering or tuning.', 'Random splits on time-ordered or grouped data, which overstate generalization.', 'Assuming a good test score guarantees future performance under drift.'],
    related: ['overfitting', 'underfitting', 'learning-curves', 'train-val-test-split', 'bias-variance-tradeoff', 'data-leakage'],
    next: ['error-analysis', 'robustness-evaluation'],
    nextText: 'Once the overall number is trustworthy, find out where the model fails with error analysis.',
  },

  'error-analysis': {
    summary: 'Systematically inspecting the model’s mistakes — by segment, feature range and example — to find fixable patterns.',
    simple: 'An overall score tells you how often the model is wrong, not why. Error analysis means looking at the actual wrong predictions: which customer segments, cities, product types or value ranges have the worst metrics, and what the misclassified examples have in common. Often you find a data problem (bad labels, a missing feature) that is easier to fix than changing the algorithm.',
    why: 'Improvement effort is limited. Error analysis tells you where it pays off — e.g. "40% of missed fraud comes from new accounts in the first week" — and exposes segments where the model is unacceptable even if the average looks fine.',
    how: [
      'Collect predictions on validation/test data alongside features and metadata in a DataFrame.',
      'Compute the metric per segment (`groupby`) — city, device, customer tenure, value band.',
      'Sort segments by error rate × size to find the biggest contributors.',
      'Read 20–50 individual errors from the worst segments; tag likely causes (label noise, missing info, rare case).',
      'Check the confusion matrix for which classes are confused, and residual plots for regression.',
      'Turn findings into actions: new features, more labels for weak segments, relabelling, or business rules.',
    ],
    whenToUse: ['After every serious evaluation', 'When the overall metric plateaus', 'Before deployment to find unacceptable segments', 'When stakeholders ask "where does it fail?"'],
    whenToAvoid: ['Tuning decisions made on the test set — do error analysis on validation data where possible', 'Over-reacting to tiny segments with a handful of rows'],
    pros: ['Finds concrete, fixable problems', 'Often reveals data and label issues', 'Builds stakeholder trust', 'Cheap — just pandas'],
    cons: ['Manual and time-consuming', 'Risk of overfitting to the evaluation set if repeated too much', 'Small segments give noisy metrics'],
    example: 'A Bengaluru lending app finds overall recall for defaulters of 0.78, but `groupby("employment_type")` shows self-employed applicants at 0.52 recall. Reading 40 missed cases reveals their income field is often blank. Adding a "bank-statement average balance" feature lifts their recall to 0.70.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_samples=3000, n_features=8, n_informative=4, shuffle=False,
                           weights=[0.85], flip_y=0.02, random_state=42)
rng = np.random.default_rng(42)
segment = rng.choice(["salaried", "self_employed", "student"], size=len(y), p=[0.6, 0.3, 0.1])
mask = segment == "self_employed"
X[mask, :3] = rng.normal(size=(mask.sum(), 3))  # key info unavailable for this segment

X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(X, y, segment, stratify=y, random_state=42)
pred = RandomForestClassifier(random_state=42).fit(X_tr, y_tr).predict(X_te)

df = pd.DataFrame({"segment": s_te, "y": y_te, "pred": pred})
df["error"] = df["y"] != df["pred"]
pos = df[df["y"] == 1]
report = pd.DataFrame({
    "rows": df.groupby("segment").size(),
    "error_rate": df.groupby("segment")["error"].mean().round(3),
    "recall": pos.groupby("segment")["pred"].mean().round(3),
})
print(report.sort_values("recall"))`,
    output: 'A table per segment sorted by recall: self_employed recall ≈ 0.36 vs salaried ≈ 0.61 and student ≈ 0.58 — the segment whose key features carry no information is where defaulters are missed.',
    pitfalls: ['Only looking at aggregate metrics.', 'Drawing conclusions from segments with 10 rows.', 'Fixing test-set errors one by one and then reporting the test score as unbiased.'],
    related: ['confusion-matrix', 'residual-analysis', 'fairness-evaluation', 'feature-improvement', 'data-quality-improvement'],
    next: ['residual-analysis', 'fairness-evaluation'],
    nextText: 'For regression, continue with residual analysis; for any model, check fairness across sensitive groups.',
  },

  'residual-analysis': {
    summary: 'Plotting and testing regression residuals (actual − predicted) to detect bias, non-linearity, heteroscedasticity and outliers.',
    simple: 'A residual is the actual value minus the prediction. If a regression model has captured all the structure, residuals should look like random noise centred on zero. Patterns in residuals — a curve, a funnel that widens for large predictions, a cluster of big misses — point to missing features, a wrong model form or a need to transform the target.',
    why: 'RMSE or R² tell you how big errors are but not whether they are systematic. Systematic errors are the ones you can fix, and they can also mean that confidence intervals and statistical conclusions from linear models are invalid.',
    how: [
      'Compute residuals r = y − ŷ on validation/test data.',
      'Plot residuals vs predicted values: look for curves (non-linearity) or funnels (heteroscedasticity — error variance grows with the prediction).',
      'Check the mean residual (bias) overall and per segment.',
      'Plot a histogram or Q-Q plot of residuals for heavy tails and skew.',
      'Plot residuals against each important feature and against time to find missing effects or drift.',
      'Inspect the largest residuals individually; they are often data errors.',
    ],
    whenToUse: ['Every regression model', 'Before trusting linear-model p-values or intervals', 'Deciding whether to log-transform the target or add features', 'Forecasting (check autocorrelation of residuals over time)'],
    whenToAvoid: ['Classification (use calibration and confusion analysis instead)', 'As the only check — pair with a metric'],
    pros: ['Shows how the model fails, not just how much', 'Simple plots, rich information', 'Guides concrete fixes (transform, features, model form)'],
    cons: ['Visual judgement can be subjective', 'Hard to scan with many features', 'Formal tests are sensitive to sample size'],
    math: {
      formulas: [{ label: 'Residual', tex: String.raw`r_i=y_i-\hat y_i,\qquad \bar r=\frac{1}{n}\sum_{i=1}^{n}r_i` }],
      symbols: [['r_i', 'residual of row i'], [String.raw`\bar r`, 'mean residual; ≠ 0 means systematic bias'], ['y_i', 'actual'], [String.raw`\hat y_i`, 'prediction']],
      notes: 'Ideal residuals: mean ≈ 0, constant spread across predictions, no relationship with any feature or with time.',
    },
    example: 'A Chennai electricity-demand model shows residuals that widen sharply for high predicted loads (a funnel) and are consistently positive on Sundays. The team log-transforms the target to stabilise the spread and adds a weekday feature; the funnel disappears and RMSE drops 12%.',
    code: String.raw`import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
pred = LinearRegression().fit(X_tr, y_tr).predict(X_te)
res = y_te - pred

print(f"Mean residual (bias): {res.mean():.2f}")
print(f"Skewness: {stats.skew(res):.2f}")
df = pd.DataFrame({"pred": pred, "res": res})
df["pred_band"] = pd.qcut(df["pred"], 4, labels=["low", "mid-low", "mid-high", "high"])
print(df.groupby("pred_band", observed=True)["res"].agg(["mean", "std"]).round(1))
# import matplotlib.pyplot as plt; plt.scatter(pred, res); plt.axhline(0, color="k")`,
    output: 'Mean residual (bias): 3.74, skewness −0.12, then mean/std of residuals per prediction quartile: std grows from about 34 (low) to about 60–64 (mid-high/high) — a funnel, i.e. heteroscedastic errors; the low band is also under-predicted by about 15.',
    pitfalls: ['Only checking residuals on training data.', 'Ignoring a funnel shape — it often calls for a log-transformed target.', 'Forgetting to check residuals over time for forecasting models (autocorrelation).'],
    related: ['rmse', 'mae', 'qq-plots', 'log-transform', 'error-analysis', 'multiple-linear-regression'],
    next: ['model-comparison', 'error-analysis'],
    nextText: 'After fixing systematic errors, compare the improved model with alternatives fairly.',
  },

  'model-comparison': {
    summary: 'Comparing candidate models fairly: same data, same folds, same preprocessing, same metric, always including a simple baseline.',
    simple: 'To decide between models you must give them a level playing field: identical cross-validation splits, identical metric and preprocessing inside pipelines, and a dumb baseline (predict the mean, or the majority class) to show that any of them is useful at all. Then you weigh the score difference against its uncertainty and against practical factors like speed, cost and explainability.',
    why: 'Unfair comparisons are common — one model tuned for hours, the other with defaults; one evaluated on a lucky split. These produce false winners. A disciplined comparison makes the choice defensible to reviewers and stakeholders.',
    how: [
      'Define the primary metric and one fixed CV splitter (same `random_state`).',
      'Include a baseline (`DummyClassifier`/`DummyRegressor`) and a simple model (e.g. logistic/linear regression).',
      'Give each candidate a comparable tuning budget.',
      'Collect per-fold scores for every model so you can do paired comparisons.',
      'Summarise mean ± std, plus training time, prediction latency and interpretability.',
      'Check whether the best model is significantly better; if not, prefer the simpler one.',
    ],
    whenToUse: ['Choosing the final algorithm', 'Justifying a complex model over a simple one', 'Comparing feature sets or preprocessing variants'],
    whenToAvoid: ['Comparing scores from different papers/datasets as if they were the same experiment', 'Using the test set to pick between many models'],
    pros: ['Defensible, reproducible decisions', 'Baseline shows real value added', 'Paired folds reduce noise in comparisons'],
    cons: ['Costs compute for many models', 'Equal tuning budgets are hard to define', 'Score differences may be within noise'],
    example: 'A Mumbai bank compares four credit models on the same 5 folds: Dummy (ROC-AUC 0.50), logistic regression (0.78 ± 0.02), random forest (0.80 ± 0.02), LightGBM (0.81 ± 0.02). LightGBM is best, but regulators require explainability; the gain over logistic regression is checked for significance before the team accepts the extra complexity.',
    code: String.raw`import time
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=42)       # same folds for all
models = {
    "Dummy (majority)": DummyClassifier(strategy="prior"),
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
}
rows = []
for name, m in models.items():
    r = cross_validate(m, X, y, cv=cv, scoring="roc_auc")
    rows.append({"model": name, "roc_auc_mean": r["test_score"].mean(),
                 "roc_auc_std": r["test_score"].std(ddof=1), "fit_time_s": r["fit_time"].mean()})
print(pd.DataFrame(rows).round(3).sort_values("roc_auc_mean", ascending=False).to_string(index=False))`,
    output: 'Logistic 0.995 ± 0.006, RandomForest 0.990 ± 0.009, Dummy (majority) 0.500 ± 0.000, plus mean fit times. Both real models crush the baseline; the 0.005 gap between them is within one standard deviation.',
    pitfalls: ['Different folds or preprocessing per model.', 'Tuning the favourite model and leaving others at defaults.', 'Ignoring cost, latency and interpretability when scores are close.'],
    related: ['baseline-model', 'cv-scores', 'statistical-significance', 'hyperparameter-tuning', 'nested-cv'],
    next: ['statistical-significance', 'business-metric-alignment'],
    nextText: 'Test whether the winner is really better, then translate the difference into business value.',
  },

  'statistical-significance': {
    summary: 'Checking whether a model’s advantage is real or noise: paired tests over CV folds (with the corrected resampled t-test) and McNemar’s test on a shared test set.',
    simple: 'If model B beats model A by 0.01 AUC, is that real or just the luck of the split? A significance test estimates how likely such a difference would be if the models were actually equally good (the p-value). Because both models are evaluated on the same folds or the same test rows, you use paired tests. A naive t-test over CV folds is too optimistic because folds share training data, so you use the Nadeau–Bengio corrected version; for two classifiers on one test set, McNemar’s test looks only at the rows where they disagree.',
    why: 'Teams often ship a more complex model for a gain that would vanish on another sample. Significance testing protects against chasing noise and makes model-selection claims credible.',
    how: [
      'Evaluate both models on exactly the same folds (ideally repeated K-Fold, e.g. 5×2 or 10×10) and record per-fold differences d_j.',
      'Corrected resampled t-test: t = mean(d) / √((1/J + n_test/n_train) · s²), with J−1 degrees of freedom, where J is the number of fold evaluations.',
      'For one shared test set with two classifiers, build the 2×2 agreement table and apply McNemar’s test to the discordant counts b and c.',
      'Pick α (e.g. 0.05) beforehand; p < α suggests a real difference.',
      'Also report the effect size (mean difference and its interval) — a significant 0.001 gain may be worthless.',
      'When comparing many models, correct for multiple comparisons (e.g. Bonferroni) or use a Friedman/Nemenyi test.',
    ],
    whenToUse: ['Score differences are small relative to fold spread', 'Justifying a more complex or costly model', 'Publishing or presenting results to reviewers'],
    whenToAvoid: ['Huge datasets where any tiny difference is "significant" — focus on effect size', 'Folds from a single K-Fold with a plain t-test (inflated false positives)', 'As a substitute for an online A/B test when the real question is business impact'],
    pros: ['Separates signal from noise', 'Paired design is powerful', 'McNemar needs only one test set'],
    cons: ['Assumptions are approximate (fold scores are dependent)', 'p-values are often misread', 'Requires extra compute for repeated CV'],
    math: {
      formulas: [
        { label: 'Corrected resampled t-test (Nadeau & Bengio)', tex: String.raw`t=\frac{\bar d}{\sqrt{\left(\frac{1}{J}+\frac{n_{te}}{n_{tr}}\right)\hat\sigma^2}},\qquad \bar d=\frac{1}{J}\sum_{j=1}^{J}d_j` },
        { label: "McNemar's test (with continuity correction)", tex: String.raw`\chi^2=\frac{(\lvert b-c\rvert-1)^2}{b+c}` },
      ],
      symbols: [['d_j', 'score of model B minus model A on evaluation j'], ['J', 'number of fold evaluations (e.g. 10 repeats × 5 folds = 50)'], [String.raw`\hat\sigma^2`, 'sample variance of the d_j'], ['n_{te}, n_{tr}', 'test and training sizes in each split'], ['b', 'test rows A got right and B got wrong'], ['c', 'test rows A got wrong and B got right']],
      notes: 'The n_te/n_tr term inflates the variance to account for overlapping training sets; without it the test is far too eager to declare significance. McNemar’s χ² has 1 degree of freedom; use the exact binomial version when b + c < 25.',
    },
    example: 'Two fraud models are scored on the same 2,000 test transactions. They agree on most rows; model A alone is right on b = 18 rows and model B alone on c = 35. McNemar χ² = (|18 − 35| − 1)²/(18 + 35) = 256/53 = 4.83, p ≈ 0.028 < 0.05, so B’s advantage is unlikely to be chance.',
    code: String.raw`import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
a = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X, y, cv=cv, scoring="accuracy")
b = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=42), X, y, cv=cv, scoring="accuracy")

d = a - b
J, n_te = len(d), len(y) // 5
n_tr = len(y) - n_te
t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * d.var(ddof=1))
p = 2 * stats.t.sf(abs(t), df=J - 1)
naive_p = stats.ttest_rel(a, b).pvalue
print(f"Mean diff={d.mean():.4f}  corrected t={t:.2f}  p={p:.4f}  (naive paired t-test p={naive_p:.2e})")

table = [[0, 18], [35, 0]]   # only the off-diagonal (b, c) cells matter
print("McNemar p-value:", round(mcnemar(table, exact=False, correction=True).pvalue, 4))`,
    output: 'Mean diff=0.0478  corrected t=3.40  p=0.0024  (naive paired t-test p=2.89e-09)\nMcNemar p-value: 0.028 — the difference is real either way, but the naive test overstates certainty by six orders of magnitude.',
    pitfalls: ['Running a plain paired t-test on K-Fold scores and declaring victory.', 'Treating p > 0.05 as proof that the models are equal.', 'Testing many models and reporting only the significant pair.'],
    related: ['hypothesis-testing', 'p-values', 'confidence-intervals', 'repeated-kfold', 'model-comparison', 'cv-scores'],
    next: ['business-metric-alignment'],
    nextText: 'A statistically real gain still has to be worth it in business terms.',
  },

  'business-metric-alignment': {
    summary: 'Translating model metrics into the business KPI (₹, hours, customers) and choosing metric and threshold to maximise that value.',
    simple: 'Business leaders do not care about F1; they care about money saved, customers retained or hours freed. Business metric alignment means writing down what each prediction outcome is worth (a caught fraud saves ₹40,000, a false alarm costs ₹300 of staff time), then evaluating models — and picking the decision threshold — by the total value they create. Often the best-F1 threshold is not the most profitable one.',
    why: 'Optimising a technical metric that does not track business value is a classic reason ML projects fail to deliver. Expressing results in money also makes trade-offs obvious and wins stakeholder buy-in.',
    how: [
      'List the outcomes (TP, FP, FN, TN for classification; over/under-forecast for regression) and agree a ₹ value or cost for each with the business.',
      'Compute expected value = Σ count × value on validation data for each candidate threshold.',
      'Pick the threshold with maximum value (respecting constraints like review capacity or regulatory recall floors).',
      'Compare models by their best achievable value, not just by AUC.',
      'Report results in business units alongside technical metrics and agree how they will be verified (A/B test, pilot).',
    ],
    whenToUse: ['Any model that drives decisions with costs', 'Setting thresholds', 'Presenting results to non-technical stakeholders', 'Choosing between models with similar technical scores'],
    whenToAvoid: ['Costs are unknown and cannot be estimated (use ranges/sensitivity analysis rather than false precision)', 'Research benchmarks where a standard metric is required'],
    pros: ['Directly optimises what matters', 'Makes trade-offs explicit', 'Easy for leadership to understand', 'Naturally handles unequal error costs'],
    cons: ['Cost estimates can be rough or contested', 'Values may change over time', 'Ignores hard-to-price effects (customer goodwill, fairness)'],
    math: {
      formulas: [{ label: 'Expected value at threshold t', tex: String.raw`V(t)=v_{TP}\,TP(t)+v_{FP}\,FP(t)+v_{FN}\,FN(t)+v_{TN}\,TN(t)` }],
      symbols: [['t', 'decision threshold'], ['v_{TP}, v_{FP}, v_{FN}, v_{TN}', 'business value (₹) of each outcome; costs are negative'], ['TP(t) …', 'confusion-matrix counts at threshold t']],
    },
    example: 'A UPI-payments fraud team values a caught fraud at +₹40,000, a false alarm at −₹2,000 (call-centre time plus the chance the annoyed customer leaves), a missed fraud at −₹40,000. On validation data the F1-optimal threshold is 0.32, but the value-optimal threshold is 0.05: many more alerts, yet far more fraud caught and more rupees saved. The team deploys 0.05 only after confirming the call centre can handle the extra alerts.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

X, y = make_classification(n_samples=20000, weights=[0.98], class_sep=1.0, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)
p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_val)[:, 1]

V_TP, V_FP, V_FN, V_TN = 40_000, -2_000, -40_000, 0   # Rs per outcome
def value(t):
    tn, fp, fn, tp = confusion_matrix(y_val, p >= t).ravel()
    return V_TP * tp + V_FP * fp + V_FN * fn + V_TN * tn

ts = np.linspace(0.01, 0.9, 90)
best_val = ts[np.argmax([value(t) for t in ts])]
best_f1 = ts[np.argmax([f1_score(y_val, p >= t) for t in ts])]
print(f"F1-optimal threshold {best_f1:.2f}: value Rs {value(best_f1):,.0f}")
print(f"Value-optimal threshold {best_val:.2f}: value Rs {value(best_val):,.0f}")`,
    output: 'F1-optimal threshold 0.32: value Rs 770,000\nValue-optimal threshold 0.05: value Rs 2,046,000 — the much lower threshold is worth more because a missed fraud costs 20× a false alarm.',
    pitfalls: ['Choosing the threshold on the test set.', 'Using made-up costs without agreeing them with the business.', 'Ignoring operational constraints (review capacity, SLAs).'],
    related: ['success-metrics', 'business-kpis', 'cost-benefit-analysis', 'threshold-tuning', 'ab-testing', 'confusion-matrix'],
    next: ['fairness-evaluation', 's10'],
    nextText: 'Before sign-off, check that the value is not delivered at the expense of particular groups.',
  },

  'fairness-evaluation': {
    summary: 'Measuring whether a model’s predictions and errors differ across sensitive groups, e.g. demographic parity and equal opportunity gaps.',
    simple: 'A model can be accurate on average yet systematically worse for women, a particular region or a language group. Fairness evaluation computes metrics separately for each group and compares them. Demographic parity asks whether each group receives positive predictions (e.g. loan approvals) at similar rates. Equal opportunity asks whether truly qualified people in each group are approved at similar rates (equal true positive rates). Large gaps need investigation before deployment.',
    why: 'Unfair models harm people, break laws and regulations (lending, hiring, insurance) and damage trust. Historical data often encodes past bias, and models learn it unless you check.',
    how: [
      'Identify sensitive attributes (gender, age band, religion, region, caste where lawful to use for auditing) and keep them for evaluation even if not used as features.',
      'For each group compute: size, base rate, selection rate P(ŷ = 1), TPR (recall), FPR and precision.',
      'Demographic parity difference = max − min selection rate; disparate impact ratio = min/max (the "80% rule" flags < 0.8).',
      'Equal opportunity difference = max − min TPR; equalised odds also compares FPR.',
      'Investigate causes (proxies such as pin code, label bias, small groups) and mitigate: better data, reweighting, group-aware thresholds where legally allowed.',
      'Document results and trade-offs; different fairness definitions can be mutually incompatible.',
    ],
    whenToUse: ['Decisions about people: credit, hiring, insurance, healthcare, policing', 'Regulated domains', 'Any model where some groups are under-represented in data'],
    whenToAvoid: ['Never skip it for people-facing models; for purely technical targets (machine sensors) it may not apply', 'Do not rely on a single fairness metric as proof of fairness'],
    pros: ['Reveals hidden harms', 'Supports regulatory compliance', 'Simple group-wise pandas analysis', 'Often uncovers data quality issues too'],
    cons: ['Fairness definitions can conflict', 'Requires sensitive attributes, which may be unavailable or restricted', 'Small groups give noisy estimates'],
    math: {
      formulas: [
        { label: 'Demographic parity difference', tex: String.raw`\Delta_{DP}=\left\lvert P(\hat Y=1\mid A=a)-P(\hat Y=1\mid A=b)\right\rvert` },
        { label: 'Equal opportunity difference', tex: String.raw`\Delta_{EO}=\left\lvert P(\hat Y=1\mid Y=1,A=a)-P(\hat Y=1\mid Y=1,A=b)\right\rvert` },
        { label: 'Disparate impact ratio', tex: String.raw`DI=\frac{\min_g P(\hat Y=1\mid A=g)}{\max_g P(\hat Y=1\mid A=g)}` },
      ],
      symbols: [['A', 'sensitive attribute (group)'], ['a, b, g', 'group values'], [String.raw`\hat Y`, 'model decision'], ['Y', 'true outcome']],
      notes: 'Demographic parity ignores true outcomes; equal opportunity conditions on Y = 1. When base rates differ between groups, they cannot generally both be satisfied together with calibration.',
    },
    example: 'A loan model is audited across applicants from metro and non-metro areas. Approval (selection) rates are 42% vs 28% → demographic parity difference 0.14 and disparate impact 0.67 (< 0.8). Among applicants who actually repaid, approval rates are 81% vs 63% → equal opportunity gap 0.18: creditworthy non-metro applicants are rejected far more often. The team discovers pin-code features act as a proxy and retrains with income-stability features instead.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=4000, n_features=6, random_state=42)   # y = actually repaid
rng = np.random.default_rng(42)
group = np.where(rng.random(len(y)) < 0.35, "non_metro", "metro")
pin_proxy = (group == "non_metro") + rng.normal(0, 0.3, len(y))            # pin-code feature that leaks group
X = np.column_stack([X, pin_proxy])

X_tr, X_te, y_tr, y_te, g_tr, g_te = train_test_split(X, y, group, stratify=y, random_state=42)
y_hist = y_tr.copy()                                                        # biased historical labels:
flip = (g_tr == "non_metro") & (y_tr == 1) & (rng.random(len(y_tr)) < 0.3)  # 30% of good non-metro
y_hist[flip] = 0                                                            # applicants were rejected
pred = LogisticRegression(max_iter=1000).fit(X_tr, y_hist).predict(X_te)
df = pd.DataFrame({"group": g_te, "y": y_te, "pred": pred})

summary = df.groupby("group").agg(n=("y", "size"), base_rate=("y", "mean"), selection_rate=("pred", "mean"))
summary["TPR"] = df[df.y == 1].groupby("group")["pred"].mean()
summary["FPR"] = df[df.y == 0].groupby("group")["pred"].mean()
print(summary.round(3))
print("Demographic parity difference:", round(summary.selection_rate.max() - summary.selection_rate.min(), 3))
print("Disparate impact ratio       :", round(summary.selection_rate.min() / summary.selection_rate.max(), 3))
print("Equal opportunity difference :", round(summary.TPR.max() - summary.TPR.min(), 3))`,
    output: 'Per-group table: metro selection 0.477, TPR 0.911; non_metro selection 0.371, TPR 0.756 (base rates similar, 0.51 vs 0.49).\nDemographic parity difference: 0.106\nDisparate impact ratio       : 0.778  (fails the 80% rule)\nEqual opportunity difference : 0.155 — biased historical labels plus a pin-code proxy make the model reject creditworthy non-metro applicants.',
    pitfalls: ['Dropping the sensitive attribute and assuming the model is now fair (proxies remain).', 'Reporting one fairness metric and ignoring conflicting ones.', 'Drawing conclusions from groups with very few positives.'],
    related: ['fairness-bias-analysis', 'error-analysis', 'model-governance', 'stakeholder-requirements', 'threshold-tuning'],
    next: ['robustness-evaluation', 'fairness-bias-analysis'],
    nextText: 'Next, check that performance holds up under noisy and shifted inputs; stage 10 explores the causes of bias with explainability tools.',
  },

  'robustness-evaluation': {
    summary: 'Stress-testing a model with noise, missing values, perturbations and shifted data to see how gracefully its performance degrades.',
    simple: 'A model that scores well on a clean test set might break when real inputs are messier: typos, sensor glitches, missing fields, a new season, a new city. Robustness evaluation deliberately corrupts or shifts the test data and measures how much the metric drops. A robust model degrades slowly; a fragile one collapses with small changes.',
    why: 'Production data is never as clean as the curated test set and changes over time. Knowing in advance how sensitive the model is helps you set monitoring alerts, add input validation and choose between models with similar clean scores.',
    how: [
      'Fix the trained model and a clean test score as the reference.',
      'Add increasing Gaussian noise to numeric features (e.g. 0.1, 0.3, 0.5 × feature std) and re-score.',
      'Randomly blank out features (simulate missing values handled by the pipeline’s imputer) and re-score.',
      'Evaluate on shifted slices: a later time period, a new region, a different device type.',
      'Test edge cases and invariances: values at min/max, irrelevant changes (e.g. ID formatting) that should not change predictions.',
      'Compare models on the degradation curve, not only the clean score; record thresholds for monitoring.',
    ],
    whenToUse: ['Before deploying to noisy or changing environments', 'Sensor/IoT data, user-entered forms, OCR-derived inputs', 'Choosing between models with similar clean performance', 'Safety- or money-critical applications'],
    whenToAvoid: ['Unrealistic perturbations that will never occur (wastes effort and misleads)', 'As a substitute for production monitoring'],
    pros: ['Reveals fragility before users do', 'Informs input validation and monitoring thresholds', 'Simple to implement with numpy'],
    cons: ['Choosing realistic perturbations requires domain knowledge', 'Cannot anticipate every future shift', 'Extra evaluation compute'],
    math: {
      formulas: [{ label: 'Relative degradation', tex: String.raw`\Delta(\sigma)=\frac{M_{\text{clean}}-M(\sigma)}{M_{\text{clean}}}` }],
      symbols: [[String.raw`M_{\text{clean}}`, 'metric on the clean test set'], [String.raw`M(\sigma)`, 'metric after perturbation of strength σ'], [String.raw`\sigma`, 'perturbation strength (e.g. noise std as a multiple of feature std)']],
    },
    example: 'A Gurugram logistics firm predicts parcel weight from scanner dimensions. Adding noise equal to 30% of each feature’s spread (typical for a worn scanner) drops the gradient boosting model’s R² from 0.92 to 0.71 but a ridge model only from 0.89 to 0.82. The team ships ridge for older warehouses and adds a scanner-calibration alert.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
rng = np.random.default_rng(42)
std = X_tr.std(axis=0)

models = {
    "Logistic": make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000)),
    "RandomForest": make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=200, random_state=42)),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    line = [f"clean={roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]):.3f}"]
    for s in [0.3, 1.0]:
        Xn = X_te + rng.normal(0, s * std, X_te.shape)
        line.append(f"noise{s}={roc_auc_score(y_te, m.predict_proba(Xn)[:, 1]):.3f}")
    Xm = X_te.copy()
    Xm[rng.random(X_te.shape) < 0.3] = np.nan            # 30% of values missing
    line.append(f"30%missing={roc_auc_score(y_te, m.predict_proba(Xm)[:, 1]):.3f}")
    print(f"{name:12s} " + "  ".join(line))`,
    output: 'Logistic     clean=0.998  noise0.3=0.995  noise1.0=0.953  30%missing=0.990\nRandomForest clean=0.995  noise0.3=0.990  noise1.0=0.968  30%missing=0.992 — logistic is best on clean data but the forest degrades less under heavy noise.',
    pitfalls: ['Testing only one perturbation strength.', 'Perturbing in ways the real system never would.', 'Forgetting the pipeline must handle NaNs if you simulate missing values.'],
    related: ['generalization', 'data-drift', 'input-validation', 'model-monitoring', 'error-analysis'],
    next: ['s10', 'model-monitoring'],
    nextText: 'With performance, fairness and robustness checked, explain the model’s behaviour in stage 10.',
  },
};
