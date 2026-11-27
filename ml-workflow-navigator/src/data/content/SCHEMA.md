# Topic content schema

Every node in `src/data/flow/structure.js` (except `R(...)` references) has a content
entry keyed by its id in one of the files `src/data/content/s<N>-<name>.js`.

* The filename **must** start with the stage of the ids it contains (`s6-trees.js` holds only stage-6 ids).
  The `start` node lives in `s1-*.js`.
* Each file is an ES module: `export default { 'topic-id': { ... }, ... }`.
* **Any string containing a backslash (LaTeX, regex, `\n` inside Python) MUST be written with
  `String.raw\`...\``.** Never use a normal template literal for code or formulas (`\f` in `\frac` becomes a form-feed!).
* Inline text supports: `` `code` ``, `**bold**`, and inline math `$...$` (KaTeX). Use `$` ONLY for math —
  write money as "₹500" or "USD 20".
* Only reference ids that exist in the graph (`npm run validate` checks this).

## Fields by node kind

| field | type | topic / algorithm / metric / math / tool | decision | group | stage |
|---|---|---|---|---|---|
| `summary` | string ≤ 180 chars — one sentence shown in search/tooltips | required | required | required | required |
| `simple` | string — beginner explanation, plain English, 2–6 sentences | required | required | required | required |
| `why` | string — what problem it solves / why it exists | required | required | optional | required |
| `how` | string[] — step-by-step internal working (decision: how to decide) | required | required | optional | required (the stage's steps) |
| `whenToUse` | string[] | required | — | optional | optional |
| `whenToAvoid` | string[] | required | — | optional | optional |
| `pros` / `cons` | string[] | required (tools/concepts too) | optional | — | — |
| `math` | `{ formulas: [{ tex, label }], symbols: [[tex, meaning]], notes }` | required when a formula exists | optional | — | — |
| `example` | string — realistic business scenario | required | required | optional | optional |
| `code` | String.raw Python — runnable, self-contained | required where code makes sense | optional | — | optional |
| `codeLang` | `'python'` (default) \| `'bash'` \| `'dockerfile'` \| `'yaml'` \| `'sql'` — only set for non-Python snippets (these are not executed) | optional | | | |
| `output` | string — what the code prints/produces | required if `code` | if code | — | — |
| `pitfalls` | string[] — common mistakes | recommended | recommended | — | recommended |
| `related` | id[] — connected concepts (3–8) | required | required | optional | optional |
| `next` | id[] — where to go next in the workflow (1–3) | required | required | optional | required |
| `nextText` | string — why that is the next step | recommended | — | — | recommended |
| `advanced` | string — deeper detail shown only in Advanced mode | optional | optional | — | — |
| `mathConcepts` | id[] of stage-7 math nodes used | algorithms: required | — | — | — |
| `algo` | algorithm profile (below) | algorithms: required | — | — | — |
| `metric` | `{ range, better: 'higher'\|'lower', misleading }` | metrics: required | — | — | — |

For **decision** nodes the options (branches) come from `structure.js`; the content explains *how to decide*
(`how` = the questions to ask yourself, `example` = a worked decision).

### `algo` profile (used by Algorithm Library + Comparison)

```js
algo: {
  tasks: ['regression', 'classification'],        // any of: regression, classification, clustering, dimensionality-reduction, anomaly-detection, recommendation, association, ranking, forecasting, survival, density-estimation, semi-supervised, reinforcement
  family: 'linear',                                 // linear | tree | ensemble | kernel | instance | probabilistic | neural | clustering | decomposition | rule | time-series | other
  principle: 'One-line working principle',
  dataTypes: 'Numerical; categorical after one-hot encoding',
  dataRequirements: 'Works from ~100 rows; benefits from more data',
  scaling: 'required',                              // required | recommended | not-needed
  scalingNote: 'Penalty treats all coefficients equally, so features must share a scale.',
  assumptions: ['Linear relationship', '...'],
  hyperparams: [['alpha', 'Regularization strength ...']],
  complexity: 'Training O(n·p² + p³); prediction O(p)',
  overfitting: 'Low with a tuned alpha; ...',
  evaluation: 'RMSE / MAE / R² with K-Fold CV; inspect residuals',
  trainSpeed: 5, predictSpeed: 5, interpretability: 5,   // 1 (poor/slow) … 5 (excellent/fast)
  library: 'sklearn.linear_model.Ridge',
}
```

## Exemplar (quality bar)

```js
'ridge-regression': {
  summary: 'Linear regression with an L2 penalty that shrinks coefficients to reduce overfitting and handle correlated features.',
  simple: 'Ridge is ordinary linear regression with a "spending limit" on the coefficients. ...',
  why: 'Plain linear regression picks coefficients that fit the training data as closely as possible. With many or correlated features ...',
  how: [
    'Start from the linear model ŷ = w·x + b.',
    'Add the penalty α·Σw² to the squared-error loss ...',
    '...'
  ],
  whenToUse: ['Many features that are correlated (multicollinearity)', '...'],
  whenToAvoid: ['You need automatic feature selection (use Lasso / Elastic Net)', '...'],
  pros: ['...'], cons: ['...'],
  math: {
    formulas: [{ label: 'Objective', tex: String.raw`\min_{w,b}\ \sum_{i=1}^{n}(y_i-\hat y_i)^2+\alpha\sum_{j=1}^{p}w_j^2` },
               { label: 'Closed form', tex: String.raw`\hat w=(X^\top X+\alpha I)^{-1}X^\top y` }],
    symbols: [[String.raw`\alpha`, 'regularization strength (≥ 0); 0 = plain linear regression'], ['w_j', 'coefficient of feature j'], ['I', 'identity matrix']],
    notes: 'Adding αI makes XᵀX invertible even when features are perfectly correlated.',
  },
  example: 'A retailer predicts weekly sales from 40 promotion, price and footfall features, many of them correlated ...',
  code: String.raw`from sklearn.datasets import make_regression
...
print(f"Best alpha: {search.best_params_['ridge__alpha']}")`,
  output: 'Prints the best alpha found by cross-validation and the test RMSE ...',
  pitfalls: ['Forgetting to scale features — the penalty then punishes features measured in small units more.'],
  related: ['lasso-regression', 'elastic-net', 'l2-regularization', 'multicollinearity', 'bias-variance-tradeoff'],
  next: ['hyperparameter-tuning', 'rmse'],
  nextText: 'Tune alpha with cross-validation, then evaluate with RMSE/MAE on the test set.',
  mathConcepts: ['l2-regularization', 'matrix-inverse', 'norms', 'loss-functions'],
  algo: { ... },
}
```

## Code rules

* Python 3, self-contained, runs in < 20 s on a laptop.
* Use bundled or synthetic data only: `make_classification`, `make_regression`, `make_blobs`, `load_iris`,
  `load_breast_cancer`, `load_diabetes`, `load_wine`, `load_digits`, or a small hand-made `pandas.DataFrame`.
  **No** `fetch_*` / internet downloads / external files (deployment snippets may reference `model.joblib` etc.).
* Allowed libraries: numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, statsmodels, xgboost, lightgbm,
  catboost, optuna, shap, imbalanced-learn, mlxtend, category_encoders, joblib. Other libraries (prophet, lime,
  mlflow, fastapi, hdbscan via sklearn.cluster.HDBSCAN is fine) are allowed where they are THE tool being taught;
  they are syntax-checked but not executed.
* Use `print(...)` to show results; avoid `plt.show()` blocking (it is fine to include plotting code).
* Prefer `random_state=42`.
