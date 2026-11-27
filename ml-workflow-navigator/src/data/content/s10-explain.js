// Stage 10 — Model interpretation & explainability
export default {
  s10: {
    summary: 'Understand what your model has learned — which features drive it overall and why it made a specific prediction — and check it is fair and trustworthy.',
    simple: 'A model that scores well can still be right for the wrong reasons: relying on a leaky column, a proxy for gender, or a data glitch. Interpretation opens the box. Global methods show which features matter and how predictions change with them; local methods explain one prediction at a time. This builds trust with stakeholders, helps debugging, and is often required by regulators.',
    why: 'Accuracy metrics say how often a model is right, not why. Explanations catch leakage and spurious shortcuts before deployment, let domain experts sanity-check behaviour, give customers reasons for decisions (e.g. a declined loan), and reveal unfair treatment of groups. In finance, insurance and healthcare, explainability is frequently a legal or compliance requirement.',
    how: [
      'Decide who needs the explanation and for what: data scientists debugging, business users, regulators or affected customers.',
      'Start global: permutation importance on held-out data (or coefficients for linear models) to see what drives the model.',
      'Look at the shape of effects with partial dependence, ICE or ALE plots for the top features.',
      'Explain individual predictions with SHAP (or LIME) for case reviews and customer-facing reasons.',
      'Sanity-check against domain knowledge; investigate surprising features as possible leakage or bias.',
      'Run a fairness analysis across sensitive groups (selection rates, error rates).',
      'Document findings and limitations (model card) before deployment.'
    ],
    example: 'A Mumbai NBFC’s gradient-boosting credit model reaches AUC 0.83. Permutation importance reveals that "application channel = branch X" is the 2nd most important feature; investigation shows that branch only processed pre-approved customers — a leak. After removing it, AUC drops to 0.79 but the model generalises to new branches, and SHAP-based reason codes are sent with each declined application.',
    pitfalls: [
      'Explaining the model on training data only — importance then reflects overfitting.',
      'Reading explanations as causal (“raising income by ₹10,000 will cut default risk by 2%”).',
      'Skipping fairness checks because the protected attribute was not a model input — proxies can still carry it.'
    ],
    related: ['dec-explain', 'permutation-importance', 'shap', 'fairness-bias-analysis', 'error-analysis', 'model-transparency'],
    next: ['s11'],
    nextText: 'Once you understand and trust the model, package and deploy it.',
  },

  'dec-explain': {
    summary: 'Pick global explanations to understand overall model behaviour, or local explanations to justify a single prediction.',
    simple: 'There are two kinds of “why” questions. Global: “What does this model rely on in general?” — answered with feature importance, coefficients, partial dependence. Local: “Why did this customer get a score of 0.82?” — answered with SHAP values, LIME or ICE curves for that one row. Most projects need both: global for validation and stakeholder sign-off, local for case reviews and customer reasons.',
    why: 'Global and local methods answer different questions and can disagree: a feature that is unimportant on average may dominate one particular prediction. Choosing the right type saves effort and avoids misleading conclusions, such as using global importance to justify an individual loan decision.',
    how: [
      'Who is asking? Model developers, product owners and auditors usually want global; customer support, underwriters and affected people want local.',
      'Is the question about the model in general (“does it use pincode?”) → Which features matter overall (global).',
      'Is it about one decision (“why was this claim flagged?”) → Why this one prediction (local).',
      'Need the shape of a relationship (does risk rise steadily with age?) → global PDP/ALE; to see whether that shape differs between individuals → ICE (local).',
      'For a full picture, aggregate local SHAP values into a global summary — one method serving both views.'
    ],
    example: 'An insurer’s claim-fraud model: the risk committee asks which features drive fraud scores overall, so the team presents permutation importance and ALE plots (global). A week later a customer disputes a flagged claim of ₹2.4 lakh; the claims officer needs a local explanation, so the team shows the SHAP breakdown for that claim (hospital not empanelled +0.21, claim within 30 days of policy start +0.15…).',
    pitfalls: [
      'Using global feature importance to explain an individual decision.',
      'Generalising from a few local explanations to statements about the whole model.',
      'Choosing a method before deciding who the audience is.'
    ],
    related: ['global-vs-local', 'feature-importance', 'shap', 'lime', 'partial-dependence', 'ice-plots'],
    next: ['s10-global', 's10-local'],
  },

  's10-global': {
    summary: 'Methods that describe the model’s behaviour across the whole dataset: feature importance, coefficients, PDP and ALE.',
    simple: 'Global explanations summarise what the model does on average. They tell you which features matter most and how predictions change as a feature changes. Use them to validate the model with domain experts, detect leakage and communicate the model’s logic to stakeholders.',
  },

  'feature-importance': {
    summary: 'A score per feature describing how much the model relies on it — computed from coefficients, impurity reduction, permutation or SHAP values.',
    simple: 'Feature importance ranks inputs by how much they matter to a trained model. There are several ways to compute it, and they do not always agree: linear models use standardised coefficient size; tree models report impurity reduction (MDI); permutation importance measures how much the score drops when a feature is shuffled; SHAP averages each feature’s contribution size. Knowing which kind you are looking at is essential to reading it correctly.',
    why: 'Importance is the first global question everyone asks: “what is the model using?” It helps spot leakage (an ID or timestamp at the top), drop useless features, prioritise data quality work and explain the model at a high level. Different methods have different biases, so comparing two of them is a cheap robustness check.',
    how: [
      'Pick a method suited to the model and question: coefficients (linear, standardised features), MDI (quick look at trees), permutation (any model, held-out data), mean |SHAP| (any model, consistent with local explanations).',
      'Compute it on held-out data where the method allows it.',
      'Repeat (multiple permutations, CV folds) to see variability.',
      'Compare at least two methods; investigate disagreements.',
      'Check correlated feature groups — importance may be shared or hidden between them.',
      'Report ranking plus magnitude and uncertainty, not just an ordered list.'
    ],
    whenToUse: [
      'Validating a model with domain experts',
      'Detecting leakage or spurious shortcuts',
      'Prioritising which features to maintain or improve',
      'High-level model documentation'
    ],
    whenToAvoid: [
      'Explaining an individual prediction (use local methods)',
      'Claiming causal effects of features',
      'Relying on a single impurity-based ranking for important decisions'
    ],
    pros: [
      'Simple, intuitive summary of a model',
      'Available for virtually every model type',
      'Fast way to catch leakage',
      'Guides feature engineering and selection'
    ],
    cons: [
      'Methods disagree and each has biases',
      'No direction of effect for MDI and permutation',
      'Correlated features distort results',
      'Says nothing about causality'
    ],
    example: 'A food-delivery company’s ETA model shows "restaurant prep time" and "distance" at the top in both MDI and permutation importance, but MDI also ranks "order ID" 4th while permutation importance on next week’s orders gives it ~0. The team removes order ID, which had been memorised by deep trees.',
    code: String.raw`import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.3,
                                          random_state=42, stratify=data.target)
rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1).fit(X_tr, y_tr)

perm = permutation_importance(rf, X_te, y_te, n_repeats=5, random_state=42, scoring="roc_auc")
imp = pd.DataFrame({"MDI (train)": rf.feature_importances_,
                    "Permutation AUC drop (test)": perm.importances_mean},
                   index=X_tr.columns)
print(imp.sort_values("MDI (train)", ascending=False).head(6).round(4))
print("\nTop 6 by permutation:", list(imp["Permutation AUC drop (test)"].nlargest(6).index))`,
    output: 'Prints the six features with highest MDI next to their permutation importance on the test set, then the top six by permutation — the rankings overlap but differ, and many correlated features show small permutation drops because a correlated partner compensates.',
    pitfalls: [
      'Trusting a single importance ranking without checking another method.',
      'Interpreting a low importance as “this feature is unrelated to the target” — it may be redundant with another.',
      'Computing importance on training data for an overfit model.'
    ],
    related: ['tree-feature-importance', 'permutation-importance', 'coefficients-interpretation', 'shap', 'explainability-limitations', 'multicollinearity'],
    next: ['permutation-importance', 'partial-dependence'],
    nextText: 'Permutation importance is the most robust model-agnostic choice; PDPs then show how the top features act.',
  },

  'coefficients-interpretation': {
    summary: 'Reading linear and logistic regression coefficients as effect sizes: units of target per unit of feature, or odds ratios — with the right caveats.',
    simple: 'In linear regression, a coefficient says how much the prediction changes when that feature rises by one unit while all other features stay the same. In logistic regression, the coefficient is a change in log-odds; exp(coefficient) is an odds ratio, e.g. 1.5 means the odds of the event are 50% higher per unit. Standardising features first makes coefficients comparable across features, at the cost of “per standard deviation” units.',
    why: 'Linear models are popular precisely because their coefficients are directly interpretable, which regulators, economists and business teams value. But coefficients are easy to misread: they depend on units, on which other features are included, on collinearity and on transformations. Reading them correctly turns a simple model into a clear, defensible explanation.',
    how: [
      'Check units: a coefficient of 0.002 on income in rupees may be bigger than 3.0 on number of dependants.',
      'For comparability, standardise features and read coefficients as “per 1 standard deviation”.',
      'Linear regression: Δŷ = wⱼ for +1 unit of xⱼ, holding other features fixed.',
      'Logistic regression: exp(wⱼ) is the odds ratio per unit; >1 increases odds, <1 decreases.',
      'Log-transformed features/targets: interpret in percentage terms (e.g. log-log → elasticity).',
      'Check confidence intervals (statsmodels) and multicollinearity (VIF) before trusting a coefficient.'
    ],
    whenToUse: [
      'Linear, logistic, Poisson or other GLM models',
      'Regulated settings (credit scorecards, insurance pricing)',
      'Econometric or policy analysis where effect sizes are the deliverable'
    ],
    whenToAvoid: [
      'Strongly collinear features (coefficients are unstable)',
      'Models with many interaction or polynomial terms, where a single coefficient has no standalone meaning',
      'Non-linear black-box models (no coefficients to read)',
      'Making causal claims from observational data without a causal design'
    ],
    pros: [
      'Direct, quantitative effect sizes',
      'Come with standard errors and confidence intervals',
      'Global and local at once (contribution = wⱼ·xⱼ)',
      'Widely understood by business and regulators'
    ],
    cons: [
      'Depend on feature scaling and units',
      'Conditional on the other included features',
      'Distorted by collinearity and omitted variables',
      'Regularisation (Ridge/Lasso) biases them toward zero'
    ],
    math: {
      formulas: [
        { label: 'Linear regression', tex: String.raw`\hat y = w_0 + \sum_j w_j x_j \quad\Rightarrow\quad \frac{\partial \hat y}{\partial x_j} = w_j` },
        { label: 'Logistic regression odds ratio', tex: String.raw`\log\frac{p}{1-p} = w_0 + \sum_j w_j x_j \quad\Rightarrow\quad \text{OR}_j = e^{w_j}` }
      ],
      symbols: [['w_j', 'coefficient of feature j'], ['p', 'predicted probability of the positive class'], [String.raw`\text{OR}_j`, 'multiplicative change in odds for +1 unit of x_j']],
      notes: 'An odds ratio of 1.5 means odds × 1.5, not probability + 50%.',
    },
    example: 'A Pune housing model gives price (₹ lakh) = 12 + 0.055·area_sqft + 4.1·is_metro_nearby − 0.9·age_years. Each extra 100 sq ft adds about ₹5.5 lakh, a flat near the metro is ₹4.1 lakh dearer, and each year of age reduces price by ₹0.9 lakh — holding the other features fixed.',
    code: String.raw`import numpy as np
import pandas as pd
import statsmodels.api as sm

rng = np.random.default_rng(42)
n = 400
df = pd.DataFrame({
    "area_sqft": rng.uniform(450, 1800, n),
    "metro_nearby": rng.integers(0, 2, n),
    "age_years": rng.uniform(0, 30, n),
})
df["price_lakh"] = (12 + 0.055 * df.area_sqft + 4.1 * df.metro_nearby
                    - 0.9 * df.age_years + rng.normal(0, 5, n))

ols = sm.OLS(df.price_lakh, sm.add_constant(df.drop(columns="price_lakh"))).fit()
print(ols.params.round(3))
print("95% CI:\n", ols.conf_int().round(3))

# Logistic regression: odds ratios
df["sold_in_30d"] = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 1.2 * df.metro_nearby - 0.05 * df.age_years)))).astype(int)
logit = sm.Logit(df.sold_in_30d, sm.add_constant(df[["metro_nearby", "age_years"]])).fit(disp=0)
print("\nOdds ratios:\n", np.exp(logit.params).round(3))`,
    output: 'Prints OLS coefficients close to the true values (≈0.056 per sq ft, ≈3.6 for metro vs a true 4.1, ≈−0.85 per year) with 95% confidence intervals that contain them, then logistic odds ratios: about 2.8 for metro_nearby (odds nearly triple) and about 0.96 per year of age.',
    pitfalls: [
      'Comparing raw coefficients of features in different units.',
      'Interpreting an odds ratio as a change in probability.',
      'Reading main-effect coefficients as overall effects when interaction terms are present.'
    ],
    related: ['multiple-linear-regression', 'logistic-regression', 'multicollinearity', 'vif', 'standard-scaler', 'confidence-intervals'],
    next: ['permutation-importance', 'partial-dependence'],
    nextText: 'For non-linear models without coefficients, use permutation importance and partial dependence.',
  },

  'permutation-importance': {
    summary: 'Model-agnostic importance: how much a performance metric drops when one feature’s values are randomly shuffled, breaking its link to the target.',
    simple: 'Train the model, measure its score on held-out data, then shuffle one column so its values no longer match their rows, and measure again. If the score drops a lot, the model was relying on that feature; if it barely changes, it was not. Repeat the shuffle several times for a stable estimate. scikit-learn provides sklearn.inspection.permutation_importance for any fitted estimator.',
    why: 'Impurity importance is biased toward high-cardinality features and computed on training data; coefficients only exist for linear models. Permutation importance works for any model and measures exactly what matters — the effect on a chosen metric. Computed on held-out data, it tells you which features help the model generalise rather than which ones it used to memorise training noise.',
    how: [
      'Fit the model on the training set (ideally a full Pipeline including preprocessing).',
      'Compute a baseline score s on a validation or test set.',
      'For feature j, shuffle its column in that set, re-score, and record the drop; repeat K times (n_repeats).',
      'Importance = baseline − mean shuffled score; the std across repeats shows uncertainty.',
      'Use a scoring metric that matches the business objective (ROC-AUC, MAE…).',
      'For correlated features, permute them together (group permutation) or cluster them first, since shuffling one lets its partner compensate.'
    ],
    whenToUse: [
      'Any model type, including pipelines and ensembles',
      'Final, reportable global importance on held-out data',
      'Checking for leakage or overfitting-driven importances',
      'Comparing features of different types and cardinalities fairly'
    ],
    whenToAvoid: [
      'Strongly correlated features without grouping (importance is underestimated)',
      'Very slow models with many features (cost = features × repeats predictions)',
      'When you need direction of effect or per-row explanations'
    ],
    pros: [
      'Model-agnostic',
      'Tied to a real performance metric',
      'Not biased toward high-cardinality features when computed on held-out data',
      'Gives uncertainty via repeats'
    ],
    cons: [
      'Underestimates importance of correlated features',
      'Shuffling creates unrealistic rows (e.g. 2-year-old car with 3 lakh km)',
      'Requires many predictions',
      'Results depend on the dataset and metric used'
    ],
    math: {
      formulas: [
        { label: 'Permutation importance of feature j', tex: String.raw`I_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}` }
      ],
      symbols: [['s', 'score of the model on the original held-out data'], ['s_{k,j}', 'score after the k-th random shuffle of column j'], ['K', 'number of repeats (n_repeats)']],
      notes: 'Negative values mean shuffling slightly helped — the feature is useless (or harmful) and the result is noise.',
    },
    example: 'A telecom churn model is scored on the most recent month. Shuffling "days since last recharge" drops ROC-AUC from 0.84 to 0.71 (importance 0.13), "plan type" drops it to 0.81 (0.03), and "customer ID" changes it by 0.000 — confirming the model generalises on real behaviour.',
    code: String.raw`import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
model = GradientBoostingRegressor(random_state=42).fit(X_tr, y_tr)

for name, Xs, ys in [("train", X_tr, y_tr), ("test", X_te, y_te)]:
    r = permutation_importance(model, Xs, ys, n_repeats=10, random_state=42,
                               scoring="neg_mean_absolute_error")
    s = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
    print(f"--- {name}: MAE increase when shuffled ---")
    print(s.head(5).round(2).to_string())
    print("std of top feature:", round(r.importances_std[X.columns.get_loc(s.index[0])], 2))`,
    output: 'For the test set, bmi and s5 cause the largest MAE increase when shuffled (several units each); the training-set version shows inflated importances for more features, illustrating why held-out data should be used.',
    pitfalls: [
      'Computing it on training data, which rewards features the model memorised.',
      'Interpreting low importance of one of two correlated features as irrelevance.',
      'Using n_repeats=1 and over-reading small differences.'
    ],
    related: ['feature-importance', 'tree-feature-importance', 'shap', 'explainability-limitations', 'multicollinearity', 'train-test-split'],
    next: ['partial-dependence', 'shap'],
    nextText: 'Importance tells you which features matter; partial dependence shows how they affect predictions.',
  },

  'partial-dependence': {
    summary: 'A Partial Dependence Plot (PDP) shows how the average prediction changes as one (or two) features vary, averaging over all other features.',
    simple: 'To build a PDP for, say, age: take your dataset, set every row’s age to 20 and average the model’s predictions; then set every age to 21 and average again; and so on across a grid of values. Plotting these averages shows the model’s average response to age — rising, falling, flat or curved. Two-feature PDPs show interactions as a heatmap. scikit-learn provides partial_dependence and PartialDependenceDisplay.',
    why: 'Importance says a feature matters but not how. Stakeholders want to know the shape: “does risk keep rising with utilisation, or plateau after 80%?” PDPs answer that for any model, making complex models’ behaviour visible and comparable with domain knowledge (e.g. price should lower demand).',
    how: [
      'Choose a feature (or pair) and a grid of values (percentiles of the data, grid_resolution).',
      'For each grid value v, set the feature to v for all rows, keeping other features as they are.',
      'Predict and average over rows → one point of the curve.',
      'Plot average prediction versus v; add a rug or histogram to show where data actually exists.',
      'For classification, the curve is the average predicted probability (or decision function) for the chosen class.',
      'Use kind="both" to overlay ICE curves and spot heterogeneity hidden by the average.'
    ],
    whenToUse: [
      'Understanding the direction and shape of top features’ effects',
      'Checking monotonic expectations with domain experts',
      'Visualising two-feature interactions',
      'Features that are not strongly correlated with others'
    ],
    whenToAvoid: [
      'Strongly correlated features — PDP evaluates unrealistic combinations (use ALE)',
      'Strong heterogeneous effects where the average hides opposite individual trends (use ICE)',
      'Regions of the grid with little or no data'
    ],
    pros: [
      'Model-agnostic and intuitive',
      'Shows the shape and direction of effects',
      'Built into scikit-learn',
      'Two-way plots reveal interactions'
    ],
    cons: [
      'Assumes the feature is independent of the others (extrapolates otherwise)',
      'Averaging can hide heterogeneous effects',
      'Limited to 1–2 features per plot',
      'Computationally heavy for large data (n × grid predictions)'
    ],
    math: {
      formulas: [
        { label: 'Partial dependence (estimated)', tex: String.raw`\hat f_S(x_S) = \frac{1}{n}\sum_{i=1}^{n} \hat f\big(x_S,\ x_C^{(i)}\big)` }
      ],
      symbols: [['x_S', 'the feature(s) of interest, set to a grid value'], ['x_C^{(i)}', 'the other (complement) features of row i, left unchanged'], [String.raw`\hat f`, 'the trained model']],
      notes: 'This averages over the marginal distribution of x_C, which is why correlated features cause unrealistic inputs.',
    },
    example: 'An electricity distributor’s demand model: the PDP for temperature is flat between 18–26 °C and rises steeply above 30 °C, adding about 1.8 MW per degree. Operations teams use this to plan for heatwaves in Nagpur.',
    code: String.raw`import matplotlib
matplotlib.use("Agg")
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

X, y = load_diabetes(return_X_y=True, as_frame=True)
model = GradientBoostingRegressor(max_depth=2, random_state=42).fit(X, y)

pd_bmi = partial_dependence(model, X, features=["bmi"], kind="average",
                            grid_resolution=8, method="brute")
for v, p in zip(pd_bmi["grid_values"][0], pd_bmi["average"][0]):
    print(f"bmi={v:+.3f} -> avg prediction {p:6.1f}")

disp = PartialDependenceDisplay.from_estimator(model, X, features=["bmi", "s5", ("bmi", "s5")],
                                               grid_resolution=10)
disp.figure_.savefig("pdp.png")
print("Saved pdp.png with 1-way and 2-way partial dependence plots")`,
    output: 'Prints the average predicted disease progression at 8 BMI grid values, rising in steps from about 130 to about 210 as BMI increases, and saves a figure with PDPs for bmi, s5 and their 2-way interaction.',
    pitfalls: [
      'Reading the PDP where there is no data (check the rug/deciles).',
      'Assuming a flat PDP means no effect — opposite individual effects can cancel out.',
      'Using PDP on correlated features and trusting the extrapolated shape.'
    ],
    related: ['ice-plots', 'ale-plots', 'permutation-importance', 'shap', 'global-vs-local', 'gradient-boosting'],
    next: ['ice-plots', 'ale-plots'],
    nextText: 'ICE plots show per-row curves; ALE fixes PDP’s problem with correlated features.',
  },

  'ale-plots': {
    summary: 'Accumulated Local Effects: an alternative to PDP that measures feature effects using only small local changes within realistic data, so it stays valid with correlated features.',
    simple: 'PDP sets a feature to every grid value for every row, which creates impossible combinations when features are correlated (a 1-room flat with 3,000 sq ft). ALE avoids this. It splits the feature into small intervals, and for the rows that actually fall in each interval, it measures how much the prediction changes when the feature moves from the interval’s lower edge to its upper edge. These local differences are averaged and then added up (accumulated) across intervals to draw the curve.',
    why: 'With correlated features, PDP mixes the feature’s own effect with the model’s behaviour on unrealistic inputs, producing misleading curves. ALE only uses rows near each value and only small changes, so it never leaves the data distribution, and taking differences removes the effect of the correlated partner. It is also faster than PDP.',
    how: [
      'Split feature j into K intervals using quantiles (so each has similar row counts).',
      'For rows in interval k, compute f(upper edge, other features) − f(lower edge, other features).',
      'Average these differences within each interval → local effect.',
      'Accumulate (cumulative sum) the local effects across intervals.',
      'Centre the curve so its average over the data is zero.',
      'Plot; read values as the effect relative to the average prediction.'
    ],
    whenToUse: [
      'Features that are correlated with others',
      'Global effect shapes for any black-box model',
      'When PDP and domain knowledge disagree and you suspect extrapolation'
    ],
    whenToAvoid: [
      'Categorical features without a natural order (interval ordering becomes arbitrary)',
      'Very small datasets where intervals contain only a few rows',
      'When you need per-instance curves (use ICE)'
    ],
    pros: [
      'Unbiased by correlated features',
      'Stays within the data distribution',
      'Faster than PDP',
      'Centred, so effects are easy to compare'
    ],
    cons: [
      'Harder to explain than PDP',
      'Depends on the number of intervals',
      'Not in scikit-learn (manual code or a library such as PyALE / alibi)',
      'Interpretation is “effect within interval”, which can be unstable with sparse data'
    ],
    math: {
      formulas: [
        { label: 'Uncentred ALE', tex: String.raw`\tilde f_j(x) = \sum_{k=1}^{k_j(x)} \frac{1}{n_k}\sum_{i:\,x_j^{(i)} \in N_k} \Big[\hat f\big(z_{k}, x_{-j}^{(i)}\big) - \hat f\big(z_{k-1}, x_{-j}^{(i)}\big)\Big]` },
        { label: 'Centred ALE', tex: String.raw`\hat f_{j,\text{ALE}}(x) = \tilde f_j(x) - \frac{1}{n}\sum_{i=1}^{n}\tilde f_j\big(x_j^{(i)}\big)` }
      ],
      symbols: [['N_k', 'k-th interval of feature j, with edges z_{k-1} and z_k'], ['n_k', 'number of rows in interval k'], ['x_{-j}^{(i)}', 'all other features of row i'], ['k_j(x)', 'index of the interval containing x']],
      notes: 'Using differences of predictions for real rows is what removes the influence of correlated features.',
    },
    example: 'A property model in Bengaluru uses carpet area and number of bedrooms (r = 0.88). The PDP for bedrooms shows price falling for 4+ bedrooms because it evaluates tiny flats with 5 bedrooms. The ALE plot shows a modest positive effect, matching broker intuition.',
    code: String.raw`import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence

rng = np.random.default_rng(42)
n = 2000
x1 = rng.uniform(0, 1, n)
x2 = x1 + rng.normal(0, 0.05, n)            # strongly correlated with x1
y = x1 + x2 ** 2 + rng.normal(0, 0.05, n)    # true effect of x1 is linear, slope 1
X = np.column_stack([x1, x2])
model = RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=42).fit(X, y)

def ale_1d(model, X, j, bins=10):
    edges = np.quantile(X[:, j], np.linspace(0, 1, bins + 1))
    idx = np.clip(np.digitize(X[:, j], edges[1:-1]), 0, bins - 1)
    effects = np.zeros(bins)
    for k in range(bins):
        rows = X[idx == k]
        lo, hi = rows.copy(), rows.copy()
        lo[:, j], hi[:, j] = edges[k], edges[k + 1]
        effects[k] = (model.predict(hi) - model.predict(lo)).mean()
    ale = np.concatenate([[0], np.cumsum(effects)])
    return edges, ale - ale.mean()

edges, ale = ale_1d(model, X, 0)
pdp = partial_dependence(model, X, [0], grid_resolution=5)
print("ALE slope for x1 :", round((ale[-1] - ale[0]) / (edges[-1] - edges[0]), 2), "(true slope 1.0)")
print("PDP grid:", pdp["grid_values"][0].round(2))
print("PDP avg :", pdp["average"][0].round(2))`,
    output: 'Prints an ALE slope for x1 of about 0.85 (close to the true 1.0; the forest gives some credit to x2) while the PDP rises only from about 0.6 to 1.1 — a slope near 0.5 that flattens at the top — because it evaluates impossible (x1, x2) combinations.',
    pitfalls: [
      'Using too many intervals, so each contains very few rows and the curve is noisy.',
      'Reading ALE values as absolute predictions — they are centred effects.',
      'Applying ALE to unordered categories without defining a sensible order.'
    ],
    related: ['partial-dependence', 'ice-plots', 'multicollinearity', 'explainability-limitations', 'shap'],
    next: ['shap', 'global-vs-local'],
    nextText: 'For per-prediction explanations that also aggregate to global views, use SHAP.',
  },

  's10-local': {
    summary: 'Methods that explain one individual prediction: SHAP values, LIME and ICE curves.',
    simple: 'Local explanations answer “why did the model say this for this row?” They break one prediction into contributions from each feature, or show how that row’s prediction would change if one feature changed. They power reason codes for declined loans, case reviews by fraud analysts and debugging of strange predictions.',
  },

  shap: {
    summary: 'SHAP explains a prediction by splitting it into additive feature contributions (Shapley values from game theory) that sum to prediction minus average prediction.',
    simple: 'Imagine the features as players in a team who together produce the prediction. SHAP asks how to fairly share the “payout” (this prediction minus the average prediction) among them. It averages each feature’s marginal contribution over all possible orders in which features could be added. The result is one number per feature per row: positive pushes the prediction up, negative pushes it down, and they add up exactly to the prediction. For tree models, TreeExplainer computes exact values quickly.',
    why: 'Earlier local methods gave explanations that were inconsistent or did not add up. Shapley values are the unique attribution satisfying fairness properties: contributions sum to the prediction (efficiency), identical features get identical credit (symmetry), and an unused feature gets zero (dummy). SHAP also aggregates naturally: averaging |SHAP| over rows gives a global importance consistent with local explanations.',
    how: [
      'Train the model; pick a background (reference) dataset — the training data or a sample of it.',
      'Choose an explainer: TreeExplainer for tree models (fast, exact), LinearExplainer for linear, KernelExplainer/Explainer for anything else (slower, approximate).',
      'Compute SHAP values for the rows you want to explain.',
      'Check additivity: base value + sum of SHAP values = model output (in the model’s output space, e.g. log-odds for some classifiers).',
      'Local: show a waterfall/force plot for one row. Global: mean |SHAP| bar chart and beeswarm/summary plot.',
      'Map top contributions to human-readable reason codes for business users.'
    ],
    whenToUse: [
      'Explaining individual predictions of tree ensembles (XGBoost, LightGBM, random forest)',
      'Reason codes for credit, insurance and fraud decisions',
      'Global importance consistent with local explanations',
      'Debugging surprising predictions'
    ],
    whenToAvoid: [
      'Very large models/data with KernelExplainer (very slow)',
      'Strongly correlated features when you need causal-style statements (credit is split in ways that depend on the background data)',
      'Audiences that need a simple rule rather than a list of contributions'
    ],
    pros: [
      'Solid theoretical foundation (Shapley values)',
      'Contributions add up exactly to the prediction',
      'Local and global views in one framework',
      'Fast, exact algorithm for trees'
    ],
    cons: [
      'Model-agnostic versions are slow',
      'Values depend on the background dataset',
      'Correlated features make attributions hard to interpret',
      'Explains the model, not the real world (not causal)'
    ],
    math: {
      formulas: [
        { label: 'Shapley value of feature j', tex: String.raw`\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[f\big(S \cup \{j\}\big) - f(S)\Big]` },
        { label: 'Additivity (local accuracy)', tex: String.raw`f(x) = \phi_0 + \sum_{j=1}^{|F|} \phi_j` }
      ],
      symbols: [['F', 'set of all features'], ['S', 'a subset (coalition) of features not containing j'], ['f(S)', 'expected model output when only the features in S are known'], [String.raw`\phi_0`, 'base value: the average model output over the background data']],
      notes: 'The weight |S|!(|F|−|S|−1)!/|F|! is the fraction of feature orderings in which exactly the features in S come before j.',
    },
    example: 'A home-loan applicant in Chennai receives a default probability of 0.31 versus a portfolio average of 0.12. SHAP shows: EMI-to-income 0.62 → +0.11, two missed credit-card payments → +0.07, self-employed for 1 year → +0.04, owns property → −0.03. The underwriter can explain the decision and the applicant knows what to improve.',
    code: String.raw`import numpy as np
import shap
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42).fit(X_tr, y_tr)

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_te.iloc[:50])            # shape (50, 10)
base = float(np.ravel(explainer.expected_value)[0])

row = 0
print(f"Base value (avg prediction): {base:.1f}")
print(f"Prediction for row {row}: {model.predict(X_te.iloc[[row]])[0]:.1f}")
print(f"Base + sum(SHAP):          {base + sv[row].sum():.1f}")
contrib = sorted(zip(X.columns, sv[row]), key=lambda t: -abs(t[1]))[:4]
print("Top contributions:", [(f, round(float(v), 1)) for f, v in contrib])

global_imp = np.abs(sv).mean(axis=0)
print("Global mean |SHAP|:", dict(sorted(zip(X.columns, global_imp.round(1).tolist()), key=lambda t: -t[1])[:4]))`,
    output: 'Prints the base value, the prediction for one patient and the base plus the sum of SHAP values (they match), the four largest contributions for that patient (e.g. bmi, s5), and the global mean |SHAP| ranking over 50 rows.',
    pitfalls: [
      'Forgetting that classifier SHAP values may be in log-odds, not probability.',
      'Using a tiny or unrepresentative background dataset.',
      'Reading SHAP values as “what would happen if we changed this feature” (they are attributions, not interventions).'
    ],
    related: ['lime', 'permutation-importance', 'global-vs-local', 'xgboost', 'random-forest', 'explainability-limitations'],
    next: ['lime', 'fairness-bias-analysis'],
    nextText: 'LIME is a faster, approximate alternative; then check fairness across groups.',
  },

  lime: {
    summary: 'LIME explains one prediction by sampling perturbed points around it and fitting a simple, weighted linear model that mimics the black box locally.',
    simple: 'LIME (Local Interpretable Model-agnostic Explanations) zooms in on one prediction. It creates many slightly changed copies of the row, asks the black-box model to predict each one, and weights the copies by how close they are to the original. Then it fits a small linear model to those weighted points. The linear model’s coefficients say which features pushed this particular prediction up or down near this point.',
    why: 'Complex models are not globally linear, but almost any smooth function looks roughly linear if you zoom in far enough. LIME uses that idea to give a quick, intuitive, model-agnostic explanation that works for tabular data, text (which words mattered) and images (which super-pixels mattered).',
    how: [
      'Pick the instance x to explain.',
      'Generate perturbed samples z around x (for tabular data, sampled from training-data statistics).',
      'Get black-box predictions f(z) for each sample.',
      'Weight samples with a proximity kernel π_x(z) — closer samples count more.',
      'Fit a sparse linear model g (e.g. top-K features) to f(z) using these weights.',
      'Report g’s coefficients as the explanation; check its local fit (score) to see how faithful it is.'
    ],
    whenToUse: [
      'Quick local explanations for any black-box model',
      'Text classifiers (highlight influential words) and image models',
      'When SHAP is too slow for the model type'
    ],
    whenToAvoid: [
      'When explanations must be stable and reproducible (results vary with random sampling)',
      'Regulated decisions requiring theoretically grounded attributions (prefer SHAP)',
      'Strong non-linearity at the point of interest, where a local line fits poorly'
    ],
    pros: [
      'Model-agnostic and intuitive',
      'Works for tabular, text and image data',
      'Short, sparse explanations',
      'Fast relative to model-agnostic SHAP'
    ],
    cons: [
      'Explanations can change between runs',
      'Sensitive to kernel width and sampling strategy',
      'Perturbed samples may be unrealistic',
      'No guarantee contributions add up to the prediction'
    ],
    math: {
      formulas: [
        { label: 'LIME objective', tex: String.raw`\xi(x) = \arg\min_{g \in G}\ \mathcal{L}(f, g, \pi_x) + \Omega(g)` },
        { label: 'Locally weighted loss', tex: String.raw`\mathcal{L}(f, g, \pi_x) = \sum_{z} \pi_x(z)\,\big(f(z) - g(z')\big)^2, \qquad \pi_x(z) = \exp\!\Big(-\frac{D(x,z)^2}{\sigma^2}\Big)` }
      ],
      symbols: [['f', 'the black-box model'], ['g', 'simple interpretable model (sparse linear) from family G'], [String.raw`\pi_x(z)`, 'proximity weight of sample z to x'], [String.raw`\Omega(g)`, 'complexity penalty (e.g. number of non-zero coefficients)'], [String.raw`\sigma`, 'kernel width'], ["z'", 'interpretable representation of z']],
      notes: 'The trade-off: g must be faithful near x (small loss) yet simple enough to read (small Ω).',
    },
    example: 'A customer-support classifier labels a ticket "payment failure" with probability 0.92. LIME highlights the words "UPI", "debited" and "not received" as positive and "delivery" as negative, helping the support lead verify the model is reading the right cues.',
    code: String.raw`# pip install lime   (not executed here; shown for reference)
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)

explainer = LimeTabularExplainer(X_tr, feature_names=list(data.feature_names),
                                 class_names=list(data.target_names),
                                 mode="classification", random_state=42)
exp = explainer.explain_instance(X_te[0], model.predict_proba, num_features=5,
                                 num_samples=2000)
print("Predicted proba:", model.predict_proba(X_te[:1]).round(3))
for rule, weight in exp.as_list():
    print(f"{rule:40s} {weight:+.3f}")
print("Local surrogate R^2:", round(exp.score, 3))`,
    output: 'Prints the predicted class probabilities for the first test case, the five feature conditions LIME found most influential (e.g. "worst area <= 515.0  +0.12") with signed weights, and the R² of the local linear surrogate.',
    pitfalls: [
      'Not fixing random_state, so explanations change each run.',
      'Ignoring the surrogate’s local fit score — a poor fit means an unreliable explanation.',
      'Treating discretised rules like "income <= 30000" as the model’s actual decision rule.'
    ],
    related: ['shap', 'ice-plots', 'global-vs-local', 'explainability-limitations', 'text-features'],
    next: ['ice-plots', 'explainability-limitations'],
    nextText: 'ICE plots give another local view: how one row’s prediction changes as a feature varies.',
  },

  'ice-plots': {
    summary: 'Individual Conditional Expectation plots draw one curve per row, showing how that row’s prediction changes as one feature varies — the per-instance version of PDP.',
    simple: 'A PDP shows the average curve; ICE shows all the individual curves behind it. For each row, keep every feature fixed except one, sweep that one across a grid and plot the predictions. If all lines are parallel, the feature acts the same for everyone and the PDP is a good summary. If lines cross or go in different directions, the feature interacts with others, and the average hides that.',
    why: 'Averages can lie: if a discount increases purchase probability for price-sensitive customers and decreases it for premium customers (who see discounts as low quality), the PDP may look flat. ICE exposes such heterogeneity and interactions and lets you inspect how one specific customer would respond.',
    how: [
      'Pick a feature and a grid of values.',
      'For each row, replace the feature with each grid value and predict → one curve per row.',
      'Plot all curves (subsample if many rows) with the PDP overlaid (kind="both").',
      'Use centred ICE (centered=True) to anchor all curves at the first grid value, making differences in shape easier to see.',
      'Colour curves by another feature to identify which interaction causes divergence.'
    ],
    whenToUse: [
      'Checking whether a PDP average hides heterogeneous effects',
      'Spotting interactions',
      '“What-if” analysis for a specific customer'
    ],
    whenToAvoid: [
      'Correlated features (same unrealistic-combination problem as PDP)',
      'Thousands of rows without subsampling (unreadable plot)'
    ],
    pros: [
      'Reveals heterogeneity hidden by PDP',
      'Intuitive per-instance what-if view',
      'Built into scikit-learn'
    ],
    cons: [
      'Cluttered with many rows',
      'One feature at a time',
      'Extrapolates with correlated features'
    ],
    math: {
      formulas: [{ label: 'ICE curve of row i', tex: String.raw`\hat f^{(i)}_S(x_S) = \hat f\big(x_S,\ x_C^{(i)}\big)` }],
      symbols: [['x_S', 'feature being varied'], ['x_C^{(i)}', 'row i’s other features (kept fixed)']],
      notes: 'The PDP is simply the average of all ICE curves.',
    },
    example: 'For an e-commerce conversion model, the PDP of discount % is nearly flat. ICE curves split into two bundles: for first-time buyers, conversion rises from 4% to 11% as the discount goes from 0 to 30%; for luxury-segment customers it falls slightly. The marketing team targets discounts to first-time buyers only.',
    code: String.raw`import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

rng = np.random.default_rng(42)
n = 600
discount = rng.uniform(0, 30, n)
premium = rng.integers(0, 2, n)                  # 1 = premium customer
conv = np.where(premium == 1, 8 - 0.05 * discount, 4 + 0.25 * discount) + rng.normal(0, 0.5, n)
X = np.column_stack([discount, premium])
model = GradientBoostingRegressor(random_state=42).fit(X, conv)

res = partial_dependence(model, X, features=[0], kind="both", grid_resolution=4)
ice = res["individual"][0]                       # (n_rows, n_grid)
print("Grid:", res["grid_values"][0].round(1))
print("PDP (average):", res["average"][0].round(2))
print("ICE premium row:", ice[premium == 1][0].round(2))
print("ICE regular row:", ice[premium == 0][0].round(2))

PartialDependenceDisplay.from_estimator(model, X, [0], kind="both", centered=True,
                                        subsample=50, random_state=42).figure_.savefig("ice.png")`,
    output: 'Prints the discount grid, a PDP that rises only moderately, and two ICE curves — falling for a premium customer and rising steeply for a regular customer — then saves a centred ICE plot with 50 curves.',
    pitfalls: [
      'Plotting every row of a large dataset — subsample.',
      'Forgetting that ICE curves for correlated features include impossible inputs.',
      'Concluding “no effect” from a flat PDP without looking at ICE.'
    ],
    related: ['partial-dependence', 'ale-plots', 'interaction-features', 'shap', 'global-vs-local'],
    next: ['global-vs-local'],
    nextText: 'Step back and compare global and local explanation strategies.',
  },

  's10-principles': {
    summary: 'Principles for using explanations responsibly: global vs local scope, transparency, known limitations and fairness.',
    simple: 'Explanation tools are powerful but easy to misuse. This group covers when to use global or local views, the difference between inherently transparent models and post-hoc explanations, the limits of explainability, and how to check that a model treats groups of people fairly.',
  },

  'global-vs-local': {
    summary: 'Global explanations describe the model’s behaviour across all data; local explanations describe why it made one specific prediction.',
    simple: 'Global: “Across all customers, the model relies mostly on payment history and utilisation.” Local: “This customer was scored high-risk mainly because of three recent missed payments.” Both are needed. Global views validate the model and inform policy; local views justify decisions and help debug individual errors. A feature can be globally minor yet locally decisive for a rare case.',
    why: 'Mixing the two leads to wrong conclusions: a global importance chart cannot tell a rejected applicant why they were rejected, and a handful of local explanations cannot certify that a model is sound. Understanding the scope of each method lets you pick the right tool and communicate honestly.',
    how: [
      'Global tools: coefficients, permutation importance, PDP, ALE, mean |SHAP|.',
      'Local tools: SHAP values for one row, LIME, ICE curve for one row, counterfactual “what would need to change”.',
      'Bridge: aggregate local SHAP values (mean |SHAP|, beeswarm) to get a global view consistent with local ones.',
      'Use global explanations in model reviews and documentation.',
      'Use local explanations in decision workflows, appeals and error analysis.'
    ],
    whenToUse: [
      'Global: model validation, stakeholder sign-off, leakage detection',
      'Local: reason codes, case reviews, debugging individual errors',
      'Both: regulated domains requiring governance and individual explanations'
    ],
    whenToAvoid: [
      'Answering individual “why” questions with global charts',
      'Generalising from a few local explanations',
      'Treating either as causal evidence'
    ],
    pros: [
      'Clear framework for choosing methods',
      'Combining both gives a complete picture',
      'Local explanations aggregate into global ones with SHAP'
    ],
    cons: [
      'Global summaries hide subgroup behaviour',
      'Local explanations can be unstable and costly at scale',
      'Two views can appear to contradict each other'
    ],
    example: 'A credit-card approval model: globally, utilisation and payment history account for 55% of mean |SHAP|. Locally, a young applicant with no history was declined mainly because of "thin credit file" — a feature that is minor globally but decisive for new-to-credit customers, prompting a separate policy for them.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
n = 500
X = pd.DataFrame({"payment_delays": rng.poisson(1, n),
                  "utilisation": rng.uniform(0, 1, n),
                  "rare_flag": (rng.random(n) < 0.02).astype(int)})
y = 3 * X.payment_delays + 20 * X.utilisation + 40 * X.rare_flag + rng.normal(0, 2, n)
model = LinearRegression().fit(X, y)

# For a linear model, contribution of feature j for row i = w_j * (x_ij - mean_j)
contrib = (X - X.mean()) * model.coef_
print("GLOBAL mean |contribution|:")
print(contrib.abs().mean().round(2).to_string())

row = X.index[X.rare_flag == 1][0]
print(f"\nLOCAL contributions for row {row} (rare_flag=1):")
print(contrib.loc[row].round(2).to_string())`,
    output: 'Globally, utilisation and payment delays have the largest mean absolute contribution and rare_flag is small (it is rarely 1); for a row where rare_flag = 1, that feature contributes about +39 points and dominates the local explanation.',
    pitfalls: [
      'Presenting a global bar chart as the reason for an individual decision.',
      'Ignoring rare-but-decisive features because they look unimportant globally.',
      'Not checking explanations on subgroups.'
    ],
    related: ['dec-explain', 'feature-importance', 'shap', 'lime', 'partial-dependence', 'ice-plots'],
    next: ['model-transparency'],
    nextText: 'Next, consider whether a transparent model would avoid the need for post-hoc explanations.',
  },

  'model-transparency': {
    summary: 'How directly humans can understand a model’s logic: intrinsically interpretable (glass-box) models versus black boxes explained after the fact.',
    simple: 'Some models are transparent by design: a shallow decision tree, a scorecard, or a linear model with a few features can be read and checked completely by a person. Others — large ensembles, neural networks — are black boxes that need post-hoc explanation tools. Transparency is a spectrum, and sometimes a slightly less accurate glass-box model is the better business choice.',
    why: 'Post-hoc explanations are approximations of a model, and they can be wrong or misleading. A transparent model’s explanation is the model itself, so it can be audited, debugged and defended easily. In high-stakes or regulated decisions, transparency can matter more than the last 1% of accuracy.',
    how: [
      'Start with an interpretable baseline (logistic regression, shallow tree, rule list, GAM-like model).',
      'Train the best black-box model and compare performance on the same validation scheme.',
      'If the gap is small relative to the business value, prefer the transparent model.',
      'If the black box is needed, document why and add post-hoc explanations, monitoring and human review.',
      'Publish a model card: purpose, data, performance, limitations and explanation approach.'
    ],
    whenToUse: [
      'Regulated decisions (lending, insurance, hiring, healthcare)',
      'When users or auditors must understand every decision path',
      'When the accuracy gap to black-box models is small'
    ],
    whenToAvoid: [
      'Perception tasks (images, audio, raw text) where interpretable models perform far worse',
      'Over-simplifying to the point of unacceptable accuracy loss'
    ],
    pros: [
      'Explanation is exact, not approximate',
      'Easier auditing, debugging and stakeholder trust',
      'Simpler to deploy and monitor',
      'Supports regulatory compliance'
    ],
    cons: [
      'Often somewhat lower accuracy on complex data',
      'Transparent models with many features or deep trees stop being readable',
      'Requires more feature engineering to compete'
    ],
    example: 'A cooperative bank compares a 4-level decision tree (AUC 0.78) with gradient boosting (AUC 0.80) for gold-loan defaults. The tree’s rules (e.g. "loan-to-value > 75% and gold purity < 20 carat → high risk") can be printed in the credit policy manual, so the bank deploys the tree.',
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

data = load_breast_cancer()
X, y = data.data, data.target

glass = DecisionTreeClassifier(max_depth=3, random_state=42)
black = RandomForestClassifier(n_estimators=200, random_state=42)
for name, m in [("depth-3 tree", glass), ("random forest", black)]:
    print(f"{name:14s} CV ROC-AUC = {cross_val_score(m, X, y, cv=5, scoring='roc_auc').mean():.3f}")

glass.fit(X, y)
print("\nThe whole glass-box model:")
print(export_text(glass, feature_names=list(data.feature_names), decimals=1))`,
    output: 'Shows the depth-3 tree with ROC-AUC around 0.91 versus the random forest around 0.99, then prints the full set of tree rules (e.g. "worst radius <= 16.8 → …"), which a human can read end to end.',
    pitfalls: [
      'Assuming a model is transparent just because it is a tree or linear (50 features or depth 20 are not readable).',
      'Not measuring the actual accuracy cost of transparency.',
      'Using post-hoc explanations as if they were exact descriptions of a black box.'
    ],
    related: ['decision-tree', 'logistic-regression', 'coefficients-interpretation', 'explainability-limitations', 'model-governance', 'baseline-model'],
    next: ['explainability-limitations'],
    nextText: 'Understand what post-hoc explanation methods cannot tell you.',
  },

  'explainability-limitations': {
    summary: 'Explanations describe the model, not the world; they can be unstable, misled by correlated features, and are not proof of causation or fairness.',
    simple: 'Explanation tools are helpful but not oracles. They show what a model uses, not what causes the outcome in reality. Correlated features can split or hide importance. Different methods (and different runs of the same method) can disagree. And a convincing explanation can create false confidence in a flawed model. Treat explanations as evidence to investigate, not final truth.',
    why: 'Teams increasingly rely on SHAP charts and importance plots to sign off models and justify decisions. Knowing the failure modes prevents wrong business actions (e.g. changing a policy based on a non-causal feature), missed bias, and misleading reason codes given to customers.',
    how: [
      'Remember correlation ≠ causation: a feature can be important because it is a proxy for the true cause.',
      'Check correlated feature groups: shuffle or explain them together.',
      'Compare at least two explanation methods and several random seeds; investigate disagreements.',
      'Verify explanations on held-out data and on important subgroups.',
      'Be aware that explanations can be gamed or manipulated — use them alongside proper testing, not instead of it.',
      'For decisions about people, combine explanations with fairness metrics and human review.'
    ],
    whenToUse: [
      'Every time explanations are used to make decisions or claims',
      'Model reviews and audits',
      'Writing customer-facing reason codes'
    ],
    whenToAvoid: [
      'Do not let these caveats stop you from explaining models — use them to interpret results correctly'
    ],
    pros: [
      'Prevents over-confident or causal misreadings',
      'Improves the quality of model reviews',
      'Encourages robust, multi-method analysis'
    ],
    cons: [
      'Adds analysis effort',
      'Can leave stakeholders with less clear-cut answers',
      'No single method resolves all limitations'
    ],
    example: 'An ice-cream chain’s sales model shows "sunscreen sales in nearby pharmacy" as a top feature. Marketing proposes subsidising sunscreen. The analyst points out both are driven by temperature — the feature is a proxy, not a cause, and the subsidy would not raise ice-cream sales.',
    code: String.raw`import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 2000
temp = rng.normal(30, 5, n)
other = rng.normal(0, 1, n)
y = 2 * temp + other + rng.normal(0, 1, n)

def perm_imp(X, names):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
    m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1).fit(X_tr, y_tr)
    r = permutation_importance(m, X_te, y_te, n_repeats=5, random_state=42)
    return dict(zip(names, r.importances_mean.round(2).tolist()))

print("Without duplicate:", perm_imp(np.column_stack([temp, other]), ["temp", "other"]))
temp_copy = temp + rng.normal(0, 0.1, n)            # a proxy almost identical to temp
print("With proxy copy:  ", perm_imp(np.column_stack([temp, temp_copy, other]),
                                     ["temp", "temp_proxy", "other"]))`,
    output: 'Without the proxy, temp has a large permutation importance. After adding a near-copy, importance is split and each of temp and temp_proxy looks far less important than temp did alone — even though temperature is the true driver.',
    pitfalls: [
      'Turning feature importance into business interventions without causal reasoning.',
      'Concluding a model is fair because a protected attribute has low importance.',
      'Trusting a single explanation run.'
    ],
    related: ['multicollinearity', 'permutation-importance', 'shap', 'fairness-bias-analysis', 'model-transparency', 'data-leakage'],
    next: ['fairness-bias-analysis'],
    nextText: 'Fairness requires its own measurements beyond explanations.',
  },

  'fairness-bias-analysis': {
    summary: 'Measuring whether a model’s decisions or errors differ unfairly across groups (gender, region, age…) using metrics like demographic parity and equal opportunity.',
    simple: 'A model can be accurate overall yet systematically worse for some group — approving fewer women with the same repayment ability, or making more errors for rural customers. Fairness analysis compares selection rates and error rates across groups. Removing the sensitive column is not enough, because other features (pincode, college, shopping patterns) can act as proxies.',
    why: 'Biased models harm people, damage trust and can break laws and regulations on discrimination and responsible AI. Historical data often encodes past bias, which models learn and amplify. Measuring fairness makes these issues visible so they can be fixed before deployment and monitored afterwards.',
    how: [
      'Identify sensitive attributes and relevant groups with legal and domain experts.',
      'Collect group labels for evaluation (even if they are not model inputs).',
      'Compute per-group metrics: selection rate, TPR (recall), FPR, precision, calibration.',
      'Compare with fairness criteria: demographic parity (equal selection rates), equal opportunity (equal TPR), equalised odds (equal TPR and FPR).',
      'Use the disparate impact ratio (lowest ÷ highest selection rate); below 0.8 is a common red flag (the “four-fifths rule”).',
      'Mitigate: fix data/labels, remove proxies, re-weight, use group-aware thresholds where legally allowed, then re-measure; monitor in production.'
    ],
    whenToUse: [
      'Any model making or influencing decisions about people (credit, hiring, insurance, healthcare, policing)',
      'Before deployment and periodically in production',
      'When training data reflects historical decisions'
    ],
    whenToAvoid: [
      'Never skip it for people-impacting models; for purely physical/technical systems it may not apply',
      'Do not optimise a single fairness metric blindly — some criteria are mathematically incompatible'
    ],
    pros: [
      'Makes hidden disparities measurable',
      'Supports legal compliance and trust',
      'Often reveals data quality problems',
      'Simple metrics are easy to compute'
    ],
    cons: [
      'Requires sensitive attribute data, which may be hard to obtain',
      'Different fairness definitions conflict',
      'Mitigation may reduce overall accuracy',
      'Fairness is partly a policy question, not just a technical one'
    ],
    math: {
      formulas: [
        { label: 'Demographic parity difference', tex: String.raw`\Delta_{DP} = P(\hat Y = 1 \mid A = a) - P(\hat Y = 1 \mid A = b)` },
        { label: 'Disparate impact ratio', tex: String.raw`DI = \frac{P(\hat Y = 1 \mid A = \text{unprivileged})}{P(\hat Y = 1 \mid A = \text{privileged})}` },
        { label: 'Equal opportunity difference', tex: String.raw`\Delta_{EO} = P(\hat Y = 1 \mid Y = 1, A = a) - P(\hat Y = 1 \mid Y = 1, A = b)` }
      ],
      symbols: [['A', 'sensitive attribute (group)'], [String.raw`\hat Y`, 'model decision'], ['Y', 'true outcome']],
      notes: 'When base rates differ between groups, demographic parity and equalised odds generally cannot both hold.',
    },
    example: 'A lending app finds approval rates of 42% for men and 29% for women: DI = 0.69, below 0.8. Among applicants who actually repaid, the model approved 81% of men but only 66% of women (equal-opportunity gap 15 points). The cause is a "years of formal employment" feature that penalises women with career breaks; replacing it with repayment-capacity features cuts the gap to 4 points.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 4000
gender = rng.choice(["M", "F"], n)
capacity = rng.normal(0, 1, n)                                  # true repayment ability
formal_years = capacity + np.where(gender == "F", -1.0, 0) + rng.normal(0, 0.5, n)  # biased proxy
repaid = (capacity + rng.normal(0, 0.7, n) > 0).astype(int)

X = pd.DataFrame({"formal_years": formal_years})                # gender NOT used as input
X_tr, X_te, y_tr, y_te, g_tr, g_te = train_test_split(X, repaid, gender, random_state=42)
pred = LogisticRegression().fit(X_tr, y_tr).predict(X_te)

df = pd.DataFrame({"g": g_te, "y": y_te, "pred": pred})
rates = df.groupby("g").apply(lambda d: pd.Series({
    "selection_rate": d.pred.mean(),
    "TPR": d.loc[d.y == 1, "pred"].mean()}), include_groups=False)
print(rates.round(3))
print("Disparate impact (F/M):", round(rates.loc["F", "selection_rate"] / rates.loc["M", "selection_rate"], 3))
print("Equal-opportunity gap :", round(rates.loc["M", "TPR"] - rates.loc["F", "TPR"], 3))`,
    output: 'Shows clearly lower selection rate and TPR for group F even though gender is not a model input, a disparate impact ratio well below 0.8, and a sizeable equal-opportunity gap — caused by the biased proxy feature.',
    pitfalls: [
      'Assuming that dropping the sensitive attribute makes the model fair (proxies remain).',
      'Reporting only overall accuracy and ignoring per-group error rates.',
      'Choosing a fairness metric without involving legal, policy and domain stakeholders.'
    ],
    related: ['fairness-evaluation', 'explainability-limitations', 'model-governance', 'threshold-tuning', 'shap', 'business-metric-alignment'],
    next: ['s11'],
    nextText: 'With behaviour understood and fairness checked, move on to deployment — and keep monitoring these metrics in production.',
  },
};
