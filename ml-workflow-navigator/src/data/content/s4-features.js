// Stage 4 — Feature engineering + filter-based feature selection
export default {
  s4: {
    summary: 'Turn cleaned columns into informative features, then keep only the ones that genuinely help the model.',
    simple: 'After cleaning, your columns are correct but not necessarily useful. Feature engineering creates new columns that expose the patterns a model needs — ratios, aggregates, interactions, domain signals. Feature selection then removes columns that are useless, redundant or risky. Together they often improve a model more than switching algorithms does.',
    why: 'Most algorithms can only learn patterns that are reachable from the inputs you give them: a linear model cannot invent "EMI divided by income" on its own, and a tree needs many splits to approximate it. Good features make the signal easy to find, which improves accuracy, training speed and interpretability. Removing irrelevant or duplicated features reduces overfitting, cost and the attack surface for data leakage.',
    how: [
      'Revisit the business problem and EDA findings: list hypotheses about what drives the target (e.g. "customers who reduce order frequency churn").',
      'Engineer candidate features: mathematical transforms, ratios, group-by aggregates, interactions, date/time and domain-specific signals.',
      'Check every new feature for leakage: could it be computed at prediction time using only past information?',
      'Wrap all learned transformations (scalers, encoders, selectors) in a scikit-learn Pipeline so they are fitted only on training folds.',
      'Screen features cheaply with filter methods (variance, correlation, mutual information) to drop obvious junk.',
      'If needed, pick a final subset with wrapper (RFE, sequential selection) or embedded (Lasso, tree importance) methods, evaluated with cross-validation.',
      'Check for redundancy and multicollinearity (correlation matrix, VIF) and decide whether to drop, combine or reduce dimensions with PCA.',
      'Record the final feature list and its definitions so training and serving compute features identically.'
    ],
    example: 'A Bengaluru lending startup starts with 25 raw columns (income, loan amount, tenure, bureau score…). Adding EMI-to-income ratio, number of loan enquiries in the last 90 days and average monthly balance lifts ROC-AUC from 0.71 to 0.78. Dropping 6 near-duplicate bureau fields leaves AUC unchanged but halves scoring latency.',
    pitfalls: [
      'Computing aggregates or target statistics on the full dataset before splitting — the validation score becomes optimistic.',
      'Selecting features on all data, then cross-validating only the model — the selection step leaks information.',
      'Creating hundreds of features without checking that serving systems can compute them in production.'
    ],
    related: ['feature-engineering-overview', 'dec-feature-selection', 'dec-multicollinearity', 'data-leakage', 'sklearn-pipeline', 'column-transformer'],
    next: ['s5'],
    nextText: 'With a feature set defined, the next step is to split the data and design a validation scheme that measures it honestly.',
  },

  's4-engineering': {
    summary: 'Techniques for creating new, more informative columns from existing data and domain knowledge.',
    simple: 'Feature engineering means building new columns that make patterns obvious to a model. It ranges from simple maths (logs, ratios, products) to business-specific signals (days since last purchase, festive-season flag). Start with hypotheses from EDA and domain experts, then test whether each feature improves validation scores.',
  },

  'feature-engineering-overview': {
    summary: 'Creating new input columns from raw data so that the patterns which drive the target become easy for a model to learn.',
    simple: 'Raw data is recorded for operations, not for machine learning. Feature engineering is the craft of reshaping it into inputs that directly express what matters: instead of "loan amount" and "income" separately, you give the model "loan amount as a share of income". A good feature often captures a piece of human knowledge the model could not discover from a limited number of rows. It is usually the single biggest lever on model quality for tabular data.',
    why: 'Models learn from correlations in the columns you provide. If the true driver is a combination, a change over time or a group-level behaviour, the model must approximate it from scratch — linear models often cannot, and trees need many splits and lots of data. Engineering the feature explicitly reduces the amount of data and model complexity needed, which lowers overfitting and makes the model easier to explain.',
    how: [
      'Write down hypotheses: "what would a domain expert look at to predict this target?"',
      'For each hypothesis, design a feature that can be computed from information available at prediction time.',
      'Use simple families first: transforms (log, square root), ratios, differences, counts, group-by aggregates, date parts.',
      'Implement the features as code (functions or scikit-learn transformers) so training and serving share one definition.',
      'Compare cross-validated scores with and without each feature group; keep what helps.',
      'Document each feature: definition, source tables, refresh frequency and owner.'
    ],
    whenToUse: [
      'Tabular problems where domain knowledge suggests combinations or behaviours the raw columns hide',
      'Linear or distance-based models that cannot create interactions on their own',
      'Small or medium datasets where the model cannot learn complex patterns from data alone',
      'When you need explainable inputs that business users recognise ("debt-to-income")'
    ],
    whenToAvoid: [
      'Raw images, audio or long text where pre-trained representations usually beat hand-made features',
      'Features that cannot be computed in production in time for the prediction',
      'When you are adding features blindly without validating them — it inflates dimensionality and overfitting risk'
    ],
    pros: [
      'Often improves accuracy more than changing the algorithm',
      'Makes models simpler and more interpretable',
      'Encodes domain knowledge the data alone may not reveal',
      'Reduces the amount of data needed to learn a pattern'
    ],
    cons: [
      'Time-consuming and requires domain expertise',
      'Easy to introduce leakage (using future or target information)',
      'Every feature must be maintained in the production pipeline',
      'Too many features increase overfitting and compute cost'
    ],
    example: 'A two-wheeler loan company in Pune predicts default. Raw columns: monthly income (₹18,000–₹1,20,000), EMI (₹1,500–₹9,000), past delays. A single engineered feature, EMI ÷ income, separates defaulters far better than either raw column because a ₹6,000 EMI is trivial on ₹1 lakh income but crushing on ₹20,000.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(42)
n = 3000
income = rng.lognormal(10.6, 0.5, n)          # roughly 15,000 to 1,20,000 rupees
emi = rng.uniform(1_500, 15_000, n)
burden = emi / income                      # the true driver
p_default = 1 / (1 + np.exp(-(burden - 0.15) * 40))
y = rng.random(n) < p_default

raw = pd.DataFrame({"income": income, "emi": emi})
engineered = raw.assign(emi_to_income=raw["emi"] / raw["income"])

model = DecisionTreeClassifier(max_depth=3, random_state=42)   # a small, readable model
for name, X in [("raw", raw), ("engineered", engineered)]:
    auc = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
    print(f"{name:11s} ROC-AUC = {auc:.3f}")`,
    output: 'Prints cross-validated ROC-AUC of a depth-3 decision tree: about 0.92 on raw income and EMI, rising to about 0.96 once the EMI-to-income ratio is added — the tree no longer has to approximate a diagonal boundary with a staircase of splits.',
    pitfalls: [
      'Using information from after the prediction moment (e.g. "total payments made" when predicting default at application time).',
      'Keeping a feature because it helped on one split — always confirm with cross-validation.',
      'Defining features differently in the training notebook and the production service (training–serving skew).'
    ],
    related: ['ratio-features', 'aggregation-features', 'interaction-features', 'domain-features', 'data-leakage', 'feature-improvement'],
    next: ['mathematical-transformations', 'domain-features'],
    nextText: 'Start with the simplest family — mathematical transformations — then add domain-specific signals.',
  },

  'mathematical-transformations': {
    summary: 'Applying functions such as log, square root, reciprocal or power to a feature to fix skew, compress ranges or linearise relationships.',
    simple: 'Sometimes a feature is useful but has an awkward shape: incomes with a long right tail, or a target that grows with the square of a size. Applying a mathematical function changes the shape so the model sees a cleaner relationship. The log transform is the most common: it turns "multiplied by 10" into "plus 1", so ₹10,000 vs ₹1,00,000 looks like the same step as ₹1 lakh vs ₹10 lakh. Trees rarely need this; linear models, KNN and neural nets often benefit.',
    why: 'Linear and distance-based models assume effects are additive and roughly evenly spread. Heavily skewed features let a few extreme values dominate the fit, and curved relationships are badly approximated by a straight line. A suitable transform makes the relationship closer to linear and the distribution closer to symmetric, which stabilises coefficients and reduces the influence of outliers.',
    how: [
      'Plot the feature distribution and its relationship with the target (scatter or binned means).',
      'For right-skewed positive data try log1p (handles zeros) or square root; for strongly negative skew try squaring.',
      'For data including negatives, use Yeo-Johnson (PowerTransformer) instead of log.',
      'Apply the transform inside a Pipeline with FunctionTransformer or PowerTransformer.',
      'Compare cross-validated scores and residual plots before and after.',
      'If you transform the target, remember to invert predictions (or use TransformedTargetRegressor).'
    ],
    whenToUse: [
      'Right-skewed monetary, count or duration features (income, sales, page views)',
      'Relationships that look multiplicative or exponential',
      'Linear regression, logistic regression, KNN, SVM or neural networks',
      'Targets with long tails where you care about relative (percentage) errors'
    ],
    whenToAvoid: [
      'Tree-based models — splits are invariant to monotonic transforms',
      'When the transformed scale makes the feature hard to explain and the gain is negligible',
      'Log of data containing zeros or negatives without an offset or Yeo-Johnson'
    ],
    pros: [
      'Cheap and easy to implement',
      'Reduces the influence of extreme values without deleting data',
      'Can turn curved relationships into linear ones',
      'Monotonic transforms preserve ranking information'
    ],
    cons: [
      'Coefficients refer to the transformed scale and need careful interpretation',
      'Wrong choice can make a relationship worse',
      'Little or no benefit for tree ensembles',
      'Target transforms bias back-transformed mean predictions (e.g. exp of mean log is not the mean)'
    ],
    math: {
      formulas: [
        { label: 'Log transform (with offset)', tex: String.raw`x' = \log(1 + x)` },
        { label: 'Power (Box-Cox, x > 0)', tex: String.raw`x'(\lambda) = \begin{cases} \dfrac{x^{\lambda}-1}{\lambda} & \lambda \neq 0 \\ \log x & \lambda = 0 \end{cases}` }
      ],
      symbols: [['x', 'original feature value'], [String.raw`\lambda`, 'power parameter chosen to make the data most normal-like']],
      notes: 'Log turns multiplicative effects into additive ones: log(a·b) = log a + log b.',
    },
    example: 'An online grocery app in Mumbai predicts basket value. Customer lifetime spend ranges from ₹200 to ₹9,00,000 with a long right tail. After log1p, a linear model’s R² rises from 0.41 to 0.58 because a handful of bulk buyers no longer dominate the coefficients.',
    code: String.raw`import numpy as np
from scipy.stats import skew
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

rng = np.random.default_rng(42)
spend = rng.lognormal(mean=9, sigma=1.2, size=2000)        # skewed rupee amounts
basket = 300 * np.log1p(spend) + rng.normal(0, 150, 2000)  # target depends on log(spend)
X = spend.reshape(-1, 1)

print(f"Skew before: {skew(spend):.2f}  after log1p: {skew(np.log1p(spend)):.2f}")

plain = LinearRegression()
logged = make_pipeline(FunctionTransformer(np.log1p), LinearRegression())
for name, m in [("raw feature", plain), ("log1p feature", logged)]:
    r2 = cross_val_score(m, X, basket, cv=5, scoring="r2").mean()
    print(f"{name:14s} CV R^2 = {r2:.3f}")`,
    output: 'Prints the skewness falling from roughly 5 to near 0, then a much higher cross-validated R² for the log-transformed feature than for the raw one.',
    pitfalls: [
      'Taking log of zero or negative values — use log1p or Yeo-Johnson.',
      'Fitting a data-dependent transform (e.g. Box-Cox λ) on the full dataset instead of the training fold.',
      'Forgetting to back-transform target predictions before computing business metrics.'
    ],
    related: ['log-transform', 'sqrt-transform', 'box-cox', 'yeo-johnson', 'power-transformer', 'distribution-analysis'],
    next: ['interaction-features', 'ratio-features'],
    nextText: 'After single-column transforms, look at combinations of columns: interactions and ratios.',
  },

  'interaction-features': {
    summary: 'Features built by multiplying (or otherwise combining) two features so a model can capture effects that depend on both at once.',
    simple: 'An interaction exists when the effect of one feature depends on the value of another. A discount might boost sales a lot on weekends but barely on weekdays. A linear model adds up effects independently, so it cannot see this unless you give it a product column like discount × is_weekend. Trees and boosting can discover interactions by themselves, but explicit ones still help when data is limited.',
    why: 'Linear models assume each feature contributes the same amount no matter what the others are. Real business effects are often conditional: price sensitivity varies by customer segment, risk of a loan depends on amount and tenure together. An interaction term lets a linear model represent “the slope of A changes with B” while staying interpretable.',
    how: [
      'Use domain knowledge or EDA (e.g. plotting target vs A separately for levels of B) to spot candidate pairs.',
      'Create the product A × B; for a categorical B, multiply A by each one-hot column of B.',
      'Scale or centre numeric features before multiplying so the main effects stay interpretable.',
      'Keep both main effects (A and B) in the model alongside A × B.',
      'Compare cross-validated scores with and without the interaction.',
      'For many candidate pairs, use PolynomialFeatures(interaction_only=True) with regularisation.'
    ],
    whenToUse: [
      'Linear or logistic regression where you suspect conditional effects',
      'Domain knowledge says an effect differs between segments',
      'Small datasets where trees cannot reliably discover interactions',
      'You need an explainable statement like “discount works twice as well on weekends”'
    ],
    whenToAvoid: [
      'Gradient boosting or random forests on large data — they already model interactions',
      'Creating all pairwise products of many features without regularisation (explodes dimensionality)',
      'When there is no hypothesis and no improvement in validation scores'
    ],
    pros: [
      'Lets simple models express conditional effects',
      'Keeps the model interpretable',
      'Cheap to compute',
      'Can greatly improve linear models'
    ],
    cons: [
      'Number of pairs grows as p(p−1)/2',
      'Products of uncentred features are highly correlated with their parents',
      'Coefficients of main effects change meaning once an interaction is added',
      'Easy to overfit with many weak interactions'
    ],
    math: {
      formulas: [{ label: 'Linear model with interaction', tex: String.raw`\hat y = w_0 + w_1 x_1 + w_2 x_2 + w_3\, x_1 x_2` }],
      symbols: [['w_3', 'how much the slope of x₁ changes per unit of x₂'], ['x_1 x_2', 'the interaction feature']],
      notes: 'The effective slope of x₁ is w₁ + w₃·x₂, so it changes with x₂.',
    },
    example: 'A Delhi electronics retailer sees that a 10% discount lifts weekend sales by ₹4.5 lakh but weekday sales by only ₹0.8 lakh. Adding discount × is_weekend lets their linear demand model capture this and cuts forecast error by 18%.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "discount": rng.uniform(0, 30, n),          # percent
    "is_weekend": rng.integers(0, 2, n),
})
# Discount matters much more on weekends
df["sales"] = (50 + 0.5 * df.discount + 10 * df.is_weekend
               + 2.0 * df.discount * df.is_weekend + rng.normal(0, 5, n))

base = ["discount", "is_weekend"]
df["discount_x_weekend"] = df.discount * df.is_weekend
for cols in [base, base + ["discount_x_weekend"]]:
    r2 = cross_val_score(LinearRegression(), df[cols], df.sales, cv=5).mean()
    print(f"{len(cols)} features -> CV R^2 = {r2:.3f}")

m = LinearRegression().fit(df[base + ["discount_x_weekend"]], df.sales)
print("Coefficients:", dict(zip(base + ["discount_x_weekend"], m.coef_.round(2).tolist())))`,
    output: 'Shows CV R² improving from about 0.85 to about 0.96 when the interaction is added, and coefficients close to the true values (0.5, 10, 2.0).',
    pitfalls: [
      'Dropping the main effects and keeping only the product.',
      'Interpreting w₁ as “the effect of x₁” when an interaction is present — it is the effect when x₂ = 0.',
      'Testing hundreds of interactions and keeping the ones that look good on one split (multiple-testing overfit).'
    ],
    related: ['polynomial-features', 'feature-crosses', 'multiple-linear-regression', 'logistic-regression', 'gradient-boosting'],
    next: ['polynomial-features'],
    nextText: 'Polynomial features generate interactions and powers systematically.',
  },

  'polynomial-features': {
    summary: 'Automatically adding squared, cubed and cross-product terms of features so linear models can fit curved relationships.',
    simple: 'PolynomialFeatures takes your columns and adds all their powers and products up to a chosen degree. With features a and b and degree 2 you get 1, a, b, a², ab, b². A linear model trained on these can draw curves and capture interactions while still being "linear in its coefficients". The catch: the number of features grows very quickly, so you almost always pair it with scaling and regularisation.',
    why: 'Many real relationships are curved: demand falls faster at high prices, risk rises sharply at high utilisation. A straight line underfits these. Polynomial expansion gives a linear model the flexibility to bend, without switching to a black-box model, and the fitted curve can still be inspected.',
    how: [
      'Choose a small degree (2, occasionally 3).',
      'Build a Pipeline: PolynomialFeatures(degree) → StandardScaler → Ridge/Lasso/LogisticRegression.',
      'Use interaction_only=True if you want products but not powers.',
      'Tune degree and regularisation strength together with cross-validation.',
      'Inspect learning curves: training score far above validation score means the degree is too high.'
    ],
    whenToUse: [
      'Linear models underfit and residual plots show curvature',
      'A small number of numeric features (say ≤ 15)',
      'You want a smooth, inspectable non-linear model',
      'Physics-like or economic relationships known to be quadratic'
    ],
    whenToAvoid: [
      'Many features — degree 2 on 100 features already yields 5,151 columns',
      'Tree-based models, which handle non-linearity natively',
      'Extrapolation beyond the training range — polynomials explode at the edges',
      'Sparse high-dimensional data like text'
    ],
    pros: [
      'Adds non-linearity while keeping a linear, convex training problem',
      'Captures interactions and curvature systematically',
      'Works with any linear estimator in a Pipeline',
      'Fast to train for small feature counts'
    ],
    cons: [
      'Combinatorial growth in the number of features',
      'Strong multicollinearity between x, x², x³ (scaling + regularisation needed)',
      'Wild behaviour outside the training range',
      'High degree overfits quickly'
    ],
    math: {
      formulas: [
        { label: 'Degree-2 expansion of (a, b)', tex: String.raw`(a, b) \mapsto (1,\ a,\ b,\ a^2,\ ab,\ b^2)` },
        { label: 'Number of output features', tex: String.raw`\binom{p + d}{d} = \frac{(p+d)!}{p!\,d!}` }
      ],
      symbols: [['p', 'number of input features'], ['d', 'polynomial degree (count includes the bias column)']],
      notes: 'For p = 10, d = 3 this is already 286 columns.',
    },
    example: 'A cab-aggregator in Hyderabad models fare as a function of distance and waiting time. Fares rise non-linearly with distance because of surge zones; a degree-2 Ridge model cuts MAE from ₹38 to ₹22 per ride compared to a plain linear model.',
    code: String.raw`import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(42)
X = rng.uniform(-3, 3, size=(400, 2))
y = 2 + X[:, 0] ** 2 - 1.5 * X[:, 0] * X[:, 1] + rng.normal(0, 0.5, 400)

for degree in [1, 2, 3, 6]:
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False),
                          StandardScaler(), Ridge(alpha=1.0))
    r2 = cross_val_score(model, X, y, cv=5, scoring="r2").mean()
    n_out = model.fit(X, y)[0].n_output_features_
    print(f"degree={degree}: {n_out:3d} features, CV R^2 = {r2:.3f}")`,
    output: 'Shows degree 1 with low R² (underfits), degree 2 near 0.97, and higher degrees adding many features without improving — or slightly hurting — the score.',
    pitfalls: [
      'Skipping scaling — x³ and x live on wildly different scales, which breaks regularisation.',
      'Picking the degree on the test set rather than with cross-validation.',
      'Using the model to predict far outside the observed feature range.'
    ],
    related: ['interaction-features', 'polynomial-regression', 'ridge-regression', 'overfitting', 'model-complexity', 'standard-scaler'],
    next: ['binning-discretization', 'hyperparameter-tuning'],
    nextText: 'Binning is the opposite tool: it simplifies a continuous feature into ranges.',
  },

  'binning-discretization': {
    summary: 'Converting a continuous feature into a small number of intervals (bins) such as age groups or income bands.',
    simple: 'Binning replaces an exact number with the range it falls in: age 37 becomes "35–44". You can choose equal-width bins, equal-frequency (quantile) bins, or business-defined cut-offs. After one-hot encoding the bins, a linear model can learn a different level for each range, which approximates any non-linear shape as a staircase. It also makes features easy to explain and robust to small measurement noise.',
    why: 'Some relationships are non-monotonic (risk is high for very young and very old drivers) or have thresholds (tax slabs, credit-score bands). A linear model on the raw value can only draw one straight line. Binning lets it fit a separate effect per range, and business rules often already speak in bands, making the model easier to discuss.',
    how: [
      'Decide the strategy: business cut-offs (best when they exist), quantiles (equal counts) or uniform width.',
      'Pick a modest number of bins (4–10) so each has enough rows.',
      'Use pd.cut for fixed edges or KBinsDiscretizer inside a Pipeline for learned edges.',
      'One-hot encode the bins for linear models (encode="onehot").',
      'Validate that the binned model beats the raw feature or a spline alternative.'
    ],
    whenToUse: [
      'Linear models with clearly non-linear or threshold-like effects',
      'Business wants rules or scorecards (credit scorecards use binned features)',
      'Noisy measurements where small differences are not meaningful',
      'Naive Bayes variants that need discrete inputs'
    ],
    whenToAvoid: [
      'Tree-based models — they find optimal split points themselves',
      'When fine-grained differences matter (precise dosage, exact price)',
      'Very few rows — sparse bins give unstable estimates'
    ],
    pros: [
      'Captures non-linear and non-monotonic effects in linear models',
      'Very interpretable ("customers aged 18–24 have 2× churn")',
      'Robust to outliers and small noise',
      'Fits the way businesses already segment customers'
    ],
    cons: [
      'Throws away information within each bin',
      'Step-shaped predictions jump at bin edges',
      'Bin edges are arbitrary unless they come from domain knowledge',
      'Adds columns after one-hot encoding'
    ],
    example: 'A motor insurer in Chennai bins driver age into 18–24, 25–34, 35–54, 55–69 and 70+. Claim frequency is U-shaped (12% for 18–24, 5% for 35–54, 9% for 70+), which a linear model on raw age cannot capture but the binned model fits easily.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

rng = np.random.default_rng(42)
age = rng.uniform(18, 80, 2000).reshape(-1, 1)
claim_rate = 0.004 * (age[:, 0] - 45) ** 2 + 5 + rng.normal(0, 1, 2000)  # U-shape

raw = LinearRegression()
binned = make_pipeline(
    KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile",
                     quantile_method="averaged_inverted_cdf"),
    LinearRegression())
for name, m in [("raw age", raw), ("binned age", binned)]:
    print(f"{name:10s} CV R^2 = {cross_val_score(m, age, claim_rate, cv=5).mean():.3f}")

# Business-defined bins with pandas
bands = pd.cut(age[:5, 0], bins=[18, 25, 35, 55, 70, 100], right=False,
               labels=["18-24", "25-34", "35-54", "55-69", "70+"])
print(pd.DataFrame({"age": age[:5, 0].round(1), "band": bands}))`,
    output: 'The raw-age linear model has R² of only about 0.14 (a straight line cannot fit a U-shape) while the binned model reaches about 0.58 (the rest is noise); then five example ages with their business bands are printed.',
    pitfalls: [
      'Choosing bin edges by looking at the target on the whole dataset (leakage into validation).',
      'Too many bins with few rows each, which reintroduces noise.',
      'Binning before trees “to help” — usually it only removes information.'
    ],
    related: ['one-hot-encoding', 'mathematical-transformations', 'polynomial-features', 'linear-svm', 'decision-tree'],
    next: ['domain-features'],
    nextText: 'Next, use business knowledge directly to craft domain-specific features.',
  },

  'domain-features': {
    summary: 'Features designed from business or scientific knowledge — signals an expert would look at, which raw columns do not express directly.',
    simple: 'Domain features translate expert intuition into columns. A fraud analyst knows that a card used in two cities an hour apart is suspicious, so you build "distance from previous transaction per minute". A retailer knows Diwali week behaves differently, so you add a festive-season flag. These features are often the most predictive in the whole model because they encode knowledge accumulated over years.',
    why: 'A model only sees patterns that are present in the data it is given and frequent enough to learn. Rare but important patterns, physical laws, regulations or seasonal calendars are hard to learn from scratch. Domain features inject this knowledge directly, so the model needs less data and its behaviour is easier for stakeholders to trust.',
    how: [
      'Interview domain experts: "what would you look at to make this decision by hand?"',
      'List candidate signals: recency/frequency/monetary values, thresholds, calendars, physical or financial formulas.',
      'Check each signal is computable at prediction time from available sources.',
      'Implement the features as reusable functions and unit-test them on edge cases.',
      'Measure their incremental value with cross-validation and inspect their importance.',
      'Review with the experts — surprising importance often reveals leakage or data bugs.'
    ],
    whenToUse: [
      'Tabular business problems (credit, churn, fraud, demand, pricing)',
      'Small datasets where data alone cannot reveal complex rules',
      'Regulated settings where features must be explainable',
      'Known seasonality, holidays or business calendars'
    ],
    whenToAvoid: [
      'Raw perceptual data (images, audio) where learned representations dominate',
      'When “expert” rules are untested folklore — validate them, do not assume',
      'Features that encode protected attributes or close proxies without a fairness review'
    ],
    pros: [
      'Often the most predictive features available',
      'Highly interpretable and trusted by stakeholders',
      'Reduce the data needed for good performance',
      'Can make simple models competitive with complex ones'
    ],
    cons: [
      'Require access to experts and time',
      'Risk of hard-coding outdated beliefs',
      'Can be complex to compute in real time',
      'May leak future information if timing is not checked carefully'
    ],
    example: 'A quick-commerce company in Bengaluru predicts hourly order volume per dark store. Adding domain features — IPL match-in-progress flag, rain indicator, days to Diwali and salary-week flag (1st–7th of the month) — reduces forecast error by 23% versus date and lag features alone.',
    code: String.raw`import pandas as pd

orders = pd.DataFrame({
    "customer_id": [1, 1, 1, 2, 2, 3],
    "order_time": pd.to_datetime(["2024-10-01 09:10", "2024-10-25 20:40", "2024-11-01 21:05",
                                  "2024-10-03 13:00", "2024-10-30 19:30", "2024-11-02 08:15"]),
    "amount": [450, 2300, 3100, 799, 1250, 300],
    "weight_kg": [2.0, 5.5, 6.0, 1.5, 3.0, 0.5],
})
diwali = pd.Timestamp("2024-11-01")

orders = orders.sort_values(["customer_id", "order_time"])
orders["days_to_diwali"] = (diwali - orders.order_time.dt.normalize()).dt.days
orders["festive_window"] = orders.days_to_diwali.between(-2, 14).astype(int)
orders["salary_week"] = (orders.order_time.dt.day <= 7).astype(int)
orders["price_per_kg"] = (orders.amount / orders.weight_kg).round(1)
orders["days_since_prev_order"] = orders.groupby("customer_id").order_time.diff().dt.days
print(orders.drop(columns=["order_time"]).to_string(index=False))`,
    output: 'Prints the order table with new domain columns: days to Diwali, a festive-window flag, a salary-week flag, price per kg and days since the customer’s previous order (NaN for first orders).',
    pitfalls: [
      'Using calendar knowledge that was not known in advance (e.g. a sale announced after the prediction date).',
      'Building a feature on the whole history, including rows after the prediction time.',
      'Not updating hard-coded dates (holidays, tax slabs) each year.'
    ],
    related: ['holiday-features', 'datetime-components', 'aggregation-features', 'ratio-features', 'stakeholder-requirements', 'data-leakage'],
    next: ['aggregation-features', 'ratio-features'],
    nextText: 'Many domain signals are aggregates over history or ratios between quantities — covered next.',
  },

  'aggregation-features': {
    summary: 'Summarising many related rows (transactions, events) into per-entity statistics such as counts, sums, means and maxima.',
    simple: 'Business data is often one-to-many: one customer has hundreds of transactions. A model that predicts per customer needs one row per customer, so you summarise the transactions: number of orders, average order value, maximum delay, total spent in the last 30 days. These group-by features describe behaviour, and behaviour is usually what predicts the future.',
    why: 'Raw event tables cannot be fed directly into most models, and the single latest event says little. Aggregates compress history into stable descriptors of an entity. Time-windowed aggregates (last 7, 30, 90 days) capture trends such as declining engagement, which are among the strongest predictors for churn, fraud and demand.',
    how: [
      'Fix a cut-off date per prediction: only events before it may be aggregated.',
      'Group events by the entity (customer, store, product) with pandas groupby.',
      'Compute statistics: count, sum, mean, std, min, max, nunique, last value, recency.',
      'Repeat for several time windows and compute trend features (last 30 days ÷ previous 30 days).',
      'Merge the aggregates back onto the modelling table by entity id.',
      'For group-level statistics on the same table (e.g. city-average income), compute them on training rows only.'
    ],
    whenToUse: [
      'Transactional or event data with many rows per entity',
      'Churn, fraud, credit risk, recommendation and demand problems',
      'Comparing an individual to its group (amount vs that customer’s usual amount)',
      'Turning time series into fixed-length features'
    ],
    whenToAvoid: [
      'When you cannot enforce a time cut-off — aggregates then leak the future',
      'Group statistics on the target computed over all rows (that is target encoding and needs out-of-fold handling)',
      'Tiny groups where statistics are just noise'
    ],
    pros: [
      'Captures behaviour and trends',
      'Turns relational data into one row per entity',
      'Strongly predictive in most business problems',
      'Easy to compute with SQL or pandas'
    ],
    cons: [
      'High leakage risk if windows are not anchored to a cut-off',
      'Can create hundreds of correlated features',
      'Expensive to compute in real time',
      'Need consistent definitions between offline and online pipelines'
    ],
    example: 'A UPI wallet provider flags fraud. For each payment it computes the sender’s count of payments and total value in the previous 1 hour and 24 hours, plus the ratio of this amount to their 30-day average. A payment of ₹45,000 from a user whose 30-day average is ₹600 gets a ratio of 75, a strong fraud signal.',
    code: String.raw`import pandas as pd

tx = pd.DataFrame({
    "customer_id": [1, 1, 1, 1, 2, 2, 3],
    "date": pd.to_datetime(["2024-01-05", "2024-02-10", "2024-03-01", "2024-03-25",
                            "2024-01-20", "2024-03-28", "2024-02-15"]),
    "amount": [1200, 800, 1500, 300, 5000, 4500, 250],
})
cutoff = pd.Timestamp("2024-03-31")
hist = tx[tx.date < cutoff]                        # only the past may be used

agg = hist.groupby("customer_id").agg(
    n_orders=("amount", "size"),
    total_spend=("amount", "sum"),
    avg_order=("amount", "mean"),
    max_order=("amount", "max"),
    last_date=("date", "max"),
)
agg["recency_days"] = (cutoff - agg.pop("last_date")).dt.days
recent = hist[hist.date >= cutoff - pd.Timedelta(days=30)]
agg["spend_last_30d"] = recent.groupby("customer_id").amount.sum()
agg = agg.fillna({"spend_last_30d": 0})

# Row-level comparison with the customer's own average
tx["amount_vs_cust_avg"] = tx.amount / tx.groupby("customer_id").amount.transform("mean")
print(agg.round(1))
print(tx.round(2).head(4))`,
    output: 'Prints a per-customer table (order count, total, average, maximum, recency, last-30-day spend) and the transaction table with each amount relative to that customer’s average.',
    pitfalls: [
      'Aggregating over all history, including events after the prediction date.',
      'Computing group means on the full dataset before the train/validation split.',
      'Ignoring entities with no history — fill counts with 0 and add a “new customer” flag.'
    ],
    related: ['time-aggregation', 'rolling-window-features', 'lag-features', 'target-encoding', 'data-leakage', 'group-split'],
    next: ['ratio-features'],
    nextText: 'Aggregates are often most useful when divided by one another — ratio features.',
  },

  'ratio-features': {
    summary: 'Dividing one quantity by another (debt ÷ income, clicks ÷ impressions) to express relative size, rate or efficiency.',
    simple: 'A ratio tells you how big something is relative to something else. ₹50,000 of debt means very different things for a student and for a business owner; debt-to-income captures that. Rates (clicks per impression), densities (people per sq km) and shares (online orders ÷ all orders) are all ratios. They normalise away scale differences between entities, so one rule applies to everyone.',
    why: 'Models struggle to learn divisions: a linear model cannot represent a/b, and trees approximate it with many diagonal-staircase splits. Many business quantities only make sense in relative terms, and ratios make the signal directly available while removing size effects (big customers simply have bigger numbers of everything).',
    how: [
      'Identify pairs where the relative size is meaningful (amount vs capacity, part vs whole, outcome vs exposure).',
      'Compute the ratio, guarding against division by zero (replace 0 denominators with NaN or add a small constant).',
      'Consider log ratios for heavy-tailed results — they are symmetric (2× and 0.5× are equally far from 1).',
      'Add a missing indicator if many denominators are zero.',
      'Validate the ratio’s added value with cross-validation.'
    ],
    whenToUse: [
      'Credit and finance (debt-to-income, utilisation, loan-to-value)',
      'Marketing and product analytics (conversion rate, CTR, retention rate)',
      'Comparing entities of very different sizes (stores, cities, companies)',
      'Linear and distance-based models that cannot create divisions'
    ],
    whenToAvoid: [
      'Denominators that are frequently zero or tiny, giving huge unstable values',
      'Rates based on very few events (2 clicks out of 3 impressions is not a 67% CTR you can trust)',
      'When the absolute amount is what matters for the target'
    ],
    pros: [
      'Removes scale effects between entities',
      'Encodes standard business KPIs directly',
      'Hard for models to learn on their own, so high value',
      'Interpretable'
    ],
    cons: [
      'Division-by-zero and extreme values need handling',
      'Noisy for small denominators (consider smoothing)',
      'Can hide the absolute size information — keep the raw parts too when useful',
      'Ratios of correlated features can introduce spurious correlation'
    ],
    math: {
      formulas: [
        { label: 'Ratio', tex: String.raw`r = \frac{a}{b + \epsilon}` },
        { label: 'Smoothed rate (few events)', tex: String.raw`\tilde r = \frac{k + \alpha}{n + \alpha + \beta}` }
      ],
      symbols: [[String.raw`\epsilon`, 'small constant to avoid division by zero'], ['k, n', 'successes and trials (e.g. clicks and impressions)'], [String.raw`\alpha, \beta`, 'prior pseudo-counts that pull small-sample rates toward a typical value']],
      notes: 'Smoothing stops an ad with 1 click out of 1 impression from looking like a 100% CTR.',
    },
    example: 'A credit-card issuer computes credit utilisation = current balance ÷ credit limit. Customer A owes ₹40,000 on a ₹50,000 limit (80%), customer B owes ₹40,000 on ₹5,00,000 (8%). Same balance, very different risk; utilisation above 70% triples the default rate in their portfolio.',
    code: String.raw`import numpy as np
import pandas as pd

df = pd.DataFrame({
    "customer": ["A", "B", "C", "D"],
    "balance": [40_000, 40_000, 12_000, 0],
    "credit_limit": [50_000, 500_000, 0, 100_000],
    "monthly_income": [45_000, 250_000, 30_000, 80_000],
    "emi": [18_000, 20_000, 3_000, 0],
    "clicks": [1, 30, 0, 5], "impressions": [1, 1_000, 0, 200],
})
limit = df.credit_limit.replace(0, np.nan)            # avoid divide-by-zero
df["utilisation"] = (df.balance / limit).round(2)
df["dti"] = (df.emi / df.monthly_income).round(2)
df["no_limit_flag"] = df.credit_limit.eq(0).astype(int)

# Smoothed click-through rate (prior CTR around 2%)
alpha, beta = 1, 49
df["ctr_smoothed"] = ((df.clicks + alpha) / (df.impressions + alpha + beta)).round(3)
print(df[["customer", "utilisation", "dti", "no_limit_flag", "ctr_smoothed"]])`,
    output: 'Prints utilisation (0.8 vs 0.08 for A and B, NaN for the zero limit), debt-to-income, a no-limit flag, and smoothed CTRs where the 1-out-of-1 click becomes about 0.04 instead of 1.0.',
    pitfalls: [
      'Letting a zero denominator produce inf values that crash or distort the model.',
      'Trusting rates from tiny denominators without smoothing.',
      'Dropping the numerator and denominator when the absolute level is also informative.'
    ],
    related: ['domain-features', 'aggregation-features', 'mathematical-transformations', 'missing-indicator', 'business-kpis'],
    next: ['feature-crosses', 'feature-extraction'],
    nextText: 'For categorical combinations, use feature crosses; for compressing many raw signals, use feature extraction.',
  },

  'feature-crosses': {
    summary: 'Combining two or more categorical features into one joint category (city × device) so a model can learn effects specific to each combination.',
    simple: 'A feature cross glues categories together: city = "Pune" and device = "iOS" become "Pune_iOS". After one-hot encoding, the model gets a separate weight for every combination. This is the categorical version of an interaction term and is widely used in large-scale linear models for ads and recommendations.',
    why: 'One-hot encoding city and device separately lets a linear model learn “Pune effect + iOS effect” but not “Pune-on-iOS is special”. When the outcome depends on the combination (an XOR-like pattern), separate encodings fail. Crossing lets fast, interpretable linear models capture these combination effects, which deep or tree models would otherwise have to discover.',
    how: [
      'Pick categorical pairs that plausibly interact (location × time slot, device × app version).',
      'Concatenate their values into a new string column.',
      'One-hot encode (low cardinality) or hash (high cardinality) the crossed column.',
      'Keep the original single features too, so rare combinations can fall back on them.',
      'Regularise the model; many crosses are rare and noisy.'
    ],
    whenToUse: [
      'Linear/logistic models on categorical data (CTR prediction, recommendations)',
      'Effects that clearly depend on combinations of categories',
      'Large datasets where each combination has enough rows'
    ],
    whenToAvoid: [
      'Small datasets — most crossed cells will have too few examples',
      'Tree ensembles or factorisation machines that already model interactions',
      'Crossing many high-cardinality features (combinatorial explosion)'
    ],
    pros: [
      'Lets linear models capture combination effects',
      'Scales to huge data with hashing',
      'Interpretable weight per combination'
    ],
    cons: [
      'Cardinality multiplies (100 cities × 10 devices = 1,000 categories)',
      'Sparse, rare combinations overfit without regularisation',
      'Choosing which features to cross needs judgement'
    ],
    example: 'A food-delivery app models ad clicks. Users in Kolkata on Android click 4.1% of biryani ads, while Kolkata-iOS and Chennai-Android users click under 1.5%. A city × device cross lets the logistic CTR model capture this, raising AUC from 0.62 to 0.70.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(42)
n = 4000
df = pd.DataFrame({"city": rng.choice(["Kolkata", "Chennai"], n),
                   "device": rng.choice(["Android", "iOS"], n)})
# XOR-like pattern: high click rate only for Kolkata-Android and Chennai-iOS
high = ((df.city == "Kolkata") & (df.device == "Android")) | ((df.city == "Chennai") & (df.device == "iOS"))
y = rng.random(n) < np.where(high, 0.30, 0.05)

df["city_x_device"] = df.city + "_" + df.device
clf = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression())
for cols in [["city", "device"], ["city", "device", "city_x_device"]]:
    auc = cross_val_score(clf, df[cols], y, cv=5, scoring="roc_auc").mean()
    print(f"{' + '.join(cols):30s} AUC = {auc:.3f}")`,
    output: 'Separate one-hot features give AUC around 0.5 (no signal for a linear model in an XOR pattern); adding the cross raises AUC to around 0.75.',
    pitfalls: [
      'Crossing high-cardinality columns without hashing or minimum-count filtering.',
      'Forgetting handle_unknown="ignore" — new combinations appear in production.',
      'Expecting gains with tree models that already split on both features.'
    ],
    related: ['interaction-features', 'one-hot-encoding', 'hash-encoding', 'logistic-regression', 'high-cardinality-handling'],
    next: ['feature-extraction'],
    nextText: 'Feature extraction goes the other way: compressing many inputs into fewer, denser ones.',
  },

  'feature-extraction': {
    summary: 'Deriving a new, usually smaller, set of features from raw inputs — e.g. PCA components, TF-IDF vectors or embeddings — rather than picking existing columns.',
    simple: 'Feature extraction transforms raw data into a new representation. PCA turns 64 pixel values into 20 components that summarise most of the variation; TF-IDF turns free text into numeric word weights; pre-trained embeddings turn sentences into dense vectors. The new features are combinations of the originals, so you keep most of the information in fewer or more useful columns.',
    why: 'Raw inputs can be too many, too redundant or simply not numeric (text, images). Extraction compresses redundancy, removes noise and converts unstructured data into something a classic ML model can use. It differs from feature selection, which keeps a subset of original columns; extraction creates new ones.',
    how: [
      'Decide the goal: compress correlated numeric features, represent text/images, or denoise.',
      'Choose a method: PCA/TruncatedSVD for numeric or sparse data, TF-IDF or embeddings for text, pre-trained models for images.',
      'Fit the extractor on training data only, inside a Pipeline.',
      'Choose the output size (e.g. PCA components explaining 90–95% of variance) via cross-validation.',
      'Train the downstream model on the extracted features and compare with the raw-feature baseline.'
    ],
    whenToUse: [
      'Many correlated numeric features (sensor readings, pixel values, survey items)',
      'Text, image or audio inputs that need a numeric representation',
      'Models that suffer from high dimensionality (KNN, SVM, linear models with few rows)',
      'Speeding up training and reducing storage'
    ],
    whenToAvoid: [
      'You need to explain predictions in terms of original business columns',
      'Features are already few and mostly independent',
      'Tree models on tabular data, which usually prefer original features'
    ],
    pros: [
      'Reduces dimensionality while keeping most information',
      'Removes multicollinearity (PCA components are uncorrelated)',
      'Makes unstructured data usable',
      'Can reduce noise and overfitting'
    ],
    cons: [
      'New features are hard to interpret',
      'Unsupervised extractors (PCA) may discard directions that matter for the target',
      'Adds a fitted step that must be versioned and served',
      'Pre-trained embeddings can be heavy to compute'
    ],
    example: 'A textile manufacturer in Surat records 120 correlated sensor readings per loom. PCA reduces them to 12 components explaining 94% of variance; a logistic model on these components detects faulty batches with the same recall as on all 120 features but trains 8× faster.',
    code: String.raw`from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)                    # 64 pixel features
print("Original features:", X.shape[1])
for k in [5, 10, 20, 40]:
    pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=42),
                         LogisticRegression(max_iter=2000))
    acc = cross_val_score(pipe, X, y, cv=5).mean()
    var = pipe.fit(X, y).named_steps["pca"].explained_variance_ratio_.sum()
    print(f"{k:2d} components: {var:.0%} variance kept, CV accuracy = {acc:.3f}")`,
    output: 'Shows accuracy and retained variance growing with the number of components: about 0.77 accuracy with 5 components, about 0.90 with 20 and about 0.91 with 40 (95% of variance) — far fewer than the original 64 pixels.',
    pitfalls: [
      'Fitting PCA or TF-IDF on the full dataset before splitting.',
      'Forgetting to scale features before PCA, so large-unit features dominate.',
      'Assuming high-variance components are the most predictive ones.'
    ],
    related: ['selection-vs-extraction', 'pca', 'truncated-svd', 'tf-idf', 'sentence-embeddings', 'dimensionality-reduction-overview'],
    next: ['dec-feature-selection'],
    nextText: 'Once you have candidate features, decide how to select the ones worth keeping.',
  },

  'dec-feature-selection': {
    summary: 'Choose between filter, wrapper and embedded feature selection based on data size, compute budget and how tied the selection should be to one model.',
    simple: 'Feature selection removes columns that do not help. There are three families. Filter methods score each feature with a quick statistic, independent of any model. Wrapper methods repeatedly train your model on different subsets and keep the best one. Embedded methods let the model itself pick features while training, like Lasso setting coefficients to zero.',
    why: 'Fewer, better features reduce overfitting, speed up training and serving, cut data-collection costs and make models easier to explain. But selection itself can overfit or leak if done carelessly, and the methods differ hugely in cost. Picking the right family avoids wasting compute or fooling yourself with optimistic scores.',
    how: [
      'How many features and rows do you have? Thousands of features or very large data → start with filter methods to cut down quickly.',
      'Do you need the best subset for one specific model and can afford many training runs? → wrapper methods (RFE, sequential selection) with cross-validation.',
      'Is your model naturally sparse or tree-based (Lasso, L1-logistic, gradient boosting)? → embedded methods give selection almost for free.',
      'Do interactions between features matter? Filters score features one at a time and can drop features that are only useful together; wrappers and embedded methods handle this better.',
      'Combine them: a cheap filter (remove constants, duplicates) first, then embedded or wrapper selection on what remains.',
      'Whatever you choose, put the selector inside the Pipeline so it is re-fitted in every CV fold.'
    ],
    example: 'A telecom churn team has 1,200 candidate features and 300,000 customers. They first drop 400 near-constant and duplicate columns with variance and correlation filters (seconds). Then L1-regularised logistic regression (embedded) keeps 85 features. RFE with a gradient-boosting model would have needed hundreds of training runs on 800 features — too slow for weekly retraining — so wrappers are reserved for a final check on the top 85.',
    pitfalls: [
      'Selecting features on the whole dataset and then cross-validating — scores become optimistic, sometimes dramatically.',
      'Treating a wrapper’s best validation score as an unbiased estimate (use nested CV or a separate test set).',
      'Dropping a feature because its univariate score is low, though it is strong in combination with another.'
    ],
    related: ['variance-threshold', 'mutual-information', 'rfe', 'lasso-feature-selection', 'tree-feature-importance', 'nested-cv'],
    next: ['s4-filter', 's4-wrapper', 's4-embedded'],
  },

  's4-filter': {
    summary: 'Model-agnostic methods that score each feature with a statistic (variance, correlation, χ², F, mutual information) and keep the best.',
    simple: 'Filter methods look at each feature on its own and ask: does it vary, and is it related to the target? They are very fast and do not depend on any model, which makes them ideal for a first clean-up. Their weakness is that they ignore interactions — a feature useless alone but powerful together with another can be dropped.',
  },

  'correlation-selection': {
    summary: 'Using correlation coefficients to keep features related to the target and drop features that are near-duplicates of each other.',
    simple: 'Correlation measures how strongly two numeric columns move together, from −1 to +1. You can use it two ways: rank features by their correlation with the target (keep the strong ones), and find pairs of features that are highly correlated with each other (keep only one of each pair). It is quick, easy to explain, and a good first pass on numeric data.',
    why: 'Highly correlated features carry almost the same information. Keeping both adds no predictive power but inflates model size, slows training and makes linear coefficients unstable. Features with essentially zero relationship to the target are candidates for removal. Correlation gives a fast, transparent screen before more expensive methods.',
    how: [
      'Split the data first; compute correlations on the training set only.',
      'Compute the feature–feature correlation matrix (Pearson for linear, Spearman for monotonic relationships).',
      'Take the upper triangle and find pairs with |r| above a threshold (commonly 0.9–0.95).',
      'From each pair, drop the feature that is less correlated with the target, harder to collect, or less interpretable.',
      'Optionally rank remaining features by |correlation with target| and inspect the weakest ones.',
      'Confirm with cross-validation that dropping features does not hurt the score.'
    ],
    whenToUse: [
      'Numeric features with obvious duplicates (e.g. amounts in ₹ and in USD, totals and their components)',
      'Linear models where multicollinearity hurts coefficient stability',
      'A quick first screen on wide datasets'
    ],
    whenToAvoid: [
      'Non-linear or non-monotonic relationships — Pearson r can be 0 even when y = x²',
      'Categorical features (use χ², Cramér’s V or mutual information)',
      'As the only selection step when interactions matter'
    ],
    pros: [
      'Very fast and easy to explain',
      'Removes obvious redundancy',
      'Model-agnostic',
      'Visualisable as a heatmap'
    ],
    cons: [
      'Pearson only captures linear association',
      'Ignores interactions and conditional relevance',
      'Threshold choice is arbitrary',
      'Pairwise view misses redundancy among three or more features'
    ],
    math: {
      formulas: [{ label: 'Pearson correlation', tex: String.raw`r_{xy} = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i (x_i-\bar x)^2}\,\sqrt{\sum_i (y_i-\bar y)^2}}` }],
      symbols: [[String.raw`\bar x, \bar y`, 'means of the two variables'], ['r_{xy}', 'correlation, from −1 (perfect negative) to +1 (perfect positive)']],
      notes: 'Spearman correlation is the Pearson correlation of the ranks, so it captures any monotonic relationship.',
    },
    example: 'An insurance pricing team has both "sum insured (₹)" and "premium (₹)" — correlated at 0.97 because premium is computed from sum insured — and also "vehicle age" and "years since registration" (r = 0.99). Dropping one from each pair removes 2 of 18 features with no change in validation Gini.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=42, stratify=data.target)

corr = X_train.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
target_corr = X_train.corrwith(y_train).abs()

to_drop = set()
for col in upper.columns:
    for row in upper.index[upper[col] > 0.95]:
        # drop whichever of the pair is less related to the target
        to_drop.add(col if target_corr[col] < target_corr[row] else row)

print(f"{X_train.shape[1]} features, dropping {len(to_drop)}:")
print(sorted(to_drop))
print("Top 5 by |corr with target|:")
print(target_corr.drop(list(to_drop)).sort_values(ascending=False).head().round(3))`,
    output: 'Lists the redundant features with |r| > 0.95 (e.g. perimeter and area variants of radius) and the five remaining features most correlated with the target.',
    pitfalls: [
      'Computing correlations on the full dataset, including the test rows.',
      'Dropping both features of a correlated pair.',
      'Concluding “no correlation = no relationship” for non-linear effects.'
    ],
    related: ['correlation-analysis', 'heatmaps', 'correlation', 'multicollinearity', 'vif', 'mutual-information'],
    next: ['variance-threshold', 'mutual-information'],
    nextText: 'Combine with a variance filter, and use mutual information to catch non-linear relationships.',
  },

  'variance-threshold': {
    summary: 'Removing features whose variance is below a threshold — constant or almost-constant columns that carry no information.',
    simple: 'If a column has the same value in (almost) every row, it cannot help any model distinguish one example from another. VarianceThreshold removes such columns automatically. By default it removes only perfectly constant features; you can raise the threshold to remove near-constant ones too. It never looks at the target, so it is purely a data clean-up step.',
    why: 'Constant columns appear often: a flag that was never switched on, a country column in a single-country dataset, one-hot columns of very rare categories. They waste memory and compute, can break some algorithms (e.g. division by zero in scaling), and near-constant ones often add noise rather than signal.',
    how: [
      'Decide what counts as “near-constant” — for a binary feature with p = share of ones, variance is p(1−p).',
      'Set threshold, e.g. 0.8 × (1 − 0.8) = 0.16 removes binary features where one value appears in over 80% of rows.',
      'Note that variance depends on scale: either apply only to comparable features or scale first (MinMax) before thresholding.',
      'Place VarianceThreshold early in the Pipeline so it is fitted on training folds only.',
      'Check which columns were removed with get_feature_names_out().'
    ],
    whenToUse: [
      'As a first, cheap clean-up on any wide dataset',
      'After one-hot encoding to remove extremely rare dummy columns',
      'Automated pipelines where new constant columns may appear'
    ],
    whenToAvoid: [
      'Thresholds above zero on unscaled numeric features — variance in rupees and in lakhs differ by 10¹⁰',
      'Rare but important binary flags (fraud indicator present in 0.5% of rows) — low variance does not mean useless',
      'As your only selection method — it ignores the target'
    ],
    pros: [
      'Extremely fast and simple',
      'Safe default with threshold 0',
      'No target needed, so no target leakage',
      'Works in a Pipeline'
    ],
    cons: [
      'Ignores relationship with the target',
      'Scale-dependent for thresholds above 0',
      'Can drop rare-but-predictive flags',
      'Removes only the most obvious junk'
    ],
    math: {
      formulas: [
        { label: 'Sample variance', tex: String.raw`\operatorname{Var}(x_j) = \frac{1}{n}\sum_{i=1}^{n}(x_{ij}-\bar x_j)^2` },
        { label: 'Variance of a binary feature', tex: String.raw`\operatorname{Var}(x) = p(1-p)` }
      ],
      symbols: [['p', 'fraction of rows where the binary feature equals 1'], [String.raw`\bar x_j`, 'mean of feature j']],
    },
    example: 'An HR attrition dataset from an IT services firm has 64 columns. After one-hot encoding, 11 dummies (e.g. department = "Legal") are 1 for fewer than 0.3% of 14,000 employees, and "country = India" is constant. VarianceThreshold(0) drops the constant column; a threshold of 0.003 drops the 11 near-empty dummies.',
    code: String.raw`import pandas as pd
from sklearn.feature_selection import VarianceThreshold

df = pd.DataFrame({
    "country_india": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],      # constant
    "dept_legal":    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],      # 10% ones
    "is_remote":     [0, 1, 0, 1, 1, 0, 0, 1, 0, 1],      # 50% ones
    "tenure_years":  [1, 3, 5, 2, 8, 4, 6, 2, 9, 1],
})

vt0 = VarianceThreshold()                         # removes only constants
vt0.fit(df)
print("Variances:", dict(zip(df.columns, vt0.variances_.round(3).tolist())))
print("Kept (threshold=0):", list(vt0.get_feature_names_out()))

binary = df[["country_india", "dept_legal", "is_remote"]]
vt = VarianceThreshold(threshold=0.8 * (1 - 0.8))  # drop >80% same value
vt.fit(binary)
print("Kept binary (threshold=0.16):", list(vt.get_feature_names_out()))`,
    output: 'Prints each column’s variance, shows that only the constant column is dropped at threshold 0, and that both country_india and dept_legal are dropped at threshold 0.16, keeping is_remote.',
    pitfalls: [
      'Applying a non-zero threshold to features on different scales.',
      'Removing a rare flag that is actually very predictive of a rare target.',
      'Fitting the selector on the full dataset rather than inside the Pipeline.'
    ],
    related: ['correlation-selection', 'one-hot-encoding', 'rare-category-grouping', 'minmax-scaler', 'variance-std'],
    next: ['chi-square-selection', 'anova-f-test', 'mutual-information'],
    nextText: 'Next, use target-aware statistics to rank the remaining features.',
  },

  'chi-square-selection': {
    summary: 'Scoring non-negative (count or categorical) features by the χ² statistic, which measures how far their distribution across classes is from independence.',
    simple: 'The chi-square test asks: "if this feature had nothing to do with the class, what would we expect to see — and how far is reality from that?" Large differences between observed and expected counts give a high χ² score, meaning the feature and the class are related. In scikit-learn, SelectKBest(chi2) keeps the k highest-scoring features. It works for classification with non-negative features such as word counts, one-hot categories or frequencies.',
    why: 'For classification with many categorical or count features — like thousands of words in spam filtering — you need a fast, principled way to find the ones whose presence differs between classes. χ² compares observed and expected frequencies, is cheap to compute for all features at once, and has a long history in text classification.',
    how: [
      'Make sure all features are non-negative (counts, one-hot, TF-IDF, MinMax-scaled values).',
      'For each feature and class, compute the observed total O (sum of feature values in that class) and the expected total E if feature and class were independent.',
      'Sum (O − E)² / E across classes to get the χ² score; a p-value follows from the χ² distribution.',
      'Rank features by score and keep the top k (SelectKBest) or a top percentile (SelectPercentile).',
      'Put the selector in a Pipeline and tune k with cross-validation.'
    ],
    whenToUse: [
      'Classification targets',
      'Non-negative count or binary features (bag-of-words, one-hot categories)',
      'Very high-dimensional sparse data (text) where speed matters'
    ],
    whenToAvoid: [
      'Regression targets',
      'Features with negative values (e.g. standardised data) — scikit-learn raises an error',
      'Continuous features with no natural count meaning (use ANOVA F or mutual information)',
      'Very small expected counts, where the χ² approximation is unreliable'
    ],
    pros: [
      'Very fast, works on sparse matrices',
      'Statistically grounded with p-values',
      'Standard and effective for text classification',
      'Model-agnostic'
    ],
    cons: [
      'Only for non-negative features and categorical targets',
      'Univariate — ignores interactions and redundancy',
      'Sensitive to feature scale for non-binary features',
      'p-values become meaningless with huge sample sizes (everything is “significant”)'
    ],
    math: {
      formulas: [
        { label: 'Chi-square statistic', tex: String.raw`\chi^2 = \sum_{k=1}^{K} \frac{(O_k - E_k)^2}{E_k}` },
        { label: 'Expected value under independence', tex: String.raw`E_k = \Big(\sum_i x_{ij}\Big)\cdot\frac{n_k}{n}` }
      ],
      symbols: [['O_k', 'observed sum of the feature over samples of class k'], ['E_k', 'expected sum if the feature were independent of the class'], ['n_k / n', 'share of samples in class k'], ['K', 'number of classes']],
      notes: 'For a classic contingency table the sum runs over all cells (feature value × class). Larger χ² means stronger dependence.',
    },
    example: 'An e-commerce support team classifies 50,000 customer emails into refund, delivery and payment issues. From a 30,000-word vocabulary, SelectKBest(chi2, k=2000) keeps words like "refund", "courier" and "UPI" that are concentrated in one class, cutting training time by 90% with no loss in macro-F1.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

X, y = load_digits(return_X_y=True)      # pixel intensities 0-16 (non-negative counts)

scores, pvals = chi2(X, y)
scores = np.nan_to_num(scores)           # always-blank pixels give NaN -> treat as 0
top = scores.argsort()[::-1][:5]
print("Top 5 pixels by chi2:", top, scores[top].round(0))
print("Pixels with zero score (never inked):", int((scores == 0).sum()))

for k in [10, 20, 40, 64]:
    pipe = make_pipeline(SelectKBest(chi2, k=k), MultinomialNB())
    acc = cross_val_score(pipe, X, y, cv=5).mean()   # selection refit in each fold
    print(f"k={k:2d}: CV accuracy = {acc:.3f}")`,
    output: 'Prints the five most class-dependent pixels with their χ² scores, the number of always-blank pixels, then cross-validated Multinomial Naive Bayes accuracy for k = 10, 20, 40 and 64 features — around 40 pixels perform about as well as all 64.',
    pitfalls: [
      'Passing standardised (negative) features — chi2 raises a ValueError.',
      'Running chi2 on the full dataset and then cross-validating the model only.',
      'Treating p-values from millions of rows as evidence of practical importance.'
    ],
    related: ['anova-f-test', 'mutual-information', 'hypothesis-testing', 'p-values', 'bag-of-words', 'multinomial-nb'],
    next: ['anova-f-test', 'mutual-information'],
    nextText: 'For continuous features use the ANOVA F-test; for any non-linear dependence use mutual information.',
  },

  'anova-f-test': {
    summary: 'Ranks numeric features by the F statistic: how much the feature’s mean differs between classes relative to its spread within classes.',
    simple: 'ANOVA (analysis of variance) asks whether the average of a numeric feature is different across the classes. If loan defaulters have a much higher average utilisation than non-defaulters, and the values within each group are fairly tight, the F score is large. In scikit-learn, f_classif computes it for classification and f_regression computes the equivalent for a numeric target (based on correlation).',
    why: 'For classification with continuous features, you want a quick test of whether a feature separates the classes at all. ANOVA F compares between-class differences to within-class noise, which is exactly the separation a classifier needs. It is fast, gives p-values and works for any number of classes.',
    how: [
      'For each feature, compute the mean in each class and the overall mean.',
      'Between-class variance: how far class means are from the overall mean, weighted by class size.',
      'Within-class variance: how spread values are around their own class mean.',
      'F = between-class mean square ÷ within-class mean square; compare to the F distribution for a p-value.',
      'Keep the top-k features with SelectKBest(f_classif, k) inside a Pipeline and tune k with CV.',
      'For regression targets use f_regression (equivalent to testing the correlation coefficient).'
    ],
    whenToUse: [
      'Numeric features with a categorical target',
      'Quick ranking of many continuous features',
      'Relationships where class means differ (roughly linear / monotonic separation)'
    ],
    whenToAvoid: [
      'Non-linear relationships where class means are equal but distributions differ (e.g. one class in both tails)',
      'Heavily skewed features with outliers — means are distorted',
      'When interactions between features drive the target'
    ],
    pros: [
      'Fast, closed-form, scales to many features',
      'Works with multi-class targets',
      'Gives interpretable p-values',
      'Available for both classification (f_classif) and regression (f_regression)'
    ],
    cons: [
      'Only detects differences in means (linear dependence)',
      'Assumes roughly normal, equal-variance groups for exact p-values',
      'Univariate — ignores redundancy and interactions',
      'Sensitive to outliers'
    ],
    math: {
      formulas: [
        { label: 'F statistic', tex: String.raw`F = \frac{\sum_{k=1}^{K} n_k(\bar x_k - \bar x)^2 / (K-1)}{\sum_{k=1}^{K}\sum_{i \in k}(x_i - \bar x_k)^2 / (N-K)}` }
      ],
      symbols: [['K', 'number of classes'], ['n_k', 'number of samples in class k'], [String.raw`\bar x_k`, 'mean of the feature within class k'], [String.raw`\bar x`, 'overall mean'], ['N', 'total samples']],
      notes: 'Numerator = between-group mean square, denominator = within-group mean square. Large F → class means differ more than noise would explain.',
    },
    example: 'A wine distributor classifies wines into three cultivars from 13 lab measurements. ANOVA F ranks proline (F ≈ 207) and flavanoids (F ≈ 234) at the top and ash (F ≈ 13) near the bottom; a model on the top 5 features loses only about 1 percentage point of accuracy versus all 13.',
    code: String.raw`import pandas as pd
from sklearn.datasets import load_wine
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_wine(as_frame=True)
X, y = data.data, data.target

F, p = f_classif(X, y)
ranking = pd.DataFrame({"F": F.round(1), "p_value": p}, index=X.columns).sort_values("F", ascending=False)
print(ranking.head(5))
print(ranking.tail(2))

for k in [2, 5, 13]:
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(max_iter=1000))
    print(f"k={k:2d}: CV accuracy = {cross_val_score(pipe, X, y, cv=5).mean():.3f}")`,
    output: 'Prints the five highest-F features (flavanoids, proline, od280/od315, alcohol, colour intensity) and the two weakest, then CV accuracy for 2, 5 and 13 selected features — 5 features already reach about 0.95–0.97.',
    pitfalls: [
      'Using f_classif for a regression target (use f_regression).',
      'Assuming a low F means the feature is useless — it may matter non-linearly or in interaction.',
      'Selecting outside the cross-validation loop.'
    ],
    related: ['chi-square-selection', 'mutual-information', 'hypothesis-testing', 'p-values', 'lda', 'correlation-selection'],
    next: ['mutual-information'],
    nextText: 'Mutual information detects any kind of dependence, not just differences in means.',
  },

  'mutual-information': {
    summary: 'Measures how much knowing a feature reduces uncertainty about the target — capturing any (including non-linear) dependence.',
    simple: 'Mutual information (MI) answers: "how much does knowing this feature tell me about the target?" It is zero when the two are independent and grows as one becomes more predictable from the other. Unlike correlation or the F-test, MI also detects curved, U-shaped or threshold relationships. scikit-learn offers mutual_info_classif and mutual_info_regression, which estimate MI with a nearest-neighbour method for continuous features.',
    why: 'Correlation and ANOVA only see linear differences. A feature such as age can have a strong U-shaped effect on risk while having near-zero correlation; a linear filter would throw it away. MI is grounded in information theory and captures any statistical dependence, so it is a safer general-purpose univariate filter.',
    how: [
      'Choose mutual_info_classif (categorical target) or mutual_info_regression (numeric target).',
      'Tell the estimator which features are discrete with discrete_features to get correct estimates.',
      'Set random_state — the estimator adds small noise and uses k-nearest neighbours (n_neighbors, default 3).',
      'Rank features by MI score; scores are in nats (natural-log units) and are ≥ 0.',
      'Use SelectKBest(score_func=...) inside a Pipeline and tune k with CV.'
    ],
    whenToUse: [
      'Suspected non-linear relationships',
      'Mixed discrete and continuous features',
      'General-purpose filter for both classification and regression'
    ],
    whenToAvoid: [
      'Very small datasets — MI estimates are noisy',
      'Very large datasets with many features where nearest-neighbour estimation becomes slow',
      'When you need to detect redundancy between features (MI with the target does not tell you that)'
    ],
    pros: [
      'Captures any kind of dependence, not only linear',
      'Works for classification and regression',
      'Scale-invariant in theory',
      'Interpretable as “information shared”'
    ],
    cons: [
      'Estimates are noisy and depend on n_neighbors and sample size',
      'Slower than F or χ²',
      'Still univariate: ignores interactions and redundancy',
      'No direct p-value'
    ],
    math: {
      formulas: [
        { label: 'Mutual information (discrete)', tex: String.raw`I(X;Y) = \sum_{x}\sum_{y} p(x,y)\,\log\frac{p(x,y)}{p(x)\,p(y)}` },
        { label: 'Relation to entropy', tex: String.raw`I(X;Y) = H(Y) - H(Y \mid X)` }
      ],
      symbols: [['p(x,y)', 'joint probability'], ['p(x), p(y)', 'marginal probabilities'], ['H(Y)', 'entropy (uncertainty) of the target'], [String.raw`H(Y \mid X)`, 'remaining uncertainty once X is known']],
      notes: 'I(X;Y) = 0 if and only if X and Y are independent. For continuous variables the sums become integrals.',
    },
    example: 'A health-insurance start-up predicts annual claim amount. BMI has a U-shaped relationship with claims (both underweight and obese customers claim more), so its Pearson correlation is only 0.05, but its mutual information ranks it third of 20 features. Keeping it reduces MAE by ₹1,800 per policy.',
    code: String.raw`import numpy as np
from sklearn.feature_selection import f_regression, mutual_info_regression

rng = np.random.default_rng(42)
n = 2000
X = rng.uniform(-3, 3, size=(n, 3))
y = (X[:, 0] ** 2                      # U-shaped (non-linear) effect
     + 0.8 * X[:, 1]                   # linear effect
     + rng.normal(0, 0.5, n))          # X[:, 2] is pure noise

F, _ = f_regression(X, y)
mi = mutual_info_regression(X, y, random_state=42)
for j, name in enumerate(["x0 (U-shape)", "x1 (linear)", "x2 (noise)"]):
    print(f"{name:13s} F = {F[j]:7.1f}   MI = {mi[j]:.3f}")`,
    output: 'The F-test gives the U-shaped feature x0 a tiny score (similar to noise) while mutual information ranks it highest; the linear feature x1 scores well on both and the noise feature is near zero on both.',
    pitfalls: [
      'Forgetting random_state, so rankings change between runs.',
      'Not flagging discrete features, which biases the estimate.',
      'Reading small MI differences on small samples as meaningful.'
    ],
    related: ['information-gain', 'anova-f-test', 'correlation-selection', 'chi-square-selection', 'conditional-probability'],
    next: ['information-gain', 's4-wrapper'],
    nextText: 'Information gain is the same idea used inside decision trees; wrappers go beyond one-feature-at-a-time scoring.',
  },

  'information-gain': {
    summary: 'The reduction in target entropy after splitting the data by a feature — the criterion decision trees use and a filter score for categorical features.',
    simple: 'Entropy measures how mixed or uncertain the target is: a 50/50 churn split has maximum uncertainty, a 100/0 split has none. Information gain (IG) is how much that uncertainty drops when you split the data by a feature. If splitting customers by "contract type" produces groups that are mostly churners or mostly loyal, the IG is high. For discrete features, IG equals the mutual information between the feature and the target.',
    why: 'IG gives an intuitive, information-theoretic score for how useful a categorical feature is for classification. It is the heart of ID3/C4.5 decision trees (scikit-learn trees can use criterion="entropy") and a useful filter for ranking features. Understanding it also explains why trees favour features with many distinct values.',
    how: [
      'Compute target entropy H(Y) on the training set.',
      'For each value v of feature X, compute the entropy of Y within that subset.',
      'Weight each subset’s entropy by its size and add them up: the conditional entropy H(Y | X).',
      'IG = H(Y) − H(Y | X); higher is better.',
      'Beware: features with many values (IDs, pincodes) get inflated IG; use gain ratio (IG ÷ split entropy) or limit cardinality.',
      'In scikit-learn, mutual_info_classif with discrete_features=True gives the same quantity (in nats).'
    ],
    whenToUse: [
      'Ranking categorical features for classification',
      'Understanding and tuning decision trees',
      'Explaining feature usefulness to non-technical audiences (“splitting on X removes 30% of uncertainty”)'
    ],
    whenToAvoid: [
      'High-cardinality features without correction — IG is biased toward them',
      'Continuous features without sensible binning',
      'Regression targets (use variance reduction instead)'
    ],
    pros: [
      'Intuitive information-theoretic meaning',
      'Handles multi-class targets naturally',
      'Same principle that drives tree splitting',
      'Cheap for categorical features'
    ],
    cons: [
      'Biased toward features with many distinct values',
      'Needs discretisation for continuous features',
      'Univariate when used as a filter',
      'Estimates are unstable for rare categories'
    ],
    math: {
      formulas: [
        { label: 'Entropy', tex: String.raw`H(Y) = -\sum_{c} p_c \log_2 p_c` },
        { label: 'Information gain', tex: String.raw`IG(Y, X) = H(Y) - \sum_{v \in \text{values}(X)} \frac{|S_v|}{|S|}\, H(Y \mid X = v)` },
        { label: 'Gain ratio (C4.5 correction)', tex: String.raw`GR = \frac{IG(Y,X)}{-\sum_v \frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|}}` }
      ],
      symbols: [['p_c', 'share of class c'], ['S_v', 'subset of rows where X = v'], ['|S|', 'number of rows']],
      notes: 'Entropy is 1 bit for a balanced binary target and 0 for a pure one.',
    },
    example: 'A broadband provider in Jaipur has 40% churn. Splitting by contract type (monthly: 70% churn; annual: 8%) reduces entropy from 0.97 bits to 0.62 bits — an information gain of 0.35 bits — making it the top-ranked feature, well ahead of payment method (IG 0.04).',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

def entropy(y):
    p = y.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

def info_gain(df, feature, target):
    weights = df[feature].value_counts(normalize=True)
    cond = sum(w * entropy(df.loc[df[feature] == v, target]) for v, w in weights.items())
    return entropy(df[target]) - cond

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({"contract": rng.choice(["monthly", "annual"], n, p=[0.5, 0.5]),
                   "payment": rng.choice(["upi", "card", "netbanking"], n)})
df["churn"] = (rng.random(n) < np.where(df.contract == "monthly", 0.70, 0.08)).astype(int)

print(f"H(churn) = {entropy(df.churn):.3f} bits")
for f in ["contract", "payment"]:
    print(f"IG(churn, {f}) = {info_gain(df, f, 'churn'):.3f} bits")

codes = df[["contract", "payment"]].apply(lambda s: s.astype("category").cat.codes)
mi = mutual_info_classif(codes, df.churn, discrete_features=True, random_state=42)
print("sklearn MI in bits:", (mi / np.log(2)).round(3))`,
    output: 'Prints the target entropy (about 0.95 bits), information gain for contract (around 0.3 bits) and payment (near 0), and confirms that scikit-learn’s discrete mutual information gives the same values after converting nats to bits.',
    pitfalls: [
      'Ranking an ID-like column (customer_id, pincode) highly because each value is “pure”.',
      'Comparing IG computed with log base 2 (bits) and natural log (nats) without converting.',
      'Computing IG on all data, including the test set.'
    ],
    related: ['mutual-information', 'decision-tree', 'chi-square-selection', 'tree-feature-importance', 'high-cardinality-handling'],
    next: ['s4-wrapper', 's4-embedded'],
    nextText: 'Filters score one feature at a time; wrapper and embedded methods evaluate features in the context of a model.',
  },
};
