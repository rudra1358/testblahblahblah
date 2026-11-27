// Stage 3 — numerical outliers: detection (IQR, z-score, modified z) and treatment.
export default {
  's3-num-outliers': {
    summary: 'Detect extreme numeric values (IQR, z-score, modified z-score) and decide whether to remove, cap, transform or keep them with robust methods.',
    simple: "An outlier is a value far from the rest — a ₹40 lakh order among ₹2,000 orders, or a 45 °C reading from a fridge. Handling them is a two-step job. First **detect** them with a rule: IQR fences (good default for skewed data), z-scores (for roughly normal data) or the modified z-score (robust, uses the median). Then **decide** what each one is: an error (remove or fix), a real but extreme value (cap/winsorize or log-transform), a common feature of the data (use robust scalers, losses or trees), or the very signal you are hunting (anomaly detection). Fences and caps must be learned on training data only.",
    related: ['dec-outliers', 'box-plots', 'distribution-analysis', 'anomaly-detection', 'invalid-records'],
    next: ['dec-outlier-treatment', 'iqr-method'],
  },

  'dec-outlier-treatment': {
    summary: 'Decide whether an extreme value is an error, a real extreme, a skew issue, a pervasive pattern, or the signal itself — each needs a different fix.',
    simple: "Detecting an outlier is the easy part; deciding what to do with it requires understanding where it came from. A typo should be removed or corrected. A genuine but extreme customer can be capped so it does not dominate a linear model. A whole column with a long right tail is better log-transformed than clipped. If outliers are everywhere, choose methods that are naturally robust. And if outliers are exactly what the business wants to find — fraud, machine failure — you must not remove them at all.",
    why: "Blindly deleting outliers is one of the most common and damaging preprocessing mistakes: it can remove the high-value customers, the fraud cases or the failures the model exists to catch, and it makes the model overconfident on new data that does contain extremes. Blindly keeping them can let a single typo bend a linear regression. The right action depends on the cause, not on the statistic.",
    how: [
      "Is it impossible or clearly a recording error (age 230, temperature −999, an extra zero typed)? → Trimming: remove the row or set the value to NaN and impute (training data only).",
      "Is it real but extreme, and you use a linear / distance-based model that it would dominate? → Capping or winsorization at fences or percentiles learned on training data.",
      "Is the whole column heavily right-skewed (income, prices, counts), so many points look like outliers? → Log transform (or Box-Cox / Yeo-Johnson) instead of cutting values.",
      "Are there many outliers and you want to keep every row? → Robust methods: RobustScaler, Huber/quantile losses, or tree-based models that are insensitive to extreme feature values.",
      "Are the extreme points exactly what you need to find (fraud, intrusions, defects)? → Keep them and treat the problem as anomaly detection.",
      "Ask a domain expert about a sample of flagged values before deciding — the cause is a business question.",
    ],
    example: "A courier company's `delivery_time_hours` has values up to 900. Inspection shows three groups: values over 2,000 km/h implied speed (data-entry errors → removed), 3–10 day deliveries to remote north-east pincodes (real → kept, column log-transformed for the linear ETA model), and parcels stuck for weeks in customs (the operations team wants to predict these → a separate anomaly/classification model). One rule for all would have been wrong for at least two of the groups.",
    pitfalls: [
      "Removing outliers from the test set or production data — the model must face reality.",
      "Using one global rule (e.g. drop |z| > 3) without understanding the causes.",
      "Treating fraud or failure cases as noise and deleting them.",
    ],
    related: ['iqr-method', 'z-score-method', 'modified-z-score', 'anomaly-detection', 'invalid-records', 'dec-outliers'],
    next: ['trimming', 'capping', 'robust-methods'],
  },

  'iqr-method': {
    summary: 'Flag values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR — the box-plot rule, robust and distribution-free.',
    simple: "The IQR method uses the middle half of the data to decide what is “far away”. Q1 is the 25th percentile and Q3 the 75th; their difference, the interquartile range (IQR), is the width of the middle 50%. Anything more than 1.5 IQRs below Q1 or above Q3 is flagged as an outlier — exactly the dots you see beyond the whiskers of a box plot. Because percentiles are barely affected by extreme values, the rule is not fooled by the outliers it is trying to find.",
    why: "You need an objective, repeatable rule to flag extreme values before deciding how to treat them. Mean-and-standard-deviation rules break down when the outliers themselves inflate the standard deviation, and they assume a bell shape. The IQR rule makes no distribution assumption and gives fences that can be stored and re-used on new data.",
    how: [
      "Using training data only, compute Q1 (25th percentile) and Q3 (75th percentile).",
      "Compute IQR = Q3 − Q1.",
      "Lower fence = Q1 − 1.5·IQR, upper fence = Q3 + 1.5·IQR (use 3·IQR for “extreme” outliers only).",
      "Flag training values outside the fences; inspect them before acting.",
      "Store the fences and apply the same ones to test and production data (e.g. to cap, or to raise a data-quality alert).",
      "For strongly skewed data, consider computing fences on the log scale, otherwise most of the long tail gets flagged.",
    ],
    whenToUse: [
      "First-pass outlier detection on any numeric column.",
      "Skewed or non-normal data where z-scores are unreliable.",
      "Deriving caps for capping/winsorization.",
      "Data-quality monitoring of production inputs.",
    ],
    whenToAvoid: [
      "Heavily skewed columns on the raw scale — legitimate high values get flagged (transform first).",
      "Columns with very few distinct values (Q1 = Q3 gives IQR = 0, flagging everything else).",
      "Multivariate outliers (a 1.9 m tall, 40 kg person) — each value alone looks fine; use multivariate methods.",
    ],
    pros: [
      "Robust: fences are not inflated by the outliers.",
      "No normality assumption; easy to explain with a box plot.",
      "Fences are simple numbers to store and reuse.",
    ],
    cons: [
      "The 1.5 multiplier is a convention, not a law.",
      "Flags many legitimate points in long-tailed data.",
      "Univariate only — looks at one column at a time.",
    ],
    math: {
      formulas: [
        { label: 'Interquartile range', tex: String.raw`\mathrm{IQR}=Q_3-Q_1` },
        { label: 'Fences', tex: String.raw`L=Q_1-k\cdot\mathrm{IQR},\qquad U=Q_3+k\cdot\mathrm{IQR},\qquad k=1.5\ (\text{or }3)` },
      ],
      symbols: [[String.raw`Q_1, Q_3`, '25th and 75th percentiles of the training data'], ['k', 'fence multiplier: 1.5 = outlier, 3 = extreme outlier'], ['L, U', 'lower and upper fences; values outside are flagged']],
      notes: 'For normally distributed data the 1.5·IQR fences sit at about ±2.7σ, flagging roughly 0.7% of points.',
    },
    example: "A quick-commerce app reviews 2 lakh basket values. On training data Q1 = ₹420, Q3 = ₹1,150, IQR = ₹730, so the upper fence is ₹2,245 and 6% of baskets are flagged — mostly genuine monthly stock-ups. Computing the fences on log(basket value) flags only 0.8%, which turn out to be bulk office orders and a few test transactions — a much more useful review list.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
values = np.concatenate([rng.lognormal(7, 0.5, 990), rng.uniform(20000, 60000, 10)])  # order value, ₹
train, test = train_test_split(pd.Series(values, name="order_value"), test_size=0.2, random_state=42)

def iqr_fences(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

lo, hi = iqr_fences(train)                                  # learned on TRAIN only
print(f"Fences: [{lo:,.0f}, {hi:,.0f}]")
print("Flagged in train:", ((train < lo) | (train > hi)).sum(), "of", len(train))
print("Flagged in test (same fences):", ((test < lo) | (test > hi)).sum(), "of", len(test))

log_lo, log_hi = iqr_fences(np.log(train))                  # fences on the log scale
flag_log = (np.log(train) < log_lo) | (np.log(train) > log_hi)
print("Flagged in train on log scale:", flag_log.sum())
print("Largest flagged values (log rule):", sorted(train[flag_log].round(-2))[-5:])`,
    output: "On the raw scale the fences flag 43 of 800 training orders — most are just the natural long tail of a log-normal distribution. On the log scale only 13 are flagged, and the largest of them are the injected ₹20,000–60,000 bulk orders. The same stored fences are applied to the test set, never recomputed on it.",
    pitfalls: [
      "Recomputing fences on the test set or on each production batch.",
      "Applying 1.5·IQR to raw skewed data and deleting a big chunk of real customers.",
      "Treating flagged points as errors without inspection.",
    ],
    related: ['box-plots', 'z-score-method', 'modified-z-score', 'capping', 'winsorization', 'dec-outlier-treatment'],
    next: ['dec-outlier-treatment', 'modified-z-score'],
    nextText: "Once values are flagged, decide what each one is; for a robust alternative score, see the modified z-score.",
  },

  'z-score-method': {
    summary: 'Flag values more than about 3 standard deviations from the mean — simple, but only reliable for roughly normal data with few outliers.',
    simple: "A z-score says how many standard deviations a value is from the mean: z = 0 is exactly average, z = 2 is two standard deviations above. For bell-shaped (normal) data, 99.7% of values fall within ±3, so anything beyond is unusual and gets flagged. The catch is that the mean and standard deviation are themselves pulled by outliers, so a few big outliers can hide each other (“masking”), and with small samples the rule can mathematically never flag anything.",
    why: "It gives a quick, intuitive “how unusual is this?” number that is easy to explain and to monitor over time (e.g. sensor readings). For large, roughly normal datasets it works well and is the basis of many control-chart style alerts.",
    how: [
      "On training data compute the mean μ and standard deviation σ of the column.",
      "For each value compute z = (x − μ) / σ.",
      "Flag |z| > 3 (sometimes 2.5 or 3.5 depending on tolerance).",
      "Apply the stored μ and σ to test and production data.",
      "Check normality first (histogram, Q-Q plot); for skewed data use IQR or modified z-scores, or transform first.",
    ],
    whenToUse: [
      "Large samples from roughly normal distributions (sensor noise, measurement errors, test scores).",
      "Monitoring dashboards where a familiar “3-sigma” rule is expected.",
      "After a log/Box-Cox transform has made the data roughly normal.",
    ],
    whenToAvoid: [
      "Skewed data (income, prices) — the threshold is meaningless.",
      "Many or large outliers — they inflate σ and mask each other.",
      "Small samples: with n points, |z| can never exceed √(n − 1), so with 10 or fewer points |z| > 3 is impossible.",
    ],
    pros: [
      "Very simple and widely understood.",
      "Gives a continuous “unusualness” score.",
      "Works well on large, normal data.",
    ],
    cons: [
      "Mean and σ are not robust; masking and swamping occur.",
      "Assumes normality.",
      "Unreliable for small samples.",
    ],
    math: {
      formulas: [
        { label: 'Z-score', tex: String.raw`z_i=\frac{x_i-\mu}{\sigma}` },
        { label: 'Flag rule', tex: String.raw`|z_i|>3` },
        { label: 'Largest possible |z| in a sample of n (σ with ddof = 0)', tex: String.raw`\max_i|z_i|\le\sqrt{n-1}` },
      ],
      symbols: [[String.raw`\mu`, 'training mean'], [String.raw`\sigma`, 'training standard deviation'], ['n', 'sample size']],
      notes: 'Under a normal distribution P(|z| > 3) ≈ 0.27%, so even clean data with 1 lakh rows will have about 270 flagged points.',
    },
    example: "A vaccine cold-chain operator logs fridge temperatures every minute (mean 4.0 °C, σ 0.5 °C, roughly normal). Readings with |z| > 3 (below 2.5 °C or above 5.5 °C) raise an alert. It works well across thousands of readings — but on a 10-reading daily summary, a broken 25 °C reading produced z just under 3 and was never flagged, so the team switched to modified z-scores for small batches.",
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
temps = rng.normal(4.0, 0.5, 1000)                 # fridge temperature, °C
temps[[10, 200, 850]] = [9.5, 11.0, -3.0]          # two faults in train, one in test
train, test = temps[:800], temps[800:]

mu, sigma = train.mean(), train.std()              # learned on TRAIN only
print(f"Train mean={mu:.2f}  std={sigma:.2f}")
z_test = (test - mu) / sigma
print("Test readings flagged (|z| > 3):", np.round(test[np.abs(z_test) > 3], 1))

# Masking / small-sample problem
small = np.array([4.1, 3.9, 4.0, 4.2, 3.8, 4.1, 4.0, 3.9, 4.2, 25.0])
z_small = (small - small.mean()) / small.std()
print(f"Max |z| among 10 readings incl. 25 °C: {np.abs(z_small).max():.3f}  (limit sqrt(n-1) = {np.sqrt(9):.0f})")`,
    output: "The training σ is inflated by the two faults (0.58 instead of 0.5), yet with 800 points the −3 °C test reading is still flagged — together with one genuine 2.2 °C reading, a reminder that 3-sigma rules also raise false alarms. In the 10-reading example the obvious 25 °C fault gets |z| ≈ 2.999, just below the theoretical maximum √(n − 1) = 3 — the |z| > 3 rule can never flag it.",
    pitfalls: [
      "Using z-scores on skewed money columns.",
      "Computing μ and σ including the test set.",
      "Using |z| > 3 on small groups (per-store, per-day) where it cannot trigger.",
    ],
    related: ['modified-z-score', 'iqr-method', 'standard-scaler', 'normal-distribution', 'variance-std', 'qq-plots'],
    next: ['modified-z-score', 'dec-outlier-treatment'],
    nextText: "The modified z-score fixes the masking and small-sample weaknesses by using the median and MAD.",
  },

  'modified-z-score': {
    summary: 'A robust z-score using the median and MAD: M = 0.6745·(x − median)/MAD, flag |M| > 3.5.',
    simple: "The modified z-score is the outlier-proof version of the z-score. Instead of the mean it uses the median, and instead of the standard deviation it uses the MAD — the median of the absolute distances from the median. Neither moves much when a few crazy values appear, so outliers cannot hide each other. The constant 0.6745 rescales the score so that it is comparable with an ordinary z-score on normal data, and the usual cut-off is 3.5.",
    why: "Z-scores fail exactly when you need them most: when outliers are large or numerous they inflate the standard deviation and mask themselves, and in small batches they can never exceed 3. The median and MAD have a 50% breakdown point — up to half the data can be corrupted before they become meaningless.",
    how: [
      "On training data compute the median x̃ of the column.",
      "Compute MAD = median(|xᵢ − x̃|).",
      "For each value compute M = 0.6745·(x − x̃)/MAD.",
      "Flag |M| > 3.5 (the Iglewicz–Hoaglin recommendation).",
      "Store x̃ and MAD and reuse them for test/production data.",
      "If MAD = 0 (more than half the values identical), fall back to the mean absolute deviation or the IQR rule.",
    ],
    whenToUse: [
      "Small batches (per store, per day, per machine).",
      "Data contaminated with several large outliers.",
      "Roughly symmetric data where you want a robust z-like score.",
    ],
    whenToAvoid: [
      "Columns where most values are identical (MAD = 0).",
      "Strongly skewed data — still symmetric around the median; transform first or use log-scale IQR.",
    ],
    pros: [
      "Highly robust (50% breakdown point).",
      "Works in small samples.",
      "Comparable to ordinary z-scores on normal data.",
    ],
    cons: [
      "Breaks when MAD = 0.",
      "Assumes symmetric spread around the median.",
      "Less familiar to stakeholders than the 3-sigma rule.",
    ],
    math: {
      formulas: [
        { label: 'Median absolute deviation', tex: String.raw`\mathrm{MAD}=\operatorname{median}_i\left(|x_i-\tilde{x}|\right)` },
        { label: 'Modified z-score', tex: String.raw`M_i=\frac{0.6745\,(x_i-\tilde{x})}{\mathrm{MAD}},\qquad \text{flag if } |M_i|>3.5` },
      ],
      symbols: [[String.raw`\tilde{x}`, 'training median'], ['MAD', 'median absolute deviation from the median'], ['0.6745', String.raw`the 75th percentile of the standard normal, so that for normal data MAD ≈ 0.6745·σ`]],
      notes: 'Dividing MAD by 0.6745 (equivalently multiplying by 1.4826) turns it into a robust estimate of σ.',
    },
    example: "A pharmacy chain checks each store's daily sales of 300 SKUs. On one day a store reports 10 normal values around ₹4,000 and one ₹25,000 entry (a decimal-point error). The z-score of the bad value is just under 3, but its modified z-score is above 90, so the data pipeline catches it before it reaches the demand-forecasting model.",
    code: String.raw`import numpy as np

def fit_mad(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return med, mad

def modified_z(x, med, mad):
    return 0.6745 * (x - med) / mad

small = np.array([4.1, 3.9, 4.0, 4.2, 3.8, 4.1, 4.0, 3.9, 4.2, 25.0])
z = (small - small.mean()) / small.std()
med, mad = fit_mad(small)
m = modified_z(small, med, mad)
print("classic |z| max  :", np.abs(z).max().round(3), "-> flagged:", small[np.abs(z) > 3])
print("modified |M| max :", np.abs(m).max().round(1), "-> flagged:", small[np.abs(m) > 3.5])

# Fit on training data, apply to new data
rng = np.random.default_rng(42)
train = rng.normal(100, 10, 500)
train[:15] = rng.uniform(300, 400, 15)               # 3% gross errors
med, mad = fit_mad(train)
print(f"robust sigma estimate = {mad / 0.6745:.1f}  vs plain std = {train.std():.1f}")
new = np.array([95.0, 128.0, 150.0, 350.0])
print("new values:", new, "-> |M| =", np.abs(modified_z(new, med, mad)).round(1))`,
    output: "In the 10-reading batch the classic z-score flags nothing (max ≈ 2.999) while the modified z-score flags 25.0 with |M| ≈ 94. On the contaminated training set the robust σ estimate (about 9.6) stays close to the true 10 while the ordinary std (about 44) is inflated four-fold by the 3% errors. Of the new values, 150 and 350 exceed 3.5 and would be flagged; 95 and 128 would not.",
    pitfalls: [
      "Forgetting the 0.6745 constant, which changes the meaning of the 3.5 cut-off.",
      "Dividing by a MAD of zero for columns dominated by one value.",
      "Using it on raw, heavily skewed data.",
    ],
    related: ['z-score-method', 'iqr-method', 'robust-scaler', 'central-tendency', 'robust-methods'],
    next: ['dec-outlier-treatment'],
    nextText: "Detection done — now decide whether to remove, cap, transform or keep each flagged value.",
  },

  'winsorization': {
    summary: 'Replace values below the p-th and above the (100 − p)-th training percentile with those percentiles, keeping every row.',
    simple: "Winsorization pulls the most extreme values in to the edge of the “normal” range instead of deleting them. You choose percentiles, e.g. the 1st and 99th; any value below the 1st percentile is set to the 1st-percentile value and any value above the 99th is set to the 99th-percentile value. Every row stays in the dataset, but a handful of extreme values can no longer dominate the model.",
    why: "In linear models and anything based on means or squared errors, one extreme value can drag coefficients and scaling far away from what fits the majority. Removing rows loses data and cannot be done at prediction time; winsorization limits the influence of extremes while keeping the rows and their other features, and the same percentile limits apply cleanly to new data.",
    how: [
      "Pick the limits, typically 1st/99th or 5th/95th percentiles (can be one-sided).",
      "Compute those percentiles per column on the **training** data only and store them.",
      "Clip each column to its stored [lower, upper] range — in training, test and production.",
      "Implement it as a transformer (fit stores the percentiles, transform clips) so it lives inside the Pipeline.",
      "Compare CV performance with and without winsorization, and with different percentiles.",
    ],
    whenToUse: [
      "Real but extreme values that over-influence linear models, distance methods or means.",
      "Financial ratios and returns, where extreme tails are common.",
      "When you must keep every row (e.g. all customers must be scored).",
    ],
    whenToAvoid: [
      "Tree-based models — they split on order, so extreme values rarely hurt.",
      "When the extremes are the signal (fraud, failures).",
      "Clear errors — fix or remove them instead of moving them to the edge.",
    ],
    pros: [
      "Keeps all rows; reduces outlier influence.",
      "Percentile limits adapt to each column's scale.",
      "Easy to apply consistently to new data.",
    ],
    cons: [
      "Creates a pile-up of identical values at the limits.",
      "The percentile choice is arbitrary and should be validated.",
      "Hides information about just how extreme the values were.",
    ],
    math: {
      formulas: [
        { label: 'Winsorized value', tex: String.raw`x_i^{w}=\min\!\big(\max(x_i,\;q_{p}),\;q_{1-p}\big)` },
      ],
      symbols: [[String.raw`q_p`, 'the p-quantile of the training data (e.g. p = 0.01)'], [String.raw`q_{1-p}`, 'the (1 − p)-quantile (e.g. 0.99)']],
      notes: 'Winsorization is capping where the caps are percentiles; capping is the general idea with any thresholds (domain limits, IQR fences).',
    },
    example: "A bank's credit-risk scorecard uses `debt_to_income`, which is 0.2–0.6 for most customers but reaches 45 for a few self-employed applicants with tiny declared incomes. Winsorizing at the 1st/99th training percentiles (0.05 and 2.8) stops those 1% of applicants from flattening the logistic-regression coefficient, improving the Gini coefficient by 3 points without dropping anyone from scoring.",
    code: String.raw`import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to percentiles learned on the training data."""
    def __init__(self, lower=1.0, upper=99.0):
        self.lower, self.upper = lower, upper
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(X, [self.lower, self.upper], axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)

rng = np.random.default_rng(42)
n = 1000
x_true = rng.normal(0, 1, n)
y = 3 * x_true + rng.normal(0, 1, n)
x_obs = x_true.copy()
bad = rng.random(n) < 0.02
x_obs[bad] *= 25                                   # 2% wildly inflated readings
X = x_obs.reshape(-1, 1)

for name, pipe in [("plain", make_pipeline(LinearRegression())),
                   ("winsorized 1-99%", make_pipeline(Winsorizer(1, 99), LinearRegression()))]:
    r2 = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()
    slope = pipe.fit(X, y)[-1].coef_[0]
    print(f"{name:17s} CV R^2 = {r2:.3f}   slope = {slope:.2f} (true 3)")
print("Learned limits:", np.round(make_pipeline(Winsorizer()).fit(X)[0].lo_, 2), np.round(make_pipeline(Winsorizer()).fit(X)[0].hi_, 2))`,
    output: "The plain regression's slope is dragged to about 0.4 (true 3) by the 2% inflated readings and its CV R² is only about 0.15. With the Winsorizer inside the pipeline (percentiles learned on each training fold), the slope recovers to about 2.65 and CV R² jumps to about 0.80. The last line shows the learned 1st/99th percentile limits.",
    pitfalls: [
      "Computing the percentiles on the full dataset before splitting.",
      "Using a stateless `FunctionTransformer` with `np.percentile` inside — it would recompute limits on every batch, including test data.",
      "Winsorizing the target in the test set and reporting the improved error as real.",
    ],
    related: ['capping', 'iqr-method', 'trimming', 'robust-methods', 'sklearn-pipeline', 'dec-outlier-treatment'],
    next: ['capping', 's3-num-scaling'],
    nextText: "Capping generalises winsorization to domain or IQR-based limits; once extremes are tamed, move on to scaling.",
  },

  'capping': {
    summary: 'Clip values to fixed limits (business rules or IQR fences learned on training data) so extreme values stop dominating the model.',
    simple: "Capping (or clipping) sets every value above an upper limit to that limit, and every value below a lower limit to that limit. The limits come from domain knowledge (“count ages above 100 as 100”), from IQR fences, or from percentiles (which is called winsorization). The row stays, the order of values is preserved, but extreme numbers no longer have outsized influence on linear models, distances or scalers.",
    why: "A few real but extreme values can control a linear model's slope, stretch a MinMax scaler so everyone else is squeezed near 0, or dominate KNN distances. Capping limits that leverage while keeping every row available for training and scoring. Because the limits are stored, production data is treated exactly like training data.",
    how: [
      "Choose the limit source: business rule (fixed numbers), IQR fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR) or percentiles.",
      "Learn data-driven limits on training data only and store them.",
      "Apply `np.clip(x, lower, upper)` to train, test and production with the stored limits.",
      "Wrap it in a transformer so it is fitted inside the Pipeline and cross-validation.",
      "Optionally add a 0/1 “was capped” flag if the extremeness itself is informative.",
    ],
    whenToUse: [
      "Real extreme values that hurt linear, distance-based or neural models.",
      "Known physical or business limits (age ≤ 100, discount ≤ 100%).",
      "Protecting production from absurd inputs (sensor spikes) without rejecting the request.",
    ],
    whenToAvoid: [
      "Tree models, which are insensitive to extreme feature values.",
      "Extremes that carry the signal you want to predict.",
      "Heavily skewed columns — a log transform keeps more information than chopping the tail.",
    ],
    pros: [
      "Keeps every row and preserves ordering.",
      "Simple, fast and transparent.",
      "Doubles as a production safety guard.",
    ],
    cons: [
      "Distorts the distribution at the limits (spikes).",
      "Choice of limits needs validation.",
      "Loses the information about how extreme a value was.",
    ],
    math: {
      formulas: [{ label: 'Clipping', tex: String.raw`x_i^{c}=\min\!\big(\max(x_i,\;L),\;U\big)` }],
      symbols: [['L, U', 'lower and upper limits — fixed business values or fences/percentiles learned on training data']],
    },
    example: "A ride-hailing company predicts trip fare from distance. GPS glitches occasionally report 900 km trips inside Bengaluru. Capping distance at the training upper IQR fence (about 38 km) — plus a hard business cap of 150 km for outstation trips — keeps those rows in training while stopping them from flattening the linear fare model's per-km coefficient.",
    code: String.raw`import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

class IQRCapper(BaseEstimator, TransformerMixin):
    """Clip each column to IQR fences learned in fit()."""
    def __init__(self, k=1.5):
        self.k = k
    def fit(self, X, y=None):
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.lower_, self.upper_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
        return self
    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)

rng = np.random.default_rng(42)
km = rng.gamma(3, 4, 2000)                         # trip distance, km
fare = 50 + 14 * km + rng.normal(0, 20, 2000)      # ₹
glitch = rng.random(2000) < 0.01
km[glitch] = rng.uniform(300, 900, glitch.sum())   # GPS glitches; fare is still correct
X_train, X_test, y_train, y_test = train_test_split(km.reshape(-1, 1), fare, test_size=0.25, random_state=42)

for name, pipe in [("no capping", make_pipeline(StandardScaler(), LinearRegression())),
                   ("IQR capping", make_pipeline(IQRCapper(k=1.5), StandardScaler(), LinearRegression()))]:
    pipe.fit(X_train, y_train)
    mae = np.abs(pipe.predict(X_test) - y_test).mean()
    print(f"{name:12s} test MAE = ₹{mae:.0f}")
capper = pipe[0]
print(f"Learned caps (train): [{capper.lower_[0]:.1f}, {capper.upper_[0]:.1f}] km")`,
    output: "Without capping, the 1% of 300–900 km glitches flatten the per-km slope, so the test MAE is about ₹78. With the IQRCapper fitted on training data inside the pipeline, the glitches are pulled down to the upper fence (about 29 km) and the test MAE drops to about ₹21. The learned caps are printed; the lower fence is negative, so effectively only the upper cap applies.",
    pitfalls: [
      "Computing caps on all data, or recomputing them on test data.",
      "Capping with a stateless function inside the pipeline (limits change per batch).",
      "Capping a feature where the extreme values are exactly the cases you care about.",
    ],
    related: ['winsorization', 'iqr-method', 'trimming', 'minmax-scaler', 'sklearn-pipeline', 'dec-outlier-treatment'],
    next: ['s3-num-scaling', 'log-transform'],
    nextText: "After limiting extremes, scale the features; if the whole column is skewed, a log transform may be better than capping.",
  },

  'trimming': {
    summary: 'Remove rows whose values are errors or impossible — only from the training data, and only after checking the cause.',
    simple: "Trimming means deleting the outlier rows. It is the right tool when a value is clearly wrong — an extra zero typed, a sensor reporting −999, a test account — and cannot be corrected. Because scikit-learn pipelines cannot drop rows, trimming is done on the training data before fitting. The test set and production data are never trimmed; instead, invalid inputs there are caught by validation rules.",
    why: "Genuine errors teach the model false relationships: one ₹10,00,000 “cup of tea” can bend a linear price model. If the value cannot be fixed, the least harmful option is to remove the row from training so the model learns from real behaviour.",
    how: [
      "Detect candidates on the training data (IQR, modified z-score, business rules).",
      "Inspect them — confirm they are errors, not rare but real cases.",
      "Correct values where possible (unit or decimal mistakes); otherwise set to NaN or remove the row.",
      "Remove only the confirmed-error rows from the training set; record how many and why.",
      "Leave the test set untouched; for production, add input validation that rejects or flags impossible values.",
      "Re-check class balance and key distributions after trimming.",
    ],
    whenToUse: [
      "Confirmed data-entry or sensor errors that cannot be corrected.",
      "Test/dummy records that slipped into the data.",
      "A small number of rows relative to the dataset.",
    ],
    whenToAvoid: [
      "Real but extreme values (use capping, transforms or robust methods).",
      "Anomaly or fraud problems where the outliers are the target.",
      "When many rows would be removed — you are probably deleting part of the real population.",
      "Never on the test set or production data.",
    ],
    pros: [
      "Removes genuinely wrong information completely.",
      "Simple and transparent.",
      "No distortion of the remaining values.",
    ],
    cons: [
      "Loses rows (and their other, valid features).",
      "Risk of removing real, important cases.",
      "Cannot be used at prediction time — production needs validation instead.",
    ],
    example: "A grocery chain's sales history shows 31 transactions with quantity 9,999 — a POS default when cashiers skipped the quantity field. They are removed from the 18-lakh-row training set (the quantity cannot be recovered), and the production feature pipeline now rejects quantities above 500 for a manual check. The demand model's MAE improves by 6% on an untouched test month.",
    code: String.raw`import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 1500
size_sqft = rng.uniform(400, 2500, n)
rent = 8 * size_sqft + rng.normal(0, 1500, n)       # monthly rent, ₹
typo = rng.random(n) < 0.03
rent[typo] *= 10                                    # an extra zero typed
X_train, X_test, y_train, y_test, typo_tr, typo_te = train_test_split(
    size_sqft.reshape(-1, 1), rent, typo, test_size=0.25, random_state=42)

# Detect on TRAIN: rent per sqft is a stable ratio, so use IQR fences on it
ratio = y_train / X_train[:, 0]
q1, q3 = np.percentile(ratio, [25, 75])
keep = (ratio >= q1 - 3 * (q3 - q1)) & (ratio <= q3 + 3 * (q3 - q1))
print(f"Trimmed {np.sum(~keep)} training rows (true typos in train: {typo_tr.sum()})")

clean_test = ~typo_te                               # evaluate on genuine rents only
for name, (Xf, yf) in {"all rows": (X_train, y_train), "trimmed": (X_train[keep], y_train[keep])}.items():
    model = LinearRegression().fit(Xf, yf)
    mae = np.abs(model.predict(X_test[clean_test]) - y_test[clean_test]).mean()
    print(f"{name:8s} slope = {model.coef_[0]:.2f} (true 8)   MAE on genuine test rents = ₹{mae:,.0f}")`,
    output: "The rent-per-sqft fences flag 46 training rows against 37 true typos — a few genuine but unusual rents are caught too, which is why flagged rows should be inspected before deletion. Trained on all rows, the slope is inflated to about 11 and the MAE on genuine test rents is about ₹3,600; trained on the trimmed data, the slope is about 7.95 (true 8) and the error drops roughly three-fold to about ₹1,200. The test set itself was never trimmed — typos there would be caught by input validation.",
    pitfalls: [
      "Trimming the test set, which makes scores look better than reality.",
      "Deleting real high-value customers or rare events as “outliers”.",
      "Trying to put row removal inside a sklearn Pipeline (transformers cannot drop rows).",
    ],
    related: ['invalid-records', 'capping', 'iqr-method', 'modified-z-score', 'input-validation', 'dec-outlier-treatment'],
    next: ['s3-num-scaling'],
    nextText: "With erroneous rows gone from training, continue with feature scaling.",
  },

  'robust-methods': {
    summary: 'Keep every outlier but use techniques that are not dominated by them: RobustScaler, Huber/quantile losses, median-based statistics and tree models.',
    simple: "Instead of changing the data, you can choose tools that simply do not care much about extreme values. `RobustScaler` scales with the median and IQR instead of the mean and standard deviation. Huber and quantile regression use losses that grow slowly for big errors, so a few wild points cannot pull the fit. Tree-based models split on thresholds and therefore ignore how extreme a feature value is. These methods let you keep all rows, which matters when outliers are common or when you cannot tell errors from real extremes.",
    why: "When outliers are numerous, removing or capping them changes a large part of the data and requires many judgment calls. Squared-error methods (ordinary least squares, mean/std scaling) give each point influence proportional to its squared distance, so extremes dominate. Robust methods bound that influence by design.",
    how: [
      "Scaling: use `RobustScaler` (median and IQR) instead of `StandardScaler` for features with outliers.",
      "Regression loss: use `HuberRegressor` (squared loss for small errors, linear for large) or `QuantileRegressor` / MAE-based objectives.",
      "Statistics: use median and MAD instead of mean and standard deviation in features and monitoring.",
      "Models: tree ensembles (random forest, gradient boosting) are insensitive to extreme feature values, though extreme targets still matter with squared-error loss — use `loss='absolute_error'` or `'huber'` options.",
      "Fit all of it inside a Pipeline and compare with cross-validation against the non-robust version.",
    ],
    whenToUse: [
      "Many outliers, or outliers you cannot classify as errors.",
      "Heavy-tailed data (financial returns, claim amounts, web traffic).",
      "When every row must be kept and scored.",
    ],
    whenToAvoid: [
      "Clean, roughly normal data — standard methods are slightly more efficient.",
      "When outliers are clear errors that should simply be removed.",
      "Anomaly detection, where you want the extremes to stand out.",
    ],
    pros: [
      "No rows removed, no values altered.",
      "Fewer manual decisions about individual points.",
      "Often more stable in production when extreme inputs appear.",
    ],
    cons: [
      "Extra hyperparameters (e.g. Huber's epsilon).",
      "Some robust estimators are slower to fit.",
      "Robust scaling does not bound the values — outliers remain large after `RobustScaler`.",
    ],
    math: {
      formulas: [
        { label: 'Huber loss', tex: String.raw`L_\delta(r)=\begin{cases}\tfrac12 r^2 & |r|\le\delta\\ \delta\left(|r|-\tfrac12\delta\right) & |r|>\delta\end{cases}` },
        { label: 'Robust scaling', tex: String.raw`x'=\frac{x-\tilde{x}}{Q_3-Q_1}` },
      ],
      symbols: [['r', String.raw`residual y − ŷ`], [String.raw`\delta`, 'threshold where the loss switches from quadratic to linear (epsilon in scikit-learn, scaled)'], [String.raw`\tilde{x}`, 'training median'], [String.raw`Q_3-Q_1`, 'training interquartile range']],
    },
    example: "An insurer models motor-claim severity: most claims are ₹20,000–80,000, but 4% exceed ₹10 lakh (total losses, injuries), and they are real. Removing them would underprice risk; ordinary least squares let them distort every coefficient. A Huber regression on RobustScaled features keeps all claims, and its coefficients for vehicle age and city match the actuaries' expectations, while a gradient-boosting model with absolute-error loss serves as a non-linear challenger.",
    code: String.raw`import numpy as np
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

rng = np.random.default_rng(42)
n = 800
vehicle_age = rng.uniform(0, 15, n)
claim = 40000 + 3000 * vehicle_age + rng.normal(0, 8000, n)   # ₹
big = rng.random(n) < 0.05
claim[big] += rng.uniform(5e5, 1.5e6, big.sum())               # real but extreme claims
X = vehicle_age.reshape(-1, 1)
X_train, X_test, y_train, y_test = train_test_split(X, claim, test_size=0.25, random_state=42)

models = {
    "OLS + StandardScaler": make_pipeline(StandardScaler(), LinearRegression()),
    "Huber + RobustScaler": make_pipeline(RobustScaler(), HuberRegressor(epsilon=1.35, max_iter=1000)),
}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    reg, scaler = pipe[-1], pipe[0]
    per_year = reg.coef_[0] / scaler.scale_[0]                  # back to ₹ per year of age
    med_err = np.median(np.abs(pipe.predict(X_test) - y_test))
    print(f"{name:21s} ₹/year of vehicle age = {per_year:8,.0f} (true 3,000)   median abs error = ₹{med_err:,.0f}")`,
    output: "Ordinary least squares is pulled by the 5% huge claims: the per-year effect is off (about ₹2,600) and the intercept is inflated, so typical claims are over-predicted by about ₹58,000 (median absolute error). Huber regression on robust-scaled features recovers about ₹3,000 per year and a median error of about ₹6,000 for typical claims, while still training on every row.",
    pitfalls: [
      "Assuming `RobustScaler` removes outliers — it only centres and scales robustly; the extreme values remain extreme.",
      "Using tree models with squared-error loss and expecting robustness to extreme **targets**.",
      "Not tuning Huber's epsilon; the default 1.35 is a sensible start, not always optimal.",
    ],
    related: ['robust-scaler', 'huber-regression', 'quantile-regression', 'random-forest', 'modified-z-score', 'dec-outlier-treatment'],
    next: ['robust-scaler', 's3-num-scaling'],
    nextText: "RobustScaler is the scaling side of robust methods; the scaling group explains when any scaling is needed at all.",
  },
};
