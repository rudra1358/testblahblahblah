export default {
  's2-eda': {
    summary: 'Exploratory Data Analysis: looking at your data with statistics and charts before modelling, to find patterns, problems and leakage.',
    simple: "EDA is the \"get to know your data\" phase. It contains single-column checks (univariate), pair checks (bivariate), many-column checks (multivariate), and focused looks at distributions, correlations and the target. Start with the overview and univariate analysis, then move to relationships with the target; use the correlation and covariance topics when you need to quantify how features move together.",
    why: 'Models silently learn whatever is in the data, including errors, leakage and quirks. EDA is where you catch those before they become a wrong model in production.',
    related: ['s2-plots', 's2-health', 'data-quality-assessment', 'target-distribution'],
    next: ['eda-overview'],
  },

  'eda-overview': {
    summary: 'EDA is a structured first look at a dataset — shapes, distributions, relationships and oddities — done before any modelling decision.',
    simple: "Exploratory Data Analysis (EDA) means poking at your data with summary statistics and charts until you understand it. You check how big it is, what each column looks like, which values are missing or strange, and how the features relate to the thing you want to predict. It is detective work: you are forming hypotheses (\"high-value customers churn less\") and checking them quickly. The output is not a model but a list of findings and decisions: what to clean, what to engineer, what to drop, and which model families look sensible.",
    why: "Real business data is messy: duplicated rows from bad joins, ages of 250, prices stored as text, a column that was filled in only after the event you are predicting. A model trained on such data still produces a number, so nothing warns you. EDA is the cheapest place to discover these issues — fixing them later, after deployment, costs far more. It also tells you which preprocessing (scaling, transforms, encodings) and which validation strategy the data needs.",
    how: [
      'Check the basics: `df.shape`, `df.dtypes`, `df.head()`, and confirm each column means what the data dictionary says.',
      'Profile every column on its own (univariate): `describe()`, missing-value share, number of unique values, histograms or count plots.',
      'Look at the target: its distribution (skew for regression, class balance for classification).',
      'Look at feature–target relationships (bivariate): grouped means, box plots by class, scatter plots, correlations.',
      'Look at feature–feature relationships (multivariate): correlation heatmap, pair plots of key features, segment breakdowns.',
      'Run health checks: duplicates, impossible values, inconsistent spellings, suspiciously predictive “too good” features.',
      'Write down findings as concrete actions (e.g. “log-transform income”, “drop `refund_date` — leakage”, “use GroupKFold by customer”).',
      'Ideally do the deep feature–target exploration on the training split only, so your choices are not tuned to the test set.',
    ],
    whenToUse: [
      'At the start of every new project or new data source',
      'When a model performs surprisingly well or badly and you need to understand why',
      'After a data pipeline change (new join, new source) to confirm nothing broke',
      'Before choosing preprocessing steps and model families',
    ],
    whenToAvoid: [
      'Do not let EDA become endless — time-box it and move on once findings stop changing decisions',
      'Avoid heavy target-driven exploration on the full dataset including the test set; it leaks test information into your choices',
    ],
    pros: [
      'Catches data errors and leakage cheaply, before they reach a model',
      'Guides preprocessing, feature engineering and model choice with evidence',
      'Builds domain understanding you can explain to stakeholders',
      'Often reveals quick business insights even without a model',
    ],
    cons: [
      'Time-consuming on wide datasets (hundreds of columns)',
      'Patterns found by eye can be chance; many comparisons produce false discoveries',
      'Charts can mislead if axes, bins or sampling are chosen poorly',
    ],
    example: "A telecom company in India wants to predict which of its 2,00,000 prepaid customers will churn next month. EDA shows: 4% churn (imbalanced), 12% of rows duplicated due to a recharge-table join, `monthly_spend` heavily right-skewed (median ₹249, max ₹18,000), and a column `port_out_request_date` that is only filled for churners — a leakage feature. Each finding becomes an action before any model is trained.",
    code: String.raw`import pandas as pd
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
df = data.frame  # 30 numeric features + 'target'

print("Shape:", df.shape)
print("Dtypes:", df.dtypes.value_counts().to_dict())
print("Missing values total:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

print("\nTarget balance (share of each class):")
print(df["target"].value_counts(normalize=True).round(3))

print("\nMost skewed features:")
print(df.drop(columns="target").skew().sort_values(ascending=False).head(3).round(2))

corr = df.corr()["target"].drop("target")
print("\nStrongest correlations with target:")
print(corr.abs().sort_values(ascending=False).head(5).round(3))`,
    output: 'Prints the shape (569 rows × 31 columns), that all features are float, zero missing values and duplicates, a roughly 63/37 class split, the three most right-skewed features (e.g. area error with skew ≈ 5), and the five features most correlated with the target (concave/worst perimeter-type features near 0.78). Read it as a checklist: no cleaning needed, mild imbalance, skewed features may benefit from transforms, and several features are strongly informative.',
    pitfalls: [
      'Exploring the target relationships on all rows, then evaluating on a test set you already “looked at” — the test score becomes optimistic.',
      'Trusting `describe()` alone; it hides bimodality, sentinel values like -999 and text-encoded numbers.',
      'Forgetting to write findings down as actions, so EDA insights never reach the pipeline.',
    ],
    related: ['univariate-analysis', 'bivariate-analysis', 'multivariate-analysis', 'data-quality-assessment', 'data-leakage', 's2-plots'],
    next: ['univariate-analysis'],
    nextText: 'Start with one column at a time — univariate analysis — before looking at relationships.',
  },

  'univariate-analysis': {
    summary: 'Analysing one variable at a time — its centre, spread, shape, missing values and unusual values.',
    simple: "Univariate analysis looks at each column on its own. For a numeric column you ask: what is a typical value, how spread out are the values, is it symmetric or skewed, are there extreme values? For a categorical column you ask: how many categories are there, which are most common, and are some extremely rare? This is the foundation of EDA because you cannot interpret relationships between columns until you understand each column.",
    why: 'Many data problems are visible in a single column: a sentinel value like 0 or -1 meaning “unknown”, a currency column with a few values 100× too large, a category spelled five different ways. Univariate analysis also tells you which preprocessing each column needs — skewed numbers may need a log transform, rare categories may need grouping.',
    how: [
      'For numeric columns compute count, mean, median, standard deviation, min, max and quartiles (`df.describe()`).',
      'Compare mean and median: a mean far above the median signals right skew (a long tail of large values).',
      'Compute skewness and look at a histogram or box plot to see the shape and extreme values.',
      'For categorical columns use `value_counts()` (with and without `normalize=True`) and count unique values.',
      'Record the missing-value share for every column.',
      'Flag anything impossible or suspicious (negative quantities, ages > 110, a single value covering 99% of rows).',
    ],
    whenToUse: [
      'First pass over any new dataset',
      'Deciding on transformations (log, Box-Cox) and outlier handling',
      'Deciding how to encode categorical columns (cardinality, rare levels)',
      'Spotting constant or near-constant columns to drop',
    ],
    whenToAvoid: [
      'Do not draw conclusions about predictive power from univariate analysis alone — a feature can look boring and still be very predictive in combination',
      'For hundreds of columns, automate the summary instead of plotting each one by hand',
    ],
    pros: [
      'Fast and simple; scales to many columns with automated summaries',
      'Catches data-entry errors, sentinel values and type problems early',
      'Directly informs scaling, transformation and encoding choices',
    ],
    cons: [
      'Says nothing about relationships between features or with the target',
      'Summary statistics can hide shape (two very different distributions can have the same mean and SD)',
      'Easy to over-react to extremes that are actually legitimate',
    ],
    math: {
      formulas: [
        { label: 'Mean', tex: String.raw`\bar x=\frac{1}{n}\sum_{i=1}^{n}x_i` },
        { label: 'Sample standard deviation', tex: String.raw`s=\sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)^2}` },
      ],
      symbols: [['x_i', 'value of the column in row i'], ['n', 'number of non-missing rows'], [String.raw`\bar x`, 'sample mean'], ['s', 'sample standard deviation (typical distance from the mean)']],
      notes: 'The median (middle value when sorted) is robust to extreme values; the mean is not. A big gap between them is a quick skew signal.',
    },
    example: "An e-commerce team profiles `order_value` for 50,000 orders: median ₹780, mean ₹1,450, max ₹4,90,000. The gap between mean and median shows a long right tail. The maximum turns out to be a B2B bulk order. They also find `payment_method` has 14 categories, three of which appear fewer than 20 times — candidates for an “Other” group.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "order_value": np.round(rng.lognormal(mean=6.7, sigma=0.8, size=5000), 0),
    "payment": rng.choice(["UPI", "Card", "COD", "Wallet", "EMI"], size=5000,
                          p=[0.55, 0.25, 0.15, 0.04, 0.01]),
})

s = df["order_value"]
print(s.describe().round(1))
print(f"Mean / median ratio: {s.mean() / s.median():.2f}")
print(f"Skewness: {s.skew():.2f}")
print(f"Skewness after log1p: {np.log1p(s).skew():.2f}")

print("\nPayment method shares:")
print(df["payment"].value_counts(normalize=True).round(3))
print("Unique payment methods:", df["payment"].nunique())`,
    output: 'Shows summary statistics where the mean (~1,100) is well above the median (~810), a skewness above 3 that drops to about 0 after a log transform, and payment shares with EMI at about 1%. Interpretation: order_value is right-skewed and a log transform makes it roughly symmetric; EMI is a rare category worth watching when encoding.',
    pitfalls: [
      'Treating codes like 0, -1 or 9999 as real values — they distort the mean and SD.',
      'Removing all “outliers” from a heavy-tailed business variable such as revenue, where the tail is genuine and important.',
      'Ignoring the missing-value share because `describe()` silently skips NaNs.',
    ],
    related: ['distribution-analysis', 'histograms', 'box-plots', 'count-plots', 'central-tendency', 'variance-std'],
    next: ['bivariate-analysis', 'distribution-analysis'],
    nextText: 'Once each column is understood, look at how pairs of variables — especially feature and target — relate.',
  },

  'bivariate-analysis': {
    summary: 'Analysing two variables together to see whether and how they move together — numeric–numeric, numeric–categorical or categorical–categorical.',
    simple: "Bivariate analysis studies pairs of variables. The method depends on the types: two numeric columns → scatter plot and correlation; a numeric and a categorical column → compare the numeric distribution across groups (box plots, grouped means); two categorical columns → a cross-tabulation (a table of counts) and maybe a chi-square test. The most important pairs are each feature with the target.",
    why: 'Prediction is about relationships. Bivariate analysis tells you which features carry signal for the target, whether that relationship is linear or curved (which affects model choice), and which pairs of features are redundant. It also surfaces leakage: a feature with an almost perfect relationship to the target deserves suspicion.',
    how: [
      'Pick the pair and identify the type combination (num–num, num–cat, cat–cat).',
      'Num–num: draw a scatter plot; compute Pearson (linear) and Spearman (monotonic) correlation.',
      'Num–cat: compare medians and distributions per group with box or violin plots and `groupby().agg()`.',
      'Cat–cat: build `pd.crosstab(a, b, normalize="index")` to compare rates; optionally run a chi-square test of independence.',
      'Check sample sizes per group — a 60% rate on 5 rows means little.',
      'Note non-linear or threshold patterns; they suggest tree models or engineered features.',
    ],
    whenToUse: [
      'Screening which features relate to the target',
      'Finding redundant feature pairs before modelling linear models',
      'Choosing between linear and non-linear models',
      'Explaining a key driver to business stakeholders',
    ],
    whenToAvoid: [
      'Do not treat a weak pairwise relationship as proof a feature is useless — it may matter through interactions',
      'Avoid running hundreds of significance tests and reporting only the “significant” ones (multiple-comparison problem)',
    ],
    pros: [
      'Intuitive and easy to communicate',
      'Reveals shape (linear, curved, threshold) not just strength',
      'Quickly flags leakage and redundancy',
    ],
    cons: [
      'Misses effects that only appear when combining 3+ variables',
      'Correlation is not causation; confounders can create or hide relationships',
      'Number of pairs grows quadratically with columns',
    ],
    example: "A bank analysing 30,000 personal-loan applications finds that default rate is 2.1% for customers with a credit score above 750 but 11.8% below 650 (num–cat after binning), and a crosstab shows self-employed applicants default at 7.5% vs 3.9% for salaried. Both are strong candidate features; the analysts also note that `collections_flag` predicts default with 99% accuracy — and confirm it is recorded after default, i.e. leakage.",
    code: String.raw`import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

rng = np.random.default_rng(42)
n = 3000
score = rng.normal(700, 60, n).round()
employment = rng.choice(["salaried", "self-employed"], n, p=[0.7, 0.3])
logit = -2.5 - 0.02 * (score - 700) + 0.7 * (employment == "self-employed")
default = rng.random(n) < 1 / (1 + np.exp(-logit))
df = pd.DataFrame({"score": score, "employment": employment, "default": default.astype(int)})

# num - num/binary: correlation
print("Pearson r(score, default): ", round(df["score"].corr(df["default"]), 3))
print("Spearman r(score, default):", round(df["score"].corr(df["default"], method="spearman"), 3))

# num - cat: grouped summary
print(df.groupby("default")["score"].agg(["count", "median", "mean"]).round(1))

# cat - cat: crosstab + chi-square
tab = pd.crosstab(df["employment"], df["default"])
print(pd.crosstab(df["employment"], df["default"], normalize="index").round(3))
chi2, p, dof, _ = chi2_contingency(tab)
print(f"Chi-square = {chi2:.1f}, p-value = {p:.2g}")`,
    output: 'Prints a negative correlation between score and default (higher score → fewer defaults), a lower median score among defaulters, a crosstab where self-employed applicants have a visibly higher default rate, and a chi-square test with a tiny p-value. Read the p-value as “this difference is very unlikely to be pure chance”, not as a measure of how big or useful the effect is.',
    pitfalls: [
      'Using Pearson correlation for a curved relationship and concluding there is “no relationship”.',
      'Comparing group rates without looking at group sizes.',
      'Reading a strong association as a causal effect when a third variable (e.g. income) drives both.',
    ],
    related: ['correlation-analysis', 'target-analysis', 'scatter-plots', 'box-plots', 'chi-square-selection', 'correlation'],
    next: ['multivariate-analysis', 'target-analysis'],
    nextText: 'Pairs can mislead; multivariate analysis checks how relationships change when other variables are considered together.',
  },

  'multivariate-analysis': {
    summary: 'Analysing three or more variables together to find interactions, redundancy, clusters and confounding that pairwise views miss.',
    simple: "Multivariate analysis looks at many variables at once. Typical tools are a correlation heatmap of all numeric features, pair plots coloured by the target, pivot tables with two grouping columns, and a quick PCA (Principal Component Analysis, a way of compressing many features into a few combined directions) to see structure. The goal is to find things like “discounts increase sales only on weekends” (an interaction) or “these five features all measure the same thing” (redundancy).",
    why: "Real outcomes usually depend on combinations of factors. A relationship that looks positive overall can reverse inside every subgroup (Simpson's paradox), and many correlated features can make linear models unstable. Without multivariate checks you may engineer the wrong features, keep redundant ones, or tell the business a misleading story.",
    how: [
      'Draw a correlation heatmap to find blocks of strongly related features (|r| > 0.8).',
      'Make a pair plot of the 4–6 most important features, coloured by the target, to see class separation and clusters.',
      'Build pivot tables with two grouping variables (e.g. contract type × tenure band) and the target rate in each cell.',
      'Compare a relationship overall versus within subgroups to detect confounding or Simpson\'s paradox.',
      'Optionally run PCA on scaled features and check how much variance the first few components explain.',
      'Turn findings into actions: interaction features, dropping redundant columns, or choosing tree-based models.',
    ],
    whenToUse: [
      'You suspect interactions (the effect of one feature depends on another)',
      'Many numeric features that may be redundant',
      'Checking whether a pairwise finding survives after controlling for another variable',
      'Looking for natural segments or clusters',
    ],
    whenToAvoid: [
      'Very wide data (hundreds of features) — full pair plots become unreadable; summarise with heatmaps or PCA instead',
      'Tiny datasets where cross-tab cells have only a handful of rows',
    ],
    pros: [
      'Reveals interactions and confounding that pairwise analysis misses',
      'Identifies redundant feature groups early',
      'Helps decide between linear and tree-based models',
    ],
    cons: [
      'Harder to visualise and explain beyond three variables',
      'Cells of pivot tables quickly become too small to trust',
      'Easy to find spurious patterns when slicing many ways',
    ],
    example: "A hospital studies 30-day readmission for 12,000 discharges. Overall, patients seen by the cardiology unit appear to be readmitted more often (14% vs 9%). A pivot by unit × severity shows cardiology has lower readmission at every severity level — it just treats far more severe patients. Severity is a confounder; the model needs it, and the naive pairwise conclusion was wrong.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 6000
severity = rng.choice(["low", "high"], n, p=[0.6, 0.4])
# cardiology treats mostly high-severity patients
unit = np.where(severity == "high",
                rng.choice(["cardio", "general"], n, p=[0.8, 0.2]),
                rng.choice(["cardio", "general"], n, p=[0.2, 0.8]))
base = np.where(severity == "high", 0.20, 0.05)
risk = base - 0.03 * (unit == "cardio")
df = pd.DataFrame({"unit": unit, "severity": severity,
                   "readmit": (rng.random(n) < risk).astype(int)})

print("Overall readmission rate by unit:")
print(df.groupby("unit")["readmit"].mean().round(3))
print("\nReadmission rate by severity x unit:")
print(df.pivot_table(index="severity", columns="unit", values="readmit", aggfunc="mean").round(3))
print("\nRows per cell:")
print(pd.crosstab(df["severity"], df["unit"]))`,
    output: "The first table shows cardiology with a higher overall readmission rate. The pivot shows cardiology slightly lower at high severity and clearly lower at low severity. The cell counts confirm every cell is large enough to trust. This is Simpson's paradox: the overall comparison was confounded by severity.",
    pitfalls: [
      'Reporting a pairwise relationship to stakeholders without checking for confounders.',
      'Dropping one of two highly correlated features without checking which is more reliable or interpretable.',
      'Slicing data into so many cells that each contains a few rows and patterns are noise.',
    ],
    related: ['pair-plots', 'heatmaps', 'correlation-analysis', 'multicollinearity', 'interaction-features', 'pca'],
    next: ['target-analysis', 'correlation-analysis'],
    nextText: 'Next, focus every analysis on the target and quantify feature relationships with correlation.',
  },

  'distribution-analysis': {
    summary: 'Studying the shape of each numeric variable — skew, tails, modes, bounds — to choose transforms, outlier rules and models.',
    simple: "Distribution analysis asks “what shape do the values have?”. Are they symmetric like a bell curve, skewed with a long tail to one side, bunched at zero, or split into two humps (bimodal)? You use histograms, KDE curves (smooth density estimates), box plots, Q-Q plots and summary numbers like skewness. The shape decides whether you should transform a feature, which outlier rule makes sense, and which assumptions of a model may break.",
    why: 'Many methods quietly assume roughly symmetric, well-behaved data: z-score outlier rules, linear regression residuals, distance-based models. Heavy right skew (income, transaction amounts, waiting times) lets a few huge values dominate means, losses and distances. Knowing the shape lets you pick log/Box-Cox transforms, robust scalers or tree models deliberately instead of by habit.',
    how: [
      'Plot a histogram with a KDE overlay for each important numeric feature and the target.',
      'Compute skewness: around 0 is symmetric, above ~1 is strongly right-skewed, below ~-1 strongly left-skewed.',
      'Look for multiple peaks (mixtures of populations), spikes at a single value (defaults like 0) and hard bounds (percentages 0–100).',
      'For normality-sensitive steps, check a Q-Q plot rather than relying only on formal tests.',
      'Try a transform (log1p for positive skewed data, Yeo-Johnson if zeros/negatives exist) and re-check the shape.',
      'Compare distributions between segments or time periods (train vs recent data) to spot drift.',
    ],
    whenToUse: [
      'Deciding whether to log/Box-Cox/Yeo-Johnson transform a feature or target',
      'Choosing an outlier detection rule (IQR vs z-score)',
      'Checking assumptions of linear models or Gaussian Naive Bayes',
      'Comparing training data with newer data to detect drift',
    ],
    whenToAvoid: [
      'Do not force every feature to be normal — tree-based models do not need it',
      'Do not rely on normality tests (e.g. Shapiro-Wilk) with large n; they reject for tiny, irrelevant deviations',
    ],
    pros: [
      'Directly guides transformation and scaling decisions',
      'Reveals hidden sub-populations and default/sentinel values',
      'Helps explain why a linear model underperforms',
    ],
    cons: [
      'Visual judgement is subjective; bin choices change the picture',
      'Formal tests are oversensitive with big data and underpowered with small data',
      'Shape alone does not tell you predictive value',
    ],
    math: {
      formulas: [{ label: 'Sample skewness', tex: String.raw`g_1=\frac{\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar x)^3}{\left(\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar x)^2\right)^{3/2}}` }],
      symbols: [['g_1', 'skewness; 0 = symmetric, > 0 = long right tail'], ['x_i', 'value in row i'], [String.raw`\bar x`, 'mean'], ['n', 'number of rows']],
      notes: 'Cubing the deviations keeps their sign, so large values above the mean push skewness positive. pandas `.skew()` uses a bias-adjusted version of this formula.',
    },
    example: "A logistics company models delivery time across 80,000 shipments. The histogram of `delivery_hours` is right-skewed (median 30 h, long tail to 300 h for remote pin codes), with a spike at exactly 24 h caused by a default value in one warehouse system. They log-transform the target for a linear baseline and fix the spike as a data-quality issue.",
    code: String.raw`import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
hours = pd.Series(rng.gamma(shape=2.0, scale=15.0, size=4000), name="delivery_hours")
hours.iloc[:300] = 24.0  # a default value written by one warehouse system

print(f"Skewness raw:        {hours.skew():.2f}")
print(f"Skewness after log1p: {np.log1p(hours).skew():.2f}")
print("Most frequent value and its count:", hours.round(1).value_counts().head(1).to_dict())

stat, p = stats.shapiro(np.log1p(hours.sample(500, random_state=42)))
print(f"Shapiro-Wilk on log values (n=500): p = {p:.3g}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
sns.histplot(hours, bins=50, kde=True, ax=axes[0]).set_title("Raw")
sns.histplot(np.log1p(hours), bins=50, kde=True, ax=axes[1]).set_title("log1p")
plt.tight_layout()`,
    output: 'Shows skewness around 1.5 for the raw data that becomes mildly negative (about -0.6) after log1p — log can over-correct a moderate skew, so always re-check, reveals the value 24.0 occurring ~300+ times (a suspicious spike), and a Shapiro-Wilk p-value that is likely small — a reminder that “not perfectly normal” is common and not by itself a problem. The two histograms make the effect of the transform visible.',
    pitfalls: [
      'Applying log to a column with zeros or negatives (use log1p for zeros, Yeo-Johnson for negatives).',
      'Treating a spike from a default value as a genuine mode.',
      'Fitting a power transform on the whole dataset before splitting — the parameters must be learned on training data only.',
    ],
    related: ['histograms', 'qq-plots', 'log-transform', 'power-transformer', 'normal-distribution', 'univariate-analysis'],
    next: ['correlation-analysis', 'dec-outliers'],
    nextText: 'With shapes understood, measure relationships (correlation) and decide what to do about extreme values.',
  },

  'correlation-analysis': {
    summary: 'Measuring how strongly pairs of variables move together, using Pearson for linear and Spearman for monotonic relationships.',
    simple: "Correlation is a single number between -1 and +1 describing how two variables move together. +1 means they rise together perfectly, -1 means one rises as the other falls, 0 means no consistent linear (Pearson) or monotonic (Spearman) pattern. Pearson measures straight-line relationships and is sensitive to outliers; Spearman works on ranks, so it captures any always-increasing or always-decreasing relationship and is robust to extremes. In EDA you use it to find features related to the target and features that duplicate each other.",
    why: 'Correlations quickly rank candidate features, reveal redundancy (multicollinearity) that destabilises linear models, and flag suspiciously perfect relationships that often indicate leakage. They are cheap to compute for hundreds of columns.',
    how: [
      'Select numeric columns (encode binary targets as 0/1).',
      'Compute `df.corr(method="pearson")` and `df.corr(method="spearman")`.',
      'If Spearman is much larger than Pearson, the relationship is monotonic but curved, or outliers are distorting Pearson.',
      'Sort features by absolute correlation with the target to shortlist signal.',
      'Find feature pairs with |r| above about 0.8–0.9 as redundancy candidates.',
      'Always confirm important correlations visually with a scatter plot.',
    ],
    whenToUse: [
      'Quick screening of numeric feature–target relationships',
      'Detecting multicollinearity before linear or logistic regression',
      'Spotting leakage (|r| ≈ 1 with the target)',
    ],
    whenToAvoid: [
      'Non-monotonic relationships (U-shapes) — correlation can be near 0 while dependence is strong; use mutual information or plots',
      'Nominal categorical variables — use crosstabs, chi-square or Cramér\'s V instead',
      'As proof of causation',
    ],
    pros: [
      'Fast, simple, scale-free (unit independent)',
      'Spearman is robust to outliers and monotonic non-linearity',
      'Easy to visualise as a heatmap',
    ],
    cons: [
      'Only captures linear (Pearson) or monotonic (Spearman) dependence',
      'Pearson is strongly affected by outliers',
      'Pairwise only — misses interactions',
    ],
    math: {
      formulas: [
        { label: 'Pearson correlation', tex: String.raw`r_{xy}=\frac{\sum_{i}(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_{i}(x_i-\bar x)^2}\,\sqrt{\sum_{i}(y_i-\bar y)^2}}` },
        { label: 'Spearman correlation', tex: String.raw`\rho_{xy}=r_{\operatorname{rank}(x),\operatorname{rank}(y)}` },
      ],
      symbols: [['x_i, y_i', 'values of the two variables in row i'], [String.raw`\bar x, \bar y`, 'their means'], ['r_{xy}', 'Pearson correlation, between -1 and +1'], [String.raw`\rho_{xy}`, 'Spearman correlation: Pearson computed on the ranks']],
      notes: 'Pearson r is the covariance divided by the product of the two standard deviations, which is why it is unit-free.',
    },
    example: "A retailer with 1,200 stores checks what relates to monthly sales. Store area has Pearson r = 0.62, footfall r = 0.81, and `num_billing_counters` r = 0.79 but also r = 0.92 with footfall — mostly redundant. Distance to the nearest competitor shows Pearson 0.05 but a clear threshold effect in a scatter plot, a reminder that low correlation is not “no relationship”.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
x = rng.uniform(-3, 3, 500)
df = pd.DataFrame({
    "x": x,
    "linear": 2 * x + rng.normal(0, 1, 500),
    "monotonic": np.exp(x) + rng.normal(0, 0.5, 500),
    "u_shape": x ** 2 + rng.normal(0, 0.5, 500),
})
df.loc[0, "linear"] = 300  # one extreme outlier

pear = df.corr(method="pearson")["x"].drop("x")
spear = df.corr(method="spearman")["x"].drop("x")
print(pd.DataFrame({"pearson": pear, "spearman": spear}).round(3))`,
    output: 'For `linear`, Pearson is pulled down by the single outlier while Spearman stays about 0.96. For `monotonic`, Spearman is close to 1 but Pearson is lower because the curve is not a straight line. For `u_shape`, both are near 0 even though y depends completely on x — correlation misses non-monotonic patterns.',
    pitfalls: [
      'Concluding “no relationship” from r ≈ 0 without plotting.',
      'Letting a few outliers drive Pearson correlation.',
      'Computing correlations on label-encoded nominal categories, where the numbers have no order.',
      'Dropping features by correlation using the full dataset including the test set.',
    ],
    related: ['correlation', 'heatmaps', 'scatter-plots', 'covariance-analysis', 'multicollinearity', 'correlation-selection', 'mutual-information'],
    next: ['heatmaps', 'target-analysis'],
    nextText: 'Visualise the correlation matrix as a heatmap and then examine each feature against the target.',
  },

  'covariance-analysis': {
    summary: 'Measuring how two variables vary together in their original units; the building block of correlation, PCA and Mahalanobis distance.',
    simple: "Covariance tells you whether two variables tend to be above their averages at the same time (positive), in opposite directions (negative), or with no consistent pattern (near zero). Unlike correlation, its size depends on the units: covariance of price in rupees is 100× bigger than in hundreds of rupees. That makes it hard to read directly, which is why EDA usually reports correlation. You still meet covariance matrices inside PCA, LDA, Gaussian models and outlier detection.",
    why: 'Understanding covariance explains why scaling matters: algorithms built on the covariance matrix (PCA, Mahalanobis distance, Elliptic Envelope) are dominated by large-unit features unless you standardise. It also shows how correlation is derived.',
    how: [
      'Centre each variable by subtracting its mean.',
      'Multiply the centred values pairwise and average (dividing by n − 1).',
      'Collect all pairwise covariances into a covariance matrix; the diagonal holds each variance.',
      'Divide by the product of standard deviations to get correlation if you need a unit-free number.',
      'Standardise features before covariance-based methods so no feature dominates by units.',
    ],
    whenToUse: [
      'Understanding inputs to PCA, LDA, Gaussian Mixture Models or Mahalanobis distance',
      'Portfolio-style questions where units matter (joint variability of returns)',
      'Explaining why scaling changes PCA results',
    ],
    whenToAvoid: [
      'Comparing strength of relationships across different variable pairs — use correlation',
      'Data with extreme outliers, which inflate covariance; consider robust estimators (MinCovDet)',
    ],
    pros: [
      'Keeps original units, useful for variance calculations',
      'Foundation of many multivariate methods',
      'Cheap to compute as a full matrix',
    ],
    cons: [
      'Magnitude depends on units, so hard to interpret',
      'Sensitive to outliers',
      'Captures only linear co-movement',
    ],
    math: {
      formulas: [
        { label: 'Sample covariance', tex: String.raw`\operatorname{cov}(x,y)=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)(y_i-\bar y)` },
        { label: 'Link to correlation', tex: String.raw`r_{xy}=\frac{\operatorname{cov}(x,y)}{s_x\,s_y}` },
      ],
      symbols: [['n', 'number of rows'], [String.raw`\bar x, \bar y`, 'means'], ['s_x, s_y', 'standard deviations'], ['r_{xy}', 'Pearson correlation']],
      notes: 'Multiplying x by a constant c multiplies the covariance by c but leaves the correlation unchanged.',
    },
    example: "A bank's risk team stores loan amount in rupees and tenure in months. The covariance between them is about 4,50,000 — a meaningless-looking number. After converting amount to lakhs it becomes 4.5, while the correlation stays at 0.38 either way. They standardise before running PCA so loan amount does not swamp every component.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
tenure = rng.integers(12, 84, 1000)
amount_rs = 50000 * tenure / 12 + rng.normal(0, 150000, 1000)
df = pd.DataFrame({"tenure_months": tenure, "amount_rs": amount_rs})

print("Covariance (rupees):\n", df.cov().round(0))
df["amount_lakh"] = df["amount_rs"] / 1e5
print("\nCov(tenure, amount) in rupees:", round(df["tenure_months"].cov(df["amount_rs"]), 1))
print("Cov(tenure, amount) in lakhs: ", round(df["tenure_months"].cov(df["amount_lakh"]), 3))
print("Correlation (either unit):    ", round(df["tenure_months"].corr(df["amount_rs"]), 3))`,
    output: 'The covariance matrix shows huge numbers driven by the rupee scale. Converting to lakhs divides the covariance by 100,000, while the correlation is identical in both units — showing why correlation is used for interpretation and why features must be standardised before covariance-based methods.',
    pitfalls: [
      'Interpreting a large covariance as a “strong” relationship.',
      'Running PCA on unscaled features and concluding the biggest-unit feature is most important.',
    ],
    related: ['covariance', 'correlation-analysis', 'pca', 'standard-scaler', 'elliptic-envelope'],
    next: ['correlation-analysis'],
    nextText: 'Use correlation, the unit-free version, for day-to-day EDA.',
  },

  'target-analysis': {
    summary: 'Examining each feature against the target to find signal, non-linear patterns and suspicious leakage before modelling.',
    simple: "Target analysis asks, for every feature: does the target change when this feature changes, and how? For classification you compare feature distributions between classes (box plots, mean per class) or the positive rate per category. For regression you look at scatter plots or the average target per feature bin. You also compute quick scores such as mutual information (a measure of how much knowing the feature reduces uncertainty about the target, capturing non-linear links too).",
    why: 'It tells you which features carry signal, what shape that signal has (linear, threshold, U-shaped), and which features are “too good to be true”. Leakage — a feature that encodes the answer, such as `refund_issued` when predicting fraud — usually shows up first here as near-perfect separation.',
    how: [
      'Split off a test set first, and do target analysis on the training portion only.',
      'Classification + numeric feature: compare distributions per class with box/violin plots and per-class medians.',
      'Classification + categorical feature: compute the positive rate and row count per category.',
      'Regression: scatter plot (with a smoothing line) or mean target per quantile bin of the feature.',
      'Rank features with mutual information or a single-feature model score to shortlist signal.',
      'Investigate any feature that almost perfectly separates the target — check when and how it is recorded.',
    ],
    whenToUse: [
      'Before feature selection and engineering',
      'To find thresholds or curves worth encoding as features',
      'To detect leakage early',
      'To explain key drivers to stakeholders',
    ],
    whenToAvoid: [
      'Do not run it on the full dataset including the test set — your choices would be fitted to the test data',
      'Do not drop features just because they look weak alone; interactions can make them useful',
    ],
    pros: [
      'Directly focused on what matters for prediction',
      'Mutual information captures non-linear relationships',
      'Primary early-warning system for leakage',
    ],
    cons: [
      'Univariate feature–target views miss interactions',
      'Rare categories give noisy target rates',
      'Easy to overfit decisions to noise when many features are screened',
    ],
    example: "An insurer predicting claims on 40,000 motor policies finds claim rate rises from 6% for drivers over 40 to 14% for under-25s, vehicle age has a U-shaped relationship with claims, and `claim_settlement_amount` separates classes perfectly — because it only exists for claims. That column is removed as leakage.",
    code: String.raw`import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)  # analyse train only

mi = pd.Series(mutual_info_classif(X_train, y_train, random_state=42), index=X_train.columns)
print("Top 5 features by mutual information:")
print(mi.sort_values(ascending=False).head(5).round(3))

feat = mi.idxmax()
print(f"\nMedian of '{feat}' per class (0=malignant, 1=benign):")
print(X_train.groupby(y_train)[feat].median().round(2))

# Binned target rate: share benign per quartile of the top feature
bins = pd.qcut(X_train[feat], 4)
print("\nShare benign per quartile:")
print(y_train.groupby(bins, observed=True).mean().round(3))`,
    output: 'Lists the five most informative features (perimeter/area/concave-points style features with MI around 0.4–0.5), shows the top feature has a much larger median for malignant tumours, and the binned table shows the benign share falling from close to 1.0 in the lowest quartile to near 0 in the highest — a strong, monotonic signal.',
    pitfalls: [
      'Doing target analysis on the whole dataset and then selecting features — a form of leakage.',
      'Trusting target rates of categories with very few rows.',
      'Missing that a “perfect” feature is recorded after the outcome.',
    ],
    related: ['bivariate-analysis', 'mutual-information', 'data-leakage', 'target-distribution', 'box-plots', 'fit-on-train-only'],
    next: ['class-imbalance-visualization', 'dec-suspicious'],
    nextText: 'Check how balanced the target classes are, and investigate any feature that looked suspiciously good.',
  },

  'class-imbalance-visualization': {
    summary: 'Visualising how often each class occurs (overall, by segment and over time) to judge whether imbalance needs special handling.',
    simple: "Class imbalance means one class is much rarer than the others — for example 2 fraudulent transactions per 100. Visualising it is simple: a bar chart of class counts with percentages written on it. It is worth also plotting the rare-class rate by segment (region, product) and by month, because imbalance often changes over time. The picture immediately tells you that plain accuracy will be misleading and that you need stratified splits and better metrics.",
    why: "With 98% negatives, a model that always predicts “negative” scores 98% accuracy and is useless. Seeing the imbalance early changes many downstream choices: stratified splitting, class weights or resampling, metrics like PR-AUC, recall and F1, and threshold tuning. Plotting by time also reveals whether the positive rate is drifting, which matters for validation and monitoring.",
    how: [
      'Compute counts and percentages with `value_counts()` and `value_counts(normalize=True)`.',
      'Draw a bar/count plot with the percentage annotated on each bar.',
      'Compute the majority-class baseline accuracy — the score of always predicting the most common class.',
      'Plot the positive rate by month and by key segments to see drift or segment differences.',
      'Note the absolute number of positives: 500 positives is workable; 30 limits what any model can learn.',
      'Decide: roughly balanced → continue; rare class → stratify, reweight, use PR-AUC/F1/recall.',
    ],
    whenToUse: [
      'Every classification project, right after loading the target',
      'Fraud, churn, default, disease, failure prediction — classic rare-event problems',
      'Before choosing metrics and the splitting strategy',
    ],
    whenToAvoid: [
      'Regression targets — look at the target distribution with a histogram instead',
      'Do not treat a 60/40 split as a problem that needs resampling; mild imbalance is usually fine',
    ],
    pros: [
      'Takes a minute and prevents the most common metric mistake',
      'Makes the problem easy to explain to stakeholders',
      'Time-based view reveals drift in the base rate',
    ],
    cons: [
      'Says nothing about how separable the classes are',
      'Percentages alone hide how few absolute positives there may be',
    ],
    example: "A payments company has 1.2 million UPI transactions in a quarter, of which 1,800 (0.15%) are confirmed fraud. A bar chart makes the imbalance obvious, the majority baseline is 99.85% accuracy, and a monthly plot shows the fraud rate doubling during the festival season. The team chooses stratified, time-aware validation and PR-AUC as the main metric.",
    code: String.raw`import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=10000, weights=[0.97], flip_y=0, random_state=42)
y = pd.Series(y, name="is_fraud")

counts = y.value_counts()
shares = y.value_counts(normalize=True)
print(pd.DataFrame({"count": counts, "share": shares.round(4)}))
print(f"Majority-class baseline accuracy: {shares.max():.3f}")
print(f"Imbalance ratio (majority : minority) = {counts.max() / counts.min():.1f} : 1")

ax = sns.countplot(x=y)
for p, s in zip(ax.patches, shares.sort_index()):
    ax.annotate(f"{s:.1%}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_title("Class distribution")
plt.tight_layout()`,
    output: 'Prints about 9,700 negatives and 300 positives (3%), a majority baseline accuracy of 0.970, and an imbalance ratio of roughly 32 : 1. The chart shows one tall and one tiny bar with percentages. Any model must beat 97% accuracy just to equal “always predict not-fraud”, so accuracy is the wrong headline metric.',
    pitfalls: [
      'Reporting accuracy for an imbalanced problem.',
      'Resampling (e.g. SMOTE) before splitting, which puts synthetic copies of test-like rows into training.',
      'Ignoring that the positive rate changes over time or across segments.',
    ],
    related: ['class-distribution', 'count-plots', 'dec-balanced', 'stratified-split', 's8-imbalance', 'pr-auc'],
    next: ['dec-balanced'],
    nextText: 'Use what you saw to answer the health-check question: is the dataset balanced?',
  },
};
