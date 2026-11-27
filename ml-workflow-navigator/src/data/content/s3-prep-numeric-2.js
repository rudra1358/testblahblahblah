// Stage 3 — numerical missing values: identification, mechanisms, imputation methods.
export default {
  's3-num-missing': {
    summary: 'Find missing numeric values, understand why they are missing, then fill them with an imputer fitted on training data only.',
    simple: "This group covers the full missing-value workflow for numeric columns. First **identify** every missing value, including disguised ones like -999 or 0. Then ask **why** it is missing (MCAR / MAR / MNAR), because that decides whether simple filling is safe. Finally pick an **imputer**: mean or median for quick, robust defaults; mode or constant when the values are discrete or the blank means “none”; KNN or iterative imputation when other columns can predict the gap; and a missing indicator whenever the fact of being missing is itself informative.",
    related: ['dec-missing', 'drop-missing', 'categorical-missing-values', 'sklearn-pipeline'],
    next: ['missing-value-identification'],
  },

  'missing-value-identification': {
    summary: 'Count real and disguised missing values (NaN, -999, 0, "?", blanks) per column and see whether missingness relates to the target.',
    simple: "Before fixing missing data you must find all of it. Some gaps are honest `NaN`s, but many systems hide missingness as special values: -999, 0, 9999, “NA”, “?” or an empty string. Identification means turning every disguised value into a real `NaN`, counting how much is missing per column and per row, and checking whether the rows with gaps behave differently — for example, whether customers with a missing income default more often.",
    why: "`df.isna()` only sees true NaNs, so a column full of -999 looks complete while its mean and scaling range are badly distorted. The amount and pattern of missingness also drives every later decision: drop or impute, which imputer, and whether to add a missing indicator.",
    how: [
      "Run `df.isna().sum()` and `df.isna().mean()` for counts and fractions per column.",
      "Look for sentinel values with `value_counts()` and `describe()`: suspicious minimums (-999, -1), zeros where zero is impossible, or text like “?”, “NA”, “”.",
      "Confirm with the data owner what each sentinel means, then replace them with `np.nan`.",
      "Count missing values per row (`df.isna().sum(axis=1)`) to spot nearly empty records.",
      "Check co-missingness: do several columns go missing together (same form section, same source system)?",
      "Compare the target rate (or mean) for rows with vs without a missing value — a big difference means missingness is informative.",
    ],
    whenToUse: [
      "At the start of every project, right after type conversion.",
      "Data from forms, surveys, sensors, or legacy systems that use placeholder codes.",
      "Before choosing between dropping and imputing.",
    ],
    whenToAvoid: [
      "Do not replace a value with NaN just because it looks odd; 0 can be a legitimate value (zero balance, zero purchases).",
      "Do not decide on imputation from the full dataset's missing patterns when they differ by time — check recent data too.",
    ],
    pros: [
      "Reveals hidden data-quality problems early.",
      "Shows whether missingness carries signal worth a missing indicator.",
      "Cheap: a few lines of pandas.",
    ],
    cons: [
      "Requires domain knowledge to recognise sentinel values.",
      "Patterns can change over time (a form field becomes optional), so checks must be repeated in production.",
    ],
    math: {
      formulas: [{ label: 'Missing rate of column j', tex: String.raw`r_j=\frac{1}{n}\sum_{i=1}^{n}\mathbb{1}\left[x_{ij}\text{ is missing}\right]` }],
      symbols: [['n', 'number of rows'], [String.raw`x_{ij}`, 'value of column j in row i'], [String.raw`\mathbb{1}[\cdot]`, 'indicator: 1 if the condition is true, else 0']],
    },
    example: "A microfinance lender's application data looks 98% complete. Profiling shows `age = -999` in 4% of rows (an old system's default), `monthly_income = 0` in 11% (the field was optional for women applying through self-help groups) and city “?” in 2%. After converting these to NaN, income is really 13% missing — and applicants with missing income default at 9% versus 5% for the rest, so the team adds a missing-income indicator.",
    code: String.raw`import numpy as np
import pandas as pd

df = pd.DataFrame({
    "age":    [34, 51, -999, 45, np.nan, 29, 62, -999],
    "income": [52000, np.nan, 61000, 0, 48000, np.nan, 75000, 39000],
    "city":   ["Pune", "?", "Delhi", "", "Mumbai", "Pune", "NA", "Delhi"],
    "defaulted": [0, 1, 0, 1, 0, 1, 0, 1],
})
print("Raw NaN counts:\n", df.isna().sum())

# Confirmed with the data owner: these codes mean "not recorded"
sentinels = {"age": [-999], "income": [0], "city": ["?", "", "NA"]}
for col, codes in sentinels.items():
    df[col] = df[col].replace(codes, np.nan)

print("\nMissing fraction after unmasking:\n", df.isna().mean().round(2))
print("\nDefault rate by whether income is missing:")
print(df.groupby(df["income"].isna())["defaulted"].mean())
print("\nRows with at least one gap:", df.isna().any(axis=1).sum(), "of", len(df))`,
    output: "Raw counts show only 1 NaN in age, 2 in income and 0 in city. After replacing sentinels the true fractions jump (age 0.38, income 0.38, city 0.38). The group-by shows defaulters are much more common when income is missing (1.0 vs 0.2 here), a strong hint to add a missing indicator. Most rows (7 of 8) have at least one gap, so dropping rows would be a disaster.",
    pitfalls: [
      "Trusting `isna()` alone and missing -999 / 0 / “?” placeholders.",
      "Replacing legitimate zeros with NaN without confirming their meaning.",
      "Ignoring the link between missingness and the target — it is often a useful feature.",
    ],
    related: ['dec-missing', 'data-quality-assessment', 'missing-mechanisms', 'missing-indicator', 'drop-missing'],
    next: ['missing-mechanisms', 'dec-impute-method'],
    nextText: "Once you know where values are missing, ask why — the mechanism determines which imputation is safe.",
  },

  'missing-mechanisms': {
    summary: 'MCAR, MAR and MNAR describe why values are missing, which decides whether dropping or simple imputation will bias your model.',
    simple: "Statisticians sort missing data into three types. **MCAR** (Missing Completely At Random): the gap has nothing to do with any data — a lab sample was dropped. **MAR** (Missing At Random): the gap depends on other columns you **do** observe — young applicants skip the income field more often. **MNAR** (Missing Not At Random): the gap depends on the missing value itself — very rich or very poor people hide their income. The type tells you how dangerous the gaps are and which fixes can work.",
    why: "Under MCAR, dropping rows or mean imputation loses power but does not bias results. Under MAR, dropping rows biases the sample, but imputers that use the other columns (KNN, iterative) can recover the information. Under MNAR, no imputer can fully recover the truth from the data alone; the best you can do is keep a missing indicator so the model can learn from the pattern, and involve domain experts.",
    how: [
      "Ask the data owner how the data is collected — the business process usually explains missingness better than statistics.",
      "Compare rows with and without a missing value on other columns (means, distributions). No differences supports MCAR; clear differences mean at least MAR.",
      "Check whether missingness predicts the target; if it does, add a missing indicator.",
      "Remember that MNAR cannot be proven from the data alone (you never see the hidden values); suspect it when the value itself plausibly drives non-response (income, symptom severity, debt).",
      "MCAR → mean/median or dropping a few rows is acceptable.",
      "MAR → KNN or iterative imputation using the related columns, plus an indicator if useful.",
      "MNAR → missing indicator plus a simple imputer, sensitivity analysis, and if possible fix data collection.",
    ],
    whenToUse: [
      "When a column has more than a few percent missing values.",
      "Regulated or scientific settings (healthcare, credit) where biased estimates have consequences.",
      "Before choosing between dropping rows, simple imputation and model-based imputation.",
    ],
    whenToAvoid: [
      "Tiny amounts of missingness (well under 1%) where any reasonable choice gives the same model.",
      "When the downstream model handles NaN natively and you only care about prediction accuracy (still worth a quick check).",
    ],
    pros: [
      "Explains when simple methods are safe and when they bias results.",
      "Guides the choice of imputer and the use of missing indicators.",
      "Encourages conversations with data owners that often fix the data at its source.",
    ],
    cons: [
      "MCAR vs MAR can be tested only partially; MNAR cannot be confirmed from the data.",
      "Real datasets usually mix mechanisms across columns.",
      "Formal tests (e.g. Little's MCAR test) are not in scikit-learn and have low power.",
    ],
    math: {
      formulas: [
        { label: 'MCAR', tex: String.raw`P(M=1\mid X_{\text{obs}},X_{\text{mis}})=P(M=1)` },
        { label: 'MAR', tex: String.raw`P(M=1\mid X_{\text{obs}},X_{\text{mis}})=P(M=1\mid X_{\text{obs}})` },
        { label: 'MNAR', tex: String.raw`P(M=1\mid X_{\text{obs}},X_{\text{mis}})\ \text{depends on}\ X_{\text{mis}}` },
      ],
      symbols: [['M', 'missingness indicator (1 = value missing)'], [String.raw`X_{\text{obs}}`, 'the values we can see'], [String.raw`X_{\text{mis}}`, 'the values that are hidden']],
      notes: 'Each line says what the probability of being missing is allowed to depend on: nothing (MCAR), only observed data (MAR), or the hidden value itself (MNAR).',
    },
    example: "In a diabetes clinic, HbA1c is missing for 20% of patients. Missingness is higher for patients under 30 (MAR: age is recorded, so an imputer using age and BMI can help). Separately, very sick patients often skip follow-up tests (MNAR: the missing value would have been high). The team uses iterative imputation for the MAR part and adds a “HbA1c missing” indicator, which turns out to be a strong predictor of hospitalisation.",
    code: String.raw`import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
n = 10_000
age = rng.uniform(22, 60, n)
income = 15000 + 900 * age + rng.normal(0, 8000, n)        # monthly income in ₹
print(f"True mean income: {income.mean():,.0f}\n")

masks = {
    "MCAR": rng.random(n) < 0.3,
    "MAR (young skip)": rng.random(n) < np.where(age < 35, 0.6, 0.1),
    "MNAR (rich skip)": rng.random(n) < np.where(income > np.percentile(income, 70), 0.7, 0.1),
}
for name, m in masks.items():
    observed_mean = income[~m].mean()
    age_gap = age[m].mean() - age[~m].mean()               # detectable difference?
    reg = LinearRegression().fit(age[~m][:, None], income[~m])
    filled = income.copy()
    filled[m] = reg.predict(age[m][:, None])               # impute from age
    print(f"{name:17s} missing={m.mean():.0%}  complete-case mean={observed_mean:,.0f}  "
          f"age gap={age_gap:+.1f}  regression-imputed mean={filled.mean():,.0f}")`,
    output: "MCAR: the complete-case mean is close to the truth and there is no age gap. MAR: dropping rows overestimates the mean (young, lower-income people are missing) and the age gap is large, but imputing from age brings the mean back to the truth. MNAR: dropping rows underestimates the mean, and imputing from age only partly fixes it — the bias that depends on the hidden value itself cannot be recovered from the observed data.",
    pitfalls: [
      "Assuming MCAR by default and dropping rows — most business data is MAR or MNAR.",
      "Believing an advanced imputer fixes MNAR; it cannot see the reason for the gap.",
      "Running mechanism checks on the test set — explore on training data.",
    ],
    related: ['missing-value-identification', 'missing-indicator', 'iterative-imputation', 'knn-imputation', 'drop-missing', 'conditional-probability'],
    next: ['dec-impute-method', 'missing-indicator'],
    nextText: "With the mechanism in mind, choose the imputation method; for MNAR or informative gaps, also add a missing indicator.",
  },

  'dec-impute-method': {
    summary: 'Pick an imputer from the shape of the column, the meaning of the gap and whether other columns can predict it.',
    simple: "There is no single best way to fill missing numbers. Ask a few questions about the column: Is it roughly symmetric (mean works) or skewed with outliers (median is safer)? Does it take a few repeated values (mode)? Does a blank really mean “none” (constant 0)? Can similar rows or other columns predict the gap (KNN or iterative)? And does the fact that it is missing carry information (missing indicator, usually combined with one of the others)? Whatever you choose, put it inside a Pipeline and compare candidates with cross-validation.",
    why: "The imputer quietly changes your data distribution. Mean imputation in a skewed income column fills gaps with values that are typical of almost nobody; filling “number of previous loans” with the mean (1.7) invents a quantity that cannot exist; ignoring informative gaps throws away signal. Matching the method to the column avoids these distortions.",
    how: [
      "Few missing values (a few %) and a roughly symmetric distribution? → Mean imputation.",
      "Skewed distribution or outliers (income, prices, durations)? → Median imputation.",
      "Discrete, repeated values (number of dependents, rating 1–5)? → Mode (most frequent).",
      "Missing actually means “none” or “not applicable” (no previous loans, no overdraft)? → Constant (usually 0).",
      "Value depends on similar records (houses in the same area, patients with similar vitals)? → KNN imputation (scale features first).",
      "Value predictable from several other columns via a regression-like relationship? → Iterative imputation (MICE-style).",
      "Does missingness itself predict the target, or is it MNAR? → Add a missing indicator (`add_indicator=True`) alongside any of the above.",
      "Finally, compare the shortlisted options with cross-validation inside a Pipeline and prefer the simplest one within noise of the best.",
    ],
    example: "A logistics firm predicts delivery delay. `distance_km` (symmetric, 1% missing) → mean; `package_weight` (heavily skewed) → median; `num_attempts` (0–3) → mode; `customs_fee` (blank for domestic shipments) → constant 0; `warehouse_temp` (missing when a sensor drops, but nearby sensors correlate) → KNN; `driver_rating` (missing more often for new drivers) → median + missing indicator. Cross-validation confirms this mix beats a single global mean imputer by 4% MAE.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
rng = np.random.default_rng(42)
X = X.copy()
X[rng.random(X.shape) < 0.2] = np.nan          # 20% of cells missing

candidates = {
    "mean": SimpleImputer(strategy="mean"),
    "median": SimpleImputer(strategy="median"),
    "median + indicator": SimpleImputer(strategy="median", add_indicator=True),
    "knn (k=5)": KNNImputer(n_neighbors=5),
    "iterative": IterativeImputer(max_iter=10, random_state=42),
}
for name, imputer in candidates.items():
    pipe = make_pipeline(StandardScaler(), imputer, Ridge(alpha=1.0))
    rmse = -cross_val_score(pipe, X, y, cv=5, scoring="neg_root_mean_squared_error")
    print(f"{name:20s} CV RMSE = {rmse.mean():.2f} +/- {rmse.std():.2f}")`,
    output: "Prints a cross-validated RMSE for each imputer. Iterative imputation comes out ahead here (about 56.3 vs about 57.9 for the others) because the diabetes features are correlated, while mean, median, indicator and KNN are within noise of each other — a reminder to compare with CV and prefer the simplest method that is not clearly worse. (`StandardScaler` ignores NaNs when fitting, so it can safely run before the imputer, which KNN needs.)",
    pitfalls: [
      "Choosing an imputer by intuition alone without a cross-validated comparison.",
      "Using mean imputation on heavily skewed columns.",
      "Fitting the imputer on the full dataset before CV instead of inside the Pipeline.",
    ],
    related: ['missing-mechanisms', 'missing-value-identification', 'sklearn-pipeline', 'cross-validation', 'distribution-analysis'],
    next: ['mean-imputation', 'median-imputation', 'knn-imputation'],
  },

  'mean-imputation': {
    summary: 'Replace missing numeric values with the column mean computed on the training data.',
    simple: "Mean imputation fills every gap in a column with that column's average, calculated from the training rows only. It is the simplest possible imputer and works fine when only a few values are missing at random and the column is roughly bell-shaped. Its downside is that all filled rows get the identical value, which squeezes the column's spread and weakens its relationship with other columns.",
    why: "Most scikit-learn models cannot accept NaN, and dropping rows wastes data. Mean imputation keeps every row with almost no effort, and for symmetric columns the mean is the most “central” guess, so it adds little error when gaps are few.",
    how: [
      "Split data into train and test (or use cross-validation).",
      "`SimpleImputer(strategy='mean')` computes the mean of the non-missing training values of each column during `fit` and stores them in `statistics_`.",
      "`transform` replaces each NaN with its column's stored mean — the same value for training, test and production rows.",
      "Place it as the first numeric step of a `Pipeline`, before scaling and the model.",
      "Optionally set `add_indicator=True` to keep a 0/1 column showing which values were filled.",
    ],
    whenToUse: [
      "Small fraction missing (rule of thumb under ~5–10%) and roughly MCAR.",
      "Roughly symmetric, outlier-free columns (temperature, test scores, heights).",
      "Fast baselines and very large datasets where speed matters.",
    ],
    whenToAvoid: [
      "Skewed columns or columns with outliers — the mean is pulled away from typical values; use the median.",
      "Large fractions missing — variance shrinks and correlations weaken badly.",
      "Discrete values where the mean is not a valid value (e.g. 1.7 children).",
      "Missing values that mean “zero/none” or that are MNAR.",
    ],
    pros: [
      "Extremely simple, fast and deterministic.",
      "Preserves the column mean exactly.",
      "Works for any numeric model and in streaming/production settings.",
    ],
    cons: [
      "Shrinks variance: all imputed points sit at one value.",
      "Weakens correlations with other features and the target.",
      "Sensitive to outliers and skew.",
      "Ignores information in other columns.",
    ],
    math: {
      formulas: [
        { label: 'Fill value (training data only)', tex: String.raw`\hat{x}_j=\bar{x}_j=\frac{1}{|O_j|}\sum_{i\in O_j}x_{ij}` },
      ],
      symbols: [[String.raw`O_j`, 'set of training rows where column j is observed'], [String.raw`|O_j|`, 'number of those rows'], [String.raw`\hat{x}_j`, 'value used for every missing cell of column j']],
      notes: 'If a fraction r of a column is filled with its mean, the sample variance shrinks by roughly a factor (1 − r).',
    },
    example: "A telecom operator models monthly bill amounts (roughly normal, mean ₹650, sd ₹150). 2% of bills are missing because of a billing-system outage on two days — missing completely at random. Mean imputation with the training mean of ₹651 is adequate and costs nothing; the churn model's AUC is unchanged versus a more elaborate KNN imputer.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
n = 2000
bill = rng.normal(650, 150, n)                      # monthly bill, ₹
data_gb = 0.02 * bill + rng.normal(0, 2, n)
y = 3 * data_gb + 0.05 * bill + rng.normal(0, 3, n) # e.g. next month's usage score
X = pd.DataFrame({"monthly_bill": bill, "data_gb": data_gb})
X.loc[rng.random(n) < 0.2, "monthly_bill"] = np.nan  # 20% missing to exaggerate effects

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
imp = SimpleImputer(strategy="mean").fit(X_train)    # learns train means only
print("Learned fill values:", imp.statistics_.round(1))
Xt = pd.DataFrame(imp.transform(X_train), columns=X.columns)
print(f"Std of bill: observed={X_train.monthly_bill.std():.1f}  after mean-impute={Xt.monthly_bill.std():.1f}")
print(f"Corr(bill, data_gb): observed={X_train.corr().iloc[0, 1]:.2f}  after={Xt.corr().iloc[0, 1]:.2f}")

model = make_pipeline(SimpleImputer(strategy="mean"), LinearRegression()).fit(X_train, y_train)
print(f"Test R^2 with mean imputation inside the pipeline: {model.score(X_test, y_test):.3f}")`,
    output: "Shows the training means used as fill values (about 640 for the bill), then the side effects: the bill's standard deviation drops by roughly 10% (from about 149 to about 134) and its correlation with data usage weakens from 0.82 to 0.74. The pipeline still produces a reasonable test R², because only training means are used to fill test gaps.",
    pitfalls: [
      "Computing the mean on the full dataset (including test) before splitting.",
      "Using it on skewed money or duration columns where a few huge values drag the mean up.",
      "Forgetting that heavy mean imputation makes the feature look less related to the target than it really is.",
    ],
    related: ['median-imputation', 'dec-impute-method', 'missing-indicator', 'central-tendency', 'sklearn-pipeline'],
    next: ['missing-indicator', 's3-num-outliers'],
    nextText: "Consider adding a missing indicator so the model knows which values were filled, then move on to outlier handling.",
  },

  'median-imputation': {
    summary: 'Replace missing values with the training-set median — the robust default for skewed columns and columns with outliers.',
    simple: "Median imputation fills each gap with the middle value of the column: half the training rows are below it and half above. Unlike the mean, the median is not dragged around by a few extreme values, so it is a much more typical value for skewed columns such as income, house prices, transaction amounts or delivery times. It is the safest simple default for most business numeric data.",
    why: "Business numbers are usually right-skewed: a few customers spend 50 times more than the rest. The mean of such a column can sit far above what most customers do, so filling gaps with it creates a crowd of artificial “above-average” rows. The median stays at a realistic, typical value regardless of outliers.",
    how: [
      "Split data first; the median must come from training rows only.",
      "`SimpleImputer(strategy='median')` sorts the observed training values of each column and stores the middle value in `statistics_`.",
      "During `transform`, every NaN in that column is replaced by the stored median.",
      "Place it at the start of the numeric branch of a `ColumnTransformer`, before scaling.",
      "Add `add_indicator=True` if the gaps might be informative.",
    ],
    whenToUse: [
      "Skewed distributions: income, prices, claim amounts, session durations.",
      "Columns with outliers you have decided to keep.",
      "As the default simple imputer for tabular business data.",
    ],
    whenToAvoid: [
      "Large fractions missing that depend on other columns (MAR) — KNN or iterative imputation can do better.",
      "Missing means “zero/none” — use constant imputation.",
      "Categorical data (use most frequent / a “Missing” category instead).",
    ],
    pros: [
      "Robust to outliers and skew.",
      "Simple, fast, deterministic and easy to explain.",
      "Fill value is always a realistic, typical value.",
    ],
    cons: [
      "Like the mean, it shrinks variance and weakens correlations.",
      "Ignores the information in other columns.",
      "Heavy imputation creates a spike at the median that can look like a real cluster.",
    ],
    math: {
      formulas: [
        { label: 'Median of the observed training values', tex: String.raw`\tilde{x}_j=\begin{cases}x_{\left(\frac{m+1}{2}\right)} & m\ \text{odd}\\[4pt]\tfrac12\left(x_{\left(\frac{m}{2}\right)}+x_{\left(\frac{m}{2}+1\right)}\right) & m\ \text{even}\end{cases}` },
      ],
      symbols: [['m', 'number of observed training values in column j'], [String.raw`x_{(k)}`, 'the k-th smallest observed value (order statistic)']],
      notes: 'The median minimises the sum of absolute errors, which is why extreme values cannot pull it far.',
    },
    example: "An e-commerce marketplace in India models seller payouts. Monthly GMV per seller has a median of ₹1.8 lakh but a mean of ₹6.5 lakh because a handful of big brands sell crores. 7% of sellers have missing GMV for a month (late reports). Median imputation fills them with ₹1.8 lakh — a typical seller — while mean imputation would have pretended each was a mid-sized brand.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 3000
gmv = rng.lognormal(mean=12, sigma=1.0, size=n)            # seller GMV in ₹, right-skewed
returns = rng.beta(2, 20, n)                                # return rate
y = ((np.log(gmv) < 11.5) & (returns > 0.1)).astype(int)   # "at-risk seller"
X = pd.DataFrame({"gmv": gmv, "return_rate": returns})
X.loc[rng.random(n) < 0.07, "gmv"] = np.nan

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train mean GMV  : ₹{X_train.gmv.mean():,.0f}")
print(f"Train median GMV: ₹{X_train.gmv.median():,.0f}")

for strategy in ["mean", "median"]:
    pipe = make_pipeline(SimpleImputer(strategy=strategy), StandardScaler(), LogisticRegression())
    auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
    print(f"{strategy:6s} imputation -> CV ROC-AUC {auc:.3f}")

fitted = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()).fit(X_train, y_train)
print("Median used for gmv:", round(fitted[0].statistics_[0]))`,
    output: "The training mean GMV is roughly 1.6× the median, showing how the long tail pulls the mean up. Median imputation gives a higher CV AUC (about 0.97 vs 0.955), because filled sellers look typical instead of artificially large. The last line prints the median actually stored in the fitted pipeline.",
    pitfalls: [
      "Computing the median on all data before splitting.",
      "Imputing with the median and then log-transforming — fine, but be consistent: put both steps in the same Pipeline in a fixed order.",
      "Assuming median imputation fixes MAR/MNAR bias — it does not.",
    ],
    related: ['mean-imputation', 'dec-impute-method', 'missing-indicator', 'robust-scaler', 'central-tendency'],
    next: ['missing-indicator', 's3-num-outliers'],
    nextText: "Pair it with a missing indicator when gaps could be informative, then handle outliers.",
  },

  'mode-imputation': {
    summary: 'Fill gaps with the most frequent value — for discrete numeric columns (counts, ratings) where the mean would be an impossible value.',
    simple: "Mode imputation replaces missing values with the value that occurs most often in the training data. It suits discrete numbers that take only a handful of values — number of dependents (0–4), number of bedrooms, a 1–5 rating — where the mean (say 1.37 children) is not a valid answer. The same strategy (`most_frequent`) is also the usual simple choice for categorical columns.",
    why: "Filling a count column with a fractional mean creates values that never occur in reality, which can confuse models and break business rules downstream (“1.37 bedrooms”). The mode always produces a real, common value.",
    how: [
      "Split data first.",
      "`SimpleImputer(strategy='most_frequent')` counts each distinct value in the training column and stores the most common one (ties → the smallest value).",
      "`transform` fills every NaN in that column with the stored mode.",
      "Use it inside the relevant ColumnTransformer branch, optionally with `add_indicator=True`.",
    ],
    whenToUse: [
      "Discrete counts with few distinct values (dependents, bedrooms, number of products held).",
      "Ordinal ratings stored as integers.",
      "Columns dominated by one value (e.g. 80% of customers have 1 credit card).",
    ],
    whenToAvoid: [
      "Continuous columns — almost every value is unique, so the “mode” is arbitrary.",
      "Columns where the mode is a special value (e.g. 0 meaning “none”) and missing means something else.",
      "Many missing values: the mode becomes heavily over-represented.",
    ],
    pros: [
      "Always produces a valid, observed value.",
      "Works for numeric and categorical columns.",
      "Simple and fast.",
    ],
    cons: [
      "Inflates the most common value, distorting the distribution.",
      "Ignores relationships with other columns.",
      "Ties are broken arbitrarily (smallest value).",
    ],
    math: {
      formulas: [{ label: 'Most frequent observed training value', tex: String.raw`\hat{x}_j=\arg\max_{v}\ \sum_{i\in O_j}\mathbb{1}[x_{ij}=v]` }],
      symbols: [['v', 'a candidate value of column j'], [String.raw`O_j`, 'training rows where column j is observed'], [String.raw`\mathbb{1}[\cdot]`, '1 if the condition is true, else 0']],
    },
    example: "A home-loan dataset has `num_dependents` (0–5) missing for 4% of 60,000 applicants. The training mean is 1.42, which would appear in reports as an impossible “1.42 dependents”. The mode is 2, which is both valid and the most common household type, so the bank uses mode imputation for this column and median imputation for income.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "num_dependents": rng.choice([0, 1, 2, 3, 4], n, p=[0.2, 0.25, 0.35, 0.15, 0.05]).astype(float),
    "num_credit_cards": rng.choice([0, 1, 2, 3], n, p=[0.1, 0.55, 0.25, 0.1]).astype(float),
})
df[rng.random(df.shape) < 0.05] = np.nan
train, test = train_test_split(df, test_size=0.2, random_state=42)

print("Train means (would be invalid):", train.mean().round(2).to_dict())
imp = SimpleImputer(strategy="most_frequent").fit(train)
print("Modes used as fill values     :", dict(zip(df.columns, imp.statistics_.tolist())))
test_filled = pd.DataFrame(imp.transform(test), columns=df.columns)
print("Test values after filling     :", sorted(test_filled.num_dependents.unique().tolist()))`,
    output: "The training means are fractional (about 1.55 dependents, 1.41 cards) — not valid counts. The fitted imputer stores the modes 2 and 1, and the filled test column contains only real values 0–4.",
    pitfalls: [
      "Using `most_frequent` on continuous columns, where the “mode” is essentially random.",
      "Filling with the mode when the blank really means zero (use constant imputation).",
      "Not noticing that heavy imputation makes the mode look even more dominant than it is.",
    ],
    related: ['dec-impute-method', 'constant-imputation', 'categorical-missing-values', 'central-tendency', 'missing-indicator'],
    next: ['constant-imputation', 's3-num-outliers'],
    nextText: "If a blank actually means “none”, constant imputation is the better tool; otherwise continue to outlier handling.",
  },

  'constant-imputation': {
    summary: 'Fill gaps with a fixed value (usually 0) when a blank genuinely means “none” or “not applicable”.',
    simple: "Sometimes a missing value is not unknown at all — it means zero. A blank `previous_loans` usually means the person has never had a loan; a blank `overdraft_amount` means there is no overdraft. In these cases the correct fill is a constant, usually 0, chosen from business meaning rather than from data statistics. A constant can also be a deliberate “out-of-range” marker for tree models, though for linear models it is better paired with a missing indicator.",
    why: "Filling “no previous loans” with the median (say 2) would invent a borrowing history that does not exist and corrupt the model's understanding of first-time borrowers. A constant restores the true meaning of the blank.",
    how: [
      "Confirm with the data owner what a blank means for this column.",
      "If it means none/zero: `SimpleImputer(strategy='constant', fill_value=0)`.",
      "If it means “not applicable” (e.g. months since last default for someone who never defaulted), fill with a neutral value and add a missing indicator so the model can separate the two meanings.",
      "Out-of-range constants such as -1 or 999 are acceptable for tree models (they just create a split), but distort linear and distance-based models.",
      "Use a separate branch in the `ColumnTransformer` for columns that need constant filling.",
    ],
    whenToUse: [
      "Counts or amounts where blank = none (previous claims, overdraft, discounts used).",
      "Data produced by joins where a missing match means zero activity (no transactions this month).",
      "Tree models, where a sentinel value like -1 can stand for “missing”.",
    ],
    whenToAvoid: [
      "The value is genuinely unknown, not zero.",
      "Linear, distance or neural models with sentinel values like 999 — they become huge fake outliers.",
      "When you have not verified the meaning of the blank.",
    ],
    pros: [
      "Encodes business meaning correctly.",
      "Deterministic and requires no statistics, so nothing can leak.",
      "Very simple to explain to stakeholders.",
    ],
    cons: [
      "Wrong if the blank does not truly mean the constant.",
      "Sentinel constants can distort scale-sensitive models.",
      "Merges “true zero” and “missing” unless an indicator is added.",
    ],
    math: {
      formulas: [{ label: 'Constant fill', tex: String.raw`\hat{x}_{ij}=c\quad\text{for every missing }x_{ij}` }],
      symbols: [['c', 'constant chosen from domain knowledge (often 0)']],
    },
    example: "A credit-card issuer joins its customer table with a disputes table. 82% of customers have no disputes, so after the left join `num_disputes` is blank for them. Filling with 0 is correct (they had none); filling with the median of the remaining 18% (2 disputes) would make every peaceful customer look like a complainer.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

customers = pd.DataFrame({
    "customer_id": [1, 2, 3, 4, 5],
    "monthly_spend": [12000, 8000, np.nan, 15000, 9500],
})
disputes = pd.DataFrame({"customer_id": [2, 5], "num_disputes": [3, 1]})
df = customers.merge(disputes, on="customer_id", how="left")   # no match -> NaN
print(df)

prep = ColumnTransformer([
    ("blank_means_zero", SimpleImputer(strategy="constant", fill_value=0), ["num_disputes"]),
    ("unknown", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))]), ["monthly_spend"]),
])
out = prep.fit_transform(df)
print(pd.DataFrame(out, columns=prep.get_feature_names_out()).to_string())`,
    output: "The merged table has NaN disputes for customers 1, 3 and 4 (no dispute rows) and one genuinely unknown spend. After the ColumnTransformer, disputes become 0 where there was no match, while the unknown spend is filled with the median (10,750) and flagged in a separate missing-indicator column — two different meanings of “blank”, handled differently.",
    pitfalls: [
      "Using 0 for values that are actually unknown (e.g. a missing salary is not a zero salary).",
      "Using sentinels like -999 with linear models or scalers.",
      "Losing the distinction between true zeros and filled zeros when it matters — add an indicator.",
    ],
    related: ['dec-impute-method', 'missing-indicator', 'mode-imputation', 'column-transformer', 'missing-value-identification'],
    next: ['missing-indicator', 's3-num-outliers'],
    nextText: "Add a missing indicator when the blank could mean several things, then handle outliers.",
  },

  'knn-imputation': {
    summary: 'Fill each gap with the average of that feature among the k most similar rows, using the other columns to measure similarity.',
    simple: "KNN imputation looks at a row with a missing value, finds the k rows that are most similar on the columns that **are** filled in, and uses the average of their values for the gap. For example, a flat's missing carpet area is guessed from the 5 flats with the most similar price, bedrooms and locality. Because it uses other columns, it keeps relationships between features much better than mean or median filling.",
    why: "Simple imputers give every row the same fill value and ignore everything else we know about the row. When features are related (MAR missingness), neighbours carry real information about the missing value, so KNN imputation produces more realistic, row-specific values and less biased models.",
    how: [
      "Scale the features first (e.g. `StandardScaler`, which ignores NaN when fitting) — otherwise large-unit columns dominate the distance.",
      "For a row with a gap in feature j, compute the `nan_euclidean` distance to every training row that has feature j, using only coordinates both rows have, and rescale for the missing ones.",
      "Pick the k nearest training rows (`n_neighbors`, default 5).",
      "Fill the gap with their (optionally distance-weighted, `weights='distance'`) average value of feature j.",
      "At `transform` time, neighbours are always searched among the stored **training** rows — test rows never borrow from each other.",
      "Tune k with cross-validation inside a Pipeline.",
    ],
    whenToUse: [
      "Moderate missingness (roughly 5–30%) in features that are correlated with other features.",
      "Small to medium datasets (up to tens of thousands of rows).",
      "Non-linear relationships that a regression-based imputer would miss.",
    ],
    whenToAvoid: [
      "Very large datasets: it stores the training set and computes distances to every row, which is slow and memory-hungry.",
      "High-dimensional data, where distances become less meaningful.",
      "Unscaled features or many categorical columns without suitable encoding.",
      "Missing indicators would capture MNAR better — KNN cannot fix MNAR on its own.",
    ],
    pros: [
      "Row-specific, realistic fill values.",
      "Preserves relationships between features better than mean/median.",
      "Captures non-linear patterns; only one main hyperparameter (k).",
    ],
    cons: [
      "Slow at prediction time on large data (distance to all training rows).",
      "Needs scaling and numeric features.",
      "Sensitive to k and to irrelevant features in the distance.",
      "Rows with many missing values have unreliable distances.",
    ],
    math: {
      formulas: [
        { label: 'NaN-aware Euclidean distance', tex: String.raw`d(a,b)=\sqrt{\frac{p}{|P|}\sum_{j\in P}(a_j-b_j)^2}` },
        { label: 'Fill value (uniform weights)', tex: String.raw`\hat{x}_{ij}=\frac{1}{k}\sum_{r\in N_k(i)}x_{rj}` },
      ],
      symbols: [['p', 'total number of features'], ['P', 'features observed in both rows a and b'], [String.raw`N_k(i)`, 'the k nearest training rows to row i that have feature j'], ['k', 'number of neighbours (n_neighbors)']],
      notes: 'The factor p/|P| scales the distance up when fewer coordinates could be compared, so rows with many gaps are not unfairly “close”.',
    },
    example: "A property portal in Pune has 40,000 listings; 15% are missing `carpet_area_sqft`. Area is strongly related to price, bedrooms and locality, so KNN imputation (k=7) on scaled features estimates a 2BHK in Baner at about 850 sqft, while median imputation would give every flat 1,050 sqft. The price-prediction model's MAE improves from ₹6.1 lakh to ₹5.2 lakh.",
    code: String.raw`import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 2000
bedrooms = rng.integers(1, 5, n)
area = 350 * bedrooms + rng.normal(0, 120, n)             # sqft
price = 0.08 * area + 5 * bedrooms + rng.normal(0, 8, n)  # ₹ lakh
X = np.column_stack([area, bedrooms, price])

X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)
truth = X_test[:, 0].copy()
mask = rng.random(len(X_test)) < 0.2
X_test_missing = X_test.copy()
X_test_missing[mask, 0] = np.nan                           # hide 20% of areas

for name, imputer in [("median", SimpleImputer(strategy="median")),
                      ("knn k=5", KNNImputer(n_neighbors=5, weights="distance"))]:
    pipe = make_pipeline(StandardScaler(), imputer).fit(X_train)   # fitted on TRAIN only
    filled = pipe.transform(X_test_missing)
    scaler = pipe[0]
    area_back = filled[:, 0] * scaler.scale_[0] + scaler.mean_[0]  # undo scaling for reporting
    mae = np.abs(area_back[mask] - truth[mask]).mean()
    print(f"{name:8s} imputation: MAE on hidden areas = {mae:.0f} sqft")`,
    output: "Median imputation misses the hidden carpet areas by about 380 sqft on average, because every flat gets the same middle value. KNN imputation, using bedrooms and price of similar training flats, is off by only about 75 sqft — roughly five times more accurate.",
    pitfalls: [
      "Running KNN imputation on unscaled data so one large-unit column decides all neighbours.",
      "Fitting the imputer on train + test, letting test rows serve as neighbours for each other.",
      "Including the target column in the imputation features at training time (leakage, and it is unavailable at prediction time).",
    ],
    related: ['knn', 'dec-impute-method', 'iterative-imputation', 'standard-scaler', 'missing-mechanisms', 'norms'],
    next: ['iterative-imputation', 's3-num-outliers'],
    nextText: "If relationships between features are more regression-like, iterative imputation is the next option; otherwise move on to outliers.",
  },

  'iterative-imputation': {
    summary: 'Model each feature with missing values as a function of the others and fill gaps in repeated rounds (scikit-learn IterativeImputer).',
    simple: "Iterative imputation treats filling a gap as a small prediction problem. For each column with missing values, it trains a regression model that predicts that column from all the other columns, uses it to fill the gaps, then moves to the next column — and repeats these rounds until the filled values stop changing. It is the scikit-learn version of the MICE idea and often gives the most realistic fills when features are related.",
    why: "When missingness depends on observed columns (MAR) and features are correlated, a column's missing value can be estimated far better from the row's other values than from a global median. Iterative imputation uses all of them jointly, preserving correlations that simple imputers destroy.",
    how: [
      "Enable the experimental API: `from sklearn.experimental import enable_iterative_imputer`, then import `IterativeImputer`.",
      "Start by filling all gaps with a simple value (`initial_strategy='mean'` by default).",
      "For each feature j with missing values (in the order set by `imputation_order`), fit the estimator (default `BayesianRidge`) on training rows where j is observed, using all other features as inputs.",
      "Predict j for rows where it is missing and replace the previous fills.",
      "Repeat the full round up to `max_iter` times (default 10) or until changes fall below `tol`.",
      "`transform` on new data reuses the fitted per-feature models — so it belongs inside a `Pipeline`.",
    ],
    whenToUse: [
      "Several correlated numeric features with moderate missingness (MAR).",
      "When preserving relationships between features matters (inference, linear models).",
      "Medium-sized data where training a few regressions per round is affordable.",
    ],
    whenToAvoid: [
      "Huge datasets or many features — each round fits one model per feature.",
      "Features largely independent of each other — no better than median, just slower.",
      "MNAR gaps, which no imputer can fix (add a missing indicator).",
      "When you need a fully stable API (it is still marked experimental).",
    ],
    pros: [
      "Uses information from all other features; preserves correlations.",
      "Flexible: any regressor (e.g. `ExtraTreesRegressor` for non-linear patterns).",
      "Fits cleanly into Pipelines and cross-validation.",
    ],
    cons: [
      "Slower than simple imputers; may not converge.",
      "Experimental API in scikit-learn.",
      "A single imputation understates uncertainty (see MICE for multiple imputation).",
    ],
    math: {
      formulas: [
        { label: 'One update for feature j in round t', tex: String.raw`\hat{x}^{(t)}_{ij}=f^{(t)}_j\!\left(x^{(t)}_{i,-j}\right),\quad f^{(t)}_j=\arg\min_f\sum_{i\in O_j}\left(x_{ij}-f(x^{(t)}_{i,-j})\right)^2` },
      ],
      symbols: [[String.raw`x_{i,-j}`, 'row i without feature j (with current fills)'], [String.raw`f_j`, 'regressor that predicts feature j'], [String.raw`O_j`, 'training rows where feature j is observed'], ['t', 'round number (up to max_iter)']],
      notes: 'BayesianRidge (the default estimator) is a regularised linear regression, so the default captures linear relationships; plug in a tree-based regressor for non-linear ones.',
    },
    example: "A hospital's ICU dataset has heart rate, blood pressure, respiratory rate, SpO2 and lactate; lactate is missing for 25% of patients (not always ordered). Lactate correlates with blood pressure and respiratory rate, so iterative imputation estimates it per patient, reducing the mortality model's Brier score compared with median imputation.",
    code: String.raw`import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (required!)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
cov = [[1, 0.8, 0.6], [0.8, 1, 0.7], [0.6, 0.7, 1]]
X = rng.multivariate_normal([0, 0, 0], cov, size=3000)   # three correlated vitals (standardised)

X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)
X_train = X_train.copy()
X_train[rng.random(X_train.shape) < 0.15] = np.nan        # training data also has gaps
truth = X_test.copy()
mask = rng.random(X_test.shape) < 0.25
X_test_missing = np.where(mask, np.nan, X_test)

for name, imp in [("mean", SimpleImputer(strategy="mean")),
                  ("iterative", IterativeImputer(max_iter=10, random_state=42))]:
    imp.fit(X_train)                                      # learns on TRAIN only
    filled = imp.transform(X_test_missing)
    rmse = np.sqrt(((filled[mask] - truth[mask]) ** 2).mean())
    print(f"{name:9s} RMSE on hidden test values: {rmse:.3f}")
print("Iterative rounds used:", imp.n_iter_)`,
    output: "Mean imputation has an RMSE close to 1 (the features' standard deviation — it knows nothing about each row). Iterative imputation, exploiting the 0.6–0.8 correlations, gives a clearly lower RMSE (about 0.68). The last line shows how many rounds it ran; 10 means it hit `max_iter` before the `tol` criterion — the fills were already stable, but you could raise `max_iter` to be sure.",
    pitfalls: [
      "Forgetting `from sklearn.experimental import enable_iterative_imputer` — the import of `IterativeImputer` fails without it.",
      "Including the target column in the imputer during training (leakage).",
      "Not scaling when using a distance-based or regularised estimator inside the imputer.",
      "Treating a single imputation's filled values as if they were real measurements in statistical inference.",
    ],
    related: ['multivariate-imputation', 'knn-imputation', 'dec-impute-method', 'bayesian-ridge', 'missing-mechanisms'],
    next: ['multivariate-imputation', 's3-num-outliers'],
    nextText: "If you need valid uncertainty estimates (not just predictions), extend this to multiple imputation (MICE); otherwise continue to outliers.",
  },

  'multivariate-imputation': {
    summary: 'MICE: create several plausible imputed datasets, analyse each, and pool the results so uncertainty about the gaps is not ignored.',
    simple: "MICE (Multivariate Imputation by Chained Equations) runs iterative imputation several times, each time adding random noise drawn from the model's uncertainty, to create, say, five slightly different completed datasets. You fit your analysis on each one and then combine the results. Where the datasets disagree, you are uncertain about the missing values — and MICE makes that uncertainty visible instead of pretending the filled values are exact.",
    why: "A single imputation treats guesses as real measurements, so confidence intervals and p-values come out too narrow — a serious problem in clinical studies, economics and credit-risk reporting. Multiple imputation with Rubin's rules gives honest standard errors. For pure prediction tasks, a single good imputation usually suffices; MICE matters most for inference.",
    how: [
      "Choose the number of imputations m (5–20 is common; more when missingness is high).",
      "For each k = 1…m, run `IterativeImputer(sample_posterior=True, random_state=k)` so fills are random draws, not just best guesses.",
      "Fit your analysis model (e.g. linear regression) on each completed training dataset.",
      "Pool the estimates: average the coefficients across the m fits.",
      "Pool the uncertainty with Rubin's rules: within-imputation variance plus inflated between-imputation variance.",
      "For prediction, you can alternatively average the m models' predictions.",
    ],
    whenToUse: [
      "Statistical inference with missing data: coefficients, confidence intervals, hypothesis tests.",
      "Regulated reporting where uncertainty must be quantified (clinical trials, credit-risk models).",
      "Substantial MAR missingness (roughly 10%+) in important variables.",
    ],
    whenToAvoid: [
      "Pure prediction where a single imputation inside a Pipeline performs just as well.",
      "Very large datasets where m full fits are too expensive.",
      "MNAR without additional modelling assumptions.",
    ],
    pros: [
      "Honest uncertainty estimates for missing data.",
      "Well-established statistical theory (Rubin's rules).",
      "Flexible per-variable models.",
    ],
    cons: [
      "m times the computation and more complex code.",
      "Pooling is straightforward for coefficients, less so for metrics like AUC.",
      "Still relies on the MAR assumption.",
    ],
    math: {
      formulas: [
        { label: 'Pooled estimate', tex: String.raw`\bar{Q}=\frac{1}{m}\sum_{k=1}^{m}\hat{Q}_k` },
        { label: 'Within / between variance', tex: String.raw`\bar{U}=\frac{1}{m}\sum_{k=1}^{m}U_k,\qquad B=\frac{1}{m-1}\sum_{k=1}^{m}(\hat{Q}_k-\bar{Q})^2` },
        { label: 'Total variance (Rubin)', tex: String.raw`T=\bar{U}+\left(1+\frac{1}{m}\right)B` },
      ],
      symbols: [['m', 'number of imputed datasets'], [String.raw`\hat{Q}_k`, 'estimate (e.g. a coefficient) from dataset k'], [String.raw`U_k`, 'its squared standard error'], ['B', 'variance between imputations — uncertainty due to missing data'], ['T', 'total variance; its square root is the pooled standard error']],
    },
    example: "A public-health team estimates how much each extra BMI point raises systolic blood pressure using a survey of 5,000 adults in which 22% of BMI values are missing. Single imputation reports 1.10 ± 0.05 mmHg per point; MICE with m = 10 reports 1.08 ± 0.08 — the wider interval honestly reflects that a fifth of BMI values were never measured.",
    code: String.raw`import numpy as np
import statsmodels.api as sm
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

rng = np.random.default_rng(42)
n = 1500
age = rng.uniform(25, 70, n)
bmi = 18 + 0.12 * age + rng.normal(0, 3.5, n)
bp = 80 + 0.4 * age + 1.1 * bmi + rng.normal(0, 8, n)   # systolic BP
bmi_obs = np.where(rng.random(n) < np.where(age > 50, 0.35, 0.1), np.nan, bmi)  # MAR on age
data = np.column_stack([age, bmi_obs, bp])               # imputation model may use the outcome (inference only)

m, estimates, variances = 5, [], []
for k in range(m):
    completed = IterativeImputer(sample_posterior=True, max_iter=10, random_state=k).fit_transform(data)
    fit = sm.OLS(completed[:, 2], sm.add_constant(completed[:, :2])).fit()
    estimates.append(fit.params[2])                      # BMI coefficient
    variances.append(fit.bse[2] ** 2)

Q_bar, U_bar, B = np.mean(estimates), np.mean(variances), np.var(estimates, ddof=1)
T = U_bar + (1 + 1 / m) * B
print("BMI coefficient per imputation:", np.round(estimates, 3))
print(f"Pooled coefficient: {Q_bar:.3f}  (true value 1.1)")
print(f"Pooled std error  : {np.sqrt(T):.3f}  vs single-imputation std error {np.sqrt(variances[0]):.3f}")`,
    output: "Prints five slightly different BMI coefficients (one per imputed dataset), a pooled coefficient of about 1.16 (within one standard error of the true 1.1), and a pooled standard error that is larger than a single imputation's — the extra width is the uncertainty caused by the missing BMI values.",
    pitfalls: [
      "Using `sample_posterior=False` — every imputation is identical and the between-variance B is zero.",
      "Averaging the imputed datasets into one and analysing that (this is just single imputation).",
      "Using the target in the imputation model for a **predictive** pipeline — allowed for inference studies, but it leaks in prediction.",
    ],
    related: ['iterative-imputation', 'missing-mechanisms', 'confidence-intervals', 'dec-impute-method', 'bayesian-ridge'],
    next: ['s3-num-outliers'],
    nextText: "With missing values handled, move on to detecting and treating outliers.",
  },

  'missing-indicator': {
    summary: 'Add a 0/1 column marking where a value was missing, so the model can learn from the fact of missingness itself.',
    simple: "A missing indicator is an extra binary feature that is 1 when the original value was missing and 0 otherwise. Imputation fills the gap with a guess, but it also hides the fact that there was a gap. Often that fact is informative: customers who leave “income” blank may default more, and patients whose lab test was never ordered may be healthier. The indicator lets the model use this signal; in scikit-learn you add it with `add_indicator=True` on any imputer or with `MissingIndicator`.",
    why: "When data is MNAR or when missingness relates to the target, imputation alone throws that information away and can even mislead the model (a filled median looks like a normal customer). Indicators restore it cheaply. They also let linear models treat imputed rows differently from real ones.",
    how: [
      "Choose an imputer for the values (median, constant, KNN, iterative...).",
      "Set `add_indicator=True` on the imputer (or put `MissingIndicator()` in a `FeatureUnion` / separate ColumnTransformer branch).",
      "During `fit`, the indicator remembers which columns had missing values in the training data (`features='missing-only'` by default).",
      "During `transform`, it appends one 0/1 column per such feature.",
      "Columns with no missing values in training get no indicator; set `features='all'` if production data may have gaps the training data did not.",
      "Compare CV scores with and without indicators to confirm they help.",
    ],
    whenToUse: [
      "Missingness is correlated with the target (check it during identification).",
      "Suspected MNAR mechanisms (income, debt, symptom severity).",
      "Constant or median imputation where the filled value could be confused with a real one.",
      "Tree models as well — they can split on the indicator directly.",
    ],
    whenToAvoid: [
      "Missingness is truly random (MCAR) and tiny — the indicator is just noise.",
      "Many sparse columns each with rare gaps — dozens of nearly-constant features.",
      "When the data-collection process will change so the missingness pattern differs in production.",
    ],
    pros: [
      "Captures signal that imputation destroys.",
      "Cheap, simple and model-agnostic.",
      "Makes models more robust to MNAR missingness.",
    ],
    cons: [
      "Adds columns; can add noise when gaps are random.",
      "Relies on the missingness pattern staying stable in production.",
      "Can encode process artefacts (e.g. one branch never records a field) rather than real behaviour.",
    ],
    math: {
      formulas: [{ label: 'Indicator for feature j', tex: String.raw`m_{ij}=\begin{cases}1 & x_{ij}\ \text{missing}\\0 & \text{otherwise}\end{cases}` }],
      symbols: [[String.raw`m_{ij}`, 'new binary feature added next to the imputed value']],
    },
    example: "A credit bureau's `credit_utilisation` is missing for 18% of applicants — mostly those with thin credit files, who default at 11% vs 4% overall. Median imputation alone made them look average; adding a missing indicator raised the scorecard's AUC from 0.74 to 0.77 and the indicator received one of the largest coefficients.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 4000
util = rng.uniform(0, 1, n)                          # credit utilisation
income = rng.lognormal(10.5, 0.4, n)
default = (rng.random(n) < 0.03 + 0.10 * util).astype(int)
# MNAR-style: risky (thin-file) applicants are far more likely to have no utilisation on record
missing = rng.random(n) < np.where(default == 1, 0.45, 0.12)
X = pd.DataFrame({"utilisation": np.where(missing, np.nan, util), "income": income})

for flag in [False, True]:
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=flag),
                         StandardScaler(), LogisticRegression())
    auc = cross_val_score(pipe, X, default, cv=5, scoring="roc_auc").mean()
    print(f"median impute, add_indicator={flag!s:5s}: CV ROC-AUC {auc:.3f}")

fitted = make_pipeline(SimpleImputer(strategy="median", add_indicator=True)).fit(X)
print("Output columns:", list(fitted.get_feature_names_out()))`,
    output: "Without the indicator, logistic regression gets a weak AUC (about 0.59); adding `add_indicator=True` raises it to about 0.74 because “utilisation missing” is a strong default signal. The last line lists the output columns: utilisation, income and missingindicator_utilisation (income had no gaps, so it gets no indicator). Tree ensembles such as `HistGradientBoostingClassifier` can learn the same signal natively by routing NaNs to the best side of each split.",
    pitfalls: [
      "Imputing first and then trying to create the indicator (the NaNs are already gone).",
      "Building indicators by hand on the full dataset instead of inside the Pipeline.",
      "Not using `features='all'` when production data may have gaps in columns that were complete in training.",
    ],
    related: ['missing-mechanisms', 'missing-value-identification', 'median-imputation', 'constant-imputation', 'hist-gradient-boosting'],
    next: ['s3-num-outliers'],
    nextText: "With gaps filled and flagged, the next numeric issue is extreme values — outlier handling.",
  },
};
