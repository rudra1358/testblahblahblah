// Stage 2 — structured vs unstructured, and data understanding.
export default {
  'dec-structured': {
    summary: "Decide whether your data is structured (rows and columns) or unstructured (text, images, audio), because the workflow differs.",
    simple: "Structured data fits naturally into a table: each row is an entity or event and each column a well-defined field, like a spreadsheet of loans with amount, tenure and income. Unstructured data has no fixed columns: customer emails, scanned documents, product photos, call recordings. Classical ML algorithms (the focus of this map) need numbers in a table, so unstructured data must first be turned into numeric features, or handled with deep learning. Many projects have both — e.g. a table of claims plus a free-text description column.",
    why: "The next steps depend on the answer. Structured data goes straight into data understanding, EDA and tabular preprocessing. Unstructured data needs a representation step first (TF-IDF for text, embeddings or pretrained networks for images and audio), different tooling, more compute and often more labelled data. Recognising this early sets realistic timelines.",
    how: [
      "Look at a sample: does each record have the same fields with a consistent meaning and type? → Structured.",
      "Is the main information in free text, pixels or sound waves? → Unstructured.",
      "Semi-structured formats (JSON, XML, logs) usually become structured after flattening/parsing.",
      "If a table contains one or two free-text columns, treat the table as structured and handle those columns as text features.",
      "For images/audio, check whether pretrained models exist for your domain, and budget for compute.",
    ],
    example: "A home-loan processor receives (a) an application table with income, loan amount, property value and employer category — structured, go to data understanding; and (b) scanned salary slips and bank statements as PDFs — unstructured, which first need OCR (optical character recognition) to extract fields like net salary before they can join the table.",
    pitfalls: [
      "Treating JSON logs as unstructured when simple flattening makes them a table.",
      "Ignoring a valuable free-text column because 'the data is structured'.",
      "Underestimating the labelling and compute needs of image/audio projects.",
    ],
    related: ['s2-understanding', 'unstructured-data', 'text-features', 'image-audio-features', 'dec-feature-types'],
    next: ['s2-understanding', 'unstructured-data'],
  },

  's2-understanding': {
    summary: "First-pass profiling of a tabular dataset: shape, types, column meanings, cardinality, target and class distribution, and overall quality.",
    simple: "Data understanding is your first careful look at a table before any EDA plots or cleaning. You check how many rows and columns there are, what type each column is, what each one means (the data dictionary), how many distinct values columns have, how the target is distributed and how clean the data looks. Work top to bottom: shape and types first, then meaning, then values and quality.",
  },

  'dataset-dimensions': {
    summary: "Check the number of rows and columns (`df.shape`) and what one row represents, to judge data size and the right modelling approach.",
    simple: "The shape of a dataset is its number of rows (examples, n) and columns (features, p). In pandas, `df.shape` returns `(rows, columns)`. Equally important is the grain — what a single row stands for: one customer, one transaction, one customer-month. The ratio of rows to columns, and whether the grain matches the prediction unit, guide many later choices such as model complexity and how to split the data.",
    why: "Size determines what is realistic: 500 rows with 300 columns invites overfitting and calls for simple, regularised models; 50 million rows needs sampling or distributed tools. A grain mismatch (several rows per customer when you predict per customer) causes leakage between train and test splits and double-counting. A row count that differs from what the source system reports reveals extraction bugs.",
    how: [
      "Run `df.shape` and compare the row count with the source system or business expectations.",
      "Identify the grain: which column(s) uniquely identify a row? Check with `df[key].is_unique` or `df.duplicated(subset=keys)`.",
      "Count rows per entity (e.g. per customer) to see if entities repeat.",
      "Compute the rows-to-features ratio and memory usage (`df.memory_usage(deep=True)`).",
      "Note the time span covered, if the data has dates.",
    ],
    whenToUse: [
      "Immediately after loading any dataset.",
      "After every join or filter, to catch accidental row explosions or losses.",
      "When choosing model complexity and the validation strategy.",
    ],
    whenToAvoid: [
      "Never skip it — but do not stop at it; shape says nothing about quality or meaning.",
      "Avoid judging 'enough data' from total rows alone when the positive class is rare.",
    ],
    pros: [
      "Instant, cheap sanity check.",
      "Catches join and extraction errors early.",
      "Informs model choice and computational planning.",
    ],
    cons: [
      "Says nothing about data quality or information content.",
      "Large row counts can hide very few independent entities.",
    ],
    math: {
      formulas: [{ label: 'Data matrix', tex: String.raw`X \in \mathbb{R}^{n \times p},\quad y \in \mathbb{R}^{n}` }],
      symbols: [['n', 'number of rows (examples)'], ['p', 'number of feature columns'], ['X', 'feature matrix'], ['y', 'target vector, one value per row']],
      notes: "When $p$ approaches or exceeds $n$, many models can fit the training data perfectly and generalise badly; regularisation or feature selection becomes essential.",
    },
    example: "An analyst receives a 'customer table' with 1,84,000 rows for a churn model, but the CRM reports 61,000 customers. Checking the grain shows it is one row per customer per month for 3 months. Predicting per customer, the team must either keep one snapshot per customer or use grouped splitting so the same customer never appears in both train and test.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
customers = np.arange(1000)
df = pd.DataFrame({
    "customer_id": np.repeat(customers, 3),
    "month": np.tile(["2024-04", "2024-05", "2024-06"], 1000),
    "spend": rng.gamma(2, 800, 3000).round(0),
    "churned": rng.random(3000) < 0.05,
})

print("Shape (rows, cols):", df.shape)
print("Unique customers:", df["customer_id"].nunique())
print("Is customer_id unique?", df["customer_id"].is_unique)
print("Is (customer_id, month) unique?", not df.duplicated(["customer_id", "month"]).any())
print("Rows per customer:", df.groupby("customer_id").size().value_counts().to_dict())
print(f"Memory: {df.memory_usage(deep=True).sum() / 1024:.0f} KB")`,
    output: "Prints shape (3000, 4) but only 1,000 unique customers; `customer_id` alone is not unique while (customer_id, month) is, and every customer has 3 rows. So the grain is customer-month — a fact that changes how you split and evaluate.",
    pitfalls: [
      "Assuming one row per entity without checking.",
      "Not re-checking the shape after joins, missing silent row duplication.",
      "Judging data sufficiency by row count when rows are highly repetitive.",
    ],
    related: ['data-types-overview', 'unique-values-cardinality', 'duplicate-removal', 'group-split', 'dec-entity-groups'],
    next: ['data-types-overview'],
    nextText: "After size and grain, check what type each column is.",
  },

  'data-types-overview': {
    summary: "Identify each column's storage type (int, float, object/string, datetime, category, bool) and its real meaning type (numeric, categorical, date, text).",
    simple: "Every column has a storage type — what pandas thinks it is (`int64`, `float64`, `object`/string, `datetime64`, `bool`, `category`) — and a semantic type — what it really means (a quantity, a category, a date, free text, an ID). They often disagree: pin codes stored as integers are really categories; amounts read as text because of commas are really numbers; dates stored as strings are really dates. Checking `df.dtypes` and a few sample values reveals these mismatches.",
    why: "Algorithms and preprocessing treat types very differently: numbers get scaled, categories get encoded, dates get decomposed into parts. A pin code left as an integer makes a model believe 411001 is 'bigger' than 110001. A numeric column stored as text cannot be used at all. Getting types right is a prerequisite for every later step.",
    how: [
      "Run `df.dtypes` and `df.info()` to see storage types and non-null counts.",
      "Look at sample values per column with `df.sample(5)` to judge semantic types.",
      "Flag numeric-looking IDs and codes (pin codes, customer IDs, product codes) as categorical or identifiers.",
      "Flag text columns that should be numbers (commas, currency symbols) or dates.",
      "Record the intended type for each column in the data dictionary; convert in Stage 3.",
      "Use memory-efficient types (`category`, smaller ints) for large datasets.",
    ],
    whenToUse: [
      "Right after loading data and checking its shape.",
      "Before choosing preprocessing for each column.",
      "When building a ColumnTransformer that routes columns by type.",
    ],
    whenToAvoid: [
      "Do not rely blindly on automatic type inference — always verify semantics.",
      "Avoid converting types before understanding why values are odd (a text value in a numeric column may reveal a data error).",
    ],
    pros: [
      "Prevents nonsense operations (averaging pin codes).",
      "Determines the right preprocessing for each column.",
      "Can drastically reduce memory usage.",
    ],
    cons: [
      "Semantic types require domain knowledge, not just code.",
      "Mixed-type columns need investigation before conversion.",
    ],
    example: "A loan dataset loads with `pincode` as int64, `loan_amount` as object (values like '2,50,000'), `disbursal_date` as object and `is_salaried` as object ('Y'/'N'). Correct semantic types: pincode → categorical (or used to derive location), loan_amount → float, disbursal_date → datetime, is_salaried → boolean.",
    code: String.raw`import pandas as pd

df = pd.DataFrame({
    "pincode": [411001, 560034, 110001],
    "loan_amount": ["2,50,000", "75,000", "1,20,000"],
    "disbursal_date": ["2024-01-15", "2024-02-03", "2024-02-20"],
    "is_salaried": ["Y", "N", "Y"],
    "tenure_months": [36, 12, 24],
})
print("Before:\n", df.dtypes, sep="")

typed = df.assign(
    pincode=df["pincode"].astype(str).astype("category"),
    loan_amount=pd.to_numeric(df["loan_amount"].str.replace(",", "")),
    disbursal_date=pd.to_datetime(df["disbursal_date"]),
    is_salaried=df["is_salaried"].map({"Y": True, "N": False}),
)
print("\nAfter:\n", typed.dtypes, sep="")
print("\nMean loan amount:", typed["loan_amount"].mean())`,
    output: "The first listing shows pincode as int64 and the other converted columns as object/str; after conversion pincode is category, loan_amount int64, disbursal_date datetime64 and is_salaried bool. The mean loan amount (148333.33) can only be computed after the text-to-number conversion.",
    pitfalls: [
      "Treating numeric codes (pin codes, product IDs) as continuous numbers.",
      "Converting with `errors='coerce'` without counting how many values became NaN.",
      "Leaving dates as strings, losing all time-based features.",
    ],
    related: ['dataset-dimensions', 'data-dictionary', 'data-type-conversion', 'dec-feature-types', 'column-transformer'],
    next: ['data-dictionary'],
    nextText: "Record what each column means, its type and units in a data dictionary.",
  },

  'data-dictionary': {
    summary: "A table documenting every column: name, meaning, type, units, allowed values, source, and when it becomes available.",
    simple: "A data dictionary is the dataset's instruction manual. For every column it records what it means in plain language, its data type, units (₹, km, days), allowed values or ranges, how missing values are coded, which system it comes from, and when the value becomes known relative to the prediction time. If one exists, read it; if not, build it with domain experts while you profile the data.",
    why: "Column names like `bal_3`, `flag_x` or `amt` are ambiguous. Misreading a column — monthly vs annual income, rupees vs paise, a field filled after the outcome — leads to wrong features or leakage. A dictionary also makes the project understandable to new team members, reviewers and auditors.",
    how: [
      "Start from any existing documentation or warehouse catalogue.",
      "Auto-generate a skeleton with pandas: name, dtype, missing %, number of unique values, example values.",
      "Add meaning, units and allowed values by interviewing the data owners.",
      "Add 'available at prediction time?' and 'source system' for each column.",
      "Mark identifiers, target, potential leakage columns and sensitive (personal) fields.",
      "Version the dictionary with the code and update it when columns change.",
    ],
    whenToUse: [
      "Every project with more than a handful of columns.",
      "When data comes from unfamiliar systems or other teams.",
      "In regulated domains where documentation is required.",
    ],
    whenToAvoid: [
      "Tiny throwaway analyses — though even a few comments help.",
      "Do not let the dictionary go stale; an outdated one misleads more than none.",
    ],
    pros: [
      "Prevents misinterpretation and leakage.",
      "Speeds up onboarding and review.",
      "Supports governance, privacy and audit requirements.",
    ],
    cons: [
      "Takes time and requires domain experts.",
      "Needs maintenance as data evolves.",
    ],
    example: "In a hospital readmission dataset, the column `los` is documented as 'length of stay in days, integer, 0–365, from admission system, known at discharge'. The column `followup_visits` is documented as 'number of outpatient visits within 30 days after discharge' — recorded after the prediction time, so the dictionary flags it as leakage and it is excluded.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "patient_id": range(1, 201),
    "age": rng.integers(18, 90, 200),
    "los": rng.integers(0, 20, 200),
    "ward": rng.choice(["cardio", "ortho", "general"], 200),
    "followup_visits": rng.integers(0, 4, 200).astype(float),
})
df.loc[rng.choice(200, 15, replace=False), "followup_visits"] = np.nan

dictionary = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_%": (df.isna().mean() * 100).round(1),
    "n_unique": df.nunique(),
    "example": df.iloc[0],
})
# Human-written columns added after interviews with data owners
dictionary["meaning"] = ["record id", "age in years", "length of stay (days)", "ward at discharge",
                         "outpatient visits in 30 days AFTER discharge"]
dictionary["available_at_prediction"] = [True, True, True, True, False]
print(dictionary.to_string())`,
    output: "Prints one row per column with dtype, missing percentage (7.5% for followup_visits), unique-value count, an example value, its meaning and whether it is available at prediction time. The False flag on `followup_visits` marks it as a leakage column to exclude.",
    pitfalls: [
      "Guessing column meanings from names.",
      "Not recording when each value becomes available, leading to leakage.",
      "Forgetting units (monthly vs annual, rupees vs lakhs).",
    ],
    related: ['data-types-overview', 'available-data-understanding', 'data-leakage', 'unique-values-cardinality', 'model-governance'],
    next: ['unique-values-cardinality'],
    nextText: "With meanings documented, check how many distinct values each column has.",
  },

  'unique-values-cardinality': {
    summary: "Count distinct values per column (cardinality) to spot identifiers, constants, high-cardinality categories and data-entry inconsistencies.",
    simple: "Cardinality is the number of distinct values in a column. A `gender` column might have 3, `city` 400, `customer_id` as many as there are rows. Checking `df.nunique()` and `value_counts()` quickly reveals columns that are constant (useless), identifiers (unique per row, should not be features), categories with very many levels (need special encoding) and messy spellings ('Bengaluru', 'Bangalore', 'bangalore ').",
    why: "Cardinality drives encoding choices: one-hot encoding a column with 5,000 values creates 5,000 sparse columns, while a constant column adds nothing. Near-unique columns can let a model memorise rows. Inconsistent spellings split one real category into several, weakening the signal.",
    how: [
      "Run `df.nunique()` and compare with the number of rows.",
      "Flag columns with 1 unique value (constant) or nearly as many as rows (likely IDs).",
      "For categorical columns, look at `value_counts()` — top values and the long tail of rare ones.",
      "Check for inconsistent spellings, case and whitespace by normalising and recounting.",
      "Classify categorical columns as low (≲ 15) or high cardinality to plan encoding.",
    ],
    whenToUse: [
      "During initial profiling of every tabular dataset.",
      "Before choosing categorical encoders.",
      "When hunting for identifier columns that could leak or overfit.",
    ],
    whenToAvoid: [
      "Continuous numeric columns naturally have high cardinality — this is not a problem for them.",
      "Do not drop a column only because it has high cardinality; it may be very predictive with the right encoding.",
    ],
    pros: [
      "Fast and informative.",
      "Directly guides encoding strategy.",
      "Reveals data-entry inconsistencies.",
    ],
    cons: [
      "Raw counts do not show whether a column is predictive.",
      "Cardinality in training may differ from production (new categories appear).",
    ],
    example: "An e-commerce order table has `city` with 1,240 unique values; after lower-casing, trimming and mapping known aliases ('bombay' → 'mumbai', 'gurgaon' → 'gurugram') it drops to 960, and 700 of those have fewer than 10 orders. The team plans to group rare cities into 'other' and use frequency or target encoding instead of one-hot.",
    code: String.raw`import pandas as pd

orders = pd.DataFrame({
    "order_id": range(1, 11),
    "city": ["Bengaluru", "Bangalore", "bengaluru ", "Mumbai", "Bombay", "Pune",
             "Mumbai", "Pune", "Nashik", "mumbai"],
    "currency": ["INR"] * 10,
    "payment": ["UPI", "card", "UPI", "COD", "UPI", "UPI", "card", "UPI", "COD", "UPI"],
})
card = orders.nunique().sort_values(ascending=False)
print("Cardinality:\n", card, sep="")
print("\nConstant columns:", card[card == 1].index.tolist())
print("ID-like columns:", card[card == len(orders)].index.tolist())

aliases = {"bangalore": "bengaluru", "bombay": "mumbai"}
clean_city = orders["city"].str.strip().str.lower().replace(aliases)
print("\nCity cardinality raw -> cleaned:", orders["city"].nunique(), "->", clean_city.nunique())
print(clean_city.value_counts())`,
    output: "Cardinality shows `order_id` with 10 values (ID-like, equal to the row count), `city` with 8, `payment` with 3 and `currency` with 1 (constant). After normalising case, whitespace and aliases, city cardinality falls from 8 to 4, with mumbai and bengaluru each gaining rows that were split before.",
    pitfalls: [
      "Feeding ID columns to the model, which then memorises individual rows.",
      "One-hot encoding very high-cardinality columns blindly.",
      "Not normalising spellings, so one city is counted as several.",
    ],
    related: ['dec-cardinality', 'high-cardinality-handling', 'rare-category-grouping', 'inconsistent-values', 'categorical-features'],
    next: ['target-distribution'],
    nextText: "Now look specifically at the column you will predict — the target.",
  },

  'target-distribution': {
    summary: "Examine how the target variable is distributed — its range, skew, outliers and changes over time — before choosing models and metrics.",
    simple: "The target distribution shows what values the thing you predict actually takes. For a numeric target (price, delivery time) you look at a histogram, mean vs median, skewness and extreme values. For a categorical target you look at class counts (covered in class distribution). You also check whether the distribution shifts over time. These facts affect transformations, metrics and how impressive a given error really is.",
    why: "A right-skewed target such as house prices or claim amounts (many small values, a few huge ones) makes squared-error models chase the extremes; a log transform or a different loss may work better. Knowing the spread tells you what error is 'good' — an MAE of ₹50,000 is excellent for flats costing ₹1 crore but terrible for ₹5 lakh used cars. A target that drifts over time warns that old data may mislead.",
    how: [
      "Compute summary statistics: count, mean, median, standard deviation, min/max and percentiles.",
      "Plot a histogram (and a histogram of the log, for positive skewed targets).",
      "Measure skewness; values above about 1 indicate strong right skew.",
      "Check impossible values (negative prices, zero durations) and extreme outliers with domain experts.",
      "Plot the target over time (mean per month) to detect trends and seasonality.",
      "Decide on transformations (e.g. `log1p`), robust metrics (MAE, MAPE) or capping, to apply later in the pipeline.",
    ],
    whenToUse: [
      "Every regression problem before modelling.",
      "When choosing between metrics like RMSE, MAE and MAPE.",
      "When deciding whether to transform the target.",
    ],
    whenToAvoid: [
      "For classification targets use class distribution instead.",
      "Do not 'clean away' extreme target values that are real and important (large claims, big orders) without a business reason.",
    ],
    pros: [
      "Guides transformations, loss functions and metrics.",
      "Reveals data errors in the most important column.",
      "Sets realistic expectations for error sizes.",
    ],
    cons: [
      "Looking at the target on the full dataset (including the future test period) can bias choices; inspect training data where possible.",
      "Summary statistics can hide multi-modal shapes — always plot.",
    ],
    math: {
      formulas: [{ label: 'Sample skewness', tex: String.raw`g_1 = \frac{\frac{1}{n}\sum_{i=1}^{n}(y_i-\bar y)^3}{\left(\frac{1}{n}\sum_{i=1}^{n}(y_i-\bar y)^2\right)^{3/2}}` }],
      symbols: [['y_i', 'target value of row i'], [String.raw`\bar y`, 'mean of the target'], ['n', 'number of rows'], ['g_1', 'skewness: 0 = symmetric, > 0 = long right tail, < 0 = long left tail']],
      notes: String.raw`For strongly right-skewed positive targets, $\log(1+y)$ often makes the distribution much more symmetric.`,
    },
    example: "A motor insurer models claim amount. Median claim is ₹38,000 but the mean is ₹71,000, skewness is 4.2, and the top 1% of claims (above ₹9 lakh) make up 22% of total payout. The team models `log1p(claim)` for the bulk, evaluates with MAE in rupees, and handles total-loss claims with a separate classifier.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
claims = pd.Series(rng.lognormal(mean=10.6, sigma=0.9, size=5000).round(-2), name="claim_inr")

print(claims.describe(percentiles=[0.5, 0.9, 0.99]).round(0))
print("Skewness:", round(claims.skew(), 2))
print("Skewness of log1p:", round(np.log1p(claims).skew(), 2))
top1 = claims >= claims.quantile(0.99)
print(f"Top 1% of claims = {claims[top1].sum() / claims.sum():.1%} of total payout")`,
    output: "Prints summary statistics where the mean is well above the median and the 99th percentile is far above the 90th — signs of right skew. Skewness is strongly positive (about 3.9) but essentially 0 after `log1p`, and the top 1% of claims account for about 8% of total payout.",
    pitfalls: [
      "Using RMSE on a heavily skewed target without considering that a few large values dominate it.",
      "Removing genuine extreme values as 'outliers'.",
      "Forgetting to transform predictions back (e.g. `expm1`) before reporting errors.",
    ],
    related: ['class-distribution', 'distribution-analysis', 'log-transform', 'dec-reg-metric', 'histograms'],
    next: ['class-distribution'],
    nextText: "For classification problems, look at how examples are spread across classes.",
  },

  'class-distribution': {
    summary: "Count how many examples fall in each class of a categorical target to detect imbalance, which changes metrics, splitting and modelling.",
    simple: "Class distribution is simply the count (and percentage) of each target class, e.g. 98.7% legitimate and 1.3% fraudulent transactions. When one class is much rarer than the other, the dataset is imbalanced. Imbalance is normal in business problems — fraud, churn, defaults, machine failures — and it means accuracy becomes misleading and splits must preserve the class ratio (stratification).",
    why: "With 1% positives, a model that always predicts 'negative' is 99% accurate yet useless. Knowing the imbalance tells you to use metrics like precision, recall, PR-AUC or balanced accuracy, to stratify splits, and possibly to use class weights or threshold tuning. It also tells you how many positive examples you really have to learn from.",
    how: [
      "Run `y.value_counts()` and `y.value_counts(normalize=True)`.",
      "Compute the imbalance ratio (majority count ÷ minority count).",
      "Check the class distribution over time and across key segments (regions, products).",
      "For multi-class targets, look for classes with very few examples that may need merging.",
      "Plan: stratified splits, appropriate metrics, and imbalance handling in Stage 8 if needed.",
    ],
    whenToUse: [
      "Every classification problem, right after defining the target.",
      "When choosing evaluation metrics and the splitting strategy.",
      "When monitoring whether the positive rate changes in production.",
    ],
    whenToAvoid: [
      "Regression targets — use target distribution instead.",
      "Do not 'fix' imbalance by default; many models handle moderate imbalance fine if metrics and thresholds are chosen well.",
    ],
    pros: [
      "Trivial to compute, very informative.",
      "Directly drives metric and split choices.",
      "Reveals the true amount of minority-class data.",
    ],
    cons: [
      "The training class ratio may differ from the production ratio, especially after sampling.",
      "Says nothing about how separable the classes are.",
    ],
    math: {
      formulas: [{ label: 'Imbalance ratio', tex: String.raw`\text{IR} = \frac{n_{\text{majority}}}{n_{\text{minority}}}` }],
      symbols: [[String.raw`n_{\text{majority}}`, 'number of examples in the largest class'], [String.raw`n_{\text{minority}}`, 'number of examples in the smallest class']],
      notes: "IR = 1 is perfectly balanced; fraud datasets often have IR in the hundreds or thousands.",
    },
    example: "A credit-card issuer has 2.4 million transactions in a month with 3,100 confirmed frauds — 0.13%, an imbalance ratio of about 770:1. A naive model scores 99.87% accuracy by never flagging fraud. The team switches to PR-AUC and recall at a 0.5% alert rate, uses stratified time-aware validation, and adds class weights.",
    code: String.raw`from collections import Counter
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20000, weights=[0.987], flip_y=0, random_state=42)
counts = Counter(y)
print("Counts:", dict(counts))
print(f"Positive rate: {y.mean():.2%}")
print(f"Imbalance ratio: {counts[0] / counts[1]:.0f}:1")
print(f"Accuracy of always predicting 0: {1 - y.mean():.2%}")

_, _, y_tr_rand, y_te_rand = train_test_split(X, y, test_size=0.1, random_state=1)
_, _, y_tr_str, y_te_str = train_test_split(X, y, test_size=0.1, stratify=y, random_state=1)
print(f"Test positive rate - random: {y_te_rand.mean():.2%}, stratified: {y_te_str.mean():.2%}")`,
    output: "Prints class counts (about 19,740 vs 260), a positive rate of roughly 1.3%, an imbalance ratio near 76:1 and the 98.7% accuracy of a useless 'always 0' model. The last line compares the positive rate in a random vs a stratified test split; stratification keeps it equal to the overall rate.",
    pitfalls: [
      "Reporting accuracy on imbalanced data.",
      "Splitting without stratification, so the test set has too few positives.",
      "Oversampling before splitting, which leaks copies of test rows into training.",
    ],
    related: ['target-distribution', 'dec-balanced', 'class-imbalance-visualization', 'stratified-split', 'dec-imbalance', 'pr-auc'],
    next: ['data-quality-assessment'],
    nextText: "With the target understood, assess the overall quality of the data.",
  },

  'data-quality-assessment': {
    summary: "Systematically measure completeness, validity, consistency, uniqueness, accuracy and timeliness of the data before cleaning.",
    simple: "Data quality assessment is a health check on the dataset. Common dimensions are: completeness (how much is missing), validity (values within allowed ranges and formats), consistency (the same thing recorded the same way across columns and tables), uniqueness (no unwanted duplicates), accuracy (values match reality) and timeliness (data is recent enough). You measure each, summarise the problems, and decide which to fix in Stage 3 and which to report back to data owners.",
    why: "'Garbage in, garbage out': models faithfully learn data errors. A quality report turns vague worries into numbers — 12% of incomes missing, 0.4% negative ages, 3% duplicate orders — so you can prioritise fixes, estimate effort and alert source-system owners. It also becomes the baseline for automated data checks in production.",
    how: [
      "Completeness: percentage of missing values per column and per row.",
      "Validity: rule checks — ranges (age 18–100), formats (PAN, email), allowed categories.",
      "Uniqueness: duplicated rows and duplicated keys.",
      "Consistency: cross-field rules (delivery date ≥ order date; total = sum of items) and cross-table matches.",
      "Timeliness: latest date in the data vs today; gaps in time.",
      "Summarise into a quality table, prioritise issues by impact, and log them for Stage 3 and for data owners.",
    ],
    whenToUse: [
      "On every new dataset before cleaning.",
      "Each time data is refreshed, as automated checks in pipelines.",
      "When model performance drops unexpectedly in production.",
    ],
    whenToAvoid: [
      "Do not fix issues silently during assessment — record them first so decisions are traceable.",
      "Avoid exhaustive checks on columns you will not use; prioritise by importance.",
    ],
    pros: [
      "Quantifies problems and guides cleaning priorities.",
      "Creates reusable data validation rules.",
      "Builds trust with stakeholders and data owners.",
    ],
    cons: [
      "Accuracy (truth) is hard to verify without external reference data.",
      "Rules need domain knowledge and maintenance.",
    ],
    example: "A lending startup's application data shows: monthly income missing for 14% of rows (mostly self-employed applicants — not random!), 0.6% of applicants aged under 18 (data-entry errors), 2.1% duplicate application IDs from app retries, and 380 loans with disbursal date before application date. Each issue gets an owner and a decision in Stage 3.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "app_id": np.r_[np.arange(980), rng.integers(0, 980, 20)],   # 20 app retries
    "age": rng.integers(16, 70, n),
    "income": np.where(rng.random(n) < 0.14, np.nan, rng.normal(45000, 15000, n).round()),
    "applied": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 180, n), unit="D"),
})
lag_days = rng.integers(0, 20, n)
lag_days[rng.random(n) < 0.02] = -2            # a few impossible dates
df["disbursed"] = df["applied"] + pd.to_timedelta(lag_days, unit="D")

report = pd.Series({
    "missing income %": df["income"].isna().mean() * 100,
    "age outside 18-100 %": (~df["age"].between(18, 100)).mean() * 100,
    "duplicate app_id %": df["app_id"].duplicated().mean() * 100,
    "disbursed before applied %": (df["disbursed"] < df["applied"]).mean() * 100,
    "days since latest record": (pd.Timestamp("2024-07-15") - df["applied"].max()).days,
}).round(1)
print(report.to_string())`,
    output: "Prints a compact quality report: about 15% missing income, about 3% out-of-range ages, 2% duplicate application IDs, about 2% of loans disbursed before they were applied for (a consistency error) and how many days old the newest record is (timeliness).",
    pitfalls: [
      "Treating all missing values as random when they cluster in a segment.",
      "Fixing data silently without recording what was changed.",
      "Checking quality once instead of on every data refresh.",
    ],
    related: ['dec-missing', 'dec-duplicates', 'dec-suspicious', 'invalid-records', 'inconsistent-values', 'missing-mechanisms'],
    next: ['dec-feature-types', 's2-eda'],
    nextText: "Next, classify the kinds of features you have, then explore them in EDA.",
  },

  'unstructured-data': {
    summary: "Text, images, audio and documents have no fixed columns — they must be converted into numeric features or handled with deep learning.",
    simple: "Unstructured data includes free text (reviews, emails, call notes), images (product photos, X-rays, scanned documents), audio (call recordings) and video. Classical ML algorithms need a table of numbers, so you first convert the raw content into features: word counts or TF-IDF for text, extracted fields via OCR for documents, or embeddings — numeric vectors produced by pretrained neural networks — for text, images and audio. Then the usual tabular workflow applies.",
    why: "A huge share of business information is unstructured: complaint descriptions explain churn, claim photos show damage, doctors' notes describe symptoms. Ignoring it wastes signal; using it naively is impossible because models cannot read raw text or pixels. Knowing the conversion options lets you pick an approach that matches your data size, compute and skills.",
    how: [
      "Identify the type (text, image, audio, document) and the task (classify, extract fields, search, cluster).",
      "Check volume, labels and language(s) — Indian data is often multilingual or code-mixed (Hinglish).",
      "For text: clean, then use bag-of-words/TF-IDF for a strong baseline, or sentence embeddings for meaning.",
      "For documents: use OCR to extract text and fields, then treat them as structured or text features.",
      "For images/audio: use pretrained models to produce embeddings, or fine-tune a deep network if you have enough labelled data and compute.",
      "Combine the resulting numeric features with tabular features and continue with the normal workflow.",
    ],
    whenToUse: [
      "Key information sits in text, images, audio or documents.",
      "Tasks like ticket routing, sentiment analysis, document processing, visual inspection.",
      "Enriching tabular models with signals from free-text fields.",
    ],
    whenToAvoid: [
      "The structured fields already capture the signal and the unstructured data adds cost without value.",
      "Very little labelled data and no suitable pretrained model — consider simpler rules or annotating first.",
      "Privacy constraints make storing raw text, voice or images unacceptable.",
    ],
    pros: [
      "Unlocks rich signal unavailable in structured fields.",
      "Pretrained models make strong features available with little data.",
      "TF-IDF + linear models give fast, interpretable text baselines.",
    ],
    cons: [
      "Needs more preprocessing, storage and compute.",
      "Labelling is costlier and more subjective.",
      "Deep models are harder to explain and deploy.",
    ],
    example: "A telecom operator classifies 50,000 monthly complaint tickets (English, Hindi and Hinglish) into 8 categories. A TF-IDF + logistic regression baseline on 6,000 labelled tickets reaches 0.81 macro-F1 in a day of work; multilingual sentence embeddings raise it to 0.86. The predicted category also becomes a feature in the churn model.",
    code: String.raw`from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

tickets = [
    "internet very slow since morning", "no network signal at home", "speed is slow at night",
    "charged twice on my bill", "wrong amount in bill", "refund not received for extra charge",
    "signal drops during calls", "bill shows roaming charges i did not use",
]
labels = ["network", "network", "network", "billing", "billing", "billing", "network", "billing"]

model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
model.fit(tickets, labels)

vec = model.named_steps["tfidfvectorizer"]
print("Text became a numeric matrix of shape:", vec.transform(tickets).shape)
for t in ["my bill amount is wrong", "very slow internet speed"]:
    print(f"{t!r} -> {model.predict([t])[0]}")`,
    output: "Shows that 8 short tickets became a numeric TF-IDF matrix (8 rows × several dozen word and word-pair columns), then predicts 'billing' for 'my bill amount is wrong' and 'network' for 'very slow internet speed'. The text is now usable by an ordinary scikit-learn classifier.",
    pitfalls: [
      "Jumping to large deep-learning models before trying a TF-IDF baseline.",
      "Fitting the vectorizer on all data including the test set (leakage) — fit inside a pipeline on training data.",
      "Ignoring multilingual or code-mixed text when choosing tokenizers or pretrained models.",
    ],
    related: ['text-features', 'image-audio-features', 'dec-text-representation', 'tf-idf', 'sentence-embeddings', 'data-annotation-labeling'],
    next: ['dec-text-representation', 'dec-feature-types'],
    nextText: "Choose a text representation (Stage 3), then identify the other feature types in your data.",
  },
};
