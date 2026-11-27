// Stage 3 — overview, general cleaning, leakage, Pipeline / ColumnTransformer, column-type decision.
export default {
  's3': {
    summary: 'Turn raw, messy tables into clean, model-ready numbers — without leaking information from the test set.',
    simple: "Real data arrives with duplicates, typos, impossible values, missing cells, wildly different units and text where numbers should be. Models only understand clean numeric matrices, so this stage fixes the mess and converts every column into a form the model can use. The golden rule: every step that **learns** something from the data (a mean, a scaling range, a category list) must learn it from the training data only, which is why we wrap preprocessing in a scikit-learn `Pipeline`. Done well, this stage usually improves a model more than switching algorithms does.",
    why: "Garbage in, garbage out: a model trained on duplicated orders, ages of 230, or prices stored as text will learn wrong patterns or simply crash. Many algorithms also have hard requirements — most scikit-learn estimators reject missing values, and distance- or penalty-based models misbehave when one feature is measured in lakhs and another in fractions. Finally, careless preprocessing is the most common source of data leakage, which makes offline scores look great and production results disappoint.",
    how: [
      "General cleaning first (on the whole raw table, because these are fixes of facts, not learned statistics): remove duplicates, fix inconsistent spellings and units, flag or correct invalid records, convert columns to proper data types.",
      "Drop rows with a missing target and columns that are almost entirely empty or useless.",
      "Split off the test set (Stage 5 explains how) before computing any statistic such as a mean, median, percentile or category list.",
      "Decide per column type what it needs: numerical (imputation, outliers, scaling, transforms), categorical (encoding), datetime (component extraction), text (vectorisation).",
      "Build one small pipeline per column type and join them with a `ColumnTransformer`.",
      "Put the `ColumnTransformer` and the model into one `Pipeline`, so `fit` learns all preprocessing from training folds only and `predict` applies the identical steps to new data.",
      "Check the result: no NaNs left, expected number of output features (`get_feature_names_out()`), and cross-validated scores that make sense.",
    ],
    whenToUse: ["Every tabular ML project — there is no real-world dataset that needs zero preprocessing."],
    example: "A Bengaluru e-commerce company wants to predict which orders will be returned. The raw export has 1.2 lakh rows: 3% are duplicate webhook events, city is spelled “Bangalore”, “bengaluru” and “BLR”, 6% of `delivery_days` is missing, prices are strings like “₹1,299” and a few orders show a quantity of 9,999 (a test account). Stage 3 dedupes, standardises cities, removes the test account, converts prices to numbers, and then builds a `ColumnTransformer` that median-imputes and scales numbers and one-hot encodes categories — all inside a `Pipeline` evaluated with cross-validation.",
    pitfalls: [
      "Computing means, scalers or encoders on the full dataset before splitting — this leaks test information into training.",
      "Cleaning the training data by hand in a notebook and forgetting to apply the identical steps at prediction time; a `Pipeline` avoids this.",
      "Over-cleaning: deleting every unusual value can remove exactly the rare cases (fraud, VIP customers) the business cares about.",
    ],
    related: ['s2', 'data-quality-assessment', 'fit-on-train-only', 'sklearn-pipeline', 'column-transformer', 'data-leakage'],
    next: ['s3-general', 'dec-preprocess-type', 's4'],
    nextText: "Start with general cleaning, then pick the preprocessing route for each column type; once columns are clean and model-ready, move on to feature engineering and selection in Stage 4.",
  },

  's3-general': {
    summary: 'Type-independent cleaning steps (duplicates, inconsistencies, invalid rows, dtypes, dropping) plus the leakage-safe Pipeline tooling.',
    simple: "These steps apply to the whole table no matter what kind of column you have, so do them first. The first five (duplicates, inconsistent values, invalid records, data types, dropping hopeless rows/columns) fix the raw facts. The last four (leakage, train-test contamination, `Pipeline`, `ColumnTransformer`) are the safety rules and the tools that make every later preprocessing step correct. Work through them roughly in the listed order.",
    related: ['s3', 'dec-duplicates', 'dec-suspicious', 'data-quality-assessment'],
    next: ['duplicate-removal'],
  },

  'duplicate-removal': {
    summary: 'Find and remove repeated records (exact or near-duplicates) so each real-world event is counted once.',
    simple: "A duplicate is the same real-world thing (an order, a patient visit, a transaction) recorded more than once. They appear when systems retry a failed upload, when two tables are joined incorrectly, or when the same customer is typed slightly differently. Duplicates over-weight some examples and, worse, can land in both the training and the test set, so the model is tested on rows it has already seen. Removing them means deciding what “the same record” means for your business and keeping one copy.",
    why: "Duplicates silently distort everything downstream: class proportions, averages and the model's notion of what is common. If the same row appears in train and test, the test score measures memorisation rather than generalisation, so you ship a model that looks better than it is. In transactional data duplicates also inflate business totals (revenue counted twice).",
    how: [
      "Count exact duplicates with `df.duplicated().sum()` — every column identical.",
      "Decide the business key that defines a unique record, e.g. `order_id`, or (`customer_id`, `timestamp`, `amount`).",
      "Normalise text before comparing (strip spaces, lower-case, unify spellings), otherwise “John” and “john ” look different.",
      "Check key-based duplicates with `df.duplicated(subset=[...], keep=False)` and inspect them — are they true repeats or legitimate repeat purchases?",
      "Choose which copy to keep (`keep='first'`, `'last'`, or the most complete row) and drop the rest with `drop_duplicates`.",
      "Log how many rows were removed and why, and re-check class balance afterwards.",
    ],
    whenToUse: [
      "Data comes from event logs, APIs or webhooks that can retry and resend.",
      "Tables were merged or concatenated from several sources.",
      "Manual data entry, where the same customer or patient may be registered twice.",
      "Before any train/test split, so copies cannot straddle the split.",
    ],
    whenToAvoid: [
      "Repeated rows are genuinely separate events (a customer buying the same item twice) — they are information, not errors.",
      "Data was deliberately oversampled (e.g. SMOTE or bootstrapping) — never dedupe a resampled training set.",
      "You are unsure of the business key; dropping on the wrong subset of columns deletes real data.",
    ],
    pros: [
      "Cheap, fast and usually a clear win for data quality.",
      "Prevents the most blatant kind of train-test contamination.",
      "Makes counts, averages and class ratios trustworthy.",
    ],
    cons: [
      "Near-duplicates (typos, different formatting) need normalisation or fuzzy matching, which takes judgment.",
      "Choosing the wrong key can delete legitimate repeated events.",
      "Does not fix duplicates of the same entity across rows with different dates — that needs group-based splitting.",
    ],
    example: "A telecom operator's recharge table has 5,00,000 rows, but the payment gateway retried failed callbacks, producing 14,200 exact copies and 3,100 rows where only the trailing spaces in the customer name differ. After normalising names and deduplicating on (`txn_id`), monthly revenue drops by ₹21 lakh to the figure that finance actually reconciled, and the churn model's test AUC falls from a suspicious 0.94 to an honest 0.86.",
    code: String.raw`import pandas as pd

orders = pd.DataFrame({
    "order_id": [101, 102, 102, 103, 104, 104, 105],
    "customer": ["Asha", "Ravi", "Ravi", "Meena", "John", "john ", "Priya"],
    "amount":   [1200, 450, 450, 980, 300, 300, 760],
    "ts": ["2024-03-01 10:00", "2024-03-01 10:05", "2024-03-01 10:05", "2024-03-02 09:00",
           "2024-03-02 11:00", "2024-03-02 11:00", "2024-03-03 12:00"],
})
print("Rows:", len(orders))
print("Exact duplicates:", orders.duplicated().sum())
clean = orders.drop_duplicates()
print("After exact dedup:", len(clean))

# Normalise text, then deduplicate on the business key
clean = clean.assign(customer=clean["customer"].str.strip().str.title())
print("Duplicate order_ids after normalising:", clean.duplicated(subset=["order_id"]).sum())
clean = clean.drop_duplicates(subset=["order_id"], keep="first")
print("Final rows:", len(clean))
print(clean)`,
    output: "Prints 7 rows, 1 exact duplicate (the repeated order 102), 6 rows after exact dedup, then 1 more duplicate order_id (104, “John” vs “john ”) once names are normalised, leaving 5 clean rows. The lesson: exact matching alone misses near-duplicates.",
    pitfalls: [
      "Deduplicating after the train/test split — copies already sitting on both sides keep inflating the test score.",
      "Using `drop_duplicates()` on all columns when a timestamp or ingestion id differs between copies; dedupe on the business key instead.",
      "Treating repeated purchases by the same customer as duplicates; they are separate events (use group-based splitting instead).",
    ],
    related: ['dec-duplicates', 'inconsistent-values', 'train-test-contamination', 'group-split', 'data-quality-assessment'],
    next: ['inconsistent-values'],
    nextText: "Near-duplicates are often caused by inconsistent spellings and formats, so standardising values is the natural next step.",
  },

  'inconsistent-values': {
    summary: 'Standardise spellings, cases, units and formats so the same thing is always written the same way.',
    simple: "Inconsistent values are different spellings of the same fact: “Mumbai”, “mumbai”, “Bombay”; “M”, “Male”, “m”; “70kg” and “154 lb”. To a computer these are all different values, so a model would treat “Mumbai” and “mumbai” as two unrelated cities and an encoder would create two columns for them. Fixing them means choosing one canonical form and mapping every variant to it — trimming spaces, fixing case, applying a mapping table and converting units.",
    why: "Inconsistencies fragment categories (fewer examples per category, more one-hot columns), hide duplicates, and make numeric columns unusable when units are mixed. A weight column where some rows are in pounds and others in kilograms makes every statistic, outlier check and model coefficient wrong, without raising any error.",
    how: [
      "List the unique values of every text column with `value_counts()`; sort them to spot near-identical spellings.",
      "Apply generic fixes first: `.str.strip()`, `.str.lower()`, collapse repeated spaces, remove stray punctuation.",
      "Build an explicit mapping dictionary for known synonyms (“bombay” → “mumbai”, “blr” → “bengaluru”) and apply it with `.replace()`.",
      "For numbers with units, extract the number and unit with a regex, then convert everything to one unit.",
      "Standardise booleans (“Y”, “Yes”, “1”, “true”) and date formats.",
      "Re-run `value_counts()` and keep the mapping table in code so the same fixes run on future data.",
    ],
    whenToUse: [
      "Free-text or manually entered fields (city, gender, product names).",
      "Data merged from several systems or countries with different conventions.",
      "Numeric columns stored with units or currency symbols.",
      "Before encoding categories, so each real category gets exactly one column.",
    ],
    whenToAvoid: [
      "Case or spelling actually carries meaning (product codes where “a1” and “A1” differ).",
      "The column will be handled as raw text by an NLP pipeline that does its own normalisation.",
    ],
    pros: [
      "Fewer, cleaner categories and correct numeric values.",
      "Reveals hidden duplicates.",
      "Mapping tables are transparent and easy for domain experts to review.",
    ],
    cons: [
      "Manual mapping does not scale to thousands of variants (consider fuzzy matching).",
      "New, unseen variants keep appearing in production and need monitoring.",
      "Wrong merges (two genuinely different shops with similar names) are hard to detect later.",
    ],
    example: "A hospital chain merges patient registries from Delhi and Chennai. Gender appears as M/F/Male/female/1/2, and weight is in kg in one system and lb in the other. After mapping gender to two codes and converting lb to kg (× 0.4536), the average adult weight goes from an impossible 103 kg to a plausible 68 kg, and the diabetes-risk model stops treating weight as noise.",
    code: String.raw`import pandas as pd

df = pd.DataFrame({
    "city":   ["Mumbai", "mumbai", "Bombay", " MUMBAI ", "Bengaluru", "Bangalore", "bengaluru"],
    "gender": ["M", "Male", "m", "F", "female", "Female", "F"],
    "weight": ["70kg", "68 kg", "150 lb", "72", "65kg", "80 KG", "140lb"],
})

city_map = {"bombay": "mumbai", "bangalore": "bengaluru"}
df["city_clean"] = df["city"].str.strip().str.lower().replace(city_map)
df["gender_clean"] = df["gender"].str.strip().str.upper().str[0]

# Split "150 lb" into number + unit, convert pounds to kilograms
parts = df["weight"].str.lower().str.extract(r"([\d.]+)\s*(kg|lb)?")
num = parts[0].astype(float)
df["weight_kg"] = num.where(parts[1] != "lb", num * 0.4536).round(1)

print(df[["city_clean", "gender_clean", "weight_kg"]])
print(df["city_clean"].value_counts())`,
    output: "The cleaned table shows only two cities (mumbai ×4, bengaluru ×3), gender reduced to M/F, and weights all in kg (150 lb → 68.0 kg, 140 lb → 63.5 kg). Rows without a unit (“72”) are assumed to be kg — a decision you should confirm with the data owner.",
    pitfalls: [
      "Lower-casing but forgetting to strip spaces — “mumbai ” still differs from “mumbai”.",
      "Assuming a unit when none is given without checking with the data owner.",
      "Doing the fixes once in a notebook instead of in a reusable function, so production data arrives dirty again.",
    ],
    related: ['dec-suspicious', 'duplicate-removal', 'data-type-conversion', 'text-cleaning', 'rare-category-grouping'],
    next: ['invalid-records'],
    nextText: "Once values are written consistently, you can reliably check which ones are actually impossible.",
  },

  'invalid-records': {
    summary: 'Detect values that break business or physical rules (negative ages, discharge before admission) and correct, null out or remove them.',
    simple: "An invalid record contains a value that cannot be true: an age of −2, a blood pressure of 0 in a living patient, a delivery date before the order date, a percentage of 140. Unlike outliers, which are unusual but possible, invalid values are impossible by definition. You find them by writing explicit validation rules with the domain experts, then decide whether to fix, set to missing, or drop each one.",
    why: "Impossible values are errors from data entry, sensor glitches or broken joins. Left in, they distort averages and scaling ranges, create fake “outliers”, and teach the model nonsense. Encoding the rules in code also gives you a reusable data-quality check for production inputs.",
    how: [
      "Write down validity rules per column with domain experts: ranges (0 ≤ age ≤ 120), allowed sets (state codes), formats (10-digit phone).",
      "Add cross-column rules: discharge ≥ admission, delivered ≥ shipped, total = sum of line items.",
      "Evaluate every rule as a boolean mask and count violations per rule.",
      "Inspect samples of violating rows to understand the cause (unit error? default value? test account?).",
      "Correct values when the fix is certain (e.g. a known unit error), otherwise set the cell to `NaN` so the imputer handles it later.",
      "Drop whole rows only when the record itself is unusable (logically contradictory, test data), and log what was removed.",
    ],
    whenToUse: [
      "Any manually entered or sensor-generated data.",
      "Columns with known physical or business limits (age, percentages, prices, dates).",
      "As a permanent validation step on production inputs.",
    ],
    whenToAvoid: [
      "Values that are rare but possible — those are outliers and need a different decision (see outlier handling).",
      "When you have no domain knowledge to define the rule; guessing limits can delete valid data.",
    ],
    pros: [
      "Removes clear errors that no model can make sense of.",
      "Rules are explicit, auditable and reusable for input validation in production.",
      "Setting invalid cells to NaN keeps the rest of the row.",
    ],
    cons: [
      "Requires domain knowledge and time with stakeholders.",
      "Rules can be too strict and flag legitimate edge cases.",
      "Many invalid values may point to a deeper pipeline bug that should be fixed at the source.",
    ],
    example: "An insurer's claims table has 2.4 lakh rows. Validation finds 1,150 claims with policyholder age 0 (a default value in the old form), 87 claims dated before the policy start, and 12 claims of ₹99,99,999 entered by a test script. Ages of 0 become NaN (later imputed), the 87 contradictory claims go back to the operations team, and the 12 test claims are dropped.",
    code: String.raw`import numpy as np
import pandas as pd

patients = pd.DataFrame({
    "age": [34, -2, 51, 230, 45, 29],
    "systolic_bp": [120, 135, 0, 140, 300, 118],
    "admit": pd.to_datetime(["2024-01-05", "2024-01-07", "2024-01-09", "2024-01-10", "2024-01-12", "2024-01-15"]),
    "discharge": pd.to_datetime(["2024-01-08", "2024-01-06", "2024-01-12", "2024-01-11", "2024-01-14", "2024-01-18"]),
})
rules = pd.DataFrame({
    "age_out_of_range": ~patients["age"].between(0, 120),
    "bp_impossible": ~patients["systolic_bp"].between(50, 260),
    "discharge_before_admit": patients["discharge"] < patients["admit"],
})
print("Violations per rule:\n", rules.sum())
print("Rows with any violation:", list(patients.index[rules.any(axis=1)]))

clean = patients.copy()
clean.loc[rules["age_out_of_range"], "age"] = np.nan          # impossible value -> missing
clean.loc[rules["bp_impossible"], "systolic_bp"] = np.nan
clean = clean[~rules["discharge_before_admit"]]               # contradictory record -> drop
print(clean)`,
    output: "Each rule flags one or two rows (age −2 and 230, BP 0 and 300, one discharge before admission); rows 1–4 violate at least one rule. In the cleaned table impossible ages/BPs become NaN (to be imputed later) and the contradictory record (row 1) is removed, leaving 5 rows.",
    pitfalls: [
      "Silently dropping every row with any problem — you can lose a large, non-random part of the data.",
      "Confusing outliers (possible but rare) with invalid values (impossible).",
      "Validating only the training data and not checking production inputs with the same rules.",
    ],
    related: ['dec-suspicious', 'inconsistent-values', 'dec-outlier-treatment', 'input-validation', 'data-quality-assessment'],
    next: ['data-type-conversion'],
    nextText: "With impossible values handled, make sure every column is stored with the right data type so numeric operations and encoders work.",
  },

  'data-type-conversion': {
    summary: 'Store every column with the type it really is — numbers as numbers, dates as datetimes, codes as categories.',
    simple: "Pandas often guesses types wrongly: prices like “₹1,299” become text, dates become plain strings, and PIN codes or customer IDs become numbers. The wrong type breaks things quietly — you cannot average text, you cannot extract a month from a string, and a model will treat PIN code 560034 as “bigger” than 110001. Converting types means parsing each column into the type that matches its meaning.",
    why: "Every later step depends on types: scalers and imputers need numeric columns, datetime features need real datetimes, encoders need categories. `make_column_selector` in a `ColumnTransformer` also routes columns by dtype, so a mis-typed column goes through the wrong pipeline. Converting with `errors='coerce'` also surfaces unparseable junk as NaN, which you can then count and investigate.",
    how: [
      "Inspect `df.dtypes` and `df.head()`; look for numeric-looking columns stored as `object`/`str`.",
      "Strip currency symbols, thousands separators and units, then use `pd.to_numeric(..., errors='coerce')`.",
      "Parse dates with `pd.to_datetime(..., format=..., errors='coerce')`; an explicit format is faster and avoids day/month confusion.",
      "Map yes/no-style text to booleans.",
      "Convert identifiers and codes (PIN code, store id) to strings or `category` — they are labels, not quantities.",
      "Count new NaNs created by coercion and inspect the original values that failed.",
    ],
    whenToUse: [
      "Right after loading CSV/Excel files, where everything may arrive as text.",
      "Before any numeric preprocessing, datetime extraction or encoding.",
      "When memory matters: `category` and smaller numeric dtypes shrink big DataFrames.",
    ],
    whenToAvoid: [
      "Do not convert identifier-like codes to numbers just because they contain digits.",
      "Do not coerce blindly without counting failures — you may silently turn half a column into NaN.",
    ],
    pros: [
      "Enables correct arithmetic, date logic and encoding.",
      "Coercion reveals dirty values in a countable way.",
      "Correct dtypes let `ColumnTransformer` select columns automatically.",
    ],
    cons: [
      "Date parsing is ambiguous (03/04 = 3 April or 4 March?) unless the format is known.",
      "Coercion can hide problems if you do not check the NaN count afterwards.",
      "Nullable integer types (`Int64`) behave slightly differently from NumPy ints.",
    ],
    example: "A D2C brand exports 80,000 orders from Shopify to CSV. `price` arrives as “₹1,299”, `order_date` as text, `is_prime` as Yes/No and `pincode` as an integer. After conversion, the team discovers 412 prices that read “N/A” (free samples) and 37 dates like “2024-13-01” — both invisible until coercion turned them into NaN.",
    code: String.raw`import pandas as pd

raw = pd.DataFrame({
    "price": ["₹1,299", "₹849", "₹2,050", "N/A"],
    "qty": ["3", "1", "two", "5"],
    "order_date": ["2024-03-01", "2024-03-05", "2024-13-01", "2024-03-09"],
    "is_prime": ["Yes", "No", "yes", "NO"],
    "pincode": ["400001", "560034", "110001", "600028"],
})
print(raw.dtypes, "\n")

df = raw.copy()
df["price"] = pd.to_numeric(df["price"].str.replace(r"[₹,]", "", regex=True), errors="coerce")
df["qty"] = pd.to_numeric(df["qty"], errors="coerce").astype("Int64")
df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
df["is_prime"] = df["is_prime"].str.lower().map({"yes": True, "no": False})
df["pincode"] = df["pincode"].astype("category")   # a label, NOT a quantity

print(df.dtypes, "\n")
print(df)
print("\nValues that failed to convert:\n", df.isna().sum())`,
    output: "First all columns show a text dtype. After conversion: price is float64, qty Int64, order_date datetime64, is_prime bool, pincode category. The failure count shows one NaN each in price (“N/A”), qty (“two”) and order_date (month 13) — dirty values you should now investigate.",
    pitfalls: [
      "Treating ZIP/PIN codes, phone numbers or IDs as numeric features.",
      "Letting `to_datetime` guess the format on mixed day-first/month-first data.",
      "Not checking how many values `errors='coerce'` turned into NaN.",
    ],
    related: ['data-types-overview', 'date-parsing', 'inconsistent-values', 'column-transformer', 'numerical-features'],
    next: ['drop-missing'],
    nextText: "Type conversion often reveals new missing values; next decide which rows or columns are too empty to keep.",
  },

  'drop-missing': {
    summary: 'Remove rows or columns with missing values only when the loss is small, the data is hopeless, or the target is missing.',
    simple: "The simplest answer to missing data is to delete it: drop rows that contain blanks, or drop a column that is mostly empty. It is the right call in a few clear situations — rows without a target label cannot be used for supervised learning, and a column that is 95% empty carries little information. In most other cases dropping throws away good data and can bias the sample, so imputation is usually better.",
    why: "Most scikit-learn models refuse NaN values, so something must be done. Dropping is quick and introduces no invented values, but each deleted row also deletes all its other, perfectly good values. If the rows that are missing differ systematically from the rest (e.g. low-income customers skip the income question), the remaining data no longer represents the population.",
    how: [
      "Drop rows whose **target** is missing — they cannot be used to train or evaluate a supervised model.",
      "Split into train and test, then compute the missing fraction per column on the **training** set.",
      "Consider dropping columns above a high threshold (often 60–80% missing) unless the missingness itself is predictive (then keep a missing indicator).",
      "Drop rows with missing features only if they are a small fraction (rule of thumb under ~5%) and look random (MCAR).",
      "Apply exactly the same column drops to the test set and to production data.",
      "Compare the distribution of key variables before and after dropping to check you have not biased the sample.",
    ],
    whenToUse: [
      "The target variable is missing.",
      "A column is almost entirely empty and the missingness is not informative.",
      "Very few rows are affected and missingness appears completely random.",
      "Quick baselines, where you will later replace dropping with imputation.",
    ],
    whenToAvoid: [
      "Missingness depends on something (MAR/MNAR) — dropping biases the data.",
      "Many columns each have a few missing values: row-wise dropping compounds and can delete most of the data.",
      "Production data will also have missing values — the model must handle them, so learn to impute.",
      "Small datasets where every row matters.",
    ],
    pros: [
      "Simple, fast and introduces no made-up values.",
      "Removes useless near-empty columns, reducing noise and dimensionality.",
      "Unbiased if data is truly missing completely at random.",
    ],
    cons: [
      "Loses information, sometimes a lot.",
      "Biases the sample when missingness is not random.",
      "Does not help at prediction time: new rows with NaN still need handling.",
    ],
    example: "A bank's loan dataset has 50,000 applications. 210 have no repayment outcome yet (dropped — no label), `fax_number` is 92% empty (dropped), and `co_applicant_income` is 35% missing. Dropping all rows with any NaN would leave only 29,000 applications, mostly salaried applicants, so instead the team keeps them and imputes `co_applicant_income` with 0 plus a missing indicator.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "income": rng.normal(50000, 15000, n).round(),
    "age": rng.integers(21, 65, n).astype(float),
    "fax_number": np.where(rng.random(n) < 0.92, np.nan, 1.0),
    "target": rng.integers(0, 2, n).astype(float),
})
df.loc[rng.random(n) < 0.03, "income"] = np.nan
df.loc[rng.random(n) < 0.02, "target"] = np.nan

df = df.dropna(subset=["target"])                 # 1) no label -> unusable
train, test = train_test_split(df, test_size=0.2, random_state=42)

miss = train.isna().mean().sort_values(ascending=False)
print("Missing fraction (train):\n", miss.round(3))
too_empty = miss[miss > 0.6].index                 # 2) decided on TRAIN only
train, test = train.drop(columns=too_empty), test.drop(columns=too_empty)
print("Dropped columns:", list(too_empty))

rows_before = len(train)
train_rows_dropped = train.dropna()                # 3) row-drop only if loss is small
print(f"Row-wise drop would remove {rows_before - len(train_rows_dropped)} of {rows_before} rows")`,
    output: "Shows about 91% missing in fax_number, about 2.7% in income and 0 in age/target (target NaNs were already dropped). fax_number is dropped from both train and test; row-wise dropping would remove 21 of 783 training rows (about 3%) — small enough to be acceptable for a baseline, though imputation keeps them.",
    pitfalls: [
      "Using `df.dropna()` on the full table and losing most rows because many columns each have a few gaps.",
      "Deciding which columns to drop using test data statistics.",
      "Dropping a mostly-empty column whose missingness is actually predictive (e.g. “no previous loan” encoded as blank).",
    ],
    related: ['dec-missing', 'missing-value-identification', 'missing-mechanisms', 'dec-impute-method', 'missing-indicator'],
    next: ['data-leakage', 'dec-impute-method'],
    nextText: "Before imputing anything, learn the leakage rules that govern every learned preprocessing step; then choose an imputation method for what remains.",
  },

  'data-leakage': {
    summary: 'Prevent information that would not be available at prediction time — especially from the target or the test set — from reaching training.',
    simple: "Data leakage means the model gets a hint during training that it will not have in real life. Two common kinds: **target leakage**, where a feature is a consequence of the answer (e.g. “refund_issued” when predicting returns), and **preprocessing leakage**, where statistics such as a mean, a scaler range or a selected feature list were computed using the test data. Leakage makes validation scores look excellent and then the model fails in production. The cure is to ask, for every feature and every step, “would I know this at the moment of prediction, using only training data?”",
    why: "A leaked model is worse than a weak one, because nobody knows it is broken until money is lost. Leakage is easy to introduce: one `scaler.fit(X)` before splitting, one feature computed after the event, or one feature selection on the full data is enough. Even with pure noise, selecting features on all rows before cross-validation can produce a high accuracy that is entirely fake.",
    how: [
      "For every feature, write down when its value becomes known; drop anything recorded after the prediction moment (target leakage).",
      "Be suspicious of features that alone give near-perfect scores — investigate before celebrating.",
      "Split the data (train / validation / test) before computing any statistic.",
      "Put every learned step — imputer, scaler, encoder, feature selector, resampler — inside a `Pipeline` so it is re-fitted on each training fold.",
      "For time-ordered data, split by time and build lag/rolling features only from the past.",
      "For repeated entities (customers, patients), split by group so the same entity is never in both train and test.",
    ],
    whenToUse: [
      "Always — leakage checks belong in every project.",
      "Especially when using feature selection, target encoding, oversampling, or time-based features.",
      "When validation scores look too good to be true.",
    ],
    whenToAvoid: [
      "There is no case where leakage is acceptable; the only trade-off is how much effort to spend on auditing features.",
    ],
    pros: [
      "Gives honest validation scores that match production performance.",
      "Prevents costly failed deployments.",
      "Pipelines that prevent leakage are also easier to deploy.",
    ],
    cons: [
      "Honest scores are often lower, which can be disappointing to stakeholders.",
      "Target leakage requires domain knowledge to spot; no tool detects it automatically.",
      "Time-aware and group-aware validation is more work to set up.",
    ],
    example: "A hospital builds a model to predict sepsis at admission. It reaches 0.97 AUC — because one feature was “antibiotics_prescribed”, which doctors only do after suspecting sepsis. Removing it and every other post-admission field drops AUC to 0.81, which turns out to match real-world performance when the model is piloted in two wards.",
    code: String.raw`import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 5000))   # 5,000 pure-noise features
y = rng.integers(0, 2, 100)        # random labels: the true accuracy is 50%

# WRONG: choose the 20 "best" features using ALL rows, then cross-validate
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=5).mean()

# RIGHT: feature selection is re-done inside every training fold
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
honest = cross_val_score(pipe, X, y, cv=5).mean()

print(f"Leaky CV accuracy : {leaky:.2f}")
print(f"Honest CV accuracy: {honest:.2f}")`,
    output: "The leaky version reports an impressive accuracy (about 0.89) on data that is pure noise, because the feature selector already “saw” the validation labels. The pipeline version scores about 0.52 — the truth. Same data, same model; only the order of operations changed.",
    pitfalls: [
      "Fitting a scaler, imputer or encoder on the full dataset before `train_test_split` or cross-validation.",
      "Oversampling (e.g. SMOTE) before splitting, so synthetic copies of test rows appear in training.",
      "Features created after the outcome (refund issued, account closed date, final diagnosis).",
      "Target encoding computed on the whole dataset without out-of-fold estimates.",
    ],
    related: ['train-test-contamination', 'fit-on-train-only', 'sklearn-pipeline', 'time-based-split', 'group-split', 'target-encoding'],
    next: ['train-test-contamination', 'sklearn-pipeline'],
    nextText: "Train-test contamination is the most common form of leakage in practice; the sklearn Pipeline is the main tool that prevents it.",
  },

  'train-test-contamination': {
    summary: 'When test rows, or statistics computed from them, influence training — making the test score an over-optimistic lie.',
    simple: "The test set is supposed to be a sealed envelope that simulates the future. Contamination happens whenever something from that envelope leaks into training: the same rows (or the same customer) appear on both sides, or a preprocessing step learned its mean, range or vocabulary from data that included the test rows. The model then gets partially graded on material it has already seen.",
    why: "A contaminated test set no longer estimates how the model will do on genuinely new data, so model selection and go/no-go decisions are made on false numbers. The effect can be small (a scaler fitted on all data) or huge (the same customers in train and test, letting the model memorise them).",
    how: [
      "Remove exact duplicates before splitting.",
      "If rows belong to entities (customer, patient, device), split by entity with `GroupShuffleSplit` / `GroupKFold`.",
      "If data is time-ordered, train on the past and test on the future.",
      "Split first, then call `fit` (or `fit_transform`) only on training data and `transform` on the test data — or let a `Pipeline` do it.",
      "Never look at the test set while making preprocessing decisions (thresholds, which columns to drop, outlier fences).",
      "Use the test set once, at the very end.",
    ],
    whenToUse: [
      "Every evaluation — this is a check, not an optional technique.",
      "Datasets with repeated measurements per entity (monthly customer snapshots, multiple visits per patient).",
      "Projects with heavy preprocessing (imputation, scaling, encoding, selection).",
    ],
    whenToAvoid: [
      "Not applicable — contamination should always be avoided. The only exception is purely unsupervised exploration where no evaluation is reported.",
    ],
    pros: [
      "Trustworthy test metrics.",
      "Correct comparisons between models and preprocessing choices.",
      "Forces a clean, reproducible workflow.",
    ],
    cons: [
      "Group- and time-based splits produce lower (but real) scores.",
      "Requires knowing the entity and time structure of the data.",
      "Very small test sets after grouping can make metrics noisy.",
    ],
    example: "A telecom churn dataset has 12 monthly snapshots for each of 40,000 subscribers. A random row-level split puts 11 of a subscriber's months in train and 1 in test; the model memorises each subscriber's profile and reports 0.95 AUC. Splitting by `subscriber_id` gives 0.82, which matches the next quarter's live results.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

rng = np.random.default_rng(42)
# 300 customers, each appearing in 1-5 monthly snapshot rows
cust = np.repeat(np.arange(300), rng.integers(1, 6, 300))
df = pd.DataFrame({"customer_id": cust})
df["avg_spend"] = rng.normal(2000, 500, 300)[cust].round()
df["churned"] = rng.integers(0, 2, 300)[cust]
print("Rows:", len(df), "| customers:", df.customer_id.nunique())

tr, te = train_test_split(df, test_size=0.2, random_state=42)
shared = set(tr.customer_id) & set(te.customer_id)
print(f"Random split: {len(shared)} of {te.customer_id.nunique()} test customers also appear in train")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(df, groups=df.customer_id))
shared = set(df.customer_id.iloc[tr_idx]) & set(df.customer_id.iloc[te_idx])
print(f"Group split : {len(shared)} test customers also appear in train")`,
    output: "With a random row split, almost all test customers (about 126 of 141) also appear in training — the model would be graded on people it has already memorised. The group split reports 0 shared customers, so the test score reflects genuinely new customers.",
    pitfalls: [
      "Calling `StandardScaler().fit_transform(X)` before splitting.",
      "Random splitting of data with several rows per customer, patient or device.",
      "Tuning preprocessing thresholds (e.g. outlier fences) by looking at test-set results.",
    ],
    related: ['data-leakage', 'fit-on-train-only', 'group-split', 'group-kfold', 'duplicate-removal', 'time-based-split'],
    next: ['sklearn-pipeline', 'fit-on-train-only'],
    nextText: "A Pipeline makes “fit on train only” automatic, including inside cross-validation.",
  },

  'sklearn-pipeline': {
    summary: 'Chain preprocessing steps and a model into one estimator so everything is fitted on training data only and applied identically at prediction time.',
    simple: "A scikit-learn `Pipeline` is an ordered list of steps — for example “fill missing values → scale → logistic regression” — that behaves like a single model. When you call `pipe.fit(X_train, y_train)`, each step learns its parameters (the median, the mean and standard deviation, the coefficients) from the training data and passes transformed data to the next step. When you call `pipe.predict(X_new)`, the same learned transformations are applied, in the same order, before the model predicts. You never call `fit` on test data by accident, and you ship one object instead of five.",
    why: "Without a pipeline you must remember to fit each preprocessing step on the training data, transform the test data with the same fitted objects, and redo all of it correctly inside every cross-validation fold — which almost nobody does by hand, so leakage creeps in. Pipelines also make hyperparameter tuning cover preprocessing choices (e.g. which imputer strategy) and make deployment safe, because the exact preprocessing travels with the model in one saved file.",
    how: [
      "List steps as `(name, estimator)` tuples: every step except the last must be a transformer (has `fit` and `transform`); the last can be any estimator.",
      "`pipe.fit(X, y)` calls `fit_transform` on each transformer in order, then `fit` on the final model.",
      "`pipe.predict(X)` / `predict_proba` / `score` call only `transform` on each transformer (using stored parameters), then the model's method.",
      "Pass the whole pipeline to `cross_val_score` or `GridSearchCV`; each fold re-fits every step on that fold's training part only.",
      "Tune any step's parameter with the `stepname__parameter` syntax, e.g. `'impute__strategy'` or `'model__C'`.",
      "Inspect fitted steps via `pipe.named_steps['impute'].statistics_`; save the fitted pipeline with `joblib.dump` for deployment.",
      "Use `make_pipeline(...)` for automatic step names, and `ColumnTransformer` as a step when different columns need different preprocessing.",
    ],
    whenToUse: [
      "Any project with at least one learned preprocessing step (imputer, scaler, encoder, selector).",
      "Cross-validation and hyperparameter search — this is where manual preprocessing leaks most.",
      "Deployment: one artifact contains preprocessing plus model.",
      "Comparing preprocessing variants fairly (swap a step and re-run).",
    ],
    whenToAvoid: [
      "Steps that change the number of rows (dropping outliers, deduplication, SMOTE) do not fit a standard sklearn `Pipeline`; do them before splitting (facts) or use `imblearn.pipeline.Pipeline` for resamplers.",
      "One-off exploratory plots, where a quick `df.describe()` is enough.",
      "Feature engineering that needs joins across tables — do it upstream, then pipe the resulting table.",
    ],
    pros: [
      "Prevents train-test contamination by construction, including inside CV.",
      "Single object to tune, save, version and serve.",
      "Readable, reproducible code; preprocessing choices become tunable hyperparameters.",
      "Works with every sklearn tool (`GridSearchCV`, `cross_validate`, `permutation_importance`).",
    ],
    cons: [
      "Custom transformations need a `FunctionTransformer` or a small custom class.",
      "Debugging intermediate outputs takes an extra step (slice the pipeline: `pipe[:-1].transform(X)`).",
      "Cannot drop or add rows inside a standard pipeline.",
    ],
    math: {
      formulas: [
        { label: 'Fit (training data only)', tex: String.raw`\theta_k=\operatorname{fit}_k\!\left(T_{k-1}(\cdots T_1(X_{\text{train}}))\right),\quad k=1,\dots,K` },
        { label: 'Predict (new data)', tex: String.raw`\hat y=f_{\text{model}}\!\left(T_K(\cdots T_2(T_1(X_{\text{new}};\theta_1);\theta_2)\cdots;\theta_K)\right)` },
      ],
      symbols: [
        ['T_k', 'the k-th transformer (imputer, scaler, encoder, ...)'],
        [String.raw`\theta_k`, 'parameters it learned during fit (medians, means, categories)'],
        [String.raw`f_{\text{model}}`, 'the final estimator'],
      ],
      notes: 'The key point: every θ is computed from training data only and then re-used, unchanged, on validation, test and production data.',
    },
    example: "A healthcare start-up predicts 30-day readmission from 30 lab values with about 5% missing. The first notebook imputed and scaled the full dataset, then ran 5-fold CV (AUC 0.79). Rebuilding it as `Pipeline([impute, scale, LogisticRegression])` gives an honest 0.77, lets `GridSearchCV` choose between mean and median imputation, and the saved pipeline is deployed as a single `model.joblib` file that the hospital API loads.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
rng = np.random.default_rng(42)
X = X.copy()
X[rng.random(X.shape) < 0.05] = np.nan            # knock out 5% of values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])
grid = {"impute__strategy": ["mean", "median"], "model__C": [0.01, 0.1, 1, 10]}
search = GridSearchCV(pipe, grid, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)                       # every fold re-fits impute + scale

print("Best params:", search.best_params_)
print(f"CV ROC-AUC  : {search.best_score_:.3f}")
print(f"Test ROC-AUC: {search.score(X_test, y_test):.3f}")
best = search.best_estimator_
print("Fill value for feature 0 (learned on train):", round(best.named_steps["impute"].statistics_[0], 2))
print("Prediction for first test row:", best.predict(X_test[:1]))`,
    output: "Prints the best imputation strategy and C, a cross-validated ROC-AUC around 0.99 and a similar test ROC-AUC, the fill value learned for feature 0 from the training data only, and a 0/1 prediction for a test row whose NaNs were filled automatically by the pipeline.",
    pitfalls: [
      "Fitting a scaler outside the pipeline “just once” and then passing scaled data into `cross_val_score` — leakage is back.",
      "Calling `fit_transform` on the test set instead of `transform` (or calling `pipe.fit` on test data).",
      "Wrong parameter names in grids: it is `stepname__param` with a double underscore.",
      "Putting row-removing steps (outlier trimming, SMOTE) in a sklearn `Pipeline` — use imbalanced-learn's pipeline for resamplers.",
    ],
    related: ['column-transformer', 'data-leakage', 'fit-on-train-only', 'cross-validation', 'hyperparameter-tuning', 'model-serialization'],
    next: ['column-transformer'],
    nextText: "Real tables mix numeric and categorical columns that need different steps; `ColumnTransformer` lets one pipeline handle them all.",
  },

  'column-transformer': {
    summary: 'Apply a different preprocessing pipeline to each group of columns (numeric, categorical, ordinal…) and join the results into one feature matrix.',
    simple: "Real tables are mixed: income and age need imputing and scaling, city needs one-hot encoding, education level needs ordinal encoding. A `ColumnTransformer` is a router: you give it a list of `(name, transformer, columns)` triples, it sends each set of columns to its own transformer (often a small `Pipeline`), and then glues all the outputs side by side into one matrix. Put it as the first step of a `Pipeline` with the model, and the entire mixed-type preprocessing is fitted on training data only and replayed exactly on new data.",
    why: "Without it you would split the DataFrame by hand, preprocess each part separately, and concatenate them — then repeat that exactly for test data, every CV fold and production. That is fragile and leak-prone: column order can change, unseen categories crash the encoder, and statistics get fitted on the wrong rows. `ColumnTransformer` does the bookkeeping, keeps column order stable, and exposes `get_feature_names_out()` so you know what each output column means.",
    how: [
      "Group columns by the treatment they need: skewed numeric, ordinary numeric, nominal categorical, ordinal categorical, passthrough.",
      "Build one small `Pipeline` per group, e.g. numeric = `SimpleImputer(median)` → `StandardScaler`; nominal = `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown='ignore')`.",
      "Create `ColumnTransformer([(name, pipeline, columns), ...], remainder='drop')`; columns may be names, or a `make_column_selector(dtype_include=...)` selector.",
      "Decide what happens to unlisted columns with `remainder` (`'drop'` by default, or `'passthrough'`).",
      "Wrap it with the model: `Pipeline([('prep', ct), ('model', clf)])` and evaluate with cross-validation.",
      "After fitting, call `get_feature_names_out()` to see the output columns (useful for coefficients and feature importance).",
      "At prediction time pass a raw DataFrame with the same column names — the fitted transformer handles imputation, encoding, scaling and even unseen categories.",
    ],
    whenToUse: [
      "Any dataset with more than one column type — i.e. almost every business table.",
      "When some numeric columns need special treatment (e.g. log for income, nothing for already-binary flags).",
      "When you want the full preprocessing to be tuned and cross-validated together with the model.",
      "Deployment from a raw DataFrame or JSON payload with named fields.",
    ],
    whenToAvoid: [
      "All columns are numeric and need the same treatment — a plain `Pipeline` is enough.",
      "Gradient-boosting libraries with native categorical and missing-value handling (LightGBM, CatBoost, HistGradientBoosting) may need little or no ColumnTransformer work.",
      "Row-dependent operations (joins, group-by aggregates across rows) — do these before the ColumnTransformer.",
    ],
    pros: [
      "One leak-free object for mixed-type preprocessing.",
      "Clear, declarative mapping of columns to treatments.",
      "Handles unseen categories and missing values at prediction time when configured.",
      "Feature names out make models interpretable.",
    ],
    cons: [
      "Column names must match exactly between training and prediction data.",
      "Nested pipelines make parameter names long (`prep__num__impute__strategy`).",
      "Output order follows the transformer list, not the original column order — always check `get_feature_names_out()`.",
    ],
    example: "A Jaipur-based NBFC predicts personal-loan default from 1,000 applications with monthly income (₹, right-skewed, 8% missing), age, loan amount, city, employment type (5% missing) and education level. Income gets log + median imputation + missing flag + scaling, other numbers get median + scaling, city and employment get mode imputation + one-hot (ignoring cities never seen in training, such as a new Lucknow branch), and education is ordinally encoded school < graduate < postgraduate. One `Pipeline` wraps it all with logistic regression and is cross-validated and deployed as a unit.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "monthly_income": rng.lognormal(10.8, 0.5, n).round(-2),          # ₹, right-skewed
    "age": rng.integers(21, 60, n).astype(float),
    "loan_amount": rng.normal(300000, 80000, n).clip(50000).round(-3),
    "city": rng.choice(["Mumbai", "Pune", "Delhi", "Jaipur"], n),
    "employment": rng.choice(["salaried", "self-employed", "gig"], n, p=[0.6, 0.3, 0.1]),
    "education": rng.choice(["school", "graduate", "postgraduate"], n),
})
logit = -1 + 2 * df.loan_amount / (12 * df.monthly_income) - 0.03 * (df.age - 40) + 0.8 * (df.employment == "gig")
df["default"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
df.loc[rng.random(n) < 0.08, "monthly_income"] = np.nan
df.loc[rng.random(n) < 0.05, "employment"] = np.nan

X, y = df.drop(columns="default"), df["default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

preprocess = ColumnTransformer([
    ("skewed", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                         ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler())]), ["monthly_income"]),
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), ["age", "loan_amount"]),
    ("nom", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["city", "employment"]),
    ("ord", OrdinalEncoder(categories=[["school", "graduate", "postgraduate"]]), ["education"]),
], remainder="drop")
model = Pipeline([("prep", preprocess), ("clf", LogisticRegression(max_iter=1000))])

scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
print(f"CV ROC-AUC: {scores.mean():.3f} +/- {scores.std():.3f}")
model.fit(X_train, y_train)
print(f"Test ROC-AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")
print("Output features:", list(model.named_steps["prep"].get_feature_names_out()))

new = pd.DataFrame([{"monthly_income": np.nan, "age": 35, "loan_amount": 400000,
                     "city": "Lucknow", "employment": "gig", "education": "graduate"}])
print("Default probability, new applicant:", model.predict_proba(new)[0, 1].round(3))`,
    output: "Prints a cross-validated ROC-AUC (roughly 0.6–0.7 on this noisy synthetic data) and a similar test AUC, then the 12 output features: skewed__monthly_income, skewed__missingindicator_monthly_income, num__age, num__loan_amount, seven one-hot columns (4 cities + 3 employment types), and ord__education. Finally it scores a brand-new applicant whose income is missing and whose city (Lucknow) never appeared in training — the pipeline imputes, flags and ignores the unknown city instead of crashing.",
    pitfalls: [
      "Forgetting `handle_unknown='ignore'` on `OneHotEncoder`, so production crashes on a new city.",
      "Passing a NumPy array at prediction time when columns were specified by name — keep using DataFrames with identical column names.",
      "Listing a column in two transformers (it gets used twice) or in none (silently dropped by `remainder='drop'`).",
      "Fitting the ColumnTransformer separately and then passing transformed data into cross-validation — wrap it in the Pipeline instead.",
    ],
    related: ['sklearn-pipeline', 'one-hot-encoding', 'ordinal-encoding', 'standard-scaler', 'median-imputation', 'missing-indicator', 'log-transform'],
    next: ['dec-preprocess-type'],
    nextText: "Now decide, column type by column type, which transformers belong inside each branch of the ColumnTransformer.",
  },

  'dec-preprocess-type': {
    summary: 'Route each column to the right preprocessing branch: numerical, categorical, datetime, text — or several at once via ColumnTransformer.',
    simple: "Different kinds of columns need completely different treatments: numbers need imputing, outlier handling and maybe scaling; categories need encoding into numbers; dates need to be broken into useful parts; text needs to be turned into vectors. This decision asks “what kind of column is this?” and sends you to the right toolbox. Most real datasets have several types, in which case you follow several branches and join them with a `ColumnTransformer`.",
    why: "Applying the wrong treatment silently ruins a feature: scaling a PIN code, one-hot encoding a continuous price, or feeding raw date strings to a model. Identifying the type correctly — by meaning, not just by pandas dtype — is the first step to choosing correct preprocessing.",
    how: [
      "Is the column a measured quantity where differences and averages make sense (income, age, temperature)? → Numerical.",
      "Is it a label from a fixed set (city, product category, plan type), even if stored as digits like a PIN code? → Categorical.",
      "Is it a date or timestamp (order date, last login)? → Datetime — extract components, durations, cyclic features.",
      "Is it free-form language (reviews, complaint notes)? → Text — clean and vectorise.",
      "Does the table contain several of these (almost always)? → Mixed types: build one branch per type and combine them in a `ColumnTransformer`.",
      "Check with `make_column_selector(dtype_include=...)` that the dtypes match your intended routing, after fixing dtypes in general cleaning.",
    ],
    example: "A food-delivery dataset has `order_value` (₹, numerical), `restaurant_cuisine` (categorical, 40 values), `order_time` (datetime) and `customer_review` (text). The team follows all four branches: median-impute and scale order value; one-hot encode cuisine; extract hour and weekday from order time; TF-IDF the review — and joins them in one ColumnTransformer feeding a logistic regression that predicts late deliveries.",
    code: String.raw`import pandas as pd
from sklearn.compose import make_column_selector

df = pd.DataFrame({
    "order_value": [450.0, 1200.0, 300.0],
    "items": [2, 5, 1],
    "cuisine": pd.Categorical(["north-indian", "chinese", "south-indian"]),
    "order_time": pd.to_datetime(["2024-05-01 13:05", "2024-05-01 20:40", "2024-05-02 09:15"]),
    "review": ["late and cold", "great biryani", "ok"],
})
print("Numerical  :", make_column_selector(dtype_include="number")(df))
print("Categorical:", make_column_selector(dtype_include="category")(df))
print("Datetime   :", make_column_selector(dtype_include="datetime")(df))
print("Text/other :", make_column_selector(dtype_include=[object, "string"])(df))`,
    output: "Lists order_value and items as numerical, cuisine as categorical, order_time as datetime and review as text — the four branches this decision routes to. If a column lands in the wrong list, fix its dtype first.",
    pitfalls: [
      "Trusting pandas dtypes blindly — numeric-looking IDs and codes are categorical.",
      "Treating low-cardinality integers (number of children 0–4) as categorical when their order and spacing are meaningful.",
      "Processing each type separately outside a ColumnTransformer and then concatenating by hand.",
    ],
    related: ['column-transformer', 'dec-feature-types', 'data-type-conversion', 'numerical-features', 'categorical-features', 'datetime-features', 'text-features'],
    next: ['s3-num', 's3-cat', 'column-transformer'],
  },

  's3-num': {
    summary: 'Preprocessing for numeric columns: fill missing values, handle outliers, scale, and reshape skewed distributions.',
    simple: "Numeric columns usually need up to four treatments, in this order: **impute** missing values, decide what to do with **outliers**, **transform** strongly skewed distributions (log, Box-Cox, Yeo-Johnson), and **scale** features to comparable ranges if your model is distance-, gradient- or penalty-based. Not every column needs every step — tree-based models, for example, need neither scaling nor most transforms. Every learned step (median, fences, λ, mean/σ) goes inside a Pipeline.",
    related: ['numerical-features', 'distribution-analysis', 'column-transformer', 'dec-outliers', 'dec-missing'],
    next: ['s3-num-missing', 's3-num-outliers', 's3-num-scaling'],
  },
};
