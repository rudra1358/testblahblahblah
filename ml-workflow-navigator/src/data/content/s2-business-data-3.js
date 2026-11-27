// Stage 2 — feature types.
export default {
  'dec-feature-types': {
    summary: "Identify what kinds of features you have — numerical, categorical, datetime, text, location, images/audio, or a mix — because each needs different preprocessing.",
    simple: "Before cleaning and encoding, classify each column by what it really represents. Numbers that measure quantities (income, distance) are numerical. Labels from a fixed set (city, plan type) are categorical. Timestamps are datetime. Free text such as reviews is text. Latitude/longitude or pin codes are location. Photos and recordings are images/audio. Most real datasets mix several of these, and scikit-learn's ColumnTransformer lets you process each group differently in one pipeline.",
    why: "Each feature type needs its own treatment: scaling for numbers, encoding for categories, component extraction for dates, vectorisation for text, distance computations for locations, and pretrained networks for images. Applying the wrong treatment — e.g. scaling a pin code or one-hot encoding free text — produces meaningless features and weak models.",
    how: [
      "Does the column measure a quantity where differences and averages make sense (amount, age, count)? → Numerical.",
      "Does it take one of a limited set of labels, even if stored as numbers (city, plan, pin code, yes/no)? → Categorical (check nominal vs ordinal vs boolean).",
      "Is it a date or timestamp? → Datetime.",
      "Is it free-form human language? → Text.",
      "Does it describe a place (lat/long, address, pin code, region)? → Location / geographical.",
      "Is it pixels or sound? → Images / audio.",
      "Several of the above in one table (the usual case)? → Build a ColumnTransformer that routes each group to its own pipeline.",
    ],
    example: "A food-delivery dataset has `order_value` and `items_count` (numerical), `cuisine` and `payment_mode` (categorical), `is_first_order` (boolean), `order_time` (datetime), `customer_note` (text), `restaurant_lat/lon` and `customer_pincode` (location), and dish photos (images). The team treats it as mixed: a ColumnTransformer for the tabular parts, TF-IDF for notes, and leaves photos out of the first version.",
    pitfalls: [
      "Trusting pandas dtypes instead of thinking about meaning (pin codes as numbers).",
      "Treating ordered categories as unordered, or vice versa.",
      "Processing all columns with one transformer instead of a type-aware ColumnTransformer.",
    ],
    related: ['data-types-overview', 'column-transformer', 'dec-preprocess-type', 'numerical-features', 'categorical-features'],
    next: ['numerical-features', 's2-cat-kinds', 'column-transformer'],
  },

  'numerical-features': {
    summary: "Columns that measure quantities — continuous (income, temperature) or discrete counts (number of orders) — where arithmetic is meaningful.",
    simple: "Numerical features are numbers where differences and averages make sense: monthly income in ₹, distance in km, number of logins last week. They can be continuous (any value in a range, like weight) or discrete (whole-number counts, like children or orders). They are the most natural input for ML models, but often need checking for skew, outliers, missing values and very different scales across columns.",
    why: "Many algorithms — linear models, SVMs, k-NN, neural networks — are sensitive to the scale and distribution of numeric inputs. A salary column in lakhs next to an age column in years can dominate distance calculations; a heavily skewed variable can make linear models fit poorly. Understanding each numeric feature's distribution guides imputation, outlier treatment, scaling and transformation in Stage 3.",
    how: [
      "Confirm the column truly measures a quantity (not a code or ID).",
      "Note the unit and whether it is continuous or a discrete count.",
      "Compute `describe()`: mean, median, std, min/max, percentiles; and the missing-value rate.",
      "Check skewness and look at a histogram or box plot for outliers.",
      "Compare scales across numeric columns to see if scaling will be needed.",
      "Note domain limits (e.g. age ≥ 0) for validity checks.",
    ],
    whenToUse: [
      "Any measured quantity: money, counts, durations, physical measurements, rates and ratios.",
      "Engineered aggregates such as average spend or days since last purchase.",
    ],
    whenToAvoid: [
      "Numeric codes without numeric meaning — pin codes, product IDs, store numbers — treat as categorical.",
      "Small integer ratings where steps are not equal in meaning may be better as ordinal categories.",
    ],
    pros: [
      "Directly usable by almost all algorithms.",
      "Carry rich information (magnitude and order).",
      "Easy to summarise and visualise.",
    ],
    cons: [
      "Sensitive to outliers and skew in many models.",
      "Different scales hurt distance-based and gradient-based models.",
      "Units and errors (paise vs rupees) can silently corrupt them.",
    ],
    math: {
      formulas: [
        { label: 'Mean', tex: String.raw`\bar x = \frac{1}{n}\sum_{i=1}^{n} x_i` },
        { label: 'Standard deviation', tex: String.raw`s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)^2}` },
      ],
      symbols: [['x_i', 'value of the feature in row i'], ['n', 'number of non-missing values'], [String.raw`\bar x`, 'sample mean'], ['s', 'sample standard deviation (spread around the mean)']],
      notes: "When the mean is far above the median, the feature is right-skewed and the mean is pulled by large values.",
    },
    example: "In a personal-loan dataset, `monthly_income` (₹8,000 to ₹12,00,000, median ₹42,000, strong right skew), `age` (21–65, roughly symmetric) and `existing_emis` (count 0–7) are numerical. Income's scale is about 1,000 times age's, so k-NN or logistic regression will need scaling, and a log transform will make income far less skewed.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "monthly_income": rng.lognormal(10.7, 0.6, 2000).round(-2),
    "age": rng.normal(38, 9, 2000).clip(21, 65).round(),
    "existing_emis": rng.poisson(1.2, 2000),
})
summary = df.describe().T[["mean", "50%", "std", "min", "max"]]
summary["skew"] = df.skew()
print(summary.round(1))
print("\nRatio of std devs (income / age):", round(df["monthly_income"].std() / df["age"].std()))`,
    output: "Prints mean, median, std, min, max and skewness for each numeric column. Income's mean is above its median with positive skew, age is near-symmetric, and EMIs are a discrete count. The ratio of standard deviations (in the thousands) shows why scaling matters for distance-based models.",
    pitfalls: [
      "Treating numeric codes as quantities.",
      "Ignoring units and mixing rupees and thousands of rupees.",
      "Scaling or imputing using statistics from the full dataset instead of the training set.",
    ],
    related: ['s3-num', 'dec-need-scaling', 'distribution-analysis', 'dec-outliers', 'log-transform', 'histograms'],
    next: ['s3-num', 'univariate-analysis'],
    nextText: "Explore their distributions in EDA, then apply numeric preprocessing in Stage 3.",
  },

  's2-cat-kinds': {
    summary: "Categorical features hold labels from a limited set; they can be nominal (no order), ordinal (ordered) or boolean (two values).",
    simple: "This group explains categorical features and their three flavours. Nominal categories have no natural order (city, payment mode); ordinal categories do (education level, satisfaction rating); boolean features have exactly two values (yes/no). Start with the general topic, then decide which flavour each column is — that choice determines the encoding you will use in Stage 3.",
  },

  'categorical-features': {
    summary: "Columns whose values are labels from a limited set (city, plan, product category) rather than measured quantities.",
    simple: "A categorical feature records which group something belongs to: payment mode (UPI, card, COD), city, product category, customer segment. Categories may be stored as text or as numbers, but arithmetic on them is meaningless — the 'average city' does not exist. Most ML algorithms need categories converted into numbers through encoding, and the right encoding depends on whether there is an order and how many distinct values there are (cardinality).",
    why: "Categorical columns often carry strong signal (customers on a prepaid plan churn differently from postpaid) but cannot be fed to most models as raw text. Encoding them badly — such as assigning arbitrary integers 1, 2, 3 to unordered cities in a linear model — invents a fake order and distance. Understanding categories also reveals messy spellings, rare levels and new categories that appear in production.",
    how: [
      "List columns whose values are labels, including numeric-looking codes.",
      "Check cardinality and value frequencies with `value_counts()`.",
      "Decide the flavour: nominal, ordinal or boolean.",
      "Normalise spelling, case and whitespace; plan how to group rare levels.",
      "Check missing values — 'missing' may itself be an informative category.",
      "Plan encoding: one-hot for low-cardinality nominal, ordinal encoding for ordered, target/frequency/hash encoding for high cardinality, or native support in CatBoost/LightGBM/HistGradientBoosting.",
    ],
    whenToUse: [
      "Any variable describing group membership, type, status or label.",
      "Numeric codes without quantitative meaning (pin code, branch code, MCC).",
      "Binned numeric variables when bins are meaningful to the business (age bands).",
    ],
    whenToAvoid: [
      "Do not treat genuine quantities as categories just because they have few values (number of children is a count).",
      "Avoid unique identifiers as categorical features — they lead to memorisation.",
    ],
    pros: [
      "Capture group-level differences that numeric features miss.",
      "Often easy for business users to interpret.",
      "Tree-based models and CatBoost handle them well.",
    ],
    cons: [
      "Need encoding for most algorithms.",
      "High cardinality causes sparsity and overfitting risk.",
      "Unseen categories in production must be handled explicitly.",
    ],
    example: "A telecom churn dataset has `plan_type` (prepaid/postpaid), `circle` (22 telecom circles), `handset_brand` (180 brands) and `last_complaint_category` (9 values plus missing). Plan type is boolean-like, circle and complaint category are low-to-medium cardinality nominal (one-hot), and handset brand is high cardinality, where the long tail of rare brands is grouped into 'other'.",
    code: String.raw`import pandas as pd
from sklearn.preprocessing import OneHotEncoder

df = pd.DataFrame({
    "payment_mode": ["UPI", "card", "COD", "UPI", "UPI", "netbanking"],
    "plan": ["prepaid", "postpaid", "prepaid", "prepaid", "postpaid", "prepaid"],
})
print(df["payment_mode"].value_counts())

enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoded = enc.fit_transform(df)
print("\nEncoded columns:", list(enc.get_feature_names_out()))
print(encoded[:3])

new = pd.DataFrame({"payment_mode": ["wallet"], "plan": ["prepaid"]})   # unseen category
print("\nUnseen 'wallet' encodes as:", enc.transform(new))`,
    output: "Prints payment-mode frequencies, the one-hot column names (e.g. `payment_mode_UPI`, `plan_prepaid`) and the first three encoded rows of 0s and 1s. The unseen 'wallet' becomes all zeros in the payment columns thanks to `handle_unknown='ignore'`, instead of crashing in production.",
    pitfalls: [
      "Label-encoding nominal categories as 1, 2, 3 for linear or distance-based models.",
      "Forgetting that new categories will appear in production.",
      "One-hot encoding very high-cardinality columns without grouping rare levels.",
    ],
    related: ['nominal-features', 'ordinal-features', 'boolean-features', 'unique-values-cardinality', 'dec-ordinal', 'one-hot-encoding'],
    next: ['nominal-features', 'ordinal-features', 'boolean-features'],
    nextText: "Decide which flavour each categorical column is: nominal, ordinal or boolean.",
  },

  'nominal-features': {
    summary: "Categories with no natural order — city, colour, payment mode — where any numeric encoding must not imply ranking.",
    simple: "Nominal features are labels with no meaningful order: Mumbai is not 'more' than Chennai, and UPI is not 'greater' than card. The only valid comparison is equal or not equal. Because of this, the encoding must not invent an order: one-hot encoding (one 0/1 column per category) is the standard choice for few categories, while frequency, target or hash encoding help when there are many.",
    why: "If you map cities to 1, 2, 3 and feed that to a linear model, it will assume city 3 is three times city 1 and that cities 1 and 2 are 'closer' than 1 and 3 — pure artefacts. Recognising nominal features avoids this error and points you to suitable encoders.",
    how: [
      "Confirm no order exists by asking 'does it make sense to say A < B?' — if not, it is nominal.",
      "Check cardinality and rare categories.",
      "Low cardinality (roughly ≤ 15 levels): plan one-hot encoding.",
      "High cardinality: plan frequency, target (with cross-fitting), hash encoding, or rare-level grouping.",
      "Tree-based models with native categorical support can use the categories directly.",
    ],
    whenToUse: [
      "Locations (city, state), channels, product categories, payment modes, device types.",
      "Any label set without inherent ranking.",
    ],
    whenToAvoid: [
      "Do not treat ordered categories (education, size S/M/L) as nominal — you lose the order information.",
      "Avoid plain integer (label) encoding of nominal features for linear, distance-based or neural models.",
    ],
    pros: [
      "Simple concept; one-hot encoding is transparent and works with every model.",
      "Each category can get its own effect.",
    ],
    cons: [
      "One-hot creates many columns for high cardinality.",
      "Rare categories give unreliable estimates.",
    ],
    example: "For an insurance quote model, `vehicle_make` (Maruti, Hyundai, Tata, Mahindra, Honda, other) is nominal. One-hot encoding gives six 0/1 columns, letting the model learn a separate premium adjustment for each make without implying any ranking.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(42)
makes = rng.choice(["Maruti", "Hyundai", "Tata"], 300)
effect = {"Maruti": 9000, "Hyundai": 14000, "Tata": 10000}          # not monotonic in any order
premium = np.array([effect[m] for m in makes]) + rng.normal(0, 500, 300)

codes = pd.Series(makes).map({"Maruti": 1, "Hyundai": 2, "Tata": 3}).to_frame()
onehot = OneHotEncoder(sparse_output=False).fit_transform(makes.reshape(-1, 1))
for name, X in [("integer codes", codes), ("one-hot", onehot)]:
    r2 = LinearRegression().fit(X, premium).score(X, premium)
    print(f"{name:>13}: R^2 = {r2:.3f}")`,
    output: "Integer codes give a low R² because a straight line cannot fit the non-ordered effects (Hyundai highest, in the middle code); one-hot encoding gives R² close to 1 because each make gets its own coefficient. This is why nominal features should not be integer-coded for linear models.",
    pitfalls: [
      "Integer-encoding nominal features for linear or k-NN models.",
      "Not grouping rare categories, leading to noisy estimates.",
      "Including all one-hot columns plus an intercept in unregularised linear regression (perfect multicollinearity) — use `drop='first'` there if needed.",
    ],
    related: ['categorical-features', 'ordinal-features', 'one-hot-encoding', 'dec-cardinality', 'target-encoding'],
    next: ['dec-ordinal', 'one-hot-encoding'],
    nextText: "In Stage 3, confirm there is no order and choose an encoder by cardinality.",
  },

  'ordinal-features': {
    summary: "Categories with a meaningful order — education level, size S/M/L, credit grade — where the ranking should be preserved in encoding.",
    simple: "Ordinal features are categories that can be ranked: 'school < graduate < postgraduate', 'low < medium < high risk', or a 1–5 satisfaction rating. The order carries information, but the gaps between levels are not necessarily equal. Ordinal encoding maps them to integers that respect the order (0, 1, 2…), which lets models use the ranking without creating many columns.",
    why: "Treating ordered categories as nominal throws away the ranking and creates extra columns; treating them as alphabetical text gives the wrong order ('high' < 'low' < 'medium'). Explicitly specifying the order ensures models — especially trees and linear models — can exploit 'higher level → higher risk' patterns.",
    how: [
      "Confirm with domain experts that a natural order exists and agree on it.",
      "List the categories from lowest to highest explicitly (never rely on alphabetical order).",
      "Encode with `OrdinalEncoder(categories=[[...]])` using that list.",
      "Decide how to handle unknown and missing levels (`handle_unknown='use_encoded_value'`).",
      "For linear models, consider whether equal spacing is reasonable; if not, one-hot may fit better.",
    ],
    whenToUse: [
      "Education level, seniority, product size, rating scales, risk bands, credit grades.",
      "Tree-based models, which only use the order and not the spacing.",
    ],
    whenToAvoid: [
      "When gaps between levels are very unequal and you use a linear model — consider one-hot or custom numeric values.",
      "Categories with no real order (city, colour) — those are nominal.",
    ],
    pros: [
      "Preserves ranking information.",
      "Only one column, unlike one-hot.",
      "Easy to interpret.",
    ],
    cons: [
      "Implies equal spacing between levels for linear models.",
      "Requires a manually specified order.",
    ],
    example: "A bank's internal credit grade (AAA, AA, A, BBB, BB, B) is ordinal. Encoding alphabetically would put 'A' before 'AA' and 'B' before 'BB', scrambling risk. Explicitly ordering from AAA (safest) to B (riskiest) lets a default model learn that risk rises with each step down.",
    code: String.raw`import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

df = pd.DataFrame({"grade": ["BBB", "AAA", "B", "A", "BB", "AA", "CCC"]})
order = [["AAA", "AA", "A", "BBB", "BB", "B"]]          # safest -> riskiest

wrong = OrdinalEncoder().fit(df[["grade"]].iloc[:6])    # alphabetical order learned from data
right = OrdinalEncoder(categories=order, handle_unknown="use_encoded_value", unknown_value=-1)
right.fit(df[["grade"]].iloc[:6])

df["alphabetical"] = wrong.transform(df[["grade"]].iloc[:6]).ravel().tolist() + [None]
df["risk_rank"] = right.transform(df[["grade"]]).ravel()
print("Alphabetical categories:", list(wrong.categories_[0]))
print(df)`,
    output: "Shows that the default encoder orders grades alphabetically (A, AA, AAA, B, BB, BBB), which scrambles risk, while the explicit order gives AAA = 0 … B = 5. The unseen grade 'CCC' is encoded as −1 rather than crashing.",
    pitfalls: [
      "Relying on alphabetical or appearance order.",
      "Assuming equal spacing matters when it does not hold (for linear models).",
      "Not handling new levels that appear in production.",
    ],
    related: ['categorical-features', 'nominal-features', 'ordinal-encoding', 'dec-ordinal', 'binning-discretization'],
    next: ['dec-ordinal', 'ordinal-encoding'],
    nextText: "In Stage 3 confirm the order and apply ordinal encoding.",
  },

  'boolean-features': {
    summary: "Two-valued features — yes/no, true/false, 0/1 — such as `is_first_order` or `has_credit_card`, encoded as a single 0/1 column.",
    simple: "A boolean (binary) feature can take only two values: has the customer enabled auto-pay or not, is the transaction international or not. They are the simplest categorical feature: encode as one column of 0s and 1s. In raw data they appear in many disguises — 'Y'/'N', 'Yes'/'No', 'TRUE'/'FALSE', 1/0, sometimes with blanks — so they need standardising, and a third 'unknown' state may be hiding.",
    why: "Boolean flags are often highly predictive (e.g. `is_international` for fraud) and cheap to compute. Inconsistent coding ('Y', 'y', 'Yes', 1) splits one meaning into several categories, and treating missing as 'No' can bias the model. Clean, consistent 0/1 encoding avoids both problems.",
    how: [
      "Find all variants used for true/false with `value_counts(dropna=False)`.",
      "Map them to True/False (or 1/0) with an explicit dictionary.",
      "Decide how to handle missing: keep as a separate 'unknown' category or add a missing indicator, rather than silently assuming False.",
      "Store as `bool` or a small integer type.",
      "Derive new boolean flags from other columns when useful (e.g. `amount > 50000`).",
    ],
    whenToUse: [
      "Any yes/no attribute: flags, opt-ins, presence/absence indicators.",
      "Derived flags such as weekend, first purchase, high-value order, missing-value indicators.",
    ],
    whenToAvoid: [
      "Do not collapse a genuinely multi-valued category into a boolean if the extra levels carry signal.",
      "Avoid thresholding a numeric feature into a flag when the full number is more informative (unless the business rule itself is a threshold).",
    ],
    pros: [
      "Simplest encoding: one column, no scaling needed.",
      "Highly interpretable.",
      "Cheap to compute and store.",
    ],
    cons: [
      "Inconsistent raw coding needs cleaning.",
      "Missing values are often mistaken for False.",
    ],
    example: "A credit-card dataset has `is_international` coded as 'Y', 'N', 'yes', '1' and blanks for 3% of rows. After mapping to True/False and adding an 'unknown' indicator, the team finds unknowns come from one legacy POS terminal type — and have a fraud rate four times higher than average, so the indicator is kept as a feature.",
    code: String.raw`import numpy as np
import pandas as pd

df = pd.DataFrame({"is_international": ["Y", "N", "yes", "1", None, "No", "n", "TRUE", "0", None]})
print("Raw variants:", df["is_international"].value_counts(dropna=False).to_dict())

mapping = {"y": True, "yes": True, "1": True, "true": True,
           "n": False, "no": False, "0": False, "false": False}
norm = df["is_international"].str.strip().str.lower().map(mapping)
df["intl_flag"] = norm.fillna(False).astype(int)
df["intl_unknown"] = norm.isna().astype(int)
print(df)
unmapped = df["is_international"].notna() & norm.isna()
print("Unmapped non-null values:", int(unmapped.sum()))`,
    output: "Prints the raw variants (Y, N, yes, 1, No, n, TRUE, 0 and None), then a table with a clean 0/1 `intl_flag` and a separate `intl_unknown` indicator for the two missing rows. The final check confirms no non-null value was left unmapped.",
    pitfalls: [
      "Treating missing as False without checking if 'unknown' behaves differently.",
      "Missing a variant spelling, which silently becomes NaN.",
      "Treating booleans stored as strings as a multi-category feature.",
    ],
    related: ['categorical-features', 'missing-indicator', 'weekday-weekend', 'data-type-conversion', 'inconsistent-values'],
    next: ['dec-preprocess-type'],
    nextText: "Booleans need little preprocessing; move on to the column-type decisions in Stage 3.",
  },

  'datetime-features': {
    summary: "Dates and timestamps — order date, signup time — that must be parsed and turned into useful parts, durations and time-aware features.",
    simple: "Datetime features record when something happened. Raw timestamps are not useful to most models directly, but they contain a lot of information once unpacked: hour of day, day of week, month, holiday or festival flags, time since an earlier event (customer tenure, days since last order) and recent history (lags, rolling averages). Dates also define the time order of your data, which matters for splitting without leakage.",
    why: "Behaviour depends heavily on time: deliveries are slower in evening peaks, sales spike before Diwali, churn rises near contract end. Extracting these patterns turns a single timestamp column into strong features. Ignoring time order — e.g. randomly splitting data that spans years — lets the model peek into the future and overstates accuracy.",
    how: [
      "Parse the column with `pd.to_datetime` using an explicit format and time zone.",
      "Check the range (min, max) and gaps; look for impossible dates such as 1900-01-01 placeholders.",
      "Extract components: year, month, day of week, hour, weekend flag, quarter.",
      "Add calendar context: holidays, festivals, paydays, sale events.",
      "Compute durations relative to a reference date (tenure, days since last event).",
      "Note that the data is time-ordered and plan time-based splitting and lag/rolling features in later stages.",
    ],
    whenToUse: [
      "Any dataset with event times: orders, transactions, visits, sensor readings.",
      "Forecasting and any problem with seasonality.",
      "Computing recency and tenure for customer models.",
    ],
    whenToAvoid: [
      "Do not feed raw timestamps (as large numbers) to models expecting stationary relationships — extract meaningful parts instead.",
      "Avoid 'year' or absolute-date features when the model must extrapolate to future periods unseen in training.",
    ],
    pros: [
      "Rich source of seasonal and behavioural signal.",
      "Durations and recency are often top predictors.",
      "Calendar features are cheap to compute.",
    ],
    cons: [
      "Time zones, formats and placeholder dates cause errors.",
      "Easy to leak future information through careless feature construction.",
      "Cyclical parts (hour 23 next to hour 0) need special encoding for some models.",
    ],
    example: "A quick-commerce company predicts order volume per dark store per hour. From `order_ts` it extracts hour, weekday, weekend and IPL-match-day flags, plus days to the next festival. Evening hours on match days show 35% higher volume — invisible in the raw timestamp.",
    code: String.raw`import pandas as pd

orders = pd.DataFrame({
    "order_ts": ["2024-10-31 19:45", "2024-11-02 08:10", "2024-11-03 23:55", "2024-11-04 13:20"],
    "signup_date": ["2023-05-10", "2024-10-01", "2022-12-25", "2024-11-01"],
})
orders["order_ts"] = pd.to_datetime(orders["order_ts"], format="%Y-%m-%d %H:%M").dt.tz_localize("Asia/Kolkata")
orders["signup_date"] = pd.to_datetime(orders["signup_date"]).dt.tz_localize("Asia/Kolkata")

festivals = pd.to_datetime(["2024-11-01"]).tz_localize("Asia/Kolkata")   # Diwali 2024
feat = pd.DataFrame({
    "hour": orders["order_ts"].dt.hour,
    "weekday": orders["order_ts"].dt.day_name(),
    "is_weekend": orders["order_ts"].dt.dayofweek >= 5,
    "tenure_days": (orders["order_ts"] - orders["signup_date"]).dt.days,
    "days_from_diwali": (orders["order_ts"].dt.normalize() - festivals[0]).dt.days,
})
print(feat)`,
    output: "Prints one row per order with hour, weekday name, weekend flag, customer tenure in days and days relative to Diwali (negative = before the festival, positive = after). One timestamp column has become five usable features.",
    pitfalls: [
      "Letting pandas guess ambiguous formats (day-first vs month-first).",
      "Mixing time zones (UTC server logs vs IST business dates).",
      "Using random splits on time-ordered data, leaking future information.",
    ],
    related: ['s3-datetime', 'date-parsing', 'datetime-components', 'holiday-features', 'cyclical-encoding', 'time-based-split'],
    next: ['s3-datetime', 'dec-time-dependent'],
    nextText: "Engineer date features in Stage 3 and remember to split time-ordered data by time in Stage 5.",
  },

  'text-features': {
    summary: "Free-text columns — reviews, complaint descriptions, product titles — that need cleaning and vectorisation before a model can use them.",
    simple: "Text features are columns containing human language: a customer review, a support ticket description, a product title. Models cannot read words directly, so text is converted into numbers. Classic approaches count words (bag-of-words) or weight them by importance (TF-IDF); modern approaches use embeddings that capture meaning. Even simple statistics — length, number of exclamation marks, presence of keywords like 'refund' — can be useful features.",
    why: "Text often contains the 'why' behind behaviour: a complaint about network drops explains a churn; words like 'urgent' and 'blocked' indicate fraud-related tickets. Using text can add substantial predictive power to tabular models and enables tasks such as ticket routing and sentiment analysis.",
    how: [
      "Inspect samples: language(s), length, noise (HTML, emojis, IDs), spelling, code-mixing.",
      "Compute simple statistics: length, word count, empty-text rate.",
      "Plan cleaning: lower-casing, removing noise, handling numbers and emojis.",
      "Choose a representation: bag-of-words or TF-IDF for a strong baseline; sentence embeddings for meaning.",
      "Fit the vectorizer on training data only, inside a Pipeline, and combine with other features via ColumnTransformer.",
    ],
    whenToUse: [
      "Free-text fields with potential signal: reviews, notes, ticket descriptions, product titles.",
      "Classification tasks such as spam detection, intent routing and sentiment.",
      "Search and similarity tasks.",
    ],
    whenToAvoid: [
      "Text that is actually a fixed category stored as strings ('Gold', 'Silver') — treat as categorical.",
      "Fields with sensitive personal information you are not allowed to process.",
      "Very short, highly standardised text better handled by rules or regular expressions.",
    ],
    pros: [
      "Captures rich information not present in structured fields.",
      "TF-IDF + linear models are fast, strong, interpretable baselines.",
      "Pretrained embeddings work well with limited labelled data.",
    ],
    cons: [
      "High-dimensional, sparse representations.",
      "Multilingual and noisy text complicates preprocessing.",
      "Embeddings are less interpretable and need more compute.",
    ],
    example: "An online marketplace adds TF-IDF features from the 'reason for return' free-text box to its return-fraud model. Phrases like 'box empty' and 'different product received' strongly predict confirmed fraud, adding 6 points of recall at the same review capacity.",
    code: String.raw`import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

reviews = pd.Series([
    "Box empty, product missing!!",
    "Different product received, want refund",
    "Size too small, will exchange",
    "Good quality but late delivery",
])
stats = pd.DataFrame({
    "n_chars": reviews.str.len(),
    "n_words": reviews.str.split().str.len(),
    "n_exclaim": reviews.str.count("!"),
    "mentions_refund": reviews.str.contains("refund", case=False).astype(int),
})
print(stats)

tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(reviews)
print("\nTF-IDF shape:", X.shape)
top = pd.Series(X.toarray()[0], index=tfidf.get_feature_names_out()).nlargest(3)
print("Top weighted words in review 0:\n", top.round(2), sep="")`,
    output: "Prints simple statistics per review (characters, words, exclamation marks, a 'refund' flag), then the TF-IDF matrix shape (4 rows × the vocabulary size) and the three highest-weighted words of the first review ('box', 'missing', 'product'; note that 'empty' is in scikit-learn's English stopword list and was removed — a reminder to check stopword lists), showing how text becomes numeric features.",
    pitfalls: [
      "Fitting the vectorizer on all data including the test set.",
      "Removing words that matter for the task (e.g. 'not' in sentiment) through aggressive stopword removal.",
      "Ignoring code-mixed or regional-language text.",
    ],
    related: ['s3-text', 'dec-text-representation', 'tf-idf', 'bag-of-words', 'unstructured-data', 'sentence-embeddings'],
    next: ['dec-text-representation', 's3-text'],
    nextText: "Decide on a text representation and preprocessing steps in Stage 3.",
  },

  'geographical-features': {
    summary: "Location data — latitude/longitude, pin codes, cities, regions — turned into distances, regions, densities and neighbourhood statistics.",
    simple: "Geographical features describe where something is: GPS coordinates of a store, a customer's pin code, a delivery city. Raw coordinates are rarely useful on their own; their power comes from derived features such as distance to the nearest warehouse, number of competitors within 2 km, average income of the pin code, or which delivery zone a point falls into. Pin codes and city names are categorical, often with high cardinality.",
    why: "Location drives many business outcomes: delivery times, property prices, store sales, fraud (a card used 1,500 km away an hour after its last use). Models cannot infer 'distance' from separate latitude and longitude columns easily, especially linear models, so explicit geographic features add a lot of signal.",
    how: [
      "Check the format: lat/long in decimal degrees, pin codes as strings, consistent city names.",
      "Validate ranges (India roughly lat 6–37°N, lon 68–98°E) and remove placeholder (0, 0) points.",
      "Compute distances with the haversine formula (great-circle distance) to key points.",
      "Aggregate by area: counts, densities, average target or income by pin code or grid cell.",
      "Group into regions or clusters (zones) for high-cardinality locations.",
      "Join external geographic data (census, points of interest) on pin code or district code.",
    ],
    whenToUse: [
      "Delivery, logistics, ride-hailing and ETA problems.",
      "Real-estate pricing and store-location analysis.",
      "Fraud detection (impossible travel, distance from home).",
    ],
    whenToAvoid: [
      "When location could act as a proxy for protected attributes (e.g. redlining in lending) without fairness review.",
      "When precision exceeds what privacy rules allow — aggregate to coarser areas.",
    ],
    pros: [
      "Strong signal for spatial problems.",
      "Distances and densities are intuitive to explain.",
      "Enables joining rich external area-level data.",
    ],
    cons: [
      "Requires geospatial know-how and sometimes extra libraries.",
      "Privacy and fairness risks.",
      "Pin codes and coordinates can be noisy or outdated.",
    ],
    math: {
      formulas: [{ label: 'Haversine distance', tex: String.raw`d = 2R\arcsin\sqrt{\sin^2\frac{\Delta\varphi}{2} + \cos\varphi_1\cos\varphi_2\sin^2\frac{\Delta\lambda}{2}}` }],
      symbols: [['d', 'great-circle distance between two points'], ['R', 'Earth radius ≈ 6,371 km'], [String.raw`\varphi_1, \varphi_2`, 'latitudes of the two points (radians)'], [String.raw`\Delta\varphi,\ \Delta\lambda`, 'differences in latitude and longitude (radians)']],
      notes: "Straight-line (haversine) distance underestimates road distance; a routing API gives road distance when it matters.",
    },
    example: "A cloud-kitchen brand predicts delivery time for orders in Bengaluru. Adding the haversine distance from kitchen to customer, the count of orders currently pending within 3 km, and a flag for zones across the Outer Ring Road reduces mean absolute error from 7.8 to 5.1 minutes compared with using raw latitude/longitude.",
    code: String.raw`import numpy as np
import pandas as pd

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

kitchens = pd.DataFrame({"kitchen": ["Koramangala", "Indiranagar"],
                         "lat": [12.9352, 12.9719], "lon": [77.6245, 77.6412]})
orders = pd.DataFrame({"order_id": [1, 2, 3],
                       "lat": [12.9279, 12.9784, 12.9141], "lon": [77.6271, 77.6408, 77.6101]})

dist = np.array([[haversine_km(o.lat, o.lon, k.lat, k.lon) for k in kitchens.itertuples()]
                 for o in orders.itertuples()])
orders["nearest_kitchen"] = kitchens["kitchen"].values[dist.argmin(axis=1)]
orders["distance_km"] = dist.min(axis=1).round(2)
print(orders)`,
    output: "For each order, prints the nearest kitchen and the straight-line distance in km (around 0.7–2.8 km here). These two derived columns are far more useful to a delivery-time model than raw latitude and longitude.",
    pitfalls: [
      "Using raw latitude/longitude in a linear model and expecting it to learn distances.",
      "Treating pin codes as numbers.",
      "Creating location features that proxy for protected groups without a fairness check.",
    ],
    related: ['domain-features', 'aggregation-features', 'high-cardinality-handling', 'fairness-evaluation', 'public-datasets'],
    next: ['s4-engineering'],
    nextText: "Location features are mostly built during feature engineering in Stage 4.",
  },

  'image-audio-features': {
    summary: "Pixels and sound waves need special representations — usually deep-learning embeddings — before classical ML can use them.",
    simple: "An image is a grid of pixel values; audio is a sequence of pressure samples (e.g. 16,000 numbers per second). Feeding raw pixels or samples to classical models works only for tiny, simple problems. In practice you convert them into compact numeric features: for images, embeddings from a pretrained convolutional neural network (CNN) or vision transformer; for audio, spectrogram-based features such as MFCCs or embeddings from pretrained audio models. These vectors can then go into scikit-learn models.",
    why: "Images and audio are very high-dimensional and the useful patterns (edges, shapes, tones) are spread across many raw values. Classical models on raw values need huge data and still perform poorly. Pretrained deep networks have already learned general visual and audio patterns, so using their outputs as features gives strong performance with modest data and without training a deep network yourself.",
    how: [
      "Check volume, resolution/sampling rate, labelling and quality (blur, noise, lighting).",
      "Standardise inputs: resize images, normalise pixel values; resample audio and trim silence.",
      "For a tiny/simple problem, flatten pixels or compute simple statistics as a baseline.",
      "Otherwise extract embeddings with a pretrained model (image CNNs, audio models) — this needs a deep-learning library.",
      "Train a classical model (logistic regression, gradient boosting) on the embeddings, or fine-tune the network if you have enough labelled data and GPUs.",
      "Store embeddings alongside tabular data for reuse.",
    ],
    whenToUse: [
      "Visual inspection (defects, damage assessment), document images, medical images.",
      "Call-centre audio analysis, machine sound monitoring, speaker or keyword detection.",
      "Combining image/audio signals with tabular data (e.g. claim photo + claim details).",
    ],
    whenToAvoid: [
      "Problems solvable with existing structured fields at much lower cost.",
      "Very small labelled sets with no suitable pretrained model.",
      "When privacy rules forbid storing raw images or voice recordings.",
    ],
    pros: [
      "Unlocks information unavailable in tables.",
      "Pretrained embeddings make strong features with limited data.",
      "Embeddings can be reused across tasks.",
    ],
    cons: [
      "Requires deep-learning tools and often GPUs.",
      "Large storage and processing costs.",
      "Harder to explain and audit.",
    ],
    example: "An auto insurer wants to triage claim photos into 'minor', 'moderate' and 'severe' damage. Using embeddings from a pretrained image model plus logistic regression on 4,000 labelled photos achieves 84% accuracy, enough to fast-track minor claims (≈ 45% of volume) and cut settlement time from 6 days to 2 for them.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Images: tiny 8x8 digit images flattened to 64 pixel features (works only because they are tiny)
digits = load_digits()
print("Image array shape:", digits.images.shape, "-> features:", digits.data.shape)
acc = cross_val_score(LogisticRegression(max_iter=2000), digits.data, digits.target, cv=5).mean()
print(f"Pixel-feature accuracy: {acc:.3f}")

# Audio: 1 second of a synthetic machine hum (50 Hz + 120 Hz) sampled at 8 kHz
sr = 8000
t = np.arange(sr) / sr
signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)
spectrum = np.abs(np.fft.rfft(signal))
freqs = np.fft.rfftfreq(len(signal), 1 / sr)
top = freqs[np.argsort(spectrum)[-2:]]
print("Raw audio samples:", signal.shape[0], "| dominant frequencies (Hz):", sorted(top.round().tolist()))`,
    output: "Shows 1,797 images of 8×8 pixels flattened into 64 features and a cross-validated accuracy of about 0.92 with plain logistic regression. For audio, 8,000 raw samples are summarised by a Fourier transform whose two dominant frequencies (50 and 120 Hz) are compact, meaningful features. Real photos and recordings need pretrained deep models to produce such features.",
    pitfalls: [
      "Using raw pixels of large real-world photos with classical models.",
      "Inconsistent image sizes, lighting or audio sampling rates between training and production.",
      "Leaking near-duplicate images (same object, different angle) across train and test sets.",
    ],
    related: ['unstructured-data', 'feature-extraction', 'pca', 'self-supervised-learning', 'data-annotation-labeling'],
    next: ['feature-extraction'],
    nextText: "Turning raw media into compact vectors is feature extraction, covered in Stage 4.",
  },
};
