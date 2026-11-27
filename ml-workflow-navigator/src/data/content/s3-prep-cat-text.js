// Stage 3 — B. Categorical data: missing values, encoders and the decisions between them.
export default {
  's3-cat': {
    summary: 'Turn category columns (city, plan, product type) into numbers a model can use — without inventing fake order or leaking the target.',
    simple: 'Most models only understand numbers, but many business columns are labels like "Mumbai", "Gold plan" or "UPI". This section shows how to fill missing labels, decide whether your model can take categories directly, and pick an encoder based on whether the labels have an order and how many distinct labels there are.',
    why: 'A wrong encoding silently changes what the model "sees": numbering cities 1, 2, 3 tells a linear model that city 3 is three times city 1, and averaging the target per category without care leaks the answer into the features. Getting this step right is often worth more than switching algorithms.',
    how: [
      'Fill or flag missing categories first (a missing label is often informative).',
      'Ask whether your model handles categories natively (CatBoost, LightGBM, HistGradientBoosting).',
      'If not, check whether the categories have a natural order (ordinal) or not (nominal).',
      'For nominal columns, check the cardinality (number of distinct values) to choose between one-hot and high-cardinality encoders.',
      'Put every encoder inside a ColumnTransformer + Pipeline so it is fitted on training data only.',
    ],
    example: 'A Bengaluru food-delivery app predicting late orders has `city` (8 values), `restaurant_id` (12,000 values), `payment_mode` (5 values) and `rating_band` (Low/Medium/High). Each column needs a different treatment, which this section walks through.',
    related: ['categorical-features', 'nominal-features', 'ordinal-features', 'unique-values-cardinality', 'column-transformer'],
    next: ['categorical-missing-values', 'dec-native-categorical'],
    nextText: 'Handle missing labels first, then decide whether you need to encode at all.',
  },

  's3-cat-missing': {
    summary: 'Strategies for blank or null values in categorical columns: most-frequent, an explicit "Missing" category, or letting the model handle it.',
    simple: 'Categorical columns go missing too — a customer skipped "occupation", or a form had no "referral source". You cannot take a mean of city names, so the options are different from numerical columns: fill with the most common label, or treat "Missing" as its own label.',
    related: ['categorical-missing-values', 'mode-imputation', 'missing-mechanisms', 'missing-indicator'],
    next: ['categorical-missing-values'],
  },

  'categorical-missing-values': {
    summary: 'Fill missing categories with the most frequent label or a separate "Missing" label; the second keeps the information that it was missing.',
    simple: 'When a categorical value is empty, you have two practical choices. You can replace it with the most common category (mode imputation), or you can create a new category called "Missing". The second option is usually better because the fact that something is missing often tells you something — for example, customers who leave "income" blank may behave differently from those who fill it in.',
    why: 'Encoders like OneHotEncoder or OrdinalEncoder (and most models) will fail or behave oddly on NaN values, so you must decide what a blank means. Filling with the mode hides the "was missing" signal and can over-represent the most common class. A missing label can also be informative (data missing not at random), so throwing that away loses predictive power.',
    how: [
      'Measure how much is missing per column with `df[col].isna().mean()` and check whether missingness relates to the target.',
      'If missingness is rare (< 1–2%) and random, fill with the most frequent value: `SimpleImputer(strategy="most_frequent")`.',
      'Otherwise fill with an explicit label: `SimpleImputer(strategy="constant", fill_value="Missing")`.',
      'Place the imputer before the encoder inside a Pipeline so the fill value is learned from training data only.',
      'If the column is almost entirely missing (e.g. > 90%) and the "missing" flag is not predictive, consider dropping the column.',
      'For HistGradientBoosting / LightGBM / CatBoost you can often leave NaN as is — they learn which branch missing values should follow.',
    ],
    whenToUse: [
      'Any categorical column with nulls before one-hot, ordinal or target encoding',
      'Survey or form data where blanks mean "chose not to answer"',
      'When missingness is likely linked to the target (MNAR), use the "Missing" label',
    ],
    whenToAvoid: [
      'The model handles NaN natively and you have checked it gives the same or better score',
      'Missing values are actually a data bug (e.g. a broken join) — fix the source instead of imputing',
    ],
    pros: [
      'Simple, fast and works with every encoder',
      'A "Missing" category preserves information instead of guessing',
      'Fits cleanly into a sklearn Pipeline, so no leakage',
    ],
    cons: [
      'Most-frequent filling inflates the majority category and hides uncertainty',
      'A "Missing" category with very few rows can be noisy',
      'Neither approach uses other columns to guess the value (KNN/iterative imputation can, at more cost)',
    ],
    example: 'A Pune NBFC has 50,000 loan applications; `employer_type` is blank for 6% of them. Default rate is 4% overall but 11% among blanks — applicants who hide employment details are riskier. Filling with the mode ("Private") would erase that signal; a "Missing" category lets the model use it.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.DataFrame({
    "employer_type": ["Private", "Govt", np.nan, "Private", "Self", np.nan, "Private", "Govt"],
    "defaulted":     [0, 0, 1, 0, 0, 1, 0, 0],
})
print("Missing share:", df["employer_type"].isna().mean())
print("Default rate when missing vs present:")
print(df.groupby(df["employer_type"].isna())["defaulted"].mean())

X = df[["employer_type"]].astype(object)
mode_fill = SimpleImputer(strategy="most_frequent").fit_transform(X)
const_fill = SimpleImputer(strategy="constant", fill_value="Missing").fit_transform(X)

print("Most frequent:", mode_fill.ravel().tolist())
print("Constant     :", const_fill.ravel().tolist())`,
    output: 'Shows 25% missing and a default rate of 1.0 for missing rows vs 0.0 for others — the blank itself is predictive. The most-frequent fill turns both blanks into "Private" (signal lost); the constant fill turns them into "Missing" (signal kept).',
    pitfalls: [
      'Imputing on the full dataset before splitting — the mode is then learned partly from test data.',
      'Using the string "nan" by accident (e.g. after `astype(str)`), which creates a category nobody intended.',
      'Filling with the mode for a column where 30% is missing, making the majority class look even bigger.',
    ],
    related: ['mode-imputation', 'constant-imputation', 'missing-indicator', 'missing-mechanisms', 'sklearn-pipeline'],
    next: ['dec-native-categorical'],
    nextText: 'With no blanks left, decide whether your model can consume categories directly or needs an encoder.',
  },

  'dec-native-categorical': {
    summary: 'Decide whether you can pass categories straight to the model (CatBoost, LightGBM, HistGradientBoosting) or must encode them into numbers first.',
    simple: 'Some modern gradient-boosting libraries can take a category column as is and figure out the best way to split it. Most other models — linear models, SVMs, KNN, scikit-learn random forests — need numbers, so you must encode first. This decision tells you whether encoding is your job or the model\'s.',
    why: 'Encoding manually when the model can do it natively wastes effort and can make results worse (for example, one-hot encoding 500 categories for LightGBM creates 500 sparse columns that are hard to split on). Skipping encoding when the model cannot handle categories simply crashes, or worse, silently treats codes as ordered numbers.',
    how: [
      'Which model family are you planning to try first? If gradient-boosted trees (CatBoost, LightGBM, sklearn HistGradientBoosting), native support is available.',
      'Can you mark the columns as categorical? Pandas `category` dtype for LightGBM/HistGradientBoosting, `cat_features=` for CatBoost.',
      'Will you compare several model families? If yes, you will still need an encoding pipeline for the non-tree models.',
      'Is the cardinality huge (thousands)? Native support still works, but CatBoost\'s ordered target statistics tend to be the most robust there.',
      'If any answer points to linear models, KNN, SVM, neural nets or sklearn RandomForest, go the "No" route and encode.',
    ],
    example: 'A telecom churn team has 20 numeric columns and 6 categorical ones (`circle`, `plan`, `handset_brand` with 300 brands...). Their first model is LightGBM, so they convert the 6 columns to `category` dtype and train directly (Yes branch). Their logistic-regression baseline, however, needs one-hot for `plan` and target encoding for `handset_brand` (No branch).',
    pitfalls: [
      'Assuming scikit-learn RandomForestClassifier handles categories natively — it does not; it needs numbers.',
      'Passing integer-coded categories to LightGBM without marking them categorical — they are then treated as ordered numbers.',
    ],
    related: ['native-categorical-support', 'catboost', 'lightgbm', 'hist-gradient-boosting', 'one-hot-encoding', 'dec-ordinal'],
    next: ['native-categorical-support', 'dec-ordinal'],
  },

  'native-categorical-support': {
    summary: 'CatBoost, LightGBM and sklearn HistGradientBoosting can split on category columns directly, with no manual encoding.',
    simple: 'Instead of turning "Delhi/Mumbai/Chennai" into columns of 0s and 1s, these models look at the categories themselves and find the best way to group them at each split — for example, "{Delhi, Jaipur} go left, everything else goes right". You only need to tell the model which columns are categorical.',
    why: 'One-hot encoding a column with many categories gives a tree hundreds of weak yes/no columns, each of which can only separate one category from the rest. Native handling lets a single split group many categories together, which is both faster and usually more accurate. It also removes a whole preprocessing step that can introduce bugs.',
    how: [
      'Convert the category columns to pandas `category` dtype (`df[col].astype("category")`).',
      'HistGradientBoosting: since scikit-learn 1.6 the default `categorical_features="from_dtype"` picks up `category` columns automatically.',
      'LightGBM: `category` dtype columns are detected automatically, or pass `categorical_feature=[...]`.',
      'CatBoost: pass raw strings and `cat_features=[column names]`; it uses ordered target statistics internally.',
      'Internally, at each split the model sorts categories by their gradient statistics and finds the best partition into two groups.',
      'Unknown categories at prediction time are routed like missing values, so no crash.',
    ],
    whenToUse: [
      'You are using CatBoost, LightGBM or HistGradientBoosting',
      'Medium to high cardinality columns where one-hot would explode the feature count',
      'You want a fast, strong baseline with minimal preprocessing',
    ],
    whenToAvoid: [
      'Your model is linear, distance-based (KNN, SVM) or a sklearn RandomForest',
      'Very high cardinality with few rows per category in LightGBM/HistGB — they can overfit; prefer CatBoost or target encoding with regularisation',
      'You need identical preprocessing for several model families in a comparison',
    ],
    pros: [
      'No encoding code to maintain; fewer leakage risks',
      'Splits can group many categories at once — often better accuracy than one-hot',
      'Handles missing and unseen categories gracefully',
    ],
    cons: [
      'Library-specific: settings differ between CatBoost, LightGBM and sklearn',
      'HistGradientBoosting limits native categories to at most 255 distinct values per column (`max_bins`)',
      'Can overfit on rare categories unless you tune regularisation (e.g. LightGBM `min_data_per_group`, `cat_smooth`)',
    ],
    example: 'An e-commerce firm predicting returns on 200,000 orders has `category` (40 values), `seller_state` (28 values) and `courier` (9 values). Marking them as `category` dtype in HistGradientBoostingClassifier gives a ROC-AUC of 0.81 in one line, versus 0.79 with one-hot and noticeably slower training.',
    code: String.raw`import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
n = 3000
city = rng.choice([f"city_{i}" for i in range(40)], n)
courier = rng.choice(["BlueDart", "Delhivery", "Ekart", "XpressBees"], n)
value = rng.uniform(200, 5000, n)
# Some cities and one courier have more returns
risk = np.isin(city, [f"city_{i}" for i in range(10)]) * 1.2 + (courier == "Ekart") * 0.8
y = (risk + value / 5000 + rng.normal(0, 0.6, n) > 1.3).astype(int)

X = pd.DataFrame({"city": city, "courier": courier, "order_value": value})
X["city"] = X["city"].astype("category")        # mark as categorical
X["courier"] = X["courier"].astype("category")

# LightGBM detects 'category' columns automatically.
# sklearn alternative: HistGradientBoostingClassifier(categorical_features="from_dtype")
model = LGBMClassifier(n_estimators=100, n_jobs=1, verbose=-1, random_state=42)
scores = cross_val_score(model, X, y, cv=5, scoring="roc_auc")
print("dtypes:", dict(X.dtypes.astype(str)))
print(f"ROC-AUC with native categories: {scores.mean():.3f}")`,
    output: 'Prints the dtypes (two `category` columns and one float) and a cross-validated ROC-AUC around 0.85. No encoder was written — LightGBM split directly on groups of cities and couriers. Swapping in `HistGradientBoostingClassifier(categorical_features="from_dtype")` gives a similar result.',
    pitfalls: [
      'Forgetting to convert to `category` dtype: string columns raise an error in HistGradientBoosting, and integer codes are treated as ordered numbers.',
      'Category levels differing between train and test DataFrames (different `category` dtypes) in LightGBM — set the same categories on both.',
      'Exceeding 255 categories in HistGradientBoosting; group rare values first.',
    ],
    related: ['catboost', 'lightgbm', 'hist-gradient-boosting', 'rare-category-grouping', 'target-encoding'],
    next: ['s4', 'feature-engineering-overview'],
    nextText: 'Your categorical columns are ready; move on to engineering new features from them and the rest of the data.',
  },

  'dec-ordinal': {
    summary: 'Decide whether categories have a meaningful order (ordinal: Low < Medium < High) or are just names (nominal: city, colour).',
    simple: 'Some categories have a natural ranking — education level, T-shirt size, credit rating. Others are just different names with no "bigger" or "smaller" — city, payment method, brand. Ordered ones can become 0, 1, 2, …; unordered ones must not, because the numbers would imply an order that does not exist.',
    why: 'Encoding is about telling the model the truth about the data. If you give ordered numbers to nominal values, a linear model will believe "Chennai (2) is between Delhi (1) and Mumbai (3)". If you one-hot encode an ordinal column, you throw away useful ordering information and add extra columns for nothing.',
    how: [
      'Can you sort the values in a way any domain expert would agree on? (Bronze < Silver < Gold: yes. Red vs Blue: no.)',
      'Is the "distance" between neighbouring levels roughly comparable? If not, ordinal codes are still okay for trees but be careful with linear models.',
      'Is the order alphabetical by accident? "High, Low, Medium" sorted alphabetically is not the real order — define it explicitly.',
      'If ordered → ordinal encoding with an explicit category list. If not → go to the cardinality question.',
    ],
    example: 'An insurance dataset has `policy_tier` (Basic, Silver, Gold, Platinum) and `vehicle_colour` (white, silver, red, black…). Tier has a clear order and maps to 0–3 (ordinal branch). Colour has none — "red > white" is meaningless — so it goes to the nominal branch and, with 9 colours, to one-hot.',
    pitfalls: [
      'Letting `OrdinalEncoder` sort categories alphabetically instead of passing the real order in `categories=`.',
      'Treating ID-like codes (pincode, product id) as ordinal just because they are numbers.',
    ],
    related: ['ordinal-features', 'nominal-features', 'ordinal-encoding', 'one-hot-encoding', 'dec-cardinality'],
    next: ['ordinal-encoding', 'dec-cardinality'],
  },

  'ordinal-encoding': {
    summary: 'Map ordered categories to integers that respect their order (Low=0, Medium=1, High=2) using an explicit category list.',
    simple: 'Ordinal encoding replaces each category with a number that reflects its rank. "Undergraduate, Graduate, Postgraduate" becomes 0, 1, 2. This keeps the column as a single number and lets the model use the fact that higher levels come after lower ones.',
    why: 'Models need numbers, and for ordered categories a single integer column captures the most important information — the order — compactly. Tree models can then split "tier ≥ Gold", and linear models can learn a steady trend across levels. One-hot encoding would instead throw away the order and multiply the number of columns.',
    how: [
      'Write the true order explicitly, e.g. `[["Low", "Medium", "High"]]`.',
      'Create `OrdinalEncoder(categories=order)`; never rely on the default alphabetical order.',
      'Set `handle_unknown="use_encoded_value", unknown_value=-1` so unseen levels in production do not crash.',
      'Fit on training data (inside a Pipeline/ColumnTransformer) and transform train and test.',
      'For linear models, check that equal steps make sense; if not, consider one-hot or a custom mapping (e.g. 0, 1, 3).',
    ],
    whenToUse: [
      'Clearly ordered categories: sizes, ratings, education level, severity, income bands',
      'Tree-based models (order is used naturally in splits)',
      'You want a compact single column instead of many dummies',
    ],
    whenToAvoid: [
      'Nominal categories (city, brand) with linear, KNN or SVM models — the numbers invent a false order and distance',
      'When gaps between levels are very unequal and you use a linear model',
    ],
    pros: [
      'One column per feature — compact and fast',
      'Preserves real order, which models can exploit',
      'Easy to interpret ("each step up in tier adds X")',
    ],
    cons: [
      'Assumes equal spacing between levels for linear models',
      'Wrong if the column is not truly ordered',
      'Unknown categories need explicit handling',
    ],
    example: 'A Hyderabad hospital predicts length of stay using `triage_level` (Minor, Moderate, Serious, Critical). Encoding as 0–3 lets a gradient-boosting model split "triage ≥ Serious" in one step; median stay rises from 1 day (Minor) to 9 days (Critical), a monotonic pattern the encoding preserves.',
    code: String.raw`import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

train = pd.DataFrame({"triage": ["Minor", "Serious", "Moderate", "Critical", "Minor"],
                      "size":   ["M", "L", "S", "XL", "M"]})
test = pd.DataFrame({"triage": ["Moderate", "Unknown"], "size": ["S", "XXL"]})

order = [["Minor", "Moderate", "Serious", "Critical"], ["S", "M", "L", "XL"]]
enc = OrdinalEncoder(categories=order,
                     handle_unknown="use_encoded_value", unknown_value=-1)
enc.fit(train)
print("Train encoded:\n", enc.transform(train))
print("Test encoded (unknown -> -1):\n", enc.transform(test))

# What goes wrong with the default alphabetical order:
bad = OrdinalEncoder().fit(train[["triage"]])
print("Alphabetical categories:", bad.categories_[0].tolist())`,
    output: 'Training rows map Minor→0 … Critical→3 and S→0 … XL→3. The test row with "Unknown"/"XXL" becomes -1 instead of crashing. The last line shows the default alphabetical order (Critical, Minor, Moderate, Serious) — which would scramble the real ranking.',
    pitfalls: [
      'Forgetting `categories=` so the order becomes alphabetical.',
      'Using `LabelEncoder` on features — it is designed for the target `y`, takes one column at a time and has no unknown handling.',
      'Encoding unknowns as -1 for a linear model, which then treats "unknown" as "below the lowest level".',
    ],
    related: ['ordinal-features', 'label-encoding', 'one-hot-encoding', 'column-transformer', 'decision-tree'],
    next: ['column-transformer', 's4'],
    nextText: 'Combine this encoder with the ones for your other columns in a ColumnTransformer, then move on to feature engineering.',
  },

  'dec-cardinality': {
    summary: 'For nominal categories, choose one-hot when there are few distinct values and a high-cardinality encoder when there are hundreds or more.',
    simple: 'Cardinality means "how many different values does this column have?". Payment mode might have 5; pincode might have 19,000. One-hot encoding creates one new column per value, which is perfect for 5 values and a disaster for 19,000.',
    why: 'One-hot encoding a high-cardinality column creates a huge, very sparse matrix: slow to train, memory-hungry and easy to overfit because most columns are 1 for only a handful of rows. Low-cardinality columns, on the other hand, are best handled by one-hot because it is simple, lossless and has no leakage risk.',
    how: [
      'Count distinct values on the training set: `X_train[col].nunique()`.',
      'Look at the frequency distribution: are there a few big categories and a long tail of rare ones?',
      'Roughly ≤ 15 values (or ≤ ~30 with plenty of rows) → one-hot encoding.',
      'Hundreds or more values → high-cardinality encoders (target, frequency/count, hashing, binary, or group rare values first).',
      'In between: one-hot with `min_frequency`/`max_categories` to bundle the rare tail into an "infrequent" column.',
      'Also consider the model: linear models tolerate wide sparse one-hot better than KNN does.',
    ],
    example: 'A fintech fraud model has `device_os` (4 values) and `merchant_id` (45,000 values). `device_os` is one-hot encoded into 4 columns. One-hot on `merchant_id` would add 45,000 columns, most seen fewer than 5 times, so it goes to target encoding with cross-fitting.',
    pitfalls: [
      'Counting cardinality on the full dataset (including test) rather than the training data.',
      'Ignoring growth: a column with 12 values today (e.g. product line) may have 200 next year.',
    ],
    related: ['unique-values-cardinality', 'one-hot-encoding', 'high-cardinality-handling', 'target-encoding', 'rare-category-grouping'],
    next: ['one-hot-encoding', 's3-highcard'],
  },

  'one-hot-encoding': {
    summary: 'Create one 0/1 column per category so nominal values become numbers without any fake order; use handle_unknown="ignore" for safety.',
    simple: 'One-hot encoding turns a column like `payment = UPI / Card / COD` into three columns: `payment_UPI`, `payment_Card`, `payment_COD`. Each row has a 1 in exactly one of them and 0 elsewhere. No category is "bigger" than another, so the model cannot learn a false order.',
    why: 'Nominal categories have no order or distance, but most models compute weighted sums or distances. One-hot encoding gives each category its own independent switch, so a linear model learns a separate coefficient per category and a distance-based model sees every pair of categories as equally different.',
    how: [
      'Create `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (keep the default sparse output for wide data).',
      'Fit on training data: the encoder records the list of categories it has seen (`categories_`).',
      'Transform: each row gets a 1 in the column of its category and 0 elsewhere.',
      'At prediction time an unseen category becomes all zeros instead of raising an error (that is what `handle_unknown="ignore"` does).',
      'For un-regularised linear regression, add `drop="first"` (or `"if_binary"`) to avoid the dummy-variable trap: the columns always sum to 1, which duplicates the intercept.',
      'Optionally bundle rare categories with `min_frequency=` or `max_categories=` into a single "infrequent" column.',
    ],
    whenToUse: [
      'Nominal columns with a small number of categories (roughly ≤ 15)',
      'Linear models, logistic regression, SVM, KNN and neural networks',
      'When you need a lossless, leakage-free encoding that is easy to explain',
    ],
    whenToAvoid: [
      'High-cardinality columns (hundreds+ values) — too many sparse columns',
      'Ordered categories where the order matters (use ordinal encoding)',
      'Tree boosting libraries with native categorical support, where one-hot is usually slower and weaker',
    ],
    pros: [
      'No false order or distance between categories',
      'No leakage: it never looks at the target',
      'Easy to interpret: one coefficient per category',
      'Handles unseen categories safely with `handle_unknown="ignore"`',
    ],
    cons: [
      'Number of columns grows with the number of categories',
      'Very sparse data for rare categories; can overfit them',
      'Trees need many splits to use many dummy columns',
    ],
    math: {
      formulas: [
        { label: 'One-hot vector for category k of K', tex: String.raw`\mathbf{e}_k = (0,\dots,0,\underbrace{1}_{k},0,\dots,0) \in \{0,1\}^K` },
        { label: 'Why the dummy-variable trap happens', tex: String.raw`\sum_{k=1}^{K} x_{ik} = 1 \quad \text{for every row } i \;\Rightarrow\; \text{columns are collinear with the intercept}` },
      ],
      symbols: [['K', 'number of distinct categories'], [String.raw`x_{ik}`, 'value (0 or 1) of dummy column k for row i']],
      notes: 'Dropping one column (drop="first") leaves K−1 columns; the dropped category becomes the baseline absorbed by the intercept. Regularised models (Ridge, default LogisticRegression) do not need this.',
    },
    example: 'A Chennai insurer predicts claim amount with `vehicle_type` (Hatchback, Sedan, SUV, Two-wheeler). One-hot gives 4 columns; in an OLS model with `drop="first"`, the coefficients read "SUV claims are ₹18,400 higher than Hatchback claims, all else equal" — a direct, explainable statement for the pricing team.',
    code: String.raw`import pandas as pd
from sklearn.preprocessing import OneHotEncoder

train = pd.DataFrame({"payment": ["UPI", "Card", "COD", "UPI", "Card"]})
test = pd.DataFrame({"payment": ["COD", "Wallet"]})   # "Wallet" never seen in training

enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
enc.fit(train)
print("Columns:", enc.get_feature_names_out().tolist())
print("Test encoded:\n", enc.transform(test))

# For an un-regularised linear model: drop one column to avoid the dummy-variable trap
enc_drop = OneHotEncoder(drop="first", sparse_output=False).fit(train)
print("With drop='first':", enc_drop.get_feature_names_out().tolist())

# Bundle rare categories into one 'infrequent' column
big = pd.DataFrame({"city": ["Delhi"] * 50 + ["Mumbai"] * 40 + ["Agra", "Ooty", "Kochi"]})
enc_rare = OneHotEncoder(min_frequency=5, sparse_output=False).fit(big)
print("With min_frequency=5:", enc_rare.get_feature_names_out().tolist())`,
    output: 'Columns are sorted alphabetically: payment_COD, payment_Card, payment_UPI. "COD" becomes [1, 0, 0]; the unseen "Wallet" becomes [0, 0, 0] instead of crashing. With drop="first" one column (COD) is removed and acts as the baseline. With min_frequency=5, Agra/Ooty/Kochi are merged into a single `city_infrequent_sklearn` column.',
    pitfalls: [
      'Using `pd.get_dummies` separately on train and test — the columns can differ (a category missing from test means a missing column). Use a fitted OneHotEncoder instead.',
      'Forgetting `handle_unknown="ignore"` and getting a crash in production on the first new category.',
      'Applying `drop="first"` with tree models or regularised models where it is unnecessary and can make importance harder to read.',
      'One-hot encoding an ID column with thousands of values.',
    ],
    related: ['nominal-features', 'dec-cardinality', 'rare-category-grouping', 'multicollinearity', 'column-transformer', 'logistic-regression'],
    next: ['column-transformer', 's4'],
    nextText: 'Wire the encoder into a ColumnTransformer with your numeric steps, then continue to feature engineering.',
  },

  's3-highcard': {
    summary: 'Encoders for columns with hundreds or thousands of categories: target, frequency, count, binary, hashing, and rare-category grouping.',
    simple: 'When a column like `merchant_id` or `pincode` has thousands of values, one-hot would create thousands of columns. These encoders squeeze such columns into one or a few numeric columns, each with a different trade-off between information kept, leakage risk and collisions.',
    related: ['high-cardinality-handling', 'target-encoding', 'frequency-encoding', 'hash-encoding', 'rare-category-grouping'],
    next: ['high-cardinality-handling'],
  },

  'high-cardinality-handling': {
    summary: 'How to choose and combine strategies (rare grouping, target, frequency, hashing, binary) for columns with very many categories.',
    simple: 'A high-cardinality column has so many distinct values that most of them appear only a few times. The trick is to describe each category with a small number of useful numbers — how often it appears, what its average outcome is, or a compact code — instead of a column per category.',
    why: 'High-cardinality columns are often the most predictive (a specific merchant, store or doctor), but the naive encodings fail: one-hot explodes the width and overfits rare values, and ordinal codes invent a fake order. Choosing the wrong replacement can also leak the target (naive target means) or merge unrelated categories (hash collisions).',
    how: [
      'Profile the column: number of distinct values, and how many rows the rarest 80% of categories cover.',
      'Group the rare tail first (e.g. categories with < 20 rows → "Other"); this alone often fixes the problem.',
      'If the category\'s relationship to the target matters most, use target encoding with cross-fitting (sklearn `TargetEncoder`).',
      'If popularity is what matters (e.g. busy vs quiet stores), add frequency or count encoding.',
      'If categories are unbounded or arrive in a stream (new IDs daily), use hashing with a fixed number of columns.',
      'If you need a compact, target-free code for a tree model, binary encoding is an option.',
      'Compare options with cross-validation, keeping every encoder inside the Pipeline.',
    ],
    whenToUse: [
      'IDs and codes: merchant, store, product, pincode, doctor, employer',
      'Columns with a long tail of rare values',
      'Models that do not have native categorical support',
    ],
    whenToAvoid: [
      'Fewer than ~15 categories — plain one-hot is simpler and lossless',
      'The ID is unique per row (e.g. order_id) — it carries no generalisable pattern; drop it',
    ],
    pros: [
      'Keeps predictive information from very granular columns',
      'Keeps the feature matrix small and training fast',
      'Several encoders can be combined (e.g. target + count)',
    ],
    cons: [
      'Each method loses some information or adds risk (leakage, collisions)',
      'Needs careful validation to avoid over-optimistic scores',
      'Harder to explain than one-hot',
    ],
    example: 'A Mumbai quick-commerce company predicts delivery delay with `store_id` (1,800 stores). 1,200 stores have fewer than 30 orders in the training month. The team groups those into "small_store", target-encodes the remaining 600 with cross-fitting and adds a `store_order_count` column — MAE drops from 6.1 to 5.2 minutes versus dropping the column.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
# Zipf-like store popularity: a few big stores, a long tail of tiny ones
stores = rng.zipf(1.6, 20000) % 1800
df = pd.DataFrame({"store_id": "S" + pd.Series(stores).astype(str)})

counts = df["store_id"].value_counts()
print("Distinct stores:", counts.size)
print("Stores with < 20 rows:", (counts < 20).sum())
print(f"Share of rows covered by top 50 stores: {counts.head(50).sum() / len(df):.1%}")
print("One-hot would create", counts.size, "columns")`,
    output: 'Prints about 630 distinct stores, roughly 590 of which have fewer than 20 rows, while the top 50 stores cover about 93% of all rows. This long-tail shape is exactly why one-hot is a poor choice and rare grouping + target/count encoding works well.',
    pitfalls: [
      'Target-encoding with plain per-category means computed on the full training set — leaks the target and inflates validation scores.',
      'Keeping unique-per-row IDs as features; the model memorises them.',
      'Choosing hashing with too few columns, causing many collisions.',
    ],
    related: ['unique-values-cardinality', 'target-encoding', 'count-encoding', 'hash-encoding', 'rare-category-grouping', 'binary-encoding'],
    next: ['rare-category-grouping', 'target-encoding'],
    nextText: 'Start by grouping the rare tail, then try target encoding as the strongest single encoder.',
  },

  'target-encoding': {
    summary: 'Replace each category with a smoothed average of the target for that category, computed with cross-fitting to avoid leakage.',
    simple: 'Target encoding (also called mean encoding) replaces a category with "what usually happens for this category". For fraud, merchant X becomes its historical fraud rate; for price prediction, locality Y becomes its average price. Because the raw average is unreliable for rare categories, it is pulled towards the overall average ("smoothing").',
    why: 'High-cardinality columns are often very predictive, but one-hot is too wide. Target encoding packs that predictive information into a single number. The danger is leakage: if a row\'s own target is used to compute its encoding, the feature "contains the answer", and the model looks far better in validation than it will in production. Cross-fitting solves this.',
    how: [
      String.raw`Compute the global mean of the target, $\bar y$.`,
      String.raw`For each category c, compute its count $n_c$ and its target mean $\bar y_c$.`,
      String.raw`Blend them: categories with many rows keep their own mean; rare ones are pulled towards $\bar y$ (smoothing, see formula).`,
      'Cross-fitting: split the training data into K folds; encode each fold using statistics computed on the other K−1 folds, so a row never sees its own target.',
      'sklearn `TargetEncoder` (≥ 1.3) does this automatically in `fit_transform` (default `cv=5`, `smooth="auto"`).',
      'For the test set / production, use `transform`, which applies statistics learned from the full training data.',
      'Unseen categories get the global mean.',
    ],
    whenToUse: [
      'High-cardinality nominal columns (merchant, pincode, product, employer)',
      'Linear models and other models without native categorical support',
      'When the category–target relationship is strong and stable over time',
    ],
    whenToAvoid: [
      'Small datasets where even smoothed means are noisy',
      'Time-dependent problems unless the encoding uses only past data (expanding means)',
      'When you cannot guarantee the encoder is fitted inside the CV loop / pipeline',
    ],
    pros: [
      'One column per feature, regardless of the number of categories',
      'Often the most predictive encoding for high-cardinality data',
      'Handles unseen categories gracefully (global mean)',
    ],
    cons: [
      'Leakage risk if done naively',
      'Loses within-category variation and interactions',
      'Depends on the target — must be recomputed when the target definition changes',
    ],
    math: {
      formulas: [
        { label: 'Smoothed target encoding (m-estimate)', tex: String.raw`\text{enc}(c) = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}` },
        { label: 'sklearn smooth="auto" (empirical Bayes)', tex: String.raw`\text{enc}(c) = \lambda_c\,\bar y_c + (1-\lambda_c)\,\bar y,\qquad \lambda_c = \frac{n_c}{n_c + \sigma_c^2/\tau^2}` },
      ],
      symbols: [
        [String.raw`n_c`, 'number of training rows in category c'],
        [String.raw`\bar y_c`, 'mean target within category c'],
        [String.raw`\bar y`, 'global mean target'],
        ['m', 'smoothing strength: how many "virtual" rows of the global mean to add'],
        [String.raw`\sigma_c^2`, 'variance of the target within category c'],
        [String.raw`\tau^2`, 'variance of the target over the whole training set'],
      ],
      notes: 'A category seen once with target 1 would get encoding 1.0 without smoothing; with m = 10 and a global rate of 0.05 it gets (1 + 0.5)/11 ≈ 0.14. Noisy categories (high within-category variance) are shrunk more under smooth="auto".',
    },
    example: 'A UPI fraud model has `merchant_id` with 30,000 merchants and a 0.4% overall fraud rate. A merchant with 2 transactions, 1 fraudulent, would get a naive encoding of 50% — absurd. With smoothing m = 100 it becomes (1 + 0.4)/102 ≈ 1.4%. With cross-fitting, validation AUC is 0.88 and production AUC 0.87; the naive version showed 0.97 in validation and 0.81 in production.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
n = 5000
merchant = rng.integers(0, 1500, n)                 # 1,500 merchants, ~3 rows each
risky = merchant < 150                              # 10% of merchants are risky
y = (rng.random(n) < np.where(risky, 0.30, 0.05)).astype(int)
X = pd.DataFrame({"merchant_id": "M" + pd.Series(merchant).astype(str)})

# Naive (leaky): per-merchant mean computed on ALL rows incl. the row itself
naive = X["merchant_id"].map(pd.Series(y).groupby(X["merchant_id"]).mean())
leaky = cross_val_score(LogisticRegression(), naive.to_frame(), y, cv=5, scoring="roc_auc")

# Correct: TargetEncoder cross-fits inside each CV training fold
pipe = make_pipeline(TargetEncoder(target_type="binary", random_state=42), LogisticRegression())
honest = cross_val_score(pipe, X, y, cv=5, scoring="roc_auc")

print(f"Leaky naive target mean  ROC-AUC: {leaky.mean():.3f}")
print(f"Cross-fitted TargetEncoder ROC-AUC: {honest.mean():.3f}")`,
    output: 'The leaky version scores a much higher ROC-AUC (often 0.85+) because each row\'s own label is baked into its feature. The cross-fitted TargetEncoder gives a lower, honest score (around 0.6) that reflects what you would actually get on new data.',
    pitfalls: [
      'Calling `TargetEncoder().fit(X_train, y).transform(X_train)` — this skips cross-fitting; always use `fit_transform` on training data.',
      'Computing category means before the train/test split.',
      'Using future targets in time-series data — use only past rows (expanding mean shifted by one period).',
      'No smoothing, so categories with 1–2 rows get extreme values the model trusts.',
    ],
    related: ['data-leakage', 'high-cardinality-handling', 'cross-validation', 'catboost', 'count-encoding', 'kfold'],
    next: ['column-transformer', 'data-leakage'],
    nextText: 'Place the encoder in a ColumnTransformer and double-check the leakage rules that make target encoding safe.',
  },

  'frequency-encoding': {
    summary: 'Replace each category with the fraction of training rows it appears in, so popular and rare categories become distinguishable numbers.',
    simple: 'Frequency encoding replaces a category with how common it is — its share of the training data. If 12% of orders come from Bengaluru, every "Bengaluru" becomes 0.12. It does not use the target at all, so it cannot leak the answer.',
    why: 'Popularity is often predictive by itself: a frequently used device is probably legitimate, a rarely seen browser could be a bot, and a busy store has different delays than a quiet one. Frequency encoding gives the model that signal in one column, without the width of one-hot or the leakage risk of target encoding.',
    how: [
      'On the training data, compute `freq = X_train[col].value_counts(normalize=True)`.',
      'Map each category to its frequency: `X[col].map(freq)`.',
      'Map unseen categories in test/production to 0 (or a small value), since they were never seen.',
      'Optionally add it alongside another encoding (e.g. target encoding) rather than replacing it.',
      'Wrap it in a `FunctionTransformer` or custom transformer so it is learned from training data only.',
    ],
    whenToUse: [
      'High-cardinality columns where popularity matters (devices, merchants, products)',
      'Fraud and anomaly problems: rare values are suspicious',
      'As a cheap, leakage-free companion feature to target encoding',
    ],
    whenToAvoid: [
      'When different categories share the same frequency but behave very differently — they become indistinguishable',
      'Low-cardinality columns where one-hot keeps more information',
    ],
    pros: [
      'One column, no leakage, very fast',
      'Naturally handles high cardinality and unseen values',
      'Meaningful for both trees and linear models',
    ],
    cons: [
      'Collisions: categories with equal frequency get the same value',
      'Frequencies can drift over time, so the feature must be refreshed',
      'Ignores any category-specific effect not explained by popularity',
    ],
    math: {
      formulas: [{ label: 'Frequency of category c', tex: String.raw`\text{freq}(c) = \frac{n_c}{N}` }],
      symbols: [[String.raw`n_c`, 'training rows with category c'], ['N', 'total training rows']],
      notes: 'Frequency is simply count divided by N, so it is comparable across datasets of different sizes.',
    },
    example: 'A card-fraud team encodes `device_model` (8,000 models) by frequency on the training month. Fraud rate is 3.1% for devices with frequency < 0.0001 versus 0.2% for devices above 0.01, so this single column becomes one of the top-5 features.',
    code: String.raw`import pandas as pd

train = pd.DataFrame({"device": ["iPhone14", "Redmi9", "Redmi9", "GalaxyA5", "Redmi9",
                                 "iPhone14", "OldPhoneX", "GalaxyA5", "Redmi9", "iPhone14"]})
test = pd.DataFrame({"device": ["Redmi9", "OldPhoneX", "BrandNew1"]})

freq = train["device"].value_counts(normalize=True)   # learned on TRAIN only
print("Frequency table:\n", freq)

train["device_freq"] = train["device"].map(freq)
test["device_freq"] = test["device"].map(freq).fillna(0.0)  # unseen -> 0
print(test)`,
    output: 'Redmi9 = 0.4, iPhone14 = 0.3, GalaxyA5 = 0.2, OldPhoneX = 0.1. In the test set Redmi9 → 0.4, OldPhoneX → 0.1 and the never-seen BrandNew1 → 0.0, a value the model can treat as "very rare".',
    pitfalls: [
      'Computing frequencies on train + test together (subtle leakage of test distribution).',
      'Forgetting to fill unseen categories, producing NaN at prediction time.',
      'Relying on frequency alone when several big categories have similar counts.',
    ],
    related: ['count-encoding', 'target-encoding', 'high-cardinality-handling', 'rare-category-grouping', 'anomaly-detection'],
    next: ['count-encoding', 'column-transformer'],
    nextText: 'Count encoding is the raw-count twin of this method; then combine your encoders in a ColumnTransformer.',
  },

  'count-encoding': {
    summary: 'Replace each category with the number of training rows that contain it — the raw-count version of frequency encoding.',
    simple: 'Count encoding is frequency encoding without dividing by the total. If store S17 appears 4,200 times in the training data, every S17 becomes 4,200. It tells the model how "big" or "established" a category is.',
    why: 'Counts carry real business meaning — how many orders a store handled, how many loans a branch issued, how many times a customer used a device. Unlike frequencies, raw counts are directly readable by business users. Like frequency encoding, it never touches the target, so it is leakage-free.',
    how: [
      'Compute counts on the training data: `counts = X_train[col].value_counts()`.',
      'Map: `X[col].map(counts)`; set unseen categories to 0.',
      'If counts are very skewed (a few categories with millions), apply `log1p` so the scale is manageable for linear models.',
      'For time-based problems, compute counts only over the past window (e.g. orders in the last 30 days) to avoid using the future.',
      'Category-encoders\' `CountEncoder` packages these steps as a sklearn-compatible transformer.',
    ],
    whenToUse: [
      'Popularity/volume is a meaningful signal (store size, customer activity)',
      'Tree models, which are insensitive to the scale of counts',
      'Datasets of fixed size where counts are comparable between train and production',
    ],
    whenToAvoid: [
      'Training and production datasets differ a lot in size — counts are not comparable (use frequency instead)',
      'Many categories with identical counts that behave differently',
    ],
    pros: [
      'Interpretable in business terms',
      'One column, no leakage, trivial to compute',
      'Works well in tree models',
    ],
    cons: [
      'Scale depends on dataset size; must be recomputed or normalised for production',
      'Skewed values may need a log transform for linear models',
      'Collisions between equally sized categories',
    ],
    example: 'A two-wheeler loan company in Lucknow adds `dealer_loan_count` (loans issued by the dealer in the training year). Dealers with fewer than 20 loans have a 9% default rate vs 3% for dealers with over 500 — the count gives the model a reliable "dealer maturity" signal.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dealers = rng.choice(["D01", "D02", "D03", "D04", "D05"], size=1000, p=[0.5, 0.3, 0.15, 0.04, 0.01])
train = pd.DataFrame({"dealer": dealers})
test = pd.DataFrame({"dealer": ["D01", "D05", "D99"]})

counts = train["dealer"].value_counts()          # learned on TRAIN only
train["dealer_count"] = train["dealer"].map(counts)
test["dealer_count"] = test["dealer"].map(counts).fillna(0).astype(int)
test["dealer_count_log"] = np.log1p(test["dealer_count"])

print(counts)
print(test)`,
    output: 'Counts are roughly D01 ≈ 500, D02 ≈ 300, D03 ≈ 150, D04 ≈ 40, D05 ≈ 10. In the test set D01 and D05 get their training counts, the unseen D99 gets 0, and the log column compresses the large range for linear models.',
    pitfalls: [
      'Training on a year of data but scoring with counts from a single day — the scales do not match.',
      'Counting rows across train and test together.',
      'Using lifetime counts in a time-series problem, which includes future rows.',
    ],
    related: ['frequency-encoding', 'target-encoding', 'aggregation-features', 'log-transform', 'high-cardinality-handling'],
    next: ['column-transformer', 's4'],
    nextText: 'Combine the count feature with your other encoders, then move on to feature engineering.',
  },

  'binary-encoding': {
    summary: 'Give each category an integer id, write it in binary, and use each bit as a column — about log2(K) columns instead of K.',
    simple: 'Binary encoding first numbers the categories 1, 2, 3, … and then writes each number in binary. Category 5 becomes 1-0-1, so it uses three columns. With 1,000 categories you need only 10 columns instead of 1,000 one-hot columns.',
    why: 'It is a compromise between one-hot (too wide) and ordinal codes (fake order in a single column). It keeps the feature count tiny without looking at the target, so there is no leakage risk.',
    how: [
      'Assign each category an integer id (ordinal codes, usually by order of appearance).',
      'Convert each id to binary.',
      String.raw`Create one column per bit: $\lceil \log_2(K+1) \rceil$ columns for K categories.`,
      'Use `category_encoders.BinaryEncoder`, which handles unknown and missing values.',
    ],
    whenToUse: [
      'Hundreds to thousands of categories with tree models',
      'Memory is tight and you want a target-free encoding',
    ],
    whenToAvoid: [
      'Linear or distance-based models — categories that share bits look artificially similar',
      'When interpretability matters; individual bit columns are meaningless',
    ],
    pros: ['Very compact: about log2(K) columns', 'No target leakage', 'Handles high cardinality cheaply'],
    cons: [
      'Bits mix unrelated categories (ids 4 and 5 share two bits by accident)',
      'Not interpretable',
      'Usually beaten by target encoding or native categorical support in accuracy',
    ],
    math: {
      formulas: [{ label: 'Number of columns', tex: String.raw`d = \lceil \log_2(K+1) \rceil` }],
      symbols: [['K', 'number of categories'], ['d', 'number of binary columns']],
      notes: 'The +1 reserves code 0 (all zeros) for missing/unknown values in category_encoders.',
    },
    example: 'A logistics firm has `origin_pincode` with 6,000 values. Binary encoding needs ⌈log2(6001)⌉ = 13 columns. Their random forest trains in 40 seconds instead of 12 minutes with one-hot, with a similar score.',
    code: String.raw`import pandas as pd
import category_encoders as ce

df = pd.DataFrame({"city": ["Delhi", "Pune", "Agra", "Surat", "Kochi", "Delhi", "Patna"]})
enc = ce.BinaryEncoder(cols=["city"])
out = enc.fit_transform(df)
print(pd.concat([df, out], axis=1))
print("Categories:", df["city"].nunique(), "-> columns:", out.shape[1])`,
    output: 'Six cities become 3 bit columns (city_0, city_1, city_2). Each city gets a unique bit pattern, and both "Delhi" rows share the same pattern.',
    pitfalls: [
      'Using binary encoding with a linear model and reading the bit coefficients as meaningful.',
      'Assuming it is always better than one-hot — for ≤ 15 categories, one-hot is simpler and lossless.',
    ],
    related: ['one-hot-encoding', 'hash-encoding', 'ordinal-encoding', 'high-cardinality-handling'],
    next: ['column-transformer'],
    nextText: 'Add the encoder to your ColumnTransformer like any other.',
  },

  'hash-encoding': {
    summary: 'Hash each category name into one of a fixed number of columns (the hashing trick); no vocabulary needed, but different categories can collide.',
    simple: 'The hashing trick runs each category name through a hash function, which turns any string into a number, and uses that number (modulo the number of columns) to decide which column gets a 1. You choose the number of columns in advance, say 1,024, and never need to store a list of categories.',
    why: 'In streaming or very large systems new categories appear every day (new merchants, new URLs). A fitted encoder would need retraining to know about them; a hash encoder handles any string immediately and uses fixed memory.',
    how: [
      'Pick the number of output columns m (e.g. $2^{10}$ = 1,024 or $2^{18}$).',
      'For each value, compute a hash h(value) and the column index h(value) mod m.',
      'Put +1 there (sklearn `FeatureHasher` uses a second hash for the sign, ±1, so collisions tend to cancel out on average).',
      'Use `FeatureHasher(n_features=m, input_type="string")`; it is stateless, so `fit` learns nothing.',
      'Increase m if collisions hurt accuracy.',
    ],
    whenToUse: [
      'Huge or ever-growing category sets (IDs, URLs, user agents)',
      'Online/streaming learning where no fixed vocabulary is possible',
      'Memory-constrained systems',
    ],
    whenToAvoid: [
      'You need to explain which category drove a prediction — hashing is not reversible',
      'Low cardinality, where one-hot has no collisions and is just as small',
    ],
    pros: ['Fixed memory regardless of cardinality', 'Handles unseen categories automatically', 'Stateless and fast; works with `partial_fit`'],
    cons: [
      'Collisions: unrelated categories can share a column',
      'Not interpretable or invertible',
      'Choosing m is a trade-off between memory and collisions',
    ],
    math: {
      formulas: [
        { label: 'Column index', tex: String.raw`j(c) = h(c) \bmod m` },
        { label: 'Expected colliding pairs (K categories, m columns)', tex: String.raw`\mathbb{E}[\text{collisions}] \approx \frac{K(K-1)}{2m}` },
      ],
      symbols: [['h', 'hash function (sklearn uses MurmurHash3)'], ['m', 'number of output columns'], ['K', 'number of distinct categories']],
      notes: 'With K = 10,000 merchants and m = 2^20 ≈ 1 million columns you expect about 48 colliding pairs — negligible. With m = 1,024 almost every column is shared.',
    },
    example: 'An ad-tech startup scores 50 million impressions a day with `publisher_domain` (2 million+ values, hundreds new daily). FeatureHasher with $2^{20}$ columns and SGDClassifier with `partial_fit` lets the model learn continuously without ever rebuilding a vocabulary.',
    code: String.raw`from sklearn.feature_extraction import FeatureHasher

domains = [["news.example.in"], ["cricket.example.com"], ["recipes.example.in"], ["news.example.in"]]
hasher = FeatureHasher(n_features=8, input_type="string")
X = hasher.transform(domains).toarray()
print(X)

# Measure collisions as the number of columns grows
cats = [[f"merchant_{i}"] for i in range(1000)]
for m in [64, 1024, 2**16]:
    cols = FeatureHasher(n_features=m, input_type="string").transform(cats).nonzero()[1]
    print(f"m={m:>6}: distinct columns used = {len(set(cols))} of 1000 categories")`,
    output: 'Each domain becomes a vector of length 8 with a single ±1; identical domains get identical rows. In the collision test, with m = 64 the 1,000 merchants share only 64 columns (heavy collisions); with m = 1,024 roughly 630 distinct columns are used; with m = 65,536 almost all 1,000 get their own column.',
    pitfalls: [
      'Choosing m far smaller than the number of categories and wondering why accuracy drops.',
      'Expecting to recover which category a column represents — hashing is one-way.',
    ],
    related: ['binary-encoding', 'one-hot-encoding', 'online-learning', 'high-cardinality-handling', 'bag-of-words'],
    next: ['column-transformer', 'online-learning'],
    nextText: 'Use it inside a ColumnTransformer, or pair it with online learning for streaming data.',
  },

  'rare-category-grouping': {
    summary: 'Merge categories that appear fewer than a threshold number of times into a single "Other" category before encoding.',
    simple: 'If a column has a handful of big categories and hundreds of tiny ones, the tiny ones do not have enough examples for the model to learn anything reliable. Grouping them into one "Other" bucket gives the model one sensible, well-populated category instead of hundreds of noisy ones.',
    why: 'Rare categories cause overfitting (the model memorises a category seen 3 times), widen one-hot matrices, and produce extreme target-encoding values. They are also the categories most likely to be missing from the test set or replaced by new ones in production. Grouping them stabilises every downstream encoder.',
    how: [
      'Count categories on the training data only.',
      'Choose a threshold: an absolute count (e.g. < 30 rows) or a share (e.g. < 1% of rows).',
      'Replace categories below the threshold — and unseen categories at prediction time — with "Other".',
      'With OneHotEncoder you can do this directly: `min_frequency=30` or `max_categories=20` creates an "infrequent" column.',
      'Check that the "Other" group behaves reasonably (e.g. its target rate) and tune the threshold with cross-validation.',
    ],
    whenToUse: [
      'Long-tailed categorical columns before one-hot or target encoding',
      'HistGradientBoosting with more than 255 categories',
      'Columns where new categories keep appearing in production',
    ],
    whenToAvoid: [
      'A rare category is known to be important (e.g. a specific high-risk merchant flagged by experts)',
      'Every category already has plenty of rows',
    ],
    pros: ['Reduces overfitting and dimensionality', 'Gives unseen categories a natural home', 'Simple and explainable'],
    cons: [
      'Throws away detail about the rare categories',
      'The "Other" bucket mixes very different categories',
      'The threshold is a hyperparameter to tune',
    ],
    example: 'A Jaipur e-commerce seller\'s `product_subcategory` column has 420 values; 350 of them have fewer than 25 orders and together cover only 6% of rows. Grouping them into "Other" leaves 71 categories — one-hot shrinks from 420 to 71 columns and validation F1 improves from 0.71 to 0.73.',
    code: String.raw`import pandas as pd
from sklearn.preprocessing import OneHotEncoder

train = pd.DataFrame({"subcat": ["Kurta"] * 40 + ["Saree"] * 30 + ["Shoes"] * 20 +
                                ["Bangles"] * 3 + ["Brooch"] * 2 + ["Turban"] * 1})
test = pd.DataFrame({"subcat": ["Saree", "Turban", "Umbrella"]})

# Manual grouping (learned on train)
counts = train["subcat"].value_counts()
keep = counts[counts >= 5].index
group = lambda s: s.where(s.isin(keep), "Other")
print("Train after grouping:", group(train["subcat"]).value_counts().to_dict())
print("Test after grouping :", group(test["subcat"]).tolist())

# Built into OneHotEncoder
enc = OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist", sparse_output=False)
enc.fit(train)
print(enc.get_feature_names_out().tolist())
print(enc.transform(test))`,
    output: 'Manual grouping keeps Kurta, Saree, Shoes and merges Bangles/Brooch/Turban into "Other" (6 rows); in the test set Turban and the unseen Umbrella both become "Other". The OneHotEncoder version produces the same idea automatically: three named columns plus `subcat_infrequent_sklearn`, and unseen values are routed into the infrequent column.',
    pitfalls: [
      'Computing the counts on the whole dataset instead of the training split.',
      'Using a threshold that puts 40% of rows into "Other", destroying signal.',
      'Forgetting to apply the same mapping in production, where rare values will appear more often.',
    ],
    related: ['high-cardinality-handling', 'one-hot-encoding', 'target-encoding', 'frequency-encoding', 'unique-values-cardinality'],
    next: ['target-encoding', 'one-hot-encoding'],
    nextText: 'After grouping, the remaining categories can be target-encoded or, if few enough, one-hot encoded.',
  },

  'label-encoding': {
    summary: 'LabelEncoder maps class labels of the TARGET y to 0…K−1; using it on nominal features invents a fake order.',
    simple: 'Label encoding assigns each class an integer: "churn/stay" → 1/0, or "cat/dog/bird" → 0/1/2. In scikit-learn, `LabelEncoder` is meant for the target column `y`. It is not meant for input features — for those, use OrdinalEncoder (ordered categories) or OneHotEncoder (unordered ones).',
    why: 'Some libraries and metrics expect the target as integers 0…K−1, and you need a reliable way to map predictions back to the original class names. For input features, however, integer codes tell a model that categories are ordered and evenly spaced ("Mumbai = 2 is between Delhi = 1 and Pune = 3"), which is false for nominal data and misleads linear and distance-based models.',
    how: [
      '`le = LabelEncoder().fit(y_train)` learns the sorted list of classes (`le.classes_`).',
      '`le.transform(y)` maps each label to its index in that list.',
      '`le.inverse_transform(pred)` maps model predictions back to the original names.',
      'Most sklearn classifiers accept string targets directly, so you often do not need it at all; it matters for XGBoost and some custom code.',
      'For features, use `OrdinalEncoder` (works on 2-D input, supports `categories=` and unknown handling).',
      'Integer codes for a nominal feature are tolerable only for tree models (which split on thresholds and can isolate codes with several splits) — and even then native categorical support or one-hot is usually better.',
    ],
    whenToUse: [
      'Encoding the target y for libraries that require integer classes (e.g. XGBoost)',
      'Mapping predicted class indices back to human-readable labels',
    ],
    whenToAvoid: [
      'Encoding nominal input features for linear models, SVM, KNN or neural networks',
      'Ordered features — use OrdinalEncoder with an explicit order (LabelEncoder sorts alphabetically)',
      'Inside a ColumnTransformer — LabelEncoder only accepts 1-D input and will break it',
    ],
    pros: ['Simple, reversible mapping for the target', 'Required format for some libraries', 'Keeps class names recoverable'],
    cons: [
      'Alphabetical order, not a meaningful one',
      'No handling of unseen labels (raises an error)',
      'Misleading when misused on features',
    ],
    example: 'A support-ticket router classifies tickets into "billing", "delivery", "refund" and "tech". XGBoost needs integer classes, so `LabelEncoder` maps them to 0–3; after prediction, `inverse_transform` turns class 2 back into "refund" for the routing system.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

# Correct use: the target
y = ["refund", "billing", "tech", "delivery", "refund"]
le = LabelEncoder().fit(y)
print("classes_:", le.classes_.tolist())
print("encoded y:", le.transform(y).tolist())
print("back to names:", le.inverse_transform([2, 0]).tolist())

# Misuse on a nominal feature: a linear model sees a fake order
city = pd.Series(["Delhi", "Mumbai", "Pune", "Delhi", "Mumbai", "Pune"])
price = np.array([10, 30, 12, 11, 29, 13])          # Mumbai is the expensive one
codes = LabelEncoder().fit_transform(city).reshape(-1, 1)   # Delhi=0, Mumbai=1, Pune=2
r2_codes = LinearRegression().fit(codes, price).score(codes, price)
onehot = pd.get_dummies(city).to_numpy(dtype=float)
r2_ohe = LinearRegression().fit(onehot, price).score(onehot, price)
print(f"R^2 with integer codes: {r2_codes:.2f}   R^2 with one-hot: {r2_ohe:.2f}")`,
    output: 'The classes are sorted alphabetically (billing=0, delivery=1, refund=2, tech=3), and [2, 0] maps back to ["refund", "billing"]. In the misuse demo the linear model can only draw a straight line through Delhi→Mumbai→Pune, so R² is near 0; one-hot lets each city have its own value and R² is about 1.00.',
    pitfalls: [
      'Looping `LabelEncoder` over feature columns — use OrdinalEncoder or OneHotEncoder instead.',
      'Fitting a new LabelEncoder on the test set, which may assign different codes to the same class.',
      'Assuming the codes follow business order (they are alphabetical).',
    ],
    related: ['ordinal-encoding', 'one-hot-encoding', 'target-variable-definition', 'xgboost', 'nominal-features'],
    next: ['dec-native-categorical', 'one-hot-encoding'],
    nextText: 'For your input features, go back to the encoding decision and pick a proper feature encoder.',
  },
};
