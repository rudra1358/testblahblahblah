export default {
  's5': {
    summary: 'Split the data so that model performance is measured on data the model has never seen — honestly, without leakage.',
    simple: "A model is only useful if it works on new data, so you must hold some data back to test it. This stage decides how: a simple train/test split, a train/validation/test split, or cross-validation (rotating which part is held out). The right scheme depends on whether the data is ordered in time, whether several rows belong to the same customer or patient, whether the classes are imbalanced, and how much data you have.",
    why: "Scores measured on training data are almost always too optimistic — a flexible model can memorise. Worse, a careless split (random split of time-ordered data, the same patient in train and test, scaling fitted on all rows) leaks information and produces scores that collapse in production. The split is the foundation every later number rests on; if it is wrong, model selection, tuning and the final report are all wrong.",
    how: [
      'Fix any duplicates and obvious leakage features first (stage 2–3 checks).',
      'Ask: is the data time-dependent? If yes, split by time — the past trains, the future tests.',
      'Ask: are several rows linked to the same entity (customer, patient, store)? If yes, split by group.',
      'Otherwise choose by task: stratified splits for classification (especially imbalanced), plain shuffled K-Fold for regression, repeated CV for very small datasets.',
      'Carve out a final test set and lock it away; use cross-validation or a validation set on the remaining data for model selection and tuning.',
      'Put every data-dependent preprocessing step (imputation, scaling, encoding, feature selection, resampling) inside a scikit-learn Pipeline so it is re-fitted on the training part of every split.',
      'Use nested CV (or a separate test set) when you need an unbiased estimate after hyperparameter tuning.',
      'Make the split reproducible (`random_state`) and document it.',
    ],
    pitfalls: [
      'Preprocessing (scaling, imputation, SMOTE, feature selection) on the full dataset before splitting.',
      'Random splits on time series or on data with repeated entities.',
      'Peeking at the test set repeatedly while tuning — it silently becomes a validation set.',
    ],
    related: ['why-split-data', 'fit-on-train-only', 'cross-validation', 'data-leakage', 'train-test-contamination'],
    next: ['why-split-data', 'dec-time-dependent', 's6'],
    nextText: 'Understand why splitting matters, walk through the splitting decisions, then move on to choosing algorithms in stage 6.',
  },

  's5-why': {
    summary: 'The two principles behind every split: test on unseen data, and learn every preprocessing step from training data only.',
    simple: "This group explains the reasons behind splitting and the single most important rule that keeps a split honest. Read “Why data splitting is necessary” first, then “Fit preprocessing on training data only” — the second is where most real-world leakage bugs come from.",
    related: ['data-leakage', 'sklearn-pipeline'],
    next: ['why-split-data', 'fit-on-train-only'],
  },

  'why-split-data': {
    summary: 'Splitting holds data back so you can estimate how the model performs on new, unseen data instead of on data it memorised.',
    simple: "If you test a student with the exact questions they practised, a perfect score proves only that they memorised the answers. Models are the same: a flexible model can fit its training data almost perfectly, including the noise. Splitting keeps some rows aside that the model never sees during training; its score on those rows estimates how it will do on tomorrow's customers. This estimate of performance on new data is called generalisation.",
    why: 'Training error systematically underestimates real error, and the gap grows with model flexibility. Without a held-out set you cannot detect overfitting, cannot fairly compare models, and cannot give the business a realistic performance number. Decisions like “ship the model” or “which of these five models is best” all depend on honest held-out scores.',
    how: [
      'Divide the rows into a training part (used to fit the model) and a held-out part (used only to evaluate).',
      'Fit the model and all preprocessing on the training part.',
      'Predict on the held-out part and compute the metric there.',
      'Compare training and held-out scores: a large gap signals overfitting.',
      'For model selection and tuning, use a separate validation set or cross-validation so the final test set stays untouched.',
      'Make sure the held-out data resembles future data (time order, unseen entities).',
    ],
    whenToUse: [
      'Every supervised learning project, without exception',
      'Comparing models or feature sets',
      'Reporting expected production performance to stakeholders',
    ],
    whenToAvoid: [
      'Never skip it entirely; only the method varies — very small datasets need cross-validation rather than a single small test set',
      'Purely descriptive analysis with no prediction (e.g. a one-off summary report) does not need a split',
    ],
    pros: [
      'Gives an honest estimate of real-world performance',
      'Detects overfitting',
      'Enables fair comparison between models',
    ],
    cons: [
      'Less data for training (mitigated by cross-validation)',
      'A single split gives a noisy estimate on small datasets',
      'Only honest if the split mimics how the model will be used',
    ],
    example: "A microfinance lender builds a default model on 8,000 loans. A deep decision tree scores 100% accuracy on its training data. On 2,000 held-out loans it scores 78% — barely better than the 76% majority baseline. Without the split, the team would have promised the credit committee a perfect model.",
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=2000, n_features=20, n_informative=5,
                           flip_y=0.15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

for depth in [3, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
    print(f"max_depth={str(depth):4s}  train acc = {tree.score(X_train, y_train):.3f}"
          f"  test acc = {tree.score(X_test, y_test):.3f}")`,
    output: 'The unlimited-depth tree reaches 1.000 training accuracy, but its test accuracy (about 0.75) is no better than the depth-3 tree\'s — the extra “perfection” was memorised noise (15% of labels were flipped on purpose). The depth-3 tree has similar train and test scores. The deep tree\'s training score is meaningless as a performance estimate; only the test score tells you how a model generalises.',
    pitfalls: [
      'Reporting training accuracy as model performance.',
      'Using the test set to choose hyperparameters, then reporting the same test score as unbiased.',
      'Splitting randomly when the future will look different (time drift, new customers).',
    ],
    related: ['fit-on-train-only', 'train-test-split', 'cross-validation', 'overfitting', 'generalization', 'train-vs-validation'],
    next: ['fit-on-train-only', 'dec-time-dependent'],
    nextText: 'Splitting only helps if nothing from the test part leaks into training — which is what fitting preprocessing on train only guarantees.',
  },

  'fit-on-train-only': {
    summary: 'Learn every data-dependent step (imputation, scaling, encoding, feature selection, resampling) on training data only — use Pipelines.',
    simple: "Preprocessing steps learn numbers from data: a scaler learns means and standard deviations, an imputer learns medians, a target encoder learns category averages, a feature selector learns which columns correlate with the target. If those numbers are computed on the whole dataset before splitting, the test rows have already influenced the training process. That is leakage. The fix is simple: fit preprocessing on the training part only and merely apply (transform) it to the test part. A scikit-learn `Pipeline` does this automatically, including inside every cross-validation fold.",
    why: 'Leakage through preprocessing makes offline scores optimistic — sometimes slightly (scaling), sometimes enormously (feature selection or target encoding on all rows can turn pure noise into “90% accuracy”). These bugs are invisible in the code review of a notebook and only show up when the model underperforms in production.',
    how: [
      'Split first (or define the CV scheme first); do not compute any statistic on the full data.',
      'Wrap all preprocessing plus the model in a `Pipeline` (with `ColumnTransformer` for mixed column types).',
      'Call `pipe.fit(X_train, y_train)` — each step is fitted on training rows only.',
      'Call `pipe.predict(X_test)` — each step only transforms the test rows with the learned parameters.',
      'Pass the whole pipeline to `cross_val_score` / `GridSearchCV`, so every fold re-fits preprocessing on its own training portion.',
      'For resampling such as SMOTE use `imblearn.pipeline.Pipeline`, so oversampling happens only on training folds.',
      'In production, save and load the fitted pipeline as one object so the same parameters are applied.',
    ],
    whenToUse: [
      'Always — any time preprocessing learns something from data',
      'Especially critical for feature selection, target encoding, resampling and imputation with model-based imputers',
    ],
    whenToAvoid: [
      'Stateless transforms (e.g. `np.log1p` of a column, extracting the weekday from a date) do not learn from data and can safely be applied before splitting — though putting them in the pipeline is still tidy',
      'Deterministic fixes based on domain rules (correcting a known unit error) can be done before splitting',
    ],
    pros: [
      'Eliminates a whole class of leakage bugs',
      'Pipelines make training and production preprocessing identical',
      'Works seamlessly with cross-validation and hyperparameter search',
    ],
    cons: [
      'Slightly more code and structure than ad-hoc preprocessing',
      'Custom steps need to follow the fit/transform interface',
      'Repeated re-fitting in CV costs extra compute',
    ],
    example: "A genomics start-up has 200 patients and 10,000 gene-expression features. Selecting the 50 genes most correlated with the disease on all 200 patients and then cross-validating gives 85% accuracy. Putting `SelectKBest` inside a Pipeline drops the CV score to 55% — the original 85% came from the selector seeing the test folds' labels.",
    code: String.raw`import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 5000))       # pure noise features
y = rng.integers(0, 2, 200)            # random labels: true accuracy is 50%
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

# WRONG: select features using all rows, then cross-validate
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)
wrong = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=cv)

# RIGHT: selection + scaling + model inside one Pipeline, re-fitted per fold
pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=20),
                     LogisticRegression(max_iter=1000))
right = cross_val_score(pipe, X, y, cv=cv)

print(f"Leaky CV accuracy:    {wrong.mean():.3f}")
print(f"Pipeline CV accuracy: {right.mean():.3f}  (true value ~0.5)")`,
    output: 'The leaky version reports a high accuracy (well above 0.7) on data that is pure noise, because the selector picked the 20 features that happen to correlate with the labels of all rows — including the test folds. The pipeline version reports a score close to 0.5 (chance level), which is the truth; small deviations from 0.5 are just noise from having only 200 rows.',
    pitfalls: [
      'Calling `scaler.fit_transform(X)` before `train_test_split`.',
      'Applying SMOTE or other oversampling before splitting or outside the CV loop.',
      'Target encoding on the full dataset.',
      'Calling `fit_transform` on the test set instead of `transform`.',
    ],
    related: ['sklearn-pipeline', 'column-transformer', 'data-leakage', 'train-test-contamination', 'cross-validation', 'target-encoding'],
    next: ['dec-time-dependent', 'cross-validation'],
    nextText: 'With the rule in place, decide which splitting scheme matches your data.',
  },

  'dec-time-dependent': {
    summary: 'If row order in time matters (sales, prices, sensor readings), you must split by time; otherwise continue to the entity check.',
    simple: "Ask: will the model be used to predict the future from the past, and do values depend on when they happened? Sales, stock prices, sensor readings, monthly churn snapshots and loan applications over years are time-dependent. If yes, always train on earlier data and test on later data — a random split would let the model “see the future”. If no (e.g. a one-time snapshot of independent products), move on to check for repeated entities.",
    why: 'Random splits of time-ordered data put future rows into training. Features like lags and rolling averages then overlap between train and test, and trends or seasonality are interpolated rather than forecast. Scores look excellent and collapse once the model meets genuinely new months.',
    how: [
      'Will predictions be made for future time periods? If yes → time-dependent.',
      'Do neighbouring rows in time resemble each other (autocorrelation), or does the data drift over time? If yes → time-dependent.',
      'Do features use past windows (lags, rolling means)? If yes → time-dependent.',
      'Time-dependent → TimeSeriesSplit for CV and a time-based hold-out test (the most recent period).',
      'Not time-dependent → continue to the entity-group question.',
      'If in doubt, prefer the time-based split: it is never too optimistic, just sometimes slightly pessimistic.',
    ],
    example: "A quick-commerce company forecasts daily demand per dark store from 2 years of data. A random 5-fold CV gives MAPE of 8%; a time-based split (train on the first 21 months, test on the last 3) gives 17% — closer to the 19% seen after launch. The data is clearly time-dependent, so TimeSeriesSplit is used for all model selection.",
    code: String.raw`import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

rng = np.random.default_rng(42)
t = np.arange(1000).reshape(-1, 1)               # day index as the only feature
y = np.cumsum(rng.normal(0.2, 1.0, 1000))        # trending random walk (e.g. demand)

model = RandomForestRegressor(n_estimators=100, random_state=42)
r2_random = cross_val_score(model, t, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
r2_time = cross_val_score(model, t, y, cv=TimeSeriesSplit(n_splits=5), scoring="r2")
print(f"Shuffled K-Fold R^2: {r2_random.mean():.3f}   <- model interpolates between known days")
print(f"TimeSeriesSplit R^2: {r2_time.mean():.3f}   <- model must forecast unseen future")`,
    output: 'Shuffled K-Fold reports an R² close to 1 because every test day has neighbouring days in training. TimeSeriesSplit reports a much lower (often negative) R², because a forest cannot extrapolate a trend into the future. The second number is the honest one for a forecasting use case.',
    pitfalls: [
      'Shuffling time-series data “to be safe”.',
      'Computing rolling features over the full series before splitting, so test values leak into training features.',
      'Using a random split for snapshot data that was collected across years with drift.',
    ],
    related: ['time-series-split', 'time-based-split', 'dec-entity-groups', 'lag-features', 'time-series-forecasting', 'data-leakage'],
    next: ['time-series-split', 'dec-entity-groups'],
  },

  'dec-entity-groups': {
    summary: 'If several rows belong to the same patient, user or store, keep each entity entirely in train or test (group splits).',
    simple: "Ask: can the same real-world entity appear in more than one row? Examples: many visits per patient, many transactions per customer, many images per person, weekly rows per store. If yes, and the model will be used on new entities, a random split puts the same entity on both sides and the model is tested partly on people it already knows. Use group-aware splitting (GroupKFold, GroupShuffleSplit). If rows are independent, move on to the task-type question.",
    why: "Rows from the same entity share hidden characteristics. A model can learn to recognise the entity (a patient's typical lab values, a customer's spending fingerprint) instead of learning general patterns. Random splits reward this memorisation, so the score overstates performance on new entities.",
    how: [
      'Find the entity ID column(s): customer_id, patient_id, device_id, store_id.',
      'Count rows per entity: `df.groupby(id).size().describe()`. More than one row per entity → groups exist.',
      'Ask how the model is used: on new entities (new patients) → you must group-split; on future rows of the same known entities → a time-based split is usually more appropriate.',
      'Groups exist and the use case is new entities → GroupKFold / GroupShuffleSplit (StratifiedGroupKFold if also imbalanced).',
      'Rows are independent → continue to the classification-vs-regression decision.',
    ],
    example: "A hospital builds a sepsis-risk model from 1,20,000 hourly vitals rows for 3,000 ICU patients. With a random split, AUC is 0.95; with GroupKFold by patient_id, AUC is 0.81. Because the model will be used on newly admitted patients, 0.81 is the honest estimate.",
    code: String.raw`import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

rng = np.random.default_rng(42)
n_patients, rows_each = 100, 10
patient_profile = rng.normal(size=(n_patients, 5))     # each patient's own "fingerprint"
patient_label = rng.integers(0, 2, n_patients)         # outcome NOT related to the features
groups = np.repeat(np.arange(n_patients), rows_each)
X = patient_profile[groups] + rng.normal(0, 0.1, (n_patients * rows_each, 5))
y = patient_label[groups]

model = RandomForestClassifier(n_estimators=100, random_state=42)
acc_random = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42))
acc_group = cross_val_score(model, X, y, cv=GroupKFold(n_splits=5), groups=groups)
print(f"Random K-Fold accuracy: {acc_random.mean():.3f}  <- recognises patients")
print(f"GroupKFold accuracy:    {acc_group.mean():.3f}  <- honest (~0.5)")`,
    output: 'Random K-Fold reports near-perfect accuracy even though the features carry no real signal about the outcome — the forest simply recognises each patient from their other rows. GroupKFold reports about 0.5, the true performance on unseen patients.',
    pitfalls: [
      'Not realising an entity ID exists because it is hidden in a composite key or file name.',
      'Group-splitting when the real use case is predicting future rows for the same known customers (then split by time).',
      'Very unequal group sizes producing folds of very different sizes.',
    ],
    related: ['group-kfold', 'group-split', 'dec-split-task', 'data-leakage', 'train-test-contamination'],
    next: ['group-kfold', 'dec-split-task'],
  },

  'dec-split-task': {
    summary: 'For independent rows, choose the splitter by task: stratified for classification, shuffled K-Fold for regression, repeated CV if tiny.',
    simple: "Once you know the rows are independent and not time-ordered, the splitter depends on the target. For classification, go on to check imbalance — you will stratify so each fold keeps the class proportions. For regression, plain shuffled K-Fold works well (you can optionally stratify on a binned target). If the dataset is very small (a few hundred rows), a single split is too noisy, so repeat cross-validation several times with different shuffles.",
    why: 'Different targets fail in different ways under random splitting: classification folds can miss rare classes; regression folds rarely have that problem; small datasets make any single estimate jumpy. Matching the splitter to the situation gives stable and representative estimates.',
    how: [
      'Is the target a category (classification)? → go to the imbalance check (stratified splitting either way).',
      'Is the target a number (regression)? → use `KFold(n_splits=5, shuffle=True)`; if the target is very skewed, consider stratifying on target quantile bins.',
      'Do you have only a few hundred rows? → use Repeated (Stratified) K-Fold to average over many shuffles — this applies to small classification datasets as well, combined with stratification.',
      'Keep a final test set aside if the data allows; with very small data rely on (nested) CV instead.',
    ],
    example: "A real-estate team predicting flat prices from 12,000 listings uses 5-fold shuffled K-Fold (regression). A clinic predicting a rare complication from 300 patients uses RepeatedStratifiedKFold with 5 folds × 10 repeats — both the small size and the classification target matter.",
    pitfalls: [
      'Using plain KFold for classification and getting folds without the minority class.',
      'Trusting a single 80/20 split on 300 rows — the score can swing by ±10 points with the seed.',
      'Using StratifiedKFold directly on a continuous target (it will error or treat each value as a class).',
    ],
    related: ['kfold', 'stratified-kfold', 'repeated-kfold', 'dec-split-imbalanced', 'cross-validation'],
    next: ['dec-split-imbalanced', 'kfold', 'repeated-kfold'],
  },

  'dec-split-imbalanced': {
    summary: 'For classification, stratify every split; with a rare class this is essential, and you should also report PR-AUC or F1.',
    simple: "Stratification means every split keeps the same class proportions as the full dataset. If one class is rare, a plain random split can put very few — or zero — positives in some folds, making scores unstable or undefined. So with a rare class use Stratified K-Fold and evaluate with metrics that focus on the rare class (PR-AUC, F1, recall). If the classes are balanced, stratifying is still a free, safe default.",
    why: 'With 2% positives and 5 folds of 200 rows, a fold may contain 1 or 8 positives purely by chance. Metrics like recall then jump around wildly, and model comparisons become noise. Stratification removes this source of variance at no cost.',
    how: [
      'Compute the minority-class share on the training data.',
      'Rare class (roughly < 10–20%) → StratifiedKFold for CV and `train_test_split(..., stratify=y)` for hold-outs; choose PR-AUC/F1/recall as metrics.',
      'Balanced → stratified split anyway (it costs nothing and reduces variance).',
      'Check the absolute number of positives per fold; if it is below ~10–20, reduce the number of folds or use repeated stratified CV.',
      'If groups exist as well, use StratifiedGroupKFold.',
    ],
    example: "A telecom churn dataset has 50,000 customers with 4% churners. Plain 5-fold KFold gives fold churn rates from 3.6% to 4.4%; StratifiedKFold gives 4.0% in every fold, and the standard deviation of PR-AUC across folds drops noticeably. The team reports PR-AUC and recall at the top-5% call list.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold, StratifiedKFold

X, y = make_classification(n_samples=600, weights=[0.97], flip_y=0, random_state=42)
print("Overall positives:", y.sum())
for name, Splitter in [("KFold", KFold), ("StratifiedKFold", StratifiedKFold)]:
    counts = []
    for seed in range(20):  # 20 different shuffles of 5 folds = 100 test folds
        cv = Splitter(n_splits=5, shuffle=True, random_state=seed)
        counts += [int(y[test].sum()) for _, test in cv.split(X, y)]
    print(f"{name:16s} positives per test fold: min={min(counts)}, max={max(counts)}")`,
    output: 'With only 18 positives overall, plain KFold sometimes gives a test fold very few positives and sometimes many (across 100 folds the range is wide), while StratifiedKFold always gives 3 or 4. Recall or F1 computed on a fold with 1 positive is essentially meaningless, so the unstratified estimate is far noisier.',
    pitfalls: [
      'Using stratified splits but still reporting accuracy.',
      'Oversampling before stratified splitting, which leaks duplicated positives across folds.',
      'Too many folds for too few positives (e.g. 10 folds with 15 positives).',
    ],
    related: ['stratified-kfold', 'stratified-split', 'class-imbalance-visualization', 's8-imbalance', 'pr-auc', 'f1-score'],
    next: ['stratified-kfold', 'stratified-split'],
  },

  's5-holdout': {
    summary: 'Hold-out splits set aside a fixed portion of data for validation or testing — simple, fast and the basis of the final test set.',
    simple: "A hold-out split divides the data once: train/test, or train/validation/test. Choose how to divide based on the data: random for independent rows, stratified for classification, group-based for repeated entities, and time-based for temporal data. Hold-outs are ideal for large datasets and for the final untouched test set; for smaller data, combine them with cross-validation.",
    related: ['s5-cv', 'why-split-data', 'dec-time-dependent'],
    next: ['train-test-split', 'train-val-test-split'],
  },

  'train-test-split': {
    summary: 'Divide the data once into a training set to fit the model and a test set to estimate performance on unseen data.',
    simple: "The simplest split: typically 70–80% of rows for training and 20–30% for testing. You fit the model (and its preprocessing) on the training rows and compute the final metric on the test rows. In scikit-learn, `train_test_split` shuffles the data and splits it; add `stratify=y` for classification so both parts keep the class proportions.",
    why: 'It is the quickest way to get an honest performance estimate and is the standard way to create a final test set that is touched only once, at the very end.',
    how: [
      'Separate features `X` and target `y`.',
      'Call `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` (drop `stratify` for regression).',
      'Fit a Pipeline (preprocessing + model) on `X_train, y_train`.',
      'Predict on `X_test` and compute the metric once.',
      'Do not go back and tune based on the test score; use CV on the training set for tuning.',
      'For time-ordered or grouped data, use time-based or group-based splits instead of this function\'s random shuffle.',
    ],
    whenToUse: [
      'Large datasets (tens of thousands of rows or more) where one split is already stable',
      'Creating the final locked test set before cross-validation',
      'Quick first experiments',
    ],
    whenToAvoid: [
      'Small datasets — the estimate depends heavily on which rows landed in the test set; use cross-validation',
      'Time-series data or data with repeated entities (random shuffling leaks)',
      'When you also need to tune hyperparameters and have no separate validation scheme',
    ],
    pros: ['Simple and fast', 'Easy to explain', 'Natural way to create a final untouched test set'],
    cons: ['Single estimate can be noisy', 'Uses less data for training', 'Random shuffle is wrong for temporal or grouped data'],
    example: "An e-commerce company with 4,00,000 orders predicts whether an order will be returned (8% returns). It uses an 80/20 stratified split: 3,20,000 training orders, 80,000 test orders containing about 6,400 returns — plenty for a stable PR-AUC.",
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print("Train / test sizes:", X_train.shape[0], X_test.shape[0])
print(f"Positive share  train={y_train.mean():.3f}  test={y_test.mean():.3f}")

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)                 # scaler + model fitted on train only
proba = pipe.predict_proba(X_test)[:, 1]
print(f"Test accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.3f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_test, proba):.3f}")`,
    output: 'Prints 455 training and 114 test rows with almost identical positive shares (thanks to stratify), then a test accuracy around 0.98 and ROC-AUC around 0.99. Because the scaler lives inside the pipeline, its means and standard deviations came from the training rows only.',
    pitfalls: [
      'Scaling or imputing before calling `train_test_split`.',
      'Forgetting `stratify=y` on imbalanced classification data.',
      'Re-running with different `random_state` values until the test score looks good.',
    ],
    related: ['train-val-test-split', 'stratified-split', 'random-split', 'cross-validation', 'fit-on-train-only'],
    next: ['train-val-test-split', 'cross-validation'],
    nextText: 'If you also need to tune hyperparameters, add a validation set or use cross-validation on the training part.',
  },

  'train-val-test-split': {
    summary: 'Three-way split: train to fit, validation to choose models and hyperparameters, test to report the final unbiased score once.',
    simple: "When you compare models or tune settings, you choose whichever does best on some held-out data — and that choice itself fits to that data. So you need two held-out sets: a validation set used during development for comparing and tuning, and a test set that stays locked until the very end. A common split is 60/20/20 or 70/15/15. The test score is then an honest estimate because nothing was chosen based on it.",
    why: 'If you tune on the test set, the reported test score is optimistically biased — you picked the setting that happened to work best on those specific rows. The validation set absorbs this selection bias so the test set stays clean.',
    how: [
      'First split off the test set (e.g. 20%) and set it aside.',
      'Split the remaining data into training (e.g. 75% of it) and validation (25% of it) → 60/20/20 overall.',
      'Train candidate models/hyperparameters on training data; score each on the validation set.',
      'Pick the best configuration by validation score.',
      'Optionally re-fit the chosen configuration on train + validation.',
      'Evaluate exactly once on the test set and report that number.',
    ],
    whenToUse: [
      'Large datasets where each part is big enough to be stable',
      'Expensive models where cross-validation is too slow',
      'Early stopping for boosting models (the validation set decides when to stop)',
    ],
    whenToAvoid: [
      'Small datasets — three small sets give noisy estimates; use cross-validation on train+val instead',
      'When you have already used the test set repeatedly (it is no longer a test set — collect fresh data or use nested CV)',
    ],
    pros: ['Clean separation between selection and final evaluation', 'Cheap: each model trained once', 'Matches early-stopping workflows'],
    cons: ['Wastes data on small datasets', 'Validation score is a noisy single estimate', 'Discipline required to not peek at the test set'],
    example: "A bank has 3 million card transactions for a fraud model. It holds out the most recent 20% as test, splits the rest 75/25 into train and validation, tunes LightGBM's learning rate and number of leaves on the validation set, and reports test PR-AUC once in the model-risk document.",
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=5000, n_features=30, n_informative=8, random_state=42)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print("Sizes train/val/test:", len(X_train), len(X_val), len(X_test))

scores = {}
for C in [0.001, 0.01, 0.1, 1, 10]:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    scores[C] = pipe.fit(X_train, y_train).score(X_val, y_val)
    print(f"C={C:<6} validation accuracy = {scores[C]:.3f}")

best_C = max(scores, key=scores.get)
final = make_pipeline(StandardScaler(), LogisticRegression(C=best_C, max_iter=1000))
final.fit(X_tmp, y_tmp)  # refit on train + validation
print(f"Best C = {best_C}; final test accuracy (reported once) = {final.score(X_test, y_test):.3f}")`,
    output: 'Shows 3,000 / 1,000 / 1,000 rows, the validation accuracy for each C, the chosen C, and a single final test accuracy. The test score is close to the best validation score but is the one to report, because C was chosen using the validation set.',
    pitfalls: [
      'Choosing hyperparameters by test score.',
      'Splitting validation off before removing the test set, so test rows influence tuning.',
      'Using a tiny validation set and over-interpreting differences of 0.1%.',
    ],
    related: ['train-test-split', 'cross-validation', 'nested-cv', 'hyperparameter-tuning', 'train-vs-validation'],
    next: ['cross-validation', 'hyperparameter-tuning'],
    nextText: 'Cross-validation replaces the single validation set with a more stable rotating one.',
  },

  'random-split': {
    summary: 'Shuffle rows randomly before dividing them, so each subset is a fair sample — valid only when rows are independent.',
    simple: "Random splitting shuffles the rows and then cuts them into train and test. Shuffling matters because files are often sorted (by date, by class, by region); cutting a sorted file gives a test set that looks nothing like the training set. Random splitting assumes rows are independent and identically distributed (i.i.d.) — each row is an unrelated draw from the same population. When that holds, it is the default; when it doesn't (time order, repeated entities), it leaks.",
    why: 'Without shuffling, a test set taken from the end of a sorted file can contain only one class, one region or the latest month, giving meaningless scores. Random shuffling makes train and test statistically similar.',
    how: [
      'Confirm rows are independent: no time ordering you care about and no repeated entities.',
      'Shuffle with a fixed `random_state` for reproducibility (`train_test_split` shuffles by default; `KFold` needs `shuffle=True`).',
      'Split into the desired proportions.',
      'For classification, prefer stratified random splitting.',
      'Check that key distributions (target, important features) are similar in both parts.',
    ],
    whenToUse: [
      'Independent rows: a snapshot of products, one row per customer, lab samples',
      'Regression tasks with no time or group structure',
    ],
    whenToAvoid: [
      'Time-series or any temporally drifting data',
      'Multiple rows per entity (use group splits)',
      'Very imbalanced classification without stratification',
    ],
    pros: ['Simple, unbiased for i.i.d. data', 'Train and test have similar distributions', 'Supported everywhere'],
    cons: ['Leaks on temporal or grouped data', 'Small or rare subgroups may be missing from one side', 'Results vary with the seed'],
    example: "A used-car marketplace exports 50,000 listings sorted by price. Taking the last 20% as test without shuffling would put all luxury cars in the test set. A shuffled random split gives both sets a similar price distribution.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
order = np.argsort(y)                # simulate a file sorted by class
X, y = X[order], y[order]

_, _, y_tr_ns, y_te_ns = train_test_split(X, y, test_size=0.2, shuffle=False)
_, _, y_tr_sh, y_te_sh = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
print(f"No shuffle:  train positive share={y_tr_ns.mean():.2f}, test positive share={y_te_ns.mean():.2f}")
print(f"Shuffled:    train positive share={y_tr_sh.mean():.2f}, test positive share={y_te_sh.mean():.2f}")`,
    output: 'Without shuffling, the test set contains only class 1 (positive share 1.00) while training has a lower share — evaluation would be meaningless. With shuffling, both sets have a positive share close to the overall 0.63 (about 0.64 and 0.59 here; adding `stratify=y` would make them match almost exactly).',
    pitfalls: [
      'Using `KFold()` without `shuffle=True` on sorted data.',
      'Random-splitting time series because “shuffling is best practice”.',
      'Not fixing `random_state`, making results irreproducible.',
    ],
    related: ['train-test-split', 'stratified-split', 'time-based-split', 'group-split', 'kfold'],
    next: ['stratified-split', 'time-based-split'],
    nextText: 'Stratified splitting improves random splits for classification; time-based splitting replaces them for temporal data.',
  },

  'stratified-split': {
    summary: 'A random split that preserves the class proportions of the target in every subset — the default for classification.',
    simple: "Stratified splitting randomly assigns rows to train and test but does it separately within each class, so both sets end up with the same percentage of each class as the full data. With 5% positives overall, the training and test sets each get almost exactly 5%. In scikit-learn, pass `stratify=y` to `train_test_split` or use `StratifiedKFold` for cross-validation.",
    why: 'Purely random splits can, by bad luck, give a test set with noticeably more or fewer positives than reality — especially with small data or rare classes. That makes scores noisy and comparisons unreliable. Stratifying removes this variation for free.',
    how: [
      'Identify the class label `y` (for multi-label or regression you can stratify on a derived categorical, e.g. target bins).',
      'Call `train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)`.',
      'Verify the class proportions in each set with `np.bincount` or `value_counts`.',
      'Use `StratifiedKFold` / `RepeatedStratifiedKFold` in cross-validation for the same benefit.',
      'Combine with groups using `StratifiedGroupKFold` when entities repeat.',
    ],
    whenToUse: [
      'Any classification problem (a safe default)',
      'Imbalanced classification — essential',
      'Small datasets where chance imbalance between splits is likely',
    ],
    whenToAvoid: [
      'Time-dependent data — temporal order matters more than class proportions',
      'Classes with a single member (stratification will fail; merge or drop such classes)',
    ],
    pros: ['Reduces variance of the evaluation', 'Guarantees rare classes appear in every split', 'No extra cost'],
    cons: ['Only controls the target distribution, not other features', 'Needs at least 2 members per class (more for CV)', 'Not a fix for temporal or group leakage'],
    example: "A diagnostic lab has 1,500 samples with 60 positives (4%). Ten random non-stratified 80/20 splits give test sets with 6 to 18 positives; stratified splits always give 12. Recall measured on 6 positives is too unstable to compare models.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1500, weights=[0.96], flip_y=0, random_state=42)
plain, strat = [], []
for seed in range(20):
    _, _, _, yt = train_test_split(X, y, test_size=0.2, random_state=seed)
    plain.append(yt.sum())
    _, _, _, yt = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    strat.append(yt.sum())
print("Total positives:", y.sum(), "-> expected in test:", round(y.sum() * 0.2))
print(f"Plain split positives in test:      min={min(plain)}, max={max(plain)}")
print(f"Stratified split positives in test: min={min(strat)}, max={max(strat)}")`,
    output: 'Across 20 seeds, plain splits put a widely varying number of positives in the test set, while stratified splits always put exactly (or within one of) the expected 12 positives. Less variation in the test set means more trustworthy, comparable scores.',
    pitfalls: [
      'Stratifying a continuous target directly (bin it first).',
      'Assuming stratification protects against time or group leakage.',
      'Not stratifying the second split when carving train/validation/test.',
    ],
    related: ['stratified-kfold', 'train-test-split', 'dec-split-imbalanced', 'class-imbalance-visualization', 'random-split'],
    next: ['stratified-kfold', 'cross-validation'],
    nextText: 'Extend the same idea to cross-validation with Stratified K-Fold.',
  },

  'group-split': {
    summary: 'Hold out whole entities (patients, customers, stores) so no entity appears in both training and test data.',
    simple: "In a group-based split you choose which entities go to the test set, and all their rows go with them. If patient 17 has 40 hospital visits, all 40 are either in training or in test — never split. scikit-learn's `GroupShuffleSplit` does this for a single hold-out split (and `GroupKFold` for cross-validation); you pass a `groups` array holding each row's entity ID.",
    why: "Rows from the same entity are correlated. If they appear on both sides, the model can score well by recognising the entity rather than by learning patterns that transfer to new entities. A group split measures what you actually care about: performance on entities the model has never met.",
    how: [
      'Identify the entity ID that defines a group.',
      'Create `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)`.',
      'Get indices with `next(gss.split(X, y, groups=groups))`.',
      'Verify that the sets of group IDs in train and test do not overlap.',
      'Note that `test_size` refers to the fraction of groups, so the row fraction may differ if groups vary in size.',
      'Fit the pipeline on the training rows and evaluate on the test rows.',
    ],
    whenToUse: [
      'Multiple rows per patient, user, device, store or document',
      'The model will be applied to new entities',
      'Images or audio clips from the same person/recording session',
    ],
    whenToAvoid: [
      'The model will be used on future rows of the same, already known entities — prefer a time-based split',
      'Very few groups (e.g. 5 stores) — the estimate depends heavily on which group is held out; use GroupKFold or LeaveOneGroupOut',
    ],
    pros: ['Prevents entity-level leakage', 'Estimates performance on new entities', 'Easy with scikit-learn group splitters'],
    cons: ['Row-level split sizes become uneven', 'No built-in stratification in GroupShuffleSplit', 'Needs a reliable entity ID'],
    example: "A fitness-app company predicts workout type from 2,00,000 accelerometer windows recorded by 400 users. A group split by user_id holds out 80 users entirely. Accuracy drops from 96% (random split) to 84% — the honest number for new users who download the app.",
    code: String.raw`import numpy as np
from sklearn.model_selection import GroupShuffleSplit

rng = np.random.default_rng(42)
user_ids = np.repeat(np.arange(50), rng.integers(5, 40, 50))  # unequal rows per user
X = rng.normal(size=(len(user_ids), 4))
y = rng.integers(0, 2, len(user_ids))

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=user_ids))
train_users, test_users = set(user_ids[train_idx]), set(user_ids[test_idx])
print("Users in train / test:", len(train_users), len(test_users))
print("Overlapping users:", len(train_users & test_users))
print(f"Row share in test: {len(test_idx) / len(user_ids):.2%}  (groups vary in size)")`,
    output: 'Shows 40 training users and 10 test users with zero overlap. The row share in the test set is not exactly 20% because users have different numbers of rows — expected behaviour for group splits.',
    pitfalls: [
      'Using the wrong ID (e.g. session_id when the same user has many sessions).',
      'Forgetting to pass `groups=` (the splitter then raises an error or, with other splitters, silently ignores groups).',
      'Expecting exact row proportions.',
    ],
    related: ['group-kfold', 'dec-entity-groups', 'train-test-split', 'data-leakage', 'time-based-split'],
    next: ['group-kfold'],
    nextText: 'For model selection, rotate the held-out groups with Group K-Fold.',
  },

  'time-based-split': {
    summary: 'Train on earlier data and test on later data, mimicking how a model is used in production to predict the future.',
    simple: "A time-based split picks a cut-off date: everything before it is training data, everything after it is test data. This mirrors reality — on deployment day you only have the past. It prevents the model from learning from future information, and it shows how well the model copes with change over time (drift). Often a small gap is left between train and test so features built on recent windows cannot overlap.",
    why: 'Data changes over time: prices rise, customer behaviour shifts, new products launch. A random split mixes past and future, hiding this drift and letting lag/rolling features leak future values. A time-based split gives the honest answer to “how will this model do next month?”.',
    how: [
      'Sort data by its timestamp.',
      'Choose a cut-off so the test period resembles the deployment horizon (e.g. the last 3 months).',
      'Optionally leave a gap (e.g. the forecast horizon or the length of rolling windows) between train end and test start.',
      'Build lag and rolling features using only past values, so test-period features never use test-period targets beyond what would be known.',
      'Fit preprocessing and model on the training period; evaluate on the test period.',
      'For model selection within training data use TimeSeriesSplit.',
    ],
    whenToUse: [
      'Forecasting (sales, demand, prices, load)',
      'Any prediction made about future events (churn next month, default in 12 months)',
      'Data collected over a long period with drift',
    ],
    whenToAvoid: [
      'Truly static, independent data with no time component',
      'Very short histories where the test period would be tiny — consider rolling-origin CV instead',
    ],
    pros: ['Mimics production use', 'Exposes drift and seasonality problems', 'Prevents look-ahead leakage'],
    cons: ['Test period may not represent all seasons', 'Training data excludes the most recent patterns unless re-fitted', 'Fewer rows for training than a random split if history is short'],
    example: "A lender has applications from Jan 2022 to Dec 2024. It trains on 2022–mid 2024, leaves a 1-month gap, and tests on Aug–Dec 2024. Default rate in the test period is 5.1% vs 3.8% in training — a drift the random split would have hidden.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(42)
dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
sales = 200 + 0.15 * np.arange(len(dates)) + 30 * np.sin(2 * np.pi * dates.dayofyear / 365) \
        + rng.normal(0, 10, len(dates))
df = pd.DataFrame({"date": dates, "sales": sales})
df["lag_7"] = df["sales"].shift(7)          # uses only past values
df["dow"] = df["date"].dt.dayofweek
df = df.dropna()

cutoff, gap = pd.Timestamp("2024-09-30"), pd.Timedelta(days=7)
train = df[df.date <= cutoff]
test = df[df.date > cutoff + gap]
print("Train:", train.date.min().date(), "->", train.date.max().date(), f"({len(train)} rows)")
print("Test: ", test.date.min().date(), "->", test.date.max().date(), f"({len(test)} rows)")

model = Ridge().fit(train[["lag_7", "dow"]], train["sales"])
rmse = np.sqrt(mean_squared_error(test["sales"], model.predict(test[["lag_7", "dow"]])))
print(f"Test RMSE: {rmse:.1f}")`,
    output: 'Prints the training period (Jan 2023 to 30 Sep 2024), the test period starting after the 7-day gap, and the test RMSE of a simple lag-based model. Every test prediction uses only information available before that date.',
    pitfalls: [
      'Building rolling features over the full series with centred windows (which look into the future).',
      'Choosing a test period that contains only one season and generalising from it.',
      'Using a random split for model selection inside the training period.',
    ],
    related: ['time-series-split', 'dec-time-dependent', 'lag-features', 'rolling-window-features', 'time-series-forecasting'],
    next: ['time-series-split'],
    nextText: 'Use TimeSeriesSplit to cross-validate within the training period while still respecting time order.',
  },
};
