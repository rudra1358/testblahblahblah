export default {
  's5-cv': {
    summary: 'Cross-validation rotates which part of the data is held out, giving a more stable performance estimate than a single split.',
    simple: "Cross-validation (CV) repeats the train/evaluate cycle several times on different splits and averages the scores. The splitter you choose must match the data: K-Fold for independent rows, Stratified K-Fold for classification, Group K-Fold for repeated entities, TimeSeriesSplit for temporal data, Repeated K-Fold for small datasets, and nested CV when you need an unbiased score after tuning. LOOCV and Leave-P-Out are special cases mostly of theoretical interest.",
    related: ['s5-holdout', 'dec-time-dependent', 'hyperparameter-tuning'],
    next: ['cross-validation'],
  },

  'cross-validation': {
    summary: 'Evaluate a model on K different train/validation splits and average the scores for a stable, data-efficient performance estimate.',
    simple: "In K-fold cross-validation the training data is cut into K equal parts (folds). The model is trained K times; each time one fold is held out for validation and the other K−1 folds are used for training. You get K scores, and their mean is the performance estimate while their spread tells you how stable it is. Every row is used for validation exactly once, so no data is wasted. Crucially, the whole pipeline — preprocessing plus model — is re-fitted inside each fold.",
    why: 'A single validation split is noisy: a lucky or unlucky choice of rows can shift the score by several points, especially on small data. CV averages over several splits, gives an estimate of uncertainty, and uses all data for both training and validation. It is the standard tool for comparing models and tuning hyperparameters.',
    how: [
      'Hold out a final test set if data allows; run CV on the rest.',
      'Choose a splitter that matches the data (KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit).',
      'Build a Pipeline containing every preprocessing step and the model.',
      'Run `cross_val_score(pipe, X, y, cv=splitter, scoring=...)` or `cross_validate` for several metrics.',
      'Report the mean and standard deviation across folds.',
      'Compare models with the same splitter and the same folds (fixed `random_state`).',
      'After choosing, refit the pipeline on all training data and evaluate once on the test set.',
    ],
    whenToUse: [
      'Small to medium datasets where a single split is unstable',
      'Comparing models, feature sets or preprocessing choices',
      'Hyperparameter tuning (GridSearchCV / RandomizedSearchCV use CV internally)',
    ],
    whenToAvoid: [
      'Very large datasets or very expensive models — a single validation split is usually precise enough and K times cheaper',
      'Never use a shuffled K-Fold on time-series or grouped data — use the matching splitter instead',
    ],
    pros: ['More stable estimate than one split', 'Uses all data for training and validation', 'Gives a measure of variability across folds'],
    cons: ['K times more training cost', 'Fold scores are correlated, so the standard deviation understates true uncertainty', 'Easy to leak if preprocessing is done outside the pipeline'],
    math: {
      formulas: [
        { label: 'CV estimate', tex: String.raw`\widehat{\mathrm{Score}}_{CV}=\frac{1}{K}\sum_{k=1}^{K}\mathrm{Score}\big(f^{(-k)},\,D_k\big)` },
      ],
      symbols: [['K', 'number of folds (typically 5 or 10)'], ['D_k', 'the k-th fold, used for validation'], [String.raw`f^{(-k)}`, 'model (pipeline) trained on all folds except k'], [String.raw`\mathrm{Score}`, 'the chosen metric, e.g. accuracy or RMSE']],
      notes: 'Larger K uses more data for training in each fold (less pessimistic bias) but costs more and gives more correlated folds. K = 5 or 10 is the usual compromise.',
    },
    example: "A healthcare startup has 1,800 labelled ECG summaries to detect arrhythmia. A single 80/20 split gives F1 between 0.71 and 0.80 depending on the seed. 5-fold stratified CV gives 0.76 ± 0.03, a more reliable number for comparing logistic regression with gradient boosting.",
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
for name, model in models.items():
    res = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "roc_auc"])
    acc, auc = res["test_accuracy"], res["test_roc_auc"]
    print(f"{name:7s} accuracy {acc.mean():.3f} ± {acc.std():.3f} | ROC-AUC {auc.mean():.3f} ± {auc.std():.3f}")
    print("         per-fold accuracy:", acc.round(3))`,
    output: 'For each model prints the mean ± standard deviation of accuracy and ROC-AUC across the 5 folds plus the individual fold accuracies. Both models score around 0.95–0.98; the difference between them is similar in size to the fold-to-fold spread, so it should not be over-interpreted. The scaler is re-fitted inside every fold because it is part of the pipeline.',
    pitfalls: [
      'Scaling, imputing or selecting features before `cross_val_score` instead of inside a Pipeline.',
      'Reporting the CV score of the best of many tuned configurations as the final performance (selection bias — use nested CV or a test set).',
      'Comparing models evaluated on different folds.',
    ],
    related: ['kfold', 'stratified-kfold', 'nested-cv', 'fit-on-train-only', 'cv-scores', 'hyperparameter-tuning'],
    next: ['kfold', 'stratified-kfold', 'hyperparameter-tuning'],
    nextText: 'Pick the concrete splitter that matches your data, then use CV to tune hyperparameters.',
  },

  'kfold': {
    summary: 'Split data into K equal folds; train on K−1 and validate on the remaining one, rotating K times. The default for regression.',
    simple: "K-Fold is the basic cross-validation splitter. With K = 5, rows are divided into 5 folds of about 20% each; the model trains on 4 folds and is scored on the fifth, five times over. In scikit-learn use `KFold(n_splits=5, shuffle=True, random_state=42)` — shuffling is off by default, which is dangerous if your file is sorted. It does not look at the target, so for classification Stratified K-Fold is usually better.",
    why: 'It is the simplest way to turn a dataset into multiple honest train/validation pairs, and works well for regression with independent rows where class proportions are not a concern.',
    how: [
      'Create `KFold(n_splits=5, shuffle=True, random_state=42)`.',
      'For each `(train_idx, val_idx)` from `kf.split(X)`: fit the pipeline on the training rows, predict the validation rows, compute the metric.',
      'Or pass the splitter to `cross_val_score` / `GridSearchCV` to do this automatically.',
      'Average the K scores; report the standard deviation too.',
      'For a skewed regression target, optionally stratify on quantile bins of y to make folds more similar.',
    ],
    whenToUse: [
      'Regression problems with independent rows',
      'Classification with balanced classes and plenty of data (though stratified is still preferable)',
      'As the building block inside other procedures (tuning, stacking)',
    ],
    whenToAvoid: [
      'Time-series data — use TimeSeriesSplit',
      'Multiple rows per entity — use GroupKFold',
      'Imbalanced classification — use StratifiedKFold',
    ],
    pros: ['Simple and well understood', 'Every row validated exactly once', 'Works with any model and metric'],
    cons: ['Ignores class proportions', 'Unshuffled by default in scikit-learn', 'Single run still has seed-dependent variance'],
    math: {
      formulas: [{ label: 'Fold RMSE and CV RMSE', tex: String.raw`\mathrm{RMSE}_k=\sqrt{\frac{1}{|D_k|}\sum_{i\in D_k}(y_i-\hat y_i)^2},\qquad \overline{\mathrm{RMSE}}=\frac{1}{K}\sum_{k=1}^{K}\mathrm{RMSE}_k` }],
      symbols: [['D_k', 'rows in validation fold k'], ['y_i', 'true value'], [String.raw`\hat y_i`, 'prediction from the model trained without fold k'], ['K', 'number of folds']],
      notes: 'Each training set contains (K−1)/K of the data: 80% for K = 5, 90% for K = 10.',
    },
    example: "A property portal predicts flat rent (₹/month) from 9,000 listings. 5-fold shuffled K-Fold gives RMSE of ₹4,100 ± ₹230 for gradient boosting and ₹5,600 ± ₹310 for linear regression — a clear, stable difference.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
rmses = []
for k, (tr, va) in enumerate(kf.split(X), start=1):
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    pipe.fit(X[tr], y[tr])                                   # fit on training folds only
    rmse = np.sqrt(mean_squared_error(y[va], pipe.predict(X[va])))
    rmses.append(rmse)
    print(f"Fold {k}: train={len(tr)} val={len(va)} RMSE={rmse:.1f}")
print(f"CV RMSE = {np.mean(rmses):.1f} ± {np.std(rmses):.1f}  (target std = {y.std():.1f})")`,
    output: 'Shows each fold with about 354 training and 88 validation rows and its RMSE (roughly 50–60), then the mean ± std across folds (around 54 ± 3). Comparing with the target standard deviation (~77) shows the model explains a meaningful but limited part of the variation.',
    pitfalls: [
      'Forgetting `shuffle=True` on sorted data, producing folds from different sub-populations.',
      'Using plain K-Fold for grouped or temporal data.',
      'Fitting the scaler once on all data outside the loop.',
    ],
    related: ['cross-validation', 'stratified-kfold', 'repeated-kfold', 'random-split', 'rmse'],
    next: ['repeated-kfold', 'hyperparameter-tuning'],
    nextText: 'Repeat K-Fold for small datasets, or use it inside hyperparameter search.',
  },

  'stratified-kfold': {
    summary: 'K-Fold that keeps the class proportions in every fold — the standard CV splitter for classification, essential with rare classes.',
    simple: "Stratified K-Fold works like K-Fold, but it assigns rows to folds class by class so that each fold has (almost) the same percentage of each class as the full dataset. With 3% fraud, every fold has about 3% fraud. scikit-learn uses it automatically when you pass an integer `cv=5` to `cross_val_score` with a classifier, but creating it explicitly lets you shuffle and fix the seed.",
    why: 'With a rare class, plain folds can contain very few positives by chance, making recall, precision and PR-AUC swing wildly between folds — or become undefined. Stratification removes this source of noise, making model comparisons reliable.',
    how: [
      'Create `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.',
      'Pass it to `cross_val_score`/`cross_validate`/`GridSearchCV` together with `y`.',
      'Choose metrics suited to imbalance: `average_precision` (PR-AUC), `f1`, `recall`, `roc_auc`.',
      'Make sure each fold has enough positives (rule of thumb: at least 10–20); reduce K if not.',
      'If resampling (SMOTE, undersampling) is used, put it inside an imblearn Pipeline so it only touches training folds.',
      'With repeated entities as well, use `StratifiedGroupKFold`.',
    ],
    whenToUse: [
      'Every classification CV, as a default',
      'Imbalanced problems: fraud, churn, default, disease',
      'Multi-class problems with some small classes',
    ],
    whenToAvoid: [
      'Regression targets (stratify on binned y manually if needed)',
      'Time-series classification — temporal order comes first (TimeSeriesSplit)',
      'Classes with fewer members than `n_splits` (scikit-learn warns; merge or reduce K)',
    ],
    pros: ['Stable fold-to-fold class balance', 'Lower variance of CV estimates', 'Drop-in replacement for KFold'],
    cons: ['Only balances the target, not other variables', 'Does not respect groups or time', 'Needs enough members per class'],
    example: "An insurer detects fraudulent claims: 25,000 claims, 2.4% fraud. With StratifiedKFold(5) every validation fold has about 120 frauds; PR-AUC is 0.41 ± 0.02. Plain KFold gave 0.40 ± 0.05 — same mean, much noisier.",
    code: String.raw`from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=5000, n_features=20, n_informative=6,
                           weights=[0.97], flip_y=0.01, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("Positives per validation fold:", [int(y[va].sum()) for _, va in cv.split(X, y)])

plain = make_imb_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
smote = make_imb_pipeline(StandardScaler(), SMOTE(random_state=42), LogisticRegression(max_iter=1000))
for name, pipe in [("no resampling", plain), ("SMOTE in pipeline", smote)]:
    s = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision")
    print(f"{name:18s} PR-AUC = {s.mean():.3f} ± {s.std():.3f}")`,
    output: 'Shows every validation fold with almost the same number of positives (33 or 34). Then reports PR-AUC for logistic regression with and without SMOTE. Because SMOTE sits inside the imblearn pipeline, synthetic samples are created only from the training folds, so the validation folds stay real and the comparison is fair. Note that SMOTE does not necessarily improve PR-AUC — that is a finding worth reporting, not a failure.',
    pitfalls: [
      'Applying SMOTE to the whole dataset before CV — synthetic neighbours of validation rows leak into training.',
      'Reporting accuracy with stratified CV on imbalanced data.',
      'Using too many folds for too few positives.',
    ],
    related: ['stratified-split', 'dec-split-imbalanced', 'cross-validation', 'sampling-techniques', 'pr-auc', 's8-imbalance'],
    next: ['hyperparameter-tuning', 's8-imbalance'],
    nextText: 'Use the stratified splitter inside hyperparameter tuning, and handle the imbalance itself in training.',
  },

  'loocv': {
    summary: 'Leave-One-Out CV: K equals the number of rows — train on all rows but one, test on that one, repeat for every row.',
    simple: "LOOCV is K-Fold taken to the extreme: with n rows, it trains n models, each on n−1 rows, and tests each on the single row left out. It uses almost all data for training each time, so the estimate has very little pessimistic bias. But it needs n model fits, and its estimate can have high variance because the n training sets are nearly identical.",
    why: 'For tiny datasets (a few dozen rows, e.g. rare-disease studies or expensive lab experiments) every row matters, and LOOCV squeezes the maximum training data into each fit. For some models (linear regression, ridge, KNN) it can be computed very cheaply in closed form.',
    how: [
      'Create `LeaveOneOut()` (equivalent to `KFold(n_splits=n)`).',
      'Run `cross_val_score(pipe, X, y, cv=LeaveOneOut())` — each fold scores a single row.',
      'Use metrics that work per row (accuracy, squared error) — AUC or F1 are undefined on one row, so collect predictions with `cross_val_predict` and compute them afterwards.',
      'Average the n scores.',
      'For linear smoothers, consider closed-form LOO (e.g. `RidgeCV` uses an efficient leave-one-out by default).',
    ],
    whenToUse: [
      'Very small datasets (roughly under 100 rows)',
      'Cheap models or models with closed-form LOO formulas',
    ],
    whenToAvoid: [
      'Medium or large datasets — n fits is too expensive and 5–10-fold is as good or better',
      'Grouped or temporal data (use LeaveOneGroupOut or time splits)',
      'High-variance models where LOO estimates are unstable',
    ],
    pros: ['Nearly unbiased (trains on n−1 rows)', 'Deterministic — no random shuffles', 'Maximum use of tiny datasets'],
    cons: ['n model fits — very slow for large n', 'High variance of the estimate', 'Per-fold metrics like AUC are undefined'],
    math: {
      formulas: [{ label: 'LOOCV error', tex: String.raw`\mathrm{CV}_{(n)}=\frac{1}{n}\sum_{i=1}^{n}L\big(y_i,\hat f^{(-i)}(x_i)\big)` }],
      symbols: [['n', 'number of rows (and of model fits)'], [String.raw`\hat f^{(-i)}`, 'model trained on all rows except row i'], ['L', 'loss for a single prediction, e.g. squared error or 0/1 error']],
      notes: 'For ordinary least squares the LOO residual equals the ordinary residual divided by (1 − hᵢᵢ), where hᵢᵢ is the leverage, so no refitting is needed.',
    },
    example: "A materials lab has measured the tensile strength of just 40 alloy samples. With 5-fold CV each model would train on 32 samples; LOOCV trains on 39 each time, giving a less pessimistic error estimate of the regression model at the cost of 40 cheap fits.",
    code: String.raw`from sklearn.datasets import load_iris
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
X, y = X[::3], y[::3]  # keep only 50 rows to mimic a tiny dataset
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

loo = cross_val_score(pipe, X, y, cv=LeaveOneOut())
skf = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
print(f"LOOCV: {len(loo)} fits, accuracy = {loo.mean():.3f}")
print(f"5-fold: {len(skf)} fits, accuracy = {skf.mean():.3f} ± {skf.std():.3f}")
print("Each LOO fold score is 0 or 1:", sorted(set(loo.tolist())))`,
    output: 'Prints 50 fits for LOOCV with its accuracy and 5 fits for stratified 5-fold with mean ± std. The two estimates are close; each individual LOO score is either 0 or 1 because each fold contains a single row, which is why per-fold spread is not meaningful for LOOCV.',
    pitfalls: [
      'Using LOOCV on large datasets and waiting hours for little benefit.',
      'Computing AUC per LOO fold (undefined) instead of on pooled predictions.',
      'Using LOOCV with repeated entities, where leaving one row out still leaves the same patient in training.',
    ],
    related: ['kfold', 'leave-p-out', 'cross-validation', 'repeated-kfold', 'bias-variance-tradeoff'],
    next: ['repeated-kfold'],
    nextText: 'For small datasets, Repeated K-Fold is usually a better-behaved alternative.',
  },

  'leave-p-out': {
    summary: 'Leave-P-Out CV tests on every possible subset of P rows — exhaustive but combinatorially expensive; mostly of theoretical interest.',
    simple: "Leave-P-Out generalises LOOCV: instead of leaving one row out, it leaves out P rows, and it does this for every possible combination of P rows. With 20 rows and P = 2 that is already 190 splits; with 100 rows and P = 5 it is about 75 million. Unlike K-Fold, the test sets overlap. It is rarely used in practice but helps understand the family of CV methods.",
    why: 'It gives an exhaustive, deterministic estimate for very small datasets, and is used in some statistical studies where every combination should be evaluated. Practically, repeated K-Fold approximates it at a fraction of the cost.',
    how: [
      'Choose P (usually 2).',
      'Create `LeavePOut(p=2)` and check `get_n_splits(X)` before running.',
      'Fit and score on every split; average the scores.',
      'If the number of splits is in the thousands or more, switch to `RepeatedKFold` or `ShuffleSplit`.',
    ],
    whenToUse: [
      'Tiny datasets (tens of rows) where an exhaustive estimate is affordable',
      'Teaching or research settings comparing CV schemes',
    ],
    whenToAvoid: [
      'Anything beyond tiny datasets — the number of splits explodes',
      'Grouped or temporal data',
    ],
    pros: ['Exhaustive and deterministic', 'Uses nearly all data for training', 'No randomness in the split'],
    cons: ['Combinatorial explosion of fits', 'Overlapping test sets make variance hard to interpret', 'Little practical gain over repeated K-Fold'],
    math: {
      formulas: [{ label: 'Number of splits', tex: String.raw`\binom{n}{p}=\frac{n!}{p!\,(n-p)!}` }],
      symbols: [['n', 'number of rows'], ['p', 'number of rows left out in each split'], ['n!', 'n factorial: n·(n−1)·…·1']],
      notes: 'For p = 1 this is n splits (LOOCV). For n = 100, p = 2 there are 4,950 splits; for p = 5 about 75 million.',
    },
    example: "A clinical pilot study has 18 patients. Researchers use Leave-2-Out (153 splits) to estimate the error of a simple logistic model; with the full trial of 600 patients they switch to stratified 10-fold CV.",
    code: String.raw`from math import comb
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeavePOut, cross_val_score

rng = np.random.default_rng(42)
X = rng.normal(size=(20, 2))
y = X @ np.array([3.0, -2.0]) + rng.normal(0, 0.5, 20)

lpo = LeavePOut(p=2)
print("Splits for n=20, p=2:", lpo.get_n_splits(X))
scores = cross_val_score(LinearRegression(), X, y, cv=lpo, scoring="neg_mean_squared_error")
print(f"Leave-2-Out MSE: {-scores.mean():.3f}")
for n, p in [(100, 2), (100, 5), (1000, 3)]:
    print(f"n={n}, p={p}: {comb(n, p):,} splits")`,
    output: 'Prints 190 splits for 20 rows, the average MSE across them (a small value, of the same order as the noise variance of 0.25 — with 20 rows the estimate itself is noisy), and shows how quickly the number of splits grows — 4,950 for n=100, p=2; about 75 million for n=100, p=5; about 166 million for n=1000, p=3.',
    pitfalls: [
      'Launching Leave-P-Out without checking `get_n_splits` first.',
      'Treating the many overlapping fold scores as independent when computing uncertainty.',
    ],
    related: ['loocv', 'kfold', 'repeated-kfold', 'cross-validation'],
    next: ['repeated-kfold'],
    nextText: 'Repeated K-Fold gives most of the benefit at a fraction of the cost.',
  },

  'repeated-kfold': {
    summary: 'Run K-Fold several times with different shuffles and average all scores, reducing the luck of one particular fold assignment.',
    simple: "A single K-Fold run depends on how rows happened to be shuffled into folds; on small datasets, a different seed can change the score noticeably. Repeated K-Fold simply runs K-Fold R times with different shuffles (e.g. 5 folds × 10 repeats = 50 fits) and averages everything. Use `RepeatedKFold` for regression and `RepeatedStratifiedKFold` for classification.",
    why: 'With a few hundred rows, model comparisons can flip depending on the CV seed. Averaging over repeats makes the estimate more stable and model rankings more trustworthy, at the cost of more computation.',
    how: [
      'Choose K (5 or 10) and the number of repeats R (5–10 is common).',
      'Create `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)` (or `RepeatedKFold` for regression).',
      'Run `cross_val_score` with the pipeline; you get K × R scores.',
      'Report the mean; treat the standard deviation with care since scores share data.',
      'Use the same repeated splitter for all models being compared.',
    ],
    whenToUse: [
      'Small datasets (a few hundred rows)',
      'Close model comparisons where seed noise could decide the winner',
      'Final performance estimates on limited data',
    ],
    whenToAvoid: [
      'Large datasets or slow models — the extra cost buys little',
      'Temporal or grouped data (repeating a wrong splitter does not fix leakage)',
    ],
    pros: ['Reduces variance from the fold assignment', 'More reliable model rankings', 'Easy drop-in replacement'],
    cons: ['R times more computation', 'Does not add new information — the same data is reused', 'Naive standard errors are too small because scores overlap'],
    math: {
      formulas: [{ label: 'Repeated CV estimate', tex: String.raw`\widehat{\mathrm{Score}}=\frac{1}{RK}\sum_{r=1}^{R}\sum_{k=1}^{K}\mathrm{Score}_{r,k}` }],
      symbols: [['R', 'number of repeats (different shuffles)'], ['K', 'number of folds per repeat'], [String.raw`\mathrm{Score}_{r,k}`, 'score on fold k of repeat r']],
      notes: 'Total fits = R × K. The mean is more stable than a single run, but because all repeats use the same data the uncertainty does not shrink like 1/√(RK).',
    },
    example: "A rural-health NGO predicts anaemia from 320 patient records. Single 5-fold runs with different seeds give F1 from 0.68 to 0.75, and the ranking of two models flips depending on the seed. 5 × 10 repeated stratified CV gives 0.71 vs 0.73, a stable comparison.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=300, n_features=15, n_informative=4,
                           flip_y=0.1, random_state=42)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

single = [cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s)).mean()
          for s in range(10)]
print(f"Single 5-fold runs over 10 seeds: min={min(single):.3f}, max={max(single):.3f}")

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scores = cross_val_score(pipe, X, y, cv=rskf)
print(f"Repeated 5x10: {len(scores)} fits, mean accuracy = {scores.mean():.3f}")`,
    output: 'The single 5-fold estimates vary by about two accuracy points depending only on the seed — enough to flip a close model comparison. The repeated 5×10 estimate averages 50 fits into one number within that range that changes much less if you change its own seed.',
    pitfalls: [
      'Computing a confidence interval as std/√(R·K), which is far too narrow.',
      'Repeating a leaky splitter (e.g. shuffled K-Fold on time series) and trusting it more because it was repeated.',
    ],
    related: ['kfold', 'stratified-kfold', 'loocv', 'cross-validation', 'model-comparison', 'statistical-significance'],
    next: ['nested-cv', 'hyperparameter-tuning'],
    nextText: 'When you also tune hyperparameters on a small dataset, wrap the search in nested CV.',
  },

  'group-kfold': {
    summary: 'K-Fold where each group (patient, user, store) appears in exactly one validation fold — no entity in both train and validation.',
    simple: "Group K-Fold assigns whole groups to folds. You pass a `groups` array with each row's entity ID; the splitter guarantees that all rows of one entity go to the same fold. Each round, the model is validated on entities it has never seen. scikit-learn provides `GroupKFold`, `StratifiedGroupKFold` (also balances classes) and `LeaveOneGroupOut` (one group per fold, useful with few groups such as 6 stores).",
    why: 'When an entity contributes many rows, ordinary K-Fold places the same entity on both sides, and the model gets credit for recognising entities rather than generalising. Group K-Fold measures performance on new entities, which is usually what production needs.',
    how: [
      'Build a `groups` array aligned with X (e.g. `df["patient_id"].values`).',
      'Create `GroupKFold(n_splits=5)` — or `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` for imbalanced classification.',
      'Pass `groups=groups` to `cross_val_score`, `cross_validate` or `GridSearchCV.fit`.',
      'Check that no group appears in both train and validation indices.',
      'Look at fold sizes — very large groups can make folds uneven.',
      'Make sure features do not encode the group ID itself (e.g. a patient-ID column).',
    ],
    whenToUse: [
      'Medical data with many visits/measurements per patient',
      'User behaviour data with many events per user',
      'Retail data with many rows per store, when predicting for new stores',
    ],
    whenToAvoid: [
      'Predicting future rows of known entities — use time-based validation',
      'Very few groups (< 5) — use LeaveOneGroupOut and interpret with caution',
    ],
    pros: ['Prevents entity leakage', 'Estimates performance on unseen entities', 'Works in all scikit-learn CV utilities'],
    cons: ['Uneven fold sizes with unequal groups', 'Fewer effective samples (groups) means noisier estimates', 'Plain GroupKFold does not balance classes'],
    example: "A retail chain predicts weekly sales for newly opened stores using 60 existing stores × 104 weeks. GroupKFold by store_id gives MAPE of 14%, versus 6% with ordinary K-Fold — the latter was recognising each store's sales level from its other weeks.",
    code: String.raw`import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

rng = np.random.default_rng(42)
n_stores, weeks = 60, 52
store_level = rng.normal(100, 30, n_stores)         # each store's typical sales
store_size = store_level / 10 + rng.normal(0, 3, n_stores)  # an observable store attribute
groups = np.repeat(np.arange(n_stores), weeks)
promo = rng.integers(0, 2, n_stores * weeks)
X = np.column_stack([store_size[groups] + rng.normal(0, 0.05, len(groups)), promo])
y = store_level[groups] + 15 * promo + rng.normal(0, 5, len(groups))

model = RandomForestRegressor(n_estimators=100, random_state=42)
kf = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
gkf = cross_val_score(model, X, y, cv=GroupKFold(n_splits=5), groups=groups, scoring="r2")
print(f"K-Fold R^2 (stores leak):      {kf.mean():.3f}")
print(f"GroupKFold R^2 (new stores):   {gkf.mean():.3f}")
tr, va = next(GroupKFold(n_splits=5).split(X, y, groups))
print("Stores in both train and validation:", len(set(groups[tr]) & set(groups[va])))`,
    output: 'Ordinary K-Fold gives a high R² because the forest identifies each store from its almost-constant size value and memorises its sales level. GroupKFold gives a far lower R² (here even slightly negative, i.e. worse than predicting the average) — the honest performance for a new store, where only the noisy size attribute and promotions are informative. The overlap check prints 0.',
    pitfalls: [
      'Passing `groups` to a splitter that ignores it (e.g. KFold) and assuming groups are respected.',
      'Leaving the entity ID or near-unique entity attributes as features.',
      'Using Group K-Fold when the task is forecasting future periods for the same entities.',
    ],
    related: ['group-split', 'dec-entity-groups', 'cross-validation', 'stratified-kfold', 'data-leakage'],
    next: ['hyperparameter-tuning', 'nested-cv'],
    nextText: 'Use the group splitter inside hyperparameter search (pass groups to fit), optionally nested.',
  },

  'time-series-split': {
    summary: 'Expanding-window CV for temporal data: each fold trains on the past and validates on the period that immediately follows.',
    simple: "TimeSeriesSplit cuts time-ordered data into consecutive blocks. In split 1 the model trains on block 1 and validates on block 2; in split 2 it trains on blocks 1–2 and validates on block 3; and so on. Training always comes before validation, so the model never sees the future. Options: `test_size` fixes the validation length, `max_train_size` turns it into a rolling (sliding) window, and `gap` leaves rows out between train and validation to prevent overlap of lag/rolling features or to mimic a forecast horizon.",
    why: 'Shuffled CV on time series leaks future information and overstates performance. TimeSeriesSplit mimics repeated real deployments — “train on everything up to month m, forecast month m+1” — and shows whether performance is stable over time.',
    how: [
      'Sort rows by time (TimeSeriesSplit uses row order, not a date column).',
      'Create `TimeSeriesSplit(n_splits=5, test_size=..., gap=...)`.',
      'Build lag/rolling features using only past values; set `gap` ≥ the forecast horizon if targets are predicted several steps ahead.',
      'Pass the splitter and the pipeline to `cross_val_score` or `GridSearchCV`.',
      'Inspect scores fold by fold — a downward trend over time signals drift.',
      'For multiple series (many stores), make sure the ordering is by time across all series, or split on dates with a custom splitter.',
    ],
    whenToUse: [
      'Forecasting and any temporally ordered prediction',
      'Hyperparameter tuning for time-series models',
      'Checking stability of performance over time',
    ],
    whenToAvoid: [
      'Independent, unordered data — you would waste data in early folds',
      'Very short series where the first training windows are too small to be meaningful',
    ],
    pros: ['No look-ahead leakage', 'Mimics real deployment', 'Shows performance across different periods'],
    cons: ['Early folds train on little data', 'Later folds dominate total cost', 'Rows must be correctly sorted; multi-series data needs care'],
    math: {
      formulas: [{ label: 'Default fold sizes', tex: String.raw`n_{\text{test}}=\left\lfloor\frac{n}{K+1}\right\rfloor,\qquad n_{\text{train}}^{(k)}=n-(K-k+1)\,n_{\text{test}}-g` }],
      symbols: [['n', 'number of rows'], ['K', 'number of splits'], ['k', 'split index 1…K'], ['g', 'gap (rows skipped between train and test)']],
      notes: 'Training windows grow with k (expanding window) unless max_train_size caps them (rolling window).',
    },
    example: "An electricity distributor forecasts next-day load from 3 years of hourly data. TimeSeriesSplit with 6 splits, each validating on 2 months with a 24-hour gap, shows MAPE rising from 3.1% to 4.8% in the most recent folds — a sign that new rooftop-solar installations are changing the load pattern.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

rng = np.random.default_rng(42)
n = 730
day = np.arange(n)
y = 500 + 0.3 * day + 40 * np.sin(2 * np.pi * day / 7) + rng.normal(0, 15, n)
df = pd.DataFrame({"y": y})
df["lag_1"], df["lag_7"] = df.y.shift(1), df.y.shift(7)
df = df.dropna().reset_index(drop=True)
X, target = df[["lag_1", "lag_7"]].values, df["y"].values

tscv = TimeSeriesSplit(n_splits=5, test_size=60, gap=7)
for k, (tr, va) in enumerate(tscv.split(X), start=1):
    model = Ridge().fit(X[tr], target[tr])
    mae = mean_absolute_error(target[va], model.predict(X[va]))
    print(f"Split {k}: train rows 0-{tr[-1]:3d} | gap | validate rows {va[0]}-{va[-1]}  MAE={mae:.1f}")`,
    output: 'Each line shows an expanding training window that always ends before the validation window, a 7-row gap, and a 60-row validation block, followed by its MAE. Training never includes rows after the validation block, so every score is an honest forecast error.',
    pitfalls: [
      'Forgetting to sort by time before splitting.',
      'Stacking many series in one table so that “earlier rows” are actually other stores, not earlier dates.',
      'No gap when the target is predicted several steps ahead, letting lag features overlap the validation period.',
    ],
    related: ['time-based-split', 'dec-time-dependent', 'lag-features', 'time-series-forecasting', 'cross-validation'],
    next: ['hyperparameter-tuning', 's6'],
    nextText: 'Use TimeSeriesSplit for tuning, then choose a forecasting or regression model in stage 6.',
  },

  'nested-cv': {
    summary: 'An outer CV loop estimates performance while an inner CV loop tunes hyperparameters, giving an unbiased score for the whole tuning procedure.',
    simple: "When you tune hyperparameters with GridSearchCV, the best CV score it reports is optimistic: you picked the configuration that happened to score highest on those folds. Nested CV fixes this by wrapping the tuning in a second, outer CV loop. In each outer fold, the inner GridSearchCV tunes on the outer-training data only, and the tuned model is scored on the outer-validation fold, which played no part in tuning. The average outer score estimates how well “model + tuning procedure” performs on new data.",
    why: 'On small or medium datasets with many hyperparameter combinations, the gap between the best inner score and true performance can be several points. Nested CV gives a trustworthy number for reporting or for comparing tuned model families, without needing a separate large test set.',
    how: [
      'Define the pipeline and the hyperparameter grid.',
      'Create an inner splitter (e.g. StratifiedKFold(3–5)) and wrap the pipeline in `GridSearchCV(pipe, grid, cv=inner)`.',
      'Create an outer splitter (e.g. StratifiedKFold(5)) with a different seed.',
      'Run `cross_val_score(search, X, y, cv=outer)` — each outer fold re-runs the full search on its training part.',
      'Report the mean ± std of the outer scores as the performance estimate.',
      'To get the final model, run the search once more on all the data; nested CV estimates its quality but does not produce it.',
    ],
    whenToUse: [
      'Small/medium datasets where you cannot afford a separate test set',
      'Comparing different model families each with its own tuning',
      'Research or regulated settings that require an unbiased estimate',
    ],
    whenToAvoid: [
      'Large datasets — a simple held-out test set is cheaper and sufficient',
      'Very expensive models — cost is outer folds × inner folds × grid size',
    ],
    pros: ['Unbiased estimate of a tuned model', 'Uses all data efficiently', 'Fair comparison across model families'],
    cons: ['Computationally expensive', 'Different outer folds may pick different hyperparameters (it evaluates the procedure, not one model)', 'More complex to explain'],
    math: {
      formulas: [{ label: 'Number of model fits', tex: String.raw`N_{\text{fits}}=K_{\text{out}}\big(K_{\text{in}}\cdot|G|+1\big)` }],
      symbols: [[String.raw`K_{\text{out}}`, 'number of outer folds'], [String.raw`K_{\text{in}}`, 'number of inner folds'], ['|G|', 'number of hyperparameter combinations in the grid'], ['+1', 'the refit of the best configuration on each outer-training set']],
      notes: 'With 5 outer folds, 3 inner folds and 20 combinations: 5 × (3 × 20 + 1) = 305 fits.',
    },
    example: "A biotech team has 400 samples and compares an SVM (24 combinations) with a random forest (18 combinations). Inner-CV best scores are 0.91 and 0.89, but nested CV gives 0.86 ± 0.03 and 0.87 ± 0.02 — the SVM's apparent lead came from tuning optimism.",
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X, y = X[:250], y[:250]  # smaller data makes tuning optimism more visible
pipe = make_pipeline(StandardScaler(), SVC())
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}

inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=2)
search = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy")

search.fit(X, y)
print(f"Non-nested (best inner CV) score: {search.best_score_:.3f}  params={search.best_params_}")
nested = cross_val_score(search, X, y, cv=outer, scoring="accuracy")
print(f"Nested CV score: {nested.mean():.3f} ± {nested.std():.3f}")`,
    output: 'Prints the best inner-CV score and its parameters, then the nested estimate. The nested score is typically equal to or a little lower than the best inner score; the difference is the optimism created by choosing the best of 16 configurations on the same folds. Report the nested number.',
    pitfalls: [
      'Reporting `GridSearchCV.best_score_` as the final model performance.',
      'Using the same random folds for inner and outer loops in a way that lets outer-validation rows influence tuning (passing the estimator properly via `cross_val_score(search, ...)` avoids this).',
      'Expecting nested CV to output one final set of hyperparameters.',
    ],
    related: ['cross-validation', 'hyperparameter-tuning', 'grid-search', 'train-val-test-split', 'model-comparison', 'repeated-kfold'],
    next: ['hyperparameter-tuning', 's6'],
    nextText: 'With an honest evaluation scheme in place, move on to choosing and tuning algorithms.',
  },
};
