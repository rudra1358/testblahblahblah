// Stage 8 — Model Training & Optimization: stage overview + training workflow group
export default {
  s8: {
    summary: 'Turn a chosen algorithm into a well-trained, well-tuned model: baseline first, then fit, diagnose, tune and improve — without ever touching the test set.',
    simple: 'By now you have clean features, a safe split and a short-list of algorithms. Stage 8 is where models actually learn. You start with a "dumb" baseline so you know what "good" means, train a simple model, and compare training and validation scores to see whether it underfits or overfits. Then you tune hyperparameters with cross-validation and fix specific weaknesses such as class imbalance or badly calibrated probabilities. The test set stays locked away until stage 9.',
    why: 'An algorithm with default settings is rarely the best version of itself, and a single training score tells you almost nothing about how the model will behave on new customers. A disciplined training loop — baseline, diagnose, tune, improve — tells you where the remaining error comes from (too simple a model, too little data, bad features, skewed classes) so you spend effort on the fix that actually helps. Doing all of this with cross-validation on the training data keeps the final test score an honest estimate of real-world performance.',
    how: [
      'Build a baseline: a DummyClassifier/DummyRegressor, then a simple model (logistic or linear regression) inside a Pipeline.',
      'Fit candidate models with cross-validation on the training set only and record training vs validation scores.',
      'Diagnose with learning and validation curves: is the gap a bias (underfitting) or variance (overfitting) problem?',
      'Tune hyperparameters with GridSearchCV, RandomizedSearchCV or Optuna, always on Pipeline + CV with names like model__C.',
      'Improve what the diagnosis points at: better features, cleaner data, class weighting / resampling / threshold tuning for imbalance.',
      'Calibrate probabilities if the business will use them as risk scores.',
      'Refit the final pipeline on the full training data and hand it to stage 9 for one evaluation on the untouched test set.',
    ],
    whenToUse: ['Every supervised learning project, after splitting the data and short-listing algorithms'],
    pitfalls: [
      'Skipping the baseline, so a 95% accuracy on a 95/5 dataset looks impressive when it is worthless.',
      'Tuning against the test set — the reported score becomes optimistic and you lose your only unbiased estimate.',
      'Fitting scalers, encoders or SMOTE on the full dataset before cross-validation (leakage).',
      'Spending days tuning hyperparameters when the real problem is weak features or noisy labels.',
    ],
    related: ['bias-variance-tradeoff', 'cross-validation', 'sklearn-pipeline', 'data-leakage', 'overfitting', 'underfitting'],
    next: ['baseline-model', 's9'],
    nextText: 'Start with a baseline model; once the tuned model has stable validation scores, move to stage 9 for final evaluation.',
  },

  's8-training': {
    summary: 'The core training loop: baseline, initialise, fit, compare train vs validation scores, and diagnose bias vs variance with learning and validation curves.',
    simple: 'This group covers the day-to-day mechanics of training a model. You create a baseline to beat, create and fit a model, and then read its training and validation scores like a doctor reads a blood test. Learning curves and validation curves are the two main diagnostic plots. Together they tell you whether to add data, add complexity, or add regularization.',
  },

  'baseline-model': {
    summary: 'The simplest possible model (e.g., always predict the majority class or the mean) that every real model must clearly beat.',
    simple: 'A baseline is a deliberately naive model that sets the "zero point" for your project. For classification, a DummyClassifier can always predict the most common class; for regression, a DummyRegressor always predicts the training mean or median. Next you add a simple, fast real model such as logistic or linear regression. If your fancy gradient-boosting model cannot clearly beat these, something is wrong with the features, the labels or the setup.',
    why: 'Metrics have no meaning in isolation: 92% accuracy is excellent if classes are 50/50 and useless if 92% of customers never churn. A baseline makes the value of machine learning measurable and catches bugs early — a model that ties with "always say no" is usually leaking nothing and learning nothing. It also gives stakeholders an honest comparison point: "the model reduces error by 35% versus our current rule".',
    how: [
      'Split the data first (train/test), and do everything below on the training portion with cross-validation.',
      'Fit DummyClassifier(strategy="most_frequent" or "stratified") or DummyRegressor(strategy="mean" or "median").',
      'Record the business metric (F1, recall, MAE…) — not just accuracy — for the dummy model.',
      'Build a simple real model inside a Pipeline (scaler + LogisticRegression / LinearRegression) and score it the same way.',
      'If an existing business rule exists (e.g., "flag orders above ₹50,000"), score it too — that is the real baseline to beat.',
      'Only then try more complex models and report every result relative to these baselines.',
    ],
    whenToUse: [
      'At the very start of every supervised project',
      'When a stakeholder asks "is the model actually useful?"',
      'When debugging a model whose scores look suspiciously good or bad',
      'When choosing which metric matters, since dummy scores show which metrics are misleading',
    ],
    whenToAvoid: [
      'Never skip it entirely; at most, a well-documented existing business rule can replace the dummy model',
      'Do not deploy a dummy model as a product — it is a yardstick, not a solution',
    ],
    pros: [
      'Takes minutes and needs no tuning',
      'Exposes misleading metrics such as accuracy on imbalanced data',
      'Catches pipeline bugs and label problems early',
      'Gives a clear, explainable comparison point for stakeholders',
    ],
    cons: [
      'A weak baseline can make any model look good — also compare with a simple real model or business rule',
      'Does not tell you how to improve, only whether you improved',
      'Requires the same CV/metric setup as real models to be comparable',
    ],
    example: 'A Bengaluru fintech predicts loan default, where 6% of 40,000 borrowers defaulted. A DummyClassifier predicting "no default" scores 94% accuracy but 0 recall. Logistic regression reaches 0.38 F1 for the default class and a gradient-boosting model 0.52. The team reports: "the model catches 61% of defaulters vs 0% today", which is far more meaningful than "94% accuracy".',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_validate

X, y = make_classification(n_samples=3000, n_features=15, n_informative=6,
                           weights=[0.9, 0.1], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

models = {
    "dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random forest": RandomForestClassifier(n_estimators=100, random_state=42),
}
for name, model in models.items():
    cv = cross_validate(model, X_train, y_train, cv=5, scoring=["accuracy", "f1"])
    print(f"{name:24s} accuracy={cv['test_accuracy'].mean():.3f}  f1={cv['test_f1'].mean():.3f}")`,
    output: 'Three lines: the dummy model has about 0.90 accuracy but F1 = 0.000; logistic regression and random forest show similar or higher accuracy but clearly positive F1, showing why accuracy alone hides the value.',
    pitfalls: [
      'Comparing a baseline scored on accuracy to a model scored on F1 — use the same metric and CV folds.',
      'Using only the dummy as a baseline when a business rule already exists.',
      'Evaluating the baseline on the test set and then tuning against that comparison.',
    ],
    related: ['naive-forecast', 'popularity-recommender', 'logistic-regression', 'accuracy', 'f1-score', 'training-workflow'],
    next: ['model-initialization', 'training-workflow'],
    nextText: 'With a yardstick in place, set up and fit a real model in a reproducible way.',
  },

  'model-initialization': {
    summary: 'Creating the estimator object with its hyperparameters and random seed before any data is seen.',
    simple: 'In scikit-learn, "initialising" a model just means creating the object, such as `RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)`. At this point the model has settings (hyperparameters) but has learned nothing — no data has been used. The values you pass here control model complexity and therefore underfitting vs overfitting. Fixing `random_state` makes results repeatable, so a teammate gets the same numbers.',
    why: 'Separating "configuration" from "learning" is what lets scikit-learn clone a model for each cross-validation fold and for each hyperparameter setting. Explicit initialisation also documents your choices: anyone reading the code knows which regularization strength, tree depth or class weights were used. For models with randomness (forests, boosting, SGD, neural nets), the seed and starting weights influence the result, so controlling them is essential for reproducible experiments.',
    how: [
      'Choose the estimator class from your algorithm short-list (stage 6).',
      'Set the hyperparameters you care about; leave the rest at sensible library defaults initially.',
      'Set random_state=42 (or any fixed integer) for any model with randomness.',
      'Wrap preprocessing and the estimator together in a Pipeline so they are initialised (and later cloned) as one unit.',
      'Inspect the settings with model.get_params() — these names (e.g., model__C) are what tuning tools search over.',
      'Note: parameters learned from data (coefficients, tree splits) appear only after fit, with a trailing underscore like coef_.',
    ],
    whenToUse: [
      'Every time you create a model, before fit',
      'When setting up a hyperparameter search — the initial object is the template that gets cloned',
      'When reproducibility matters (reports, audits, team collaboration)',
    ],
    whenToAvoid: [
      'Avoid hand-picking many non-default hyperparameters before you have a baseline — tune them systematically instead',
      'Do not set parameters based on test-set results',
    ],
    pros: [
      'Clear separation between settings and learned parameters',
      'Reproducible runs with a fixed random_state',
      'get_params / set_params make tuning tools work automatically',
    ],
    cons: [
      'Defaults are not always good (e.g., an unlimited-depth decision tree overfits)',
      'A fixed seed can hide how much results vary — check several seeds for important decisions',
      'Long parameter lists can be confusing for beginners',
    ],
    example: 'A Pune insurance team builds a claims-fraud model. They initialise `Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))])`, commit it to Git, and log its get_params() output to their experiment tracker. Three months later an auditor asks why claim #48,213 was flagged; the team can recreate exactly the same model.',
    code: String.raw`from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)),
])
# Settings exist, but nothing is learned yet
params = pipe.get_params()
print("model__max_depth =", params["model__max_depth"])
print("Has learned trees yet?", hasattr(pipe.named_steps["model"], "estimators_"))

X, y = load_breast_cancer(return_X_y=True)
pipe.fit(X, y)
print("After fit, number of trees:", len(pipe.named_steps["model"].estimators_))`,
    output: 'Prints model__max_depth = 6, "Has learned trees yet? False", then after fitting "number of trees: 200".',
    pitfalls: [
      'Forgetting random_state and then being unable to reproduce a promising result.',
      'Reusing one fitted model object across experiments instead of creating (or cloning) a fresh one.',
      'Confusing hyperparameters (set by you) with parameters (learned by fit).',
    ],
    related: ['model-fitting', 'hyperparameter-tuning', 'sklearn-pipeline', 'reproducibility', 'random-forest'],
    next: ['model-fitting'],
    nextText: 'Once the model is configured, fit it to the training data.',
  },

  'model-fitting': {
    summary: 'Calling .fit(X_train, y_train) so the model learns its parameters by minimising a loss on the training data.',
    simple: 'Fitting is the moment the model actually learns. You call `model.fit(X_train, y_train)` and the algorithm adjusts its internal parameters — coefficients for linear models, split rules for trees — to make its predictions match the training labels as closely as its settings allow. Afterwards you use `predict` or `predict_proba` on new data. In a Pipeline, fit also learns the preprocessing (scaler means, encoder categories) from the training data only.',
    why: 'Fitting is how the abstract algorithm becomes a concrete model for your data. Understanding what fit does — minimising a loss function, possibly with a penalty — explains why scaling matters, why some models need more iterations, and why fitting anything on test data causes leakage. Every evaluation, tuning and deployment step builds on this single call.',
    how: [
      'Pass only training data (X_train, y_train) to fit — never the test set.',
      'The pipeline first fits each preprocessing step (e.g., scaler computes mean/std) and transforms the data.',
      'The estimator then minimises its loss: closed-form for linear regression, gradient-based for logistic regression, greedy splits for trees.',
      'Learned parameters are stored in attributes ending in an underscore (coef_, feature_importances_, n_iter_).',
      'Check for convergence warnings; raise max_iter or scale features if they appear.',
      'Use predict / predict_proba / score on validation data to see how well it learned something general.',
    ],
    whenToUse: [
      'After initialising a model, on training (or training-fold) data',
      'Inside cross-validation, where fit is called once per fold automatically',
      'For the final refit on the full training set after tuning',
    ],
    whenToAvoid: [
      'Never call fit on test data or on train+test combined before evaluation',
      'Avoid refitting a deployed model on new data without validation and versioning',
    ],
    pros: [
      'One consistent API across hundreds of scikit-learn estimators',
      'Pipelines make fit leakage-safe by design',
      'Learned attributes make the model inspectable',
    ],
    cons: [
      'Silent issues (non-convergence, data leakage) are easy to miss',
      'Calling fit again overwrites previous learning (except warm_start / partial_fit)',
      'Large data may need partial_fit or more memory',
    ],
    math: {
      formulas: [{ label: 'Empirical risk minimisation', tex: String.raw`\hat\theta=\arg\min_{\theta}\ \frac{1}{n}\sum_{i=1}^{n} L\big(y_i, f_\theta(x_i)\big)+\lambda\,\Omega(\theta)` }],
      symbols: [[String.raw`\theta`, 'model parameters learned by fit'], ['L', 'loss function, e.g., squared error or log-loss'], [String.raw`\Omega(\theta)`, 'regularization penalty'], [String.raw`\lambda`, 'regularization strength (a hyperparameter)']],
      notes: 'fit searches for the parameters that make the average training loss small without letting the penalty grow too large.',
    },
    example: 'A Mumbai e-commerce company fits a logistic regression on 120,000 past sessions to predict purchase. fit learns 45 coefficients in about 2 seconds; one shows "added to wishlist" raises purchase odds 3.1×. A ConvergenceWarning disappears after the team adds StandardScaler to the pipeline.',
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)               # learns scaler stats + coefficients

clf = pipe.named_steps["logisticregression"]
print("Iterations to converge:", clf.n_iter_[0])
print("First 3 coefficients:", clf.coef_[0][:3].round(3))
print(f"Train accuracy: {pipe.score(X_train, y_train):.3f}")
print(f"Validation accuracy: {pipe.score(X_val, y_val):.3f}")
print("P(class=1) for first validation row:", pipe.predict_proba(X_val[:1])[0, 1].round(3))`,
    output: 'Prints the number of iterations, three learned coefficients, training accuracy around 0.99 and validation accuracy around 0.97, plus one predicted probability.',
    pitfalls: [
      'Scaling X before splitting, so the scaler has seen validation/test rows.',
      'Ignoring ConvergenceWarning — the coefficients may be unreliable.',
      'Judging the model by its training score alone.',
    ],
    related: ['model-initialization', 'empirical-risk-minimization', 'loss-functions', 'gradient-descent', 'fit-on-train-only', 'train-vs-validation'],
    next: ['train-vs-validation', 'training-workflow'],
    nextText: 'Compare training and validation scores to see whether the model learned something general.',
  },

  'training-workflow': {
    summary: 'The repeatable end-to-end loop: split, pipeline, baseline, cross-validate, diagnose, tune, refit on all training data, evaluate once on test.',
    simple: 'The training workflow strings together everything in this stage into one reliable recipe. You split off a test set and lock it away, build a Pipeline of preprocessing plus model, and compare candidate models with cross-validation on the training data. You diagnose problems, tune hyperparameters inside cross-validation, then refit the best pipeline on all training data. Only at the very end do you score it once on the test set.',
    why: 'Most real-world ML failures come from process mistakes, not bad algorithms: leakage from preprocessing, tuning on the test set, or comparing models on different splits. A fixed workflow prevents these mistakes, makes results comparable across experiments, and produces one artefact (a fitted Pipeline) that can be saved and deployed as-is.',
    how: [
      'Split once: train/test (stratified, grouped or time-based as stage 5 decided). Lock the test set away.',
      'Build a Pipeline / ColumnTransformer so all preprocessing is learned inside each training fold.',
      'Score baselines and 2–4 candidate models with the same CV splitter and metric.',
      'Diagnose the best candidates with train-vs-validation scores, learning curves and validation curves.',
      'Tune hyperparameters with GridSearchCV / RandomizedSearchCV / Optuna on the training data only.',
      'Apply targeted improvements (features, data quality, imbalance handling, calibration) and re-run CV.',
      'Refit the chosen pipeline on the full training set (search.best_estimator_ already does this with refit=True).',
      'Evaluate once on the test set in stage 9 and save the pipeline for deployment.',
    ],
    whenToUse: [
      'Every supervised modelling project',
      'When several people run experiments that must be comparable',
      'When the model will be deployed and must be reproducible',
    ],
    whenToAvoid: [
      'Very quick exploratory notebooks where you only want a feel for the data — but switch to the workflow before reporting any numbers',
      'Time series: keep the workflow but replace random CV with TimeSeriesSplit',
    ],
    pros: [
      'Prevents leakage and test-set overfitting',
      'Makes experiments comparable and reproducible',
      'Produces a single deployable object',
      'Scales from a laptop notebook to an automated pipeline',
    ],
    cons: [
      'Cross-validation multiplies training time by the number of folds',
      'Requires discipline when deadlines push for shortcuts',
      'Nested tuning + CV can be slow on large data',
    ],
    example: 'A Chennai telecom builds a churn model on 200,000 subscribers. They hold out 20% as test, compare a dummy (F1 0.00), logistic regression (F1 0.41) and LightGBM (F1 0.55) with 5-fold stratified CV, tune LightGBM with 30 Optuna trials (CV F1 0.58), refit on all training data, and report a single test F1 of 0.57 — close to CV, so the estimate is trustworthy.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8,
                           weights=[0.85, 0.15], random_state=42)
# 1. Split once and lock the test set away
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Pipeline so preprocessing is learned inside each fold
pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])

# 3. Tune with CV on training data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10],
                             "model__class_weight": [None, "balanced"]},
                      scoring="f1", cv=cv)
search.fit(X_train, y_train)          # refit=True -> best pipeline retrained on all train data
print("Best params:", search.best_params_)
print(f"CV F1: {search.best_score_:.3f}")

# 4. One final look at the test set
print(f"Test F1: {f1_score(y_test, search.predict(X_test)):.3f}")`,
    output: 'Prints the best C / class_weight combination, the mean cross-validated F1 and a test F1 that should be close to the CV value.',
    pitfalls: [
      'Looking at the test score after every experiment — it quietly becomes a validation set.',
      'Using different CV splits for different models, making comparisons noisy.',
      'Preprocessing outside the pipeline (e.g., fitting the scaler on all data).',
    ],
    related: ['train-val-test-split', 'cross-validation', 'sklearn-pipeline', 'nested-cv', 'hyperparameter-tuning', 'data-leakage'],
    next: ['train-vs-validation', 'hyperparameter-tuning', 's9'],
    nextText: 'Use training vs validation scores to diagnose the model before investing in tuning.',
  },

  'train-vs-validation': {
    summary: 'Comparing the score on data the model learned from with the score on held-out data to detect underfitting and overfitting.',
    simple: 'A model is always graded on two report cards. The training score shows how well it memorised the data it saw; the validation score shows how well it handles data it has never seen. If both are poor, the model is too simple (underfitting). If training is great but validation is much worse, it memorised noise (overfitting). Small gap and good scores means you are in good shape.',
    why: 'The training score alone is always optimistic — a deep decision tree can score 100% on training data and still be useless. The validation score estimates real-world performance, and the gap between the two tells you which kind of fix to apply. Without this comparison you might add complexity to an overfitting model or regularization to an underfitting one, making things worse.',
    how: [
      'Use cross_validate(..., return_train_score=True) so you get both scores for each fold.',
      'Compare the mean training score with the mean validation score using the business metric.',
      'Compare both with the baseline and with what the business needs (e.g., recall ≥ 0.7).',
      'Large gap (e.g., train 0.99, val 0.80) → high variance / overfitting.',
      'Both low and close (e.g., 0.65 vs 0.63) → high bias / underfitting.',
      'Also check the spread across folds: a large standard deviation means the estimate is unstable.',
    ],
    whenToUse: [
      'After every fit during development',
      'When choosing between models or hyperparameter values',
      'Before deciding whether to collect more data',
    ],
    whenToAvoid: [
      'Do not use the test set as the "validation" side of this comparison during development',
      'For time series, do not use shuffled splits — compare on later time periods instead',
    ],
    pros: [
      'Cheap and immediately informative',
      'Directly points to the right family of fixes',
      'Works for any model and metric',
    ],
    cons: [
      'One split can be noisy — prefer CV averages',
      'Some gap is normal for flexible models (random forests always score near 100% on train)',
      'Does not explain which features or rows cause the error',
    ],
    example: 'A Hyderabad food-delivery company predicts delivery time. A random forest has training MAE of 1.8 minutes but validation MAE of 7.9 minutes; a linear model has 7.5 vs 7.6. Neither is good enough (target: under 5 minutes). The forest is overfitting, so the team limits min_samples_leaf and adds traffic features; validation MAE drops to 4.6.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=1500, n_features=20, n_informative=5,
                           flip_y=0.05, random_state=42)
for depth in [1, 4, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    res = cross_validate(model, X, y, cv=5, return_train_score=True)
    tr, va = res["train_score"].mean(), res["test_score"].mean()
    verdict = "underfit" if tr < 0.85 else ("overfit" if tr - va > 0.08 else "ok")
    print(f"max_depth={str(depth):4s} train={tr:.3f} val={va:.3f} gap={tr - va:.3f} -> {verdict}")`,
    output: 'max_depth=1 shows low train and validation scores (underfit); max_depth=None shows train = 1.000 with a large gap (overfit); max_depth=4 has a smaller gap and the best validation score.',
    pitfalls: [
      'Panicking about any gap — what matters is whether validation performance meets the goal.',
      'Comparing a training score on accuracy with a validation score on F1.',
      'Re-using the same validation set so often that you overfit to it; use CV.',
    ],
    related: ['overfitting', 'underfitting', 'bias-variance-tradeoff', 'cross-validation', 'learning-curves', 'generalization'],
    next: ['learning-curves', 'bias-variance-diagnosis'],
    nextText: 'Learning curves show whether more data would close the gap.',
  },

  'learning-curves': {
    summary: 'Plot of training and validation score versus training-set size — shows whether more data or a more flexible model will help.',
    simple: 'A learning curve trains the same model on growing slices of the training data (say 10%, 25%, 50%, 100%) and plots the training and validation score for each size. If the two curves have met at a low score, more data will not help — the model is too simple. If there is a big gap that keeps shrinking as data grows, more data will probably help. It answers the expensive business question "should we label more data?".',
    why: 'Collecting and labelling data costs real money and time. A learning curve tells you, before spending it, whether additional rows are likely to improve the model. It also distinguishes bias problems (curves converge low) from variance problems (persistent gap), which a single train/validation score cannot do as clearly.',
    how: [
      'Choose a pipeline, a CV splitter and the business metric.',
      'Call sklearn.model_selection.learning_curve with train_sizes such as np.linspace(0.1, 1.0, 5).',
      'For each size, it trains on that subset of each training fold and scores on the matching validation fold.',
      'Plot mean training and validation scores (with ±1 std bands) against the number of training rows.',
      'Converged and low → high bias: add features or use a more flexible model; more data will not help.',
      'Large gap still closing at the right edge → high variance: more data, regularization or a simpler model will help.',
    ],
    whenToUse: [
      'Deciding whether to invest in more labelled data',
      'Diagnosing whether a model is bias- or variance-limited',
      'Choosing between a simple and a complex model for a given data size',
    ],
    whenToAvoid: [
      'Very slow models on very large data — use a few sizes or a subsample',
      'Time series where earlier subsets are not representative; use time-ordered subsets instead',
    ],
    pros: [
      'Answers the "more data?" question with evidence',
      'Clear visual diagnosis of bias vs variance',
      'Built into scikit-learn (learning_curve, LearningCurveDisplay)',
    ],
    cons: [
      'Costs (number of sizes × folds) model fits',
      'Noisy at small training sizes',
      'Extrapolating beyond the largest size is guesswork',
    ],
    example: 'A Delhi hospital network has 3,000 labelled X-ray reports for a triage classifier and labelling costs ₹40 per report. The learning curve shows validation F1 rising from 0.61 (600 rows) to 0.74 (3,000 rows) and still climbing with a large train/validation gap, so they approve labelling 5,000 more reports (₹2 lakh). A second model whose curves have flattened at 0.68 gets new features instead.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
pipe = make_pipeline(StandardScaler(), SVC(gamma=0.01))
sizes, train_scores, val_scores = learning_curve(
    pipe, X, y, train_sizes=np.linspace(0.1, 1.0, 5), cv=5, scoring="accuracy")

for n, tr, va in zip(sizes, train_scores.mean(axis=1), val_scores.mean(axis=1)):
    print(f"n_train={n:5d}  train={tr:.3f}  val={va:.3f}  gap={tr - va:.3f}")

# Plotting (optional):
# import matplotlib.pyplot as plt
# plt.plot(sizes, train_scores.mean(1), label="train"); plt.plot(sizes, val_scores.mean(1), label="validation")
# plt.xlabel("training rows"); plt.legend(); plt.savefig("learning_curve.png")`,
    output: 'Five rows: training accuracy stays near 1.0 while validation accuracy rises steadily as n_train grows, and the gap shrinks — a variance-limited model that benefits from more data.',
    pitfalls: [
      'Reading the curve from a single split instead of CV — small sizes are very noisy.',
      'Using shuffled subsets on time-ordered data.',
      'Forgetting that a different model may have a completely different curve.',
    ],
    related: ['validation-curves', 'bias-variance-diagnosis', 'bias-variance-tradeoff', 'train-vs-validation', 'data-availability-assessment'],
    next: ['validation-curves', 'bias-variance-diagnosis'],
    nextText: 'Validation curves show how a single hyperparameter moves the model between underfitting and overfitting.',
  },

  'validation-curves': {
    summary: 'Plot of training and validation score versus one hyperparameter value — shows where the model moves from underfitting to overfitting.',
    simple: 'A validation curve fixes the data and changes one hyperparameter, such as tree depth or regularization strength C, over a range of values. For each value it records the training and validation scores. At the "too simple" end both are low; at the "too complex" end training keeps rising while validation falls. The sweet spot is where validation peaks.',
    why: 'Hyperparameters control model complexity, and complexity is the dial between bias and variance. A validation curve makes that trade-off visible for one dial at a time, helps you choose a sensible search range before running a full grid search, and explains to others why a particular value was chosen.',
    how: [
      'Pick one hyperparameter and a range, usually on a log scale for C, alpha or gamma (e.g., np.logspace(-3, 2, 6)).',
      'Call validation_curve(pipe, X, y, param_name="model__C", param_range=..., cv=5).',
      'Plot mean training and validation scores against the parameter value.',
      'Left side both low → underfitting; right side large gap → overfitting.',
      'Choose the value with the best validation score (or the simplest value within one standard deviation of it).',
      'Use the curve to set the range for a multi-parameter search.',
    ],
    whenToUse: [
      'Understanding how sensitive a model is to one important hyperparameter',
      'Setting sensible ranges before GridSearchCV or Optuna',
      'Teaching or explaining the bias-variance trade-off with your own data',
    ],
    whenToAvoid: [
      'Choosing several interacting hyperparameters at once — use a proper search instead',
      'Very expensive models where each point costs hours',
    ],
    pros: [
      'Clear, intuitive picture of complexity vs performance',
      'Cheap for a single parameter',
      'Helps narrow search spaces',
    ],
    cons: [
      'Only one parameter at a time; ignores interactions',
      'Other hyperparameters are frozen at possibly poor values',
      'Picking the best point is itself a form of tuning — still validate with CV and keep the test set separate',
    ],
    example: 'A Jaipur handicraft marketplace classifies product reviews as complaints. A validation curve over logistic regression C from 0.001 to 100 shows validation F1 peaking at 0.81 for C = 1, dropping to 0.74 at C = 100 while training F1 reaches 0.99. They set the grid-search range for C to 0.1–10.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
pipe = Pipeline([("scale", StandardScaler()), ("model", SVC())])
gammas = np.logspace(-4, 0, 5)
train_s, val_s = validation_curve(pipe, X, y, param_name="model__gamma",
                                  param_range=gammas, cv=5, scoring="accuracy")
for g, tr, va in zip(gammas, train_s.mean(1), val_s.mean(1)):
    print(f"gamma={g:<8.4f} train={tr:.3f} val={va:.3f}")
best = gammas[val_s.mean(1).argmax()]
print("Best gamma by validation:", best)`,
    output: 'Small gamma gives lower train and validation accuracy (underfitting); gamma = 1 gives train ≈ 1.0 but much lower validation accuracy (overfitting); a middle value such as 0.01 is reported as best.',
    pitfalls: [
      'Using a linear range for parameters that act on a log scale.',
      'Forgetting the "model__" prefix when the estimator is inside a Pipeline.',
      'Assuming the best value stays the same after other hyperparameters change.',
    ],
    related: ['learning-curves', 'model-complexity', 'hyperparameter-tuning', 'grid-search', 'l2-regularization'],
    next: ['bias-variance-diagnosis', 'hyperparameter-tuning'],
    nextText: 'Combine both curves into a bias-variance diagnosis and decide what to fix.',
  },

  'bias-variance-diagnosis': {
    summary: 'Reading train/validation scores and curves to decide whether error comes from bias (too simple) or variance (too sensitive), and choosing the matching fix.',
    simple: 'Bias is error from a model that is too simple to capture the pattern — it is consistently wrong. Variance is error from a model that is too sensitive to the particular training rows — it changes a lot with different data and fails on new data. Diagnosis means using your train vs validation scores and curves to decide which one dominates. High bias needs more capacity or better features; high variance needs more data, regularization or a simpler model.',
    why: 'The fixes for bias and variance are opposite: adding features or depth reduces bias but increases variance, while regularization does the reverse. Applying the wrong fix wastes time and can make the model worse. A quick diagnosis turns vague "improve the model" work into a targeted plan.',
    how: [
      'Compute training and validation scores with CV and compare them with the target score (business goal or a known best, e.g. human-level performance).',
      'Gap between target and training score = avoidable bias; gap between training and validation = variance.',
      'Check the learning curve: converged-low means bias; persistent closing gap means variance.',
      'Check the validation curve: are you on the left (too simple) or right (too complex) of the peak?',
      'High bias → add/engineer features, use a more flexible model, reduce regularization, train longer.',
      'High variance → more data, stronger regularization, simpler model, feature selection, bagging/early stopping.',
      'Re-run the diagnosis after each change — fixing one can expose the other.',
    ],
    whenToUse: [
      'Whenever validation performance is below target',
      'Before deciding to buy/label more data',
      'Before investing in heavy hyperparameter tuning',
    ],
    whenToAvoid: [
      'When the real issue is label noise or leakage — check data quality first',
      'When errors are concentrated in one class or segment; that is an imbalance or error-analysis problem, not pure bias/variance',
    ],
    pros: [
      'Gives a clear, explainable improvement plan',
      'Prevents opposite, self-cancelling fixes',
      'Works with any model',
    ],
    cons: [
      'Needs a sensible target performance to measure bias against',
      'Both problems can exist at once',
      'Noise in the labels sets a floor no fix can break through',
    ],
    math: {
      formulas: [{ label: 'Expected squared error decomposition', tex: String.raw`\mathbb{E}\big[(y-\hat f(x))^2\big]=\underbrace{\big(f(x)-\mathbb{E}[\hat f(x)]\big)^2}_{\text{bias}^2}+\underbrace{\mathbb{E}\big[(\hat f(x)-\mathbb{E}[\hat f(x)])^2\big]}_{\text{variance}}+\sigma^2` }],
      symbols: [['f(x)', 'true underlying function'], [String.raw`\hat f(x)`, 'model prediction (varies with the training sample)'], [String.raw`\sigma^2`, 'irreducible noise in the labels']],
      notes: 'The decomposition is exact for squared error; for other losses the same intuition applies.',
    },
    example: 'A Kolkata bank targets 0.80 recall for fraud. Model A: train recall 0.62, validation 0.60 → high bias; they add transaction-velocity features and switch to gradient boosting (train 0.88, val 0.79). Model B: train 0.97, validation 0.66 → high variance; they raise min_child_samples and add 6 months more data, reaching 0.78 validation.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_samples=1500, n_features=20, n_informative=10,
                           n_redundant=0, flip_y=0.03, class_sep=0.8, random_state=42)
target = 0.90   # business target accuracy

def diagnose(name, model):
    r = cross_validate(model, X, y, cv=5, return_train_score=True)
    tr, va = r["train_score"].mean(), r["test_score"].mean()
    bias, var = max(target - tr, 0), tr - va
    kind = "HIGH BIAS" if bias > var else "HIGH VARIANCE"
    print(f"{name:20s} train={tr:.3f} val={va:.3f} bias={bias:.3f} variance={var:.3f} -> {kind}")

diagnose("Logistic (C=0.001)", LogisticRegression(C=0.001, max_iter=1000))
diagnose("Random forest deep", RandomForestClassifier(n_estimators=100, random_state=42))`,
    output: 'The heavily regularised logistic regression is flagged HIGH BIAS (training score well below the 0.90 target); the unrestricted random forest has training accuracy 1.0 and a noticeable gap, flagged HIGH VARIANCE.',
    pitfalls: [
      'Measuring bias without a realistic target — sometimes 70% is the best achievable.',
      'Treating a gap caused by leakage or distribution shift between folds as ordinary variance.',
      'Applying several fixes at once, so you cannot tell which one helped.',
    ],
    related: ['bias-variance-tradeoff', 'underfitting', 'overfitting', 'learning-curves', 'validation-curves', 'error-analysis'],
    next: ['dec-diagnosis'],
    nextText: 'Use the diagnosis decision to pick your next move.',
  },

  'dec-diagnosis': {
    summary: 'Decide the next step from training vs validation scores: fix underfitting, fix overfitting, handle class-specific errors, or move on to evaluation.',
    simple: 'After training you look at two numbers (training and validation score) and one extra check (are errors concentrated in one class?). Both poor means underfitting. Training great but validation poor means overfitting. Both good and close means you are ready for final evaluation. Good overall numbers but a rare class being missed points to class-imbalance handling.',
    why: 'Each situation needs a different fix, and the wrong fix wastes time or makes the model worse. Making the decision explicit also stops you from endlessly tweaking a model that is already good enough, and from shipping a model whose headline score hides failure on the class the business actually cares about.',
    how: [
      'Compute CV training and validation scores with the business metric, and compare with the baseline and the target.',
      'Both scores poor (and close to each other) → underfitting: add features, use a more flexible model, reduce regularization.',
      'Training score high but validation much lower → overfitting: more data, stronger regularization, simpler model, early stopping.',
      'Both good and close to each other → stop tuning and move to stage 9 for one evaluation on the untouched test set.',
      'Overall score good, but the per-class report or confusion matrix shows the minority class is mostly missed → go to class imbalance handling.',
      'After any fix, re-run the same CV and come back to this decision.',
    ],
    example: 'A Gurugram insurer predicts claim fraud (4% fraud). Validation accuracy is 0.96 and training 0.97 — "both good and close"? The confusion matrix shows recall for fraud is only 0.22, so the right branch is "Good offline, but class-specific errors". After class weighting and threshold tuning, fraud recall reaches 0.71 at precision 0.35, which the investigations team accepts.',
    pitfalls: [
      'Judging "good" by accuracy on imbalanced data — always look at per-class metrics.',
      'Peeking at the test set to decide which branch you are on.',
      'Treating every small gap as overfitting; some gap is normal.',
    ],
    related: ['bias-variance-diagnosis', 'underfitting', 'overfitting', 'confusion-matrix', 'train-vs-validation', 'dec-imbalance'],
    next: ['underfitting', 'overfitting', 's9'],
  },
};
