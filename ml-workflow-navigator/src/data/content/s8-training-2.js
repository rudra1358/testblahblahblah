// Stage 8 — Hyperparameter tuning
export default {
  's8-hpo': {
    summary: 'Systematic ways to find good hyperparameter values with cross-validation: grid, random, Bayesian, Optuna, Hyperopt, Successive Halving, Hyperband and PBT.',
    simple: 'Hyperparameters are the settings you choose before training, like tree depth or regularization strength. This group covers the tools that try many settings for you and keep the best one according to cross-validation. They range from simple and exhaustive (grid search) to smart and budget-aware (Bayesian optimization, early-stopping methods). All of them must be run on training data only, never on the test set.',
  },

  'hyperparameter-tuning': {
    summary: 'Searching for the hyperparameter values that give the best cross-validated score, using only the training data.',
    simple: 'Every model has knobs you set before training — `C` for logistic regression, `max_depth` and `learning_rate` for boosting. Hyperparameter tuning tries different knob settings, measures each with cross-validation on the training data, and keeps the best. In scikit-learn you put preprocessing and the model in a Pipeline and refer to the model knobs as `model__C`, `model__max_depth` and so on. The test set is never used, so its score stays an honest final check.',
    why: 'Default hyperparameters are a reasonable start but rarely optimal for your data; tuning often adds a few points of F1 or cuts error by 5–15%. Doing it by hand is slow, biased and unreproducible. A systematic search with CV gives a defensible choice. Using the test set for tuning would make the final score optimistic, because you would have chosen the settings that happen to fit those particular test rows — you would have no unbiased estimate left.',
    how: [
      'Fix the metric (the business metric, e.g., F1 or MAE) and the CV splitter (stratified, grouped or time-based).',
      'Put all preprocessing and the model in a Pipeline so each fold re-learns preprocessing without leakage.',
      'Define a search space: a list of values for grid search, or distributions (log-uniform for C, learning_rate) for random/Bayesian search.',
      'Choose a method with the "Which tuning method?" decision: grid, random, Bayesian/Optuna or successive halving.',
      'Run the search on the training data; it refits the best pipeline on all training data (refit=True).',
      'Inspect cv_results_: is the best value at the edge of the range? If so, widen the range and search again.',
      'For an unbiased estimate of the whole tuning procedure, use nested CV; otherwise evaluate the final model once on the test set.',
    ],
    whenToUse: [
      'After a baseline and diagnosis show the model is promising but not yet at target',
      'Models whose performance depends strongly on settings (SVMs, boosting, KNN)',
      'Before a final comparison between model families',
    ],
    whenToAvoid: [
      'When the diagnosis shows the problem is data or features — tuning will not fix bad inputs',
      'When gains are smaller than the CV standard deviation; you are tuning noise',
      'Huge searches on small data, which overfit the validation folds',
    ],
    pros: [
      'Reproducible and objective choice of settings',
      'Often a meaningful accuracy gain for little human effort',
      'Pipeline + CV keeps it leakage-free',
      'Results table shows how sensitive the model is to each setting',
    ],
    cons: [
      'Computationally expensive (configurations × folds fits)',
      'Can overfit the CV folds with very large search spaces',
      'Easy to waste time tuning when features are the real bottleneck',
    ],
    example: 'A Surat textile exporter forecasts which buyers will reorder. A default random forest gives CV F1 0.63. A RandomizedSearchCV with 40 configurations over max_depth, min_samples_leaf and max_features (5-fold, about 6 minutes) reaches 0.68. The held-out test F1 is 0.67, confirming the gain is real.',
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

pipe = Pipeline([("scale", StandardScaler()), ("model", SVC())])
print("Tunable names include:", [k for k in pipe.get_params() if k.startswith("model__")][:4])

grid = {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.001]}
search = GridSearchCV(pipe, grid, cv=5, scoring="accuracy")
search.fit(X_train, y_train)                 # test set never touched here

print("Best params:", search.best_params_)
print(f"Best CV accuracy: {search.best_score_:.3f}")
print(f"Final test accuracy (looked at once): {search.score(X_test, y_test):.3f}")`,
    output: 'Lists some model__ parameter names, the best C/gamma combination, a CV accuracy around 0.97–0.98 and a similar test accuracy.',
    pitfalls: [
      'Scaling or encoding outside the Pipeline, leaking validation-fold statistics.',
      'Tuning on the test set or picking the model with the best test score.',
      'Best value sits at the edge of the grid — the true optimum is probably outside it.',
      'Using a different scoring metric for tuning than the business cares about.',
    ],
    related: ['cross-validation', 'nested-cv', 'sklearn-pipeline', 'validation-curves', 'grid-search', 'random-search'],
    next: ['dec-hpo-method'],
    nextText: 'Pick the search method that fits the number of hyperparameters and your compute budget.',
  },

  'dec-hpo-method': {
    summary: 'Choose grid, random, Bayesian/Optuna or successive-halving search based on the number of hyperparameters and how expensive each fit is.',
    simple: 'The right tuning method depends on two things: how many knobs you are turning and how long one model takes to train. With two or three knobs and a fast model, just try every combination (grid search). With many knobs and a fixed budget, sample combinations randomly. If each fit is slow, use a smart method that learns from previous trials (Bayesian optimization, most easily via Optuna). If the space is huge, stop bad candidates early with successive halving.',
    why: 'Grid search cost grows multiplicatively: 5 values for each of 6 hyperparameters is 15,625 combinations × 5 folds. Picking the method that matches your problem means you get a near-optimal model in minutes rather than days, and you avoid wasting compute on obviously bad settings.',
    how: [
      'Count the hyperparameters that really matter (usually 2–6) and estimate the time for one CV fit.',
      '2–3 hyperparameters and a cheap model (seconds per fit) → GridSearchCV: exhaustive and simple.',
      'Many hyperparameters but a limited budget → RandomizedSearchCV with distributions and n_iter set to what you can afford.',
      'Expensive model (minutes per fit) and you want each trial to count → Bayesian optimization, which uses past results to choose the next trial.',
      'You want a practical, well-maintained library for that smart search, with pruning and plots → Optuna.',
      'Huge search space where bad configurations can be spotted with little data or few iterations → Successive Halving (HalvingGridSearchCV / HalvingRandomSearchCV).',
      'Whatever you choose: Pipeline + CV on training data, same metric, and a fixed random_state.',
    ],
    example: 'A Noida edtech startup tunes three models. Logistic regression with only C and class_weight: grid search, 10 combinations, 4 seconds. LightGBM with 7 hyperparameters on 500,000 rows (90 s per fit): Optuna with 40 trials and a pruner, about 45 minutes. A quick screen of 300 SVM configurations: HalvingRandomSearchCV, which kills most of them after training on 5% of the data.',
    pitfalls: [
      'Using a giant grid "to be safe" — it wastes compute and overfits the CV folds.',
      'Assuming Bayesian methods always win; for cheap models random search is just as good and simpler.',
      'Comparing methods that used different CV splits or metrics.',
    ],
    related: ['hyperparameter-tuning', 'grid-search', 'random-search', 'bayesian-optimization', 'optuna', 'successive-halving'],
    next: ['grid-search', 'random-search', 'optuna'],
  },

  'grid-search': {
    summary: 'GridSearchCV tries every combination in a hand-specified grid of hyperparameter values and keeps the one with the best cross-validated score.',
    simple: 'Grid search is the brute-force approach: you list a few values for each hyperparameter, and it trains and cross-validates a model for every combination. With C in [0.1, 1, 10] and class_weight in [None, "balanced"], that is 6 combinations, each trained 5 times with 5-fold CV. It is simple and thorough, but the number of combinations explodes as you add hyperparameters.',
    why: 'It is the most transparent and reproducible tuning method — you know exactly which settings were tried — and for small search spaces it is guaranteed to find the best value on the grid. It also produces a complete results table that shows how performance changes across the grid.',
    how: [
      'Build a Pipeline (e.g., scaler + model) and name the model step, e.g., "model".',
      'Write param_grid as a dict: {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}.',
      'Create GridSearchCV(pipe, param_grid, cv=StratifiedKFold(5), scoring="f1", n_jobs=-1).',
      'Call fit(X_train, y_train): it runs (combinations × folds) fits, then refits the best on all training data.',
      'Read best_params_, best_score_ and cv_results_ (convert to a DataFrame to compare).',
      'If the best value is at the edge of a list, extend the grid in that direction and repeat.',
    ],
    whenToUse: [
      '2–3 hyperparameters with a handful of values each',
      'Fast models (linear models, small trees, KNN)',
      'Fine-tuning around a region found by random search',
      'When you need a fully reproducible, auditable search',
    ],
    whenToAvoid: [
      'More than about 4 hyperparameters — the grid explodes',
      'Continuous hyperparameters where the best value may fall between grid points',
      'Slow models where each fit takes minutes',
    ],
    pros: [
      'Simple, exhaustive and deterministic',
      'Easy to explain and audit',
      'Parallelises trivially with n_jobs',
      'Complete results table for analysis',
    ],
    cons: [
      'Cost grows exponentially with the number of hyperparameters',
      'Wastes trials on unimportant hyperparameters',
      'Only tests the exact values you listed',
    ],
    example: 'A Lucknow microfinance company tunes a logistic-regression default model: C in 5 values × class_weight in 2 values = 10 combinations × 5 folds = 50 fits, finishing in 8 seconds. Best: C = 0.1, class_weight = "balanced", CV recall 0.71 versus 0.48 with defaults.',
    code: String.raw`import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=1500, n_features=15, weights=[0.85, 0.15], random_state=42)
pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
param_grid = {"model__C": [0.01, 0.1, 1, 10, 100],
              "model__class_weight": [None, "balanced"]}

search = GridSearchCV(pipe, param_grid, scoring="recall",
                      cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=1)
search.fit(X, y)   # in a real project: X_train, y_train only

res = pd.DataFrame(search.cv_results_)[["param_model__C", "param_model__class_weight",
                                         "mean_test_score", "rank_test_score"]]
print(res.sort_values("rank_test_score").head(5).to_string(index=False))
print("Best:", search.best_params_, f"recall={search.best_score_:.3f}")`,
    output: 'A table of the 5 best combinations sorted by rank — "balanced" class weights dominate the top — followed by the best parameters and their mean CV recall.',
    pitfalls: [
      'Forgetting the model__ prefix, which raises "Invalid parameter".',
      'Using a linear grid for C or alpha instead of a log-spaced one.',
      'Running the search on all data and then reporting best_score_ as the final performance.',
    ],
    related: ['random-search', 'hyperparameter-tuning', 'successive-halving', 'stratified-kfold', 'validation-curves'],
    next: ['random-search', 'feature-improvement'],
    nextText: 'For larger search spaces, switch to random search; once tuned, look at feature and data improvements.',
  },

  'random-search': {
    summary: 'RandomizedSearchCV samples a fixed number of random hyperparameter combinations from distributions — usually as good as grid search at a fraction of the cost.',
    simple: 'Instead of trying every combination, random search draws, say, 30 random combinations from ranges you specify, such as "learning_rate between 0.01 and 0.3 on a log scale". Because usually only one or two hyperparameters matter a lot, random sampling explores each of them at many more distinct values than a grid would. You control the cost directly with `n_iter`.',
    why: 'Research (Bergstra & Bengio, 2012) showed random search finds equally good or better settings than grid search with far fewer trials when some hyperparameters are unimportant — which is almost always the case. It handles continuous ranges naturally and its budget is independent of the number of hyperparameters.',
    how: [
      'Build a Pipeline and define param_distributions using scipy.stats distributions, e.g., loguniform(1e-3, 1e1) or randint(2, 20), or lists for categorical options.',
      'Set n_iter to your budget (e.g., 20–60) and random_state for reproducibility.',
      'Create RandomizedSearchCV(pipe, param_distributions, n_iter=..., cv=5, scoring=...).',
      'Fit on training data; it evaluates n_iter random combinations with CV and refits the best.',
      'Look at cv_results_ to see which ranges perform well, then optionally narrow them and run a small grid or a second random search.',
    ],
    whenToUse: [
      '4 or more hyperparameters',
      'Continuous hyperparameters like learning_rate, alpha, C',
      'A fixed compute budget (n_iter fits exactly the time you have)',
      'A first broad exploration before fine-tuning',
    ],
    whenToAvoid: [
      'Only 1–2 hyperparameters with few values — grid search is just as cheap and exhaustive',
      'Very expensive models where every trial must be chosen carefully — consider Bayesian optimization',
    ],
    pros: [
      'Budget controlled by n_iter, not by the number of hyperparameters',
      'Explores continuous ranges well',
      'Trivially parallel and easy to use',
      'Often matches grid search with 5–10× fewer fits',
    ],
    cons: [
      'Random — may miss a narrow optimum; results vary with the seed',
      'Does not learn from previous trials',
      'Requires choosing sensible distributions (log vs linear)',
    ],
    example: 'A Bhopal agritech company predicts crop-loan repayment with gradient boosting and 6 hyperparameters. A 4-value grid would need 4,096 combinations; RandomizedSearchCV with n_iter=40 takes 12 minutes and reaches CV ROC-AUC 0.842, versus 0.845 from a much longer search.',
    code: String.raw`from scipy.stats import loguniform, randint
from sklearn.datasets import make_classification
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, random_state=42)
pipe = Pipeline([("scale", StandardScaler()),
                 ("model", SGDClassifier(loss="log_loss", random_state=42))])
param_dist = {
    "model__alpha": loguniform(1e-6, 1e-1),          # log scale: spans 5 orders of magnitude
    "model__l1_ratio": [0.0, 0.15, 0.5, 0.85, 1.0],
    "model__penalty": ["elasticnet"],
    "model__max_iter": randint(5, 50),
}
search = RandomizedSearchCV(pipe, param_dist, n_iter=15, cv=3, scoring="roc_auc",
                            random_state=42, n_jobs=1)
search.fit(X, y)   # in a real project: training data only
print(f"Best CV ROC-AUC: {search.best_score_:.3f}")
for k, v in search.best_params_.items():
    print(f"  {k} = {v:.2e}" if isinstance(v, float) else f"  {k} = {v}")`,
    output: 'Prints the best cross-validated ROC-AUC and the sampled values of alpha, l1_ratio, penalty and max_iter that achieved it (possibly with harmless convergence warnings for low max_iter).',
    pitfalls: [
      'Using uniform(0.001, 1) for learning_rate — most samples land above 0.1; use loguniform.',
      'Setting n_iter so low (e.g., 5) that the search is mostly luck.',
      'Forgetting random_state, so results cannot be reproduced.',
    ],
    related: ['grid-search', 'bayesian-optimization', 'optuna', 'hyperparameter-tuning', 'successive-halving'],
    next: ['bayesian-optimization', 'feature-improvement'],
    nextText: 'If fits are expensive, a smarter search that learns from past trials saves time.',
  },

  'bayesian-optimization': {
    summary: 'A tuning strategy that builds a probabilistic model of score vs hyperparameters and uses it to choose the most promising next trial.',
    simple: 'Grid and random search choose trials blindly. Bayesian optimization learns as it goes: after each trial it updates a cheap "surrogate" model that predicts the CV score for any hyperparameter setting, together with how uncertain that prediction is. It then picks the next setting that best balances "probably good" (exploitation) and "we know little about this area" (exploration). It usually reaches a good result in far fewer trials.',
    why: 'When one cross-validated fit takes minutes or hours, you can only afford tens of trials. Spending them wisely matters, and a method that remembers what worked focuses on promising regions instead of wasting trials on settings similar to known bad ones.',
    how: [
      'Define the search space (ranges and distributions) and the objective: mean CV score of the pipeline for given hyperparameters.',
      'Run a few random trials to start.',
      'Fit a surrogate model to (hyperparameters → score) pairs — commonly a Gaussian process or a Tree-structured Parzen Estimator (TPE).',
      'Use an acquisition function such as Expected Improvement to pick the next hyperparameters to try.',
      'Evaluate that trial with CV, add the result to the history, and refit the surrogate.',
      'Repeat until the trial budget or time limit is reached; return the best trial.',
    ],
    whenToUse: [
      'Each fit is expensive (large data, boosting with many trees)',
      'Up to roughly 20 hyperparameters, mostly continuous',
      'A small trial budget (20–200 trials)',
    ],
    whenToAvoid: [
      'Very cheap models — random search in parallel is simpler and just as good',
      'Massively parallel clusters where sequential "learn from the last trial" limits throughput',
      'When you need a fully exhaustive, auditable search of a tiny grid',
    ],
    pros: [
      'Needs fewer trials than grid or random search',
      'Handles continuous, integer and categorical hyperparameters',
      'Mature libraries: Optuna, Hyperopt, scikit-optimize',
    ],
    cons: [
      'Mostly sequential, so harder to parallelise',
      'Overhead of the surrogate model is wasted for cheap fits',
      'Can get stuck near a local optimum if exploration is too low',
    ],
    math: {
      formulas: [{ label: 'Expected Improvement acquisition', tex: String.raw`\mathrm{EI}(\lambda)=\mathbb{E}\big[\max\big(0,\ s(\lambda)-s^{*}\big)\big]` }],
      symbols: [[String.raw`\lambda`, 'a candidate hyperparameter setting'], [String.raw`s(\lambda)`, 'CV score predicted by the surrogate (a random variable)'], ['s^{*}', 'best score observed so far']],
      notes: 'The next trial is the λ with the highest expected improvement over the current best.',
    },
    example: 'A Kochi shipping company trains an XGBoost ETA model on 3 million voyages; one 3-fold CV run takes 6 minutes. Random search needed about 80 trials (8 hours) to reach MAE 2.1 hours; Bayesian optimization with TPE reached 2.08 in 30 trials (3 hours).',
    code: String.raw`import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.WARNING)
X, y = load_breast_cancer(return_X_y=True)

def objective(trial):
    C = trial.suggest_float("C", 1e-2, 1e2, log=True)
    gamma = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
    pipe = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma))
    return cross_val_score(pipe, X, y, cv=3, scoring="accuracy").mean()

# TPE is a Bayesian-optimization sampler: it models good vs bad regions from past trials
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=20)
print(f"Best CV accuracy: {study.best_value:.3f}")
print("Best params:", {k: round(v, 4) for k, v in study.best_params.items()})`,
    output: 'After 20 guided trials, prints a best CV accuracy around 0.97–0.98 and the chosen C and gamma.',
    pitfalls: [
      'Expecting miracles with very few trials (under ~10) — the surrogate has nothing to learn from.',
      'Defining ranges on a linear scale for parameters that act multiplicatively.',
      'Optimising a noisy single split; use CV in the objective.',
    ],
    related: ['optuna', 'hyperopt', 'random-search', 'gaussian-process', 'hyperparameter-tuning', 'bayes-theorem'],
    next: ['optuna'],
    nextText: 'Optuna is the most practical way to use Bayesian optimization in Python.',
  },

  optuna: {
    summary: 'A Python hyperparameter-optimization library with a define-by-run API, TPE Bayesian sampling, pruning of bad trials and built-in visualisations.',
    simple: 'Optuna lets you write tuning as a normal Python function: inside `objective(trial)` you ask `trial.suggest_float("C", 0.01, 100, log=True)`, build your pipeline, and return the CV score. Optuna then runs many trials, using a Bayesian sampler (TPE by default) to pick promising values. It can also prune — stop early — trials that look bad halfway through. It works with scikit-learn, XGBoost, LightGBM and deep-learning libraries alike.',
    why: 'Hand-rolling Bayesian optimization is complex, and scikit-learn\'s built-in searches do not learn from past trials. Optuna gives smart search, conditional search spaces (e.g., only tune `gamma` if the kernel is "rbf"), pruning and result storage in a few lines, which makes it a common default in industry and Kaggle.',
    how: [
      'Write objective(trial): sample hyperparameters with trial.suggest_float / suggest_int / suggest_categorical.',
      'Build the Pipeline with those values and return the mean cross_val_score on training data.',
      'Create a study: optuna.create_study(direction="maximize", sampler=TPESampler(seed=42)).',
      'Call study.optimize(objective, n_trials=50) (or timeout=...).',
      'Read study.best_params / best_value; inspect study.trials_dataframe() or optuna.visualization plots.',
      'Refit the pipeline with best_params on all training data, then evaluate once on the test set.',
      'Optionally add a pruner (MedianPruner, HyperbandPruner) and report intermediate scores with trial.report for early stopping.',
    ],
    whenToUse: [
      'Medium-to-large search spaces with expensive models',
      'Conditional hyperparameters (different settings per model type)',
      'You want pruning, persistence (SQLite) or distributed tuning',
      'Tuning gradient boosting libraries (XGBoost, LightGBM, CatBoost)',
    ],
    whenToAvoid: [
      'A tiny grid with a fast model — GridSearchCV is simpler',
      'Environments where only scikit-learn is allowed',
    ],
    pros: [
      'Define-by-run API: search spaces are plain Python, including if/else',
      'Smart TPE sampling plus pruning saves compute',
      'Great visualisations (optimisation history, parameter importance)',
      'Actively maintained; integrates with most ML libraries',
    ],
    cons: [
      'You must write the CV loop and refit yourself (unlike GridSearchCV)',
      'Results depend on the seed and number of trials',
      'Easy to overfit the CV score with hundreds of trials on small data',
    ],
    example: 'A Bengaluru quick-commerce company tunes a LightGBM demand model with Optuna: 7 hyperparameters, 50 trials, HyperbandPruner. Pruning stops 60% of trials early, so the search finishes in 25 minutes instead of 70, and validation MAPE improves from 18.4% to 15.9%.',
    code: String.raw`import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
X, y = make_classification(n_samples=1200, n_features=15, n_informative=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

def objective(trial):
    kind = trial.suggest_categorical("model", ["logreg", "forest"])   # conditional space
    if kind == "logreg":
        model = LogisticRegression(C=trial.suggest_float("C", 1e-3, 1e2, log=True), max_iter=1000)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42,
                                       max_depth=trial.suggest_int("max_depth", 2, 12))
    pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
    return cross_val_score(pipe, X_train, y_train, cv=3, scoring="f1").mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=15)
print("Best params:", study.best_params)
print(f"Best CV F1: {study.best_value:.3f}")
print(study.trials_dataframe()[["number", "value", "params_model"]].head(5).to_string(index=False))`,
    output: 'Prints the best model type with its tuned hyperparameter, the best CV F1, and the first five trials with their scores.',
    pitfalls: [
      'Returning the test-set score from the objective — that is tuning on test data.',
      'Forgetting log=True for scale-type parameters.',
      'Not setting the sampler seed, so runs are not reproducible.',
    ],
    related: ['bayesian-optimization', 'hyperopt', 'hyperband', 'lightgbm', 'xgboost', 'experiment-tracking'],
    next: ['feature-improvement', 's9'],
    nextText: 'With good hyperparameters, look for remaining gains in features and data, or move to evaluation.',
  },

  hyperopt: {
    summary: 'An older Python library for Bayesian hyperparameter optimization with the TPE algorithm, using an explicit search-space dictionary and fmin().',
    simple: 'Hyperopt was one of the first popular libraries to bring Bayesian optimization (the TPE algorithm) to Python. You describe the search space up front with `hp.loguniform`, `hp.choice` and friends, write an objective that returns a loss to minimise, and call `fmin`. It is still used in older codebases and in some platforms (e.g., Databricks integrations). For new projects, Optuna offers a similar algorithm with a friendlier API.',
    why: 'Like Optuna, Hyperopt spends a limited trial budget wisely by learning from past trials. Knowing it helps you read and maintain existing projects, and its explicit search-space dictionary is a useful way to think about nested/conditional spaces.',
    how: [
      'Define the space: {"C": hp.loguniform("C", log(1e-3), log(1e2)), ...}.',
      'Write objective(params) that builds the pipeline, runs CV on training data and returns {"loss": -score, "status": STATUS_OK}.',
      'Create a Trials() object to record history.',
      'Call fmin(objective, space, algo=tpe.suggest, max_evals=50, trials=trials).',
      'Use space_eval(space, best) to turn the result back into real values (hp.choice returns indices).',
      'Refit with the best values and evaluate once on the test set.',
    ],
    whenToUse: [
      'Maintaining existing code that already uses Hyperopt',
      'Platforms with built-in Hyperopt support (e.g., SparkTrials for distributed tuning)',
    ],
    whenToAvoid: [
      'New projects — Optuna is more actively developed and easier to use',
      'You need modern pruning and visualisation features',
    ],
    pros: [
      'Proven TPE algorithm',
      'Expressive nested search spaces',
      'Distributed tuning via SparkTrials / MongoTrials',
    ],
    cons: [
      'Less active development than Optuna',
      'Minimises loss only — you must negate scores',
      'hp.choice returns indices, a common source of bugs',
    ],
    example: 'A Mumbai bank\'s 2019 credit-scoring pipeline tunes XGBoost with Hyperopt and SparkTrials across 8 workers, 100 evaluations per weekly retrain. A new team member keeps it running, while new models are tuned with Optuna.',
    code: String.raw`import numpy as np
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
space = {
    "C": hp.loguniform("C", np.log(1e-3), np.log(1e2)),
    "class_weight": hp.choice("class_weight", [None, "balanced"]),
}

def objective(params):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    score = cross_val_score(pipe, X, y, cv=5, scoring="f1").mean()
    return {"loss": -score, "status": STATUS_OK}   # hyperopt minimises

trials = Trials()
best = fmin(objective, space, algo=tpe.suggest, max_evals=20, trials=trials,
            rstate=np.random.default_rng(42))
print("Best params:", space_eval(space, best))
print(f"Best CV F1: {-min(trials.losses()):.3f}")`,
    output: 'Prints the best C and class_weight (converted from index with space_eval) and the best CV F1, around 0.98.',
    pitfalls: [
      'Returning the score instead of its negative, so Hyperopt finds the worst model.',
      'Reading best["class_weight"] directly — it is an index, not the value; use space_eval.',
    ],
    related: ['optuna', 'bayesian-optimization', 'random-search', 'hyperparameter-tuning'],
    next: ['optuna'],
    nextText: 'For new work, the same ideas are easier in Optuna.',
  },

  'successive-halving': {
    summary: 'Start many candidate configurations on a small budget (few rows or iterations), keep the best fraction, and give survivors more budget each round.',
    simple: 'Successive Halving is a tournament. In round 1, every candidate trains on a small slice of data, say 100 rows. Only the top third survive to round 2, where they get 300 rows; the top third of those get 900 rows, and so on. Bad configurations are eliminated cheaply, and the full budget is spent only on the few finalists. In scikit-learn this is `HalvingGridSearchCV` and `HalvingRandomSearchCV`.',
    why: 'Most configurations in a big search space are clearly bad, and you can often tell that from a cheap, small-budget run. Giving every candidate the full budget wastes most of the compute. Successive Halving can evaluate many more candidates in the same time as a normal grid or random search.',
    how: [
      'Enable the experimental API: from sklearn.experimental import enable_halving_search_cv.',
      'Define a grid or distributions as usual, on a Pipeline.',
      'Choose the resource: "n_samples" (default) or an iteration parameter such as model__n_estimators.',
      'Set factor (e.g., 3): each round keeps the top 1/factor of candidates and multiplies their resource by factor.',
      'Round 1: all candidates run CV with min_resources; rank by score.',
      'Repeat until one round reaches max_resources or few candidates remain; refit the best on all training data.',
    ],
    whenToUse: [
      'Large search spaces (hundreds of candidates)',
      'Large datasets where small subsets are still informative',
      'Iterative models where performance after few iterations predicts final performance',
    ],
    whenToAvoid: [
      'Small datasets — tiny subsets give unreliable early rankings',
      'Models whose ranking changes a lot with more data (e.g., complex models look bad on small data and get eliminated)',
      'Small grids where plain GridSearchCV is already fast',
    ],
    pros: [
      'Evaluates many more candidates for the same compute',
      'Drop-in replacement for GridSearchCV / RandomizedSearchCV',
      'Simple, well-understood algorithm',
    ],
    cons: [
      'Still marked experimental in scikit-learn',
      'Early rounds can wrongly eliminate "slow starters"',
      'Extra settings (factor, min_resources) to choose',
    ],
    example: 'An Ahmedabad pharma distributor screens 243 random-forest configurations for stock-out prediction on 400,000 rows. HalvingRandomSearchCV starts them on 5,000 rows, keeps 81, 27, 9 and finally 3 on the full data, finishing in 14 minutes versus an estimated 3 hours for RandomizedSearchCV over the same 243.',
    code: String.raw`from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingRandomSearchCV
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint

X, y = make_classification(n_samples=3000, n_features=20, n_informative=8, random_state=42)
pipe = Pipeline([("model", RandomForestClassifier(n_estimators=50, random_state=42))])
param_dist = {"model__max_depth": randint(2, 20),
              "model__min_samples_leaf": randint(1, 30),
              "model__max_features": ["sqrt", "log2", None]}

search = HalvingRandomSearchCV(pipe, param_dist, factor=3, resource="n_samples",
                               min_resources=150, cv=3, random_state=42, n_jobs=1)
search.fit(X, y)
for i, (n_c, n_r) in enumerate(zip(search.n_candidates_, search.n_resources_)):
    print(f"round {i}: {n_c:3d} candidates on {n_r:4d} samples")
print("Best:", search.best_params_, f"CV acc={search.best_score_:.3f}")`,
    output: 'Shows each round with the number of candidates shrinking (e.g., 20 → 7 → 3) while samples per candidate grow (150 → 450 → 1350), then the best parameters and CV accuracy.',
    pitfalls: [
      'Forgetting the enable_halving_search_cv import, causing an ImportError.',
      'Using min_resources so small that early rankings are random.',
      'Halving on n_samples with stratification-sensitive rare classes — small subsets may lack minority examples.',
    ],
    related: ['hyperband', 'random-search', 'grid-search', 'optuna', 'hyperparameter-tuning'],
    next: ['hyperband'],
    nextText: 'Hyperband removes the guesswork about how aggressively to halve.',
  },

  hyperband: {
    summary: 'Runs several Successive-Halving "brackets" with different aggressiveness, so you need not guess how early bad trials can be judged.',
    simple: 'Successive Halving has a dilemma: start many candidates on a tiny budget (fast but risky) or fewer candidates on a larger budget (safer but slower)? Hyperband simply runs several brackets covering both extremes and everything in between, then keeps the best result. The "budget" is usually training epochs or boosting rounds. It is most popular for neural networks, but works for any model trained iteratively.',
    why: 'You rarely know in advance how quickly good and bad configurations separate. Hyperband hedges across that uncertainty with strong theoretical guarantees and typically finds good configurations much faster than random search, especially when each full training run is long.',
    how: [
      'Choose a resource (epochs, boosting rounds, or data size) with a maximum R and a reduction factor η (often 3).',
      'Create several brackets: the most aggressive starts very many configurations on a tiny budget; the most conservative starts few configurations on the full budget.',
      'Within each bracket run Successive Halving: train, rank, keep the top 1/η, increase their budget by η.',
      'Collect the best configuration across all brackets.',
      'In Optuna, use HyperbandPruner with trial.report / trial.should_prune to apply the same idea to iterative training.',
    ],
    whenToUse: [
      'Iterative training where intermediate scores are available (epochs, boosting rounds)',
      'Long training runs and large search spaces',
      'You do not know how early bad configurations can be spotted',
    ],
    whenToAvoid: [
      'Models trained in one shot with no meaningful intermediate score (e.g., most linear models, KNN)',
      'Small, cheap searches — plain random or grid search is simpler',
    ],
    pros: [
      'No need to tune the halving aggressiveness',
      'Large speed-ups over random search for iterative models',
      'Available as Optuna HyperbandPruner, Ray Tune and Keras Tuner',
    ],
    cons: [
      'Mostly useful for iterative models; little benefit for scikit-learn one-shot estimators',
      'More moving parts to configure (R, η)',
      'Like halving, can kill slow starters',
    ],
    example: 'A Bengaluru speech-tech startup tunes a neural intent classifier where full training is 50 epochs (40 minutes). Hyperband with η=3 explores 150 configurations, most stopped after 2–6 epochs, and finds a model with 93.1% validation accuracy in 9 GPU-hours versus 30 for random search.',
    code: String.raw`import optuna
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np

optuna.logging.set_verbosity(optuna.logging.WARNING)
X, y = load_digits(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_tr)
X_tr, X_val = scaler.transform(X_tr), scaler.transform(X_val)

def objective(trial):
    alpha = trial.suggest_float("alpha", 1e-6, 1e-1, log=True)
    clf = SGDClassifier(alpha=alpha, random_state=42)
    for epoch in range(20):                       # the "resource" is epochs
        clf.partial_fit(X_tr, y_tr, classes=np.unique(y))
        acc = clf.score(X_val, y_val)
        trial.report(acc, epoch)
        if trial.should_prune():                  # Hyperband decides to stop early
            raise optuna.TrialPruned()
    return acc

study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=42),
                            pruner=optuna.pruners.HyperbandPruner(min_resource=2, max_resource=20, reduction_factor=3))
study.optimize(objective, n_trials=20)
pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
print(f"Best val accuracy: {study.best_value:.3f}, alpha={study.best_params['alpha']:.2e}")
print(f"Pruned trials: {pruned} of {len(study.trials)}")`,
    output: 'Prints the best validation accuracy (around 0.95) with its alpha, and how many of the 20 trials Hyperband stopped early.',
    pitfalls: [
      'Using it on models without meaningful intermediate scores.',
      'Reporting the pruning metric on the test set instead of a validation split.',
      'Setting min_resource so low that early scores are pure noise.',
    ],
    related: ['successive-halving', 'optuna', 'population-based-training', 'random-search', 'stochastic-gradient-descent'],
    next: ['population-based-training', 'feature-improvement'],
    nextText: 'Population-Based Training goes further by changing hyperparameters during training.',
  },

  'population-based-training': {
    summary: 'Trains a population of models in parallel and periodically copies the weights of the best ones into the worst, then mutates their hyperparameters.',
    simple: 'Population-Based Training (PBT), from DeepMind, treats tuning like evolution. You start, say, 16 models with random hyperparameters and train them in parallel. Every few epochs the poor performers copy the weights and settings of strong performers ("exploit") and then randomly perturb those settings, e.g., learning rate × 0.8 or × 1.2 ("explore"). The result is not just a good setting but a good schedule of settings over time. It is used almost entirely for deep learning and reinforcement learning, typically via Ray Tune.',
    why: 'For long neural-network training, the best learning rate or regularization often changes as training progresses. Normal tuning picks one fixed value and needs many full runs; PBT adapts hyperparameters within a single (parallel) training run, using roughly the same compute as a small random search.',
    how: [
      'Start N workers, each training the same model architecture with random hyperparameters.',
      'Train every worker for a fixed interval (e.g., 5 epochs) and record its validation score.',
      'Exploit: workers in the bottom fraction copy model weights and hyperparameters from the top fraction.',
      'Explore: perturb the copied hyperparameters (multiply by 0.8 or 1.2, or resample).',
      'Continue training and repeat until the budget is used; keep the best worker and its hyperparameter schedule.',
    ],
    whenToUse: [
      'Deep learning or reinforcement learning with long training runs',
      'Hyperparameters that benefit from schedules (learning rate, augmentation strength)',
      'You have parallel hardware (many GPUs/CPUs)',
    ],
    whenToAvoid: [
      'Classic scikit-learn models trained in one shot — there are no weights to copy mid-training',
      'Limited hardware with no parallelism',
      'When you need a single, simple, reproducible hyperparameter value',
    ],
    pros: [
      'Finds hyperparameter schedules, not just fixed values',
      'Efficient use of parallel compute',
      'Strong results on large neural and RL models',
    ],
    cons: [
      'Requires infrastructure (Ray Tune) and checkpointing',
      'Hard to reproduce exactly',
      'Overkill for most tabular, scikit-learn projects',
    ],
    example: 'A Hyderabad video-analytics company fine-tunes an image model on 16 GPUs. PBT with 16 workers perturbing learning rate and dropout every 2 epochs reaches 91.4% validation accuracy in one 20-hour run, matching what a 64-trial random search needed four days to find.',
    code: String.raw`# Conceptual sketch with Ray Tune (syntax-checked only; requires ray[tune])
from ray import tune
from ray.tune.schedulers import PopulationBasedTraining

def train_model(config):
    # build a model with config["lr"], train a few epochs at a time,
    # save a checkpoint, then report the validation score each interval
    for epoch in range(20):
        val_acc = 0.5 + 0.02 * epoch          # placeholder for real training
        tune.report({"val_acc": val_acc})

pbt = PopulationBasedTraining(
    time_attr="training_iteration",
    perturbation_interval=4,                  # exploit/explore every 4 iterations
    hyperparam_mutations={"lr": tune.loguniform(1e-4, 1e-1)},
)
tuner = tune.Tuner(
    train_model,
    param_space={"lr": tune.loguniform(1e-4, 1e-1)},
    tune_config=tune.TuneConfig(scheduler=pbt, metric="val_acc", mode="max", num_samples=8),
)
results = tuner.fit()
print(results.get_best_result().config)`,
    output: 'With Ray installed, trains 8 workers, periodically copies the best into the worst and mutates lr, then prints the best configuration. (Shown for illustration; not executed here.)',
    pitfalls: [
      'Forgetting checkpointing — without saved weights, "exploit" cannot copy anything.',
      'Using PBT for small tabular models where a simple search is enough.',
    ],
    related: ['hyperband', 'successive-halving', 'learning-rate-scheduling', 'bayesian-optimization', 'hyperparameter-tuning'],
    next: ['feature-improvement'],
    nextText: 'For most tabular projects, the next gains come from better features and data, not more exotic tuning.',
  },
};
