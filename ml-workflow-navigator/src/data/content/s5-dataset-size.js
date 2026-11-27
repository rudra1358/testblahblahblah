export default {
  'dec-dataset-size': {
    summary: 'On very small datasets a single train/test split or one K-Fold run gives a noisy score — repeat the CV, use LOOCV for tiny data, or nest it when tuning.',
    simple: 'Dataset size is a separate question from the task type. With thousands of rows, one 5-fold cross-validation gives a stable estimate. With a few hundred rows, the score can swing by several points just by changing which rows land in which fold. On small data you therefore repeat cross-validation and report the average and the spread. Whatever you choose here, keep the splitter you picked earlier (stratified for classification, grouped for entities, time-ordered for time series).',
    why: 'An evaluation score is itself an estimate with random error. Its variance grows as the test folds get smaller: on a 200-row dataset each fold of 5-fold CV has only 40 rows, so one misclassified row moves accuracy by 2.5 percentage points. Without repetition you may pick a model that only looked better by luck of the split, or report a number to stakeholders that will not hold up.',
    how: [
      'Count the rows (and, for classification, the rows in the rarest class — that is what really limits you).',
      'Thousands of rows or more → a single 5- or 10-fold CV with the appropriate splitter is enough.',
      'A few hundred rows → `RepeatedStratifiedKFold` / `RepeatedKFold` (e.g. 5 folds × 10 repeats) and report mean ± standard deviation.',
      'Dozens of rows and a fast model → Leave-One-Out is possible, but remember its estimate has high variance; repeated K-Fold is usually the better default.',
      'If you also tune hyperparameters on the small dataset, wrap the search in an outer CV loop (nested CV) so the reported score is not optimistically biased.',
      'Grouped or time-ordered data keep their special splitters — repetition must not break the grouping or the time order.',
    ],
    example: 'A hospital has 180 labelled patient records for a rare complication (30 positives). One 5-fold run gives ROC-AUC 0.84; a different random seed gives 0.76. Using RepeatedStratifiedKFold (5×20) reports 0.80 ± 0.05 — an honest number that shows the uncertainty, and comparisons between models are made on the same 100 splits.',
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X, y = X[:150], y[:150]                      # pretend we only have 150 rows
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

for seed in [0, 1, 2]:
    s = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc")
    print(f"single 5-fold, seed {seed}: {s.mean():.3f}")

rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
s = cross_val_score(model, X, y, cv=rep, scoring="roc_auc")
print(f"repeated 5x10: {s.mean():.3f} +/- {s.std():.3f} over {len(s)} folds")`,
    output: 'Three single 5-fold runs with different seeds give slightly different ROC-AUC values; the repeated 5×10 CV prints one mean with its standard deviation over 50 folds — the number you should report and use to compare models.',
    pitfalls: [
      'Reporting the single best seed instead of the average over repeats.',
      'Using LOOCV by default on small data — it is expensive and its estimate is not lower-variance than repeated K-Fold.',
      'Tuning and reporting on the same CV folds on a small dataset (optimistic bias) — use nested CV.',
    ],
    related: ['repeated-kfold', 'loocv', 'nested-cv', 'stratified-kfold', 'cross-validation', 'cv-scores'],
    next: ['repeated-kfold', 'cross-validation'],
    nextText: 'Set up the chosen cross-validation scheme, then move on to choosing candidate algorithms.',
  },
};
