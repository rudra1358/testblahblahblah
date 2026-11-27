// Stage 4 — Wrapper & embedded selection, redundancy and dimensionality reduction
export default {
  's4-wrapper': {
    summary: 'Selection methods that repeatedly train the actual model on different feature subsets and keep the subset that scores best.',
    simple: 'Wrapper methods treat feature selection as a search problem: try a subset, train the model, measure its validation score, adjust the subset, repeat. Because they use your real model, they account for interactions and redundancy. The price is compute — many training runs — and a risk of overfitting the validation data if you search too hard.',
  },

  'forward-selection': {
    summary: 'Start with no features and greedily add, one at a time, the feature that most improves the cross-validated score.',
    simple: 'Forward selection builds a feature set step by step. First it tries every feature alone and keeps the best one. Then it tries adding each remaining feature to that one and keeps the best pair, and so on, until it reaches the number of features you asked for or improvements become too small. scikit-learn implements this as SequentialFeatureSelector(direction="forward").',
    why: 'Trying every possible subset is impossible (2ᵖ subsets — over a million for 20 features). Forward selection is a greedy shortcut that finds a good small subset using your actual model, so it captures how features work together rather than scoring them in isolation. It is especially useful when you want a compact model with only a handful of inputs.',
    how: [
      'Start with an empty feature set S.',
      'For every feature not in S, train the model on S + that feature and compute the cross-validated score.',
      'Add the feature that gives the best score.',
      'Repeat until S has n_features_to_select features, or (with n_features_to_select="auto" and tol) the improvement falls below tol.',
      'Fit the selector inside a Pipeline and evaluate the final pipeline on held-out data or with nested CV.'
    ],
    whenToUse: [
      'You want a small, interpretable model (e.g. 5–10 inputs)',
      'Moderate number of candidate features (tens, not thousands)',
      'Fast-to-train models such as linear or logistic regression',
      'You expect only a few features to really matter'
    ],
    whenToAvoid: [
      'Thousands of features or slow models — cost is roughly p × k × folds training runs',
      'Features that are only useful in pairs (greedy steps may never pick either one first)',
      'Small datasets where the noisy CV score drives arbitrary choices'
    ],
    pros: [
      'Uses the real model, so interactions with already-selected features count',
      'Produces compact models',
      'Cheaper than backward elimination when you want few features',
      'Simple to understand and explain'
    ],
    cons: [
      'Greedy: an early choice is never revisited',
      'Expensive for many features or slow models',
      'Can overfit the validation folds',
      'Result depends on the model and scoring metric chosen'
    ],
    example: 'A microfinance lender in Odisha wants a loan-approval model that field officers can compute from 6 questions. Starting from 28 candidate fields, forward selection with logistic regression picks household income, existing EMIs, years in business, group repayment history, number of dependants and land ownership — reaching AUC 0.79, versus 0.81 with all 28.',
    code: String.raw`from sklearn.datasets import load_diabetes
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X, y = load_diabetes(return_X_y=True, as_frame=True)

sfs = SequentialFeatureSelector(LinearRegression(), n_features_to_select=4,
                                direction="forward", scoring="r2", cv=5)
sfs.fit(X, y)
print("Selected:", list(sfs.get_feature_names_out()))

# Honest estimate: selection is re-run inside each outer fold
pipe = make_pipeline(sfs, LinearRegression())
print(f"All 10 features CV R^2: {cross_val_score(LinearRegression(), X, y, cv=5).mean():.3f}")
print(f"Forward-4 pipeline CV R^2: {cross_val_score(pipe, X, y, cv=5).mean():.3f}")`,
    output: 'Prints the four selected features (typically bmi, s5, bp and one more blood-serum measure) and shows that the 4-feature pipeline scores almost as well as all 10 features.',
    pitfalls: [
      'Reporting the selector’s internal CV score as the final performance (it is optimistically biased).',
      'Running it on all data before a train/test split.',
      'Forgetting to scale inside the estimator when using regularised or distance-based models.'
    ],
    related: ['backward-elimination', 'rfe', 'rfecv', 'nested-cv', 'cross-validation', 'sklearn-pipeline'],
    next: ['backward-elimination', 'rfe'],
    nextText: 'Backward elimination runs the same greedy idea in reverse.',
  },

  'backward-elimination': {
    summary: 'Start with all features and greedily remove, one at a time, the feature whose removal hurts the cross-validated score the least.',
    simple: 'Backward elimination is forward selection in reverse. Begin with every feature; try removing each one and see how the validation score changes; permanently drop the feature whose absence matters least; repeat. Because every feature starts in the model, features that are only useful together are less likely to be lost. In scikit-learn, use SequentialFeatureSelector(direction="backward").',
    why: 'Forward selection can miss features that only help in combination, because neither looks good alone. Starting from the full set keeps those combinations intact and removes clearly useless features first. The classical statistics version removes the feature with the highest p-value at each step; the ML version uses cross-validated performance, which is more directly tied to prediction quality.',
    how: [
      'Start with the full feature set S.',
      'For each feature in S, train the model on S minus that feature and compute the CV score.',
      'Remove the feature whose removal gives the best (least reduced) score.',
      'Repeat until n_features_to_select remain, or until removing any feature lowers the score by more than tol.',
      'Wrap in a Pipeline and estimate final performance with an outer CV loop or a test set.'
    ],
    whenToUse: [
      'You expect most features to be useful and want to prune a few',
      'Features may only be predictive jointly',
      'Moderate feature count and a fast model'
    ],
    whenToAvoid: [
      'Many more features than rows (the starting model may not even fit well)',
      'Hundreds of features with a slow model — the first steps are the most expensive',
      'When you only need a very small subset (forward is cheaper then)'
    ],
    pros: [
      'Keeps jointly useful features together',
      'Uses the real model and metric',
      'Natural fit for “prune what is useless” workflows'
    ],
    cons: [
      'Starts with the most expensive models (all features)',
      'Greedy — removed features never come back',
      'Can overfit validation folds',
      'p-value-based versions ignore predictive performance and multiple testing'
    ],
    example: 'A logistics company in Gurugram has 15 features to predict delivery delay. Backward elimination with a Ridge model drops warehouse ID length, driver age and vehicle colour first (removing them changes CV MAE by under 0.1 minutes), stopping at 9 features with MAE of 6.2 minutes versus 6.1 with all 15.',
    code: String.raw`from sklearn.datasets import load_diabetes
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

X, y = load_diabetes(return_X_y=True, as_frame=True)

# n_features_to_select="auto" with tol<0: stop when removal costs more than 0.005 R^2
sfs = SequentialFeatureSelector(LinearRegression(), direction="backward",
                                n_features_to_select="auto", tol=-0.005,
                                scoring="r2", cv=5)
sfs.fit(X, y)
kept = list(sfs.get_feature_names_out())
print(f"Kept {len(kept)} of {X.shape[1]}:", kept)
print("Removed:", sorted(set(X.columns) - set(kept)))

pipe = make_pipeline(sfs, LinearRegression())
print(f"Pipeline CV R^2: {cross_val_score(pipe, X, y, cv=5).mean():.3f}")`,
    output: 'Shows which diabetes features survive backward elimination (bmi, bp, s1, s2, s5, sex and similar), which are removed (e.g. age, s4, s6), and the cross-validated R² of the pruned pipeline (about 0.48–0.49).',
    pitfalls: [
      'Using p-value stepwise elimination and then reporting those p-values as if no selection had happened.',
      'Selecting on the full dataset before evaluating.',
      'Forgetting that tol must be negative for backward “auto” mode.'
    ],
    related: ['forward-selection', 'rfe', 'multiple-linear-regression', 'p-values', 'nested-cv'],
    next: ['rfe'],
    nextText: 'RFE is a much cheaper backward method that uses the model’s own coefficients or importances.',
  },

  'rfe': {
    summary: 'Recursive Feature Elimination: fit the model, drop the least important features by coefficient or importance, refit, and repeat until k remain.',
    simple: 'RFE is a faster cousin of backward elimination. Instead of testing every possible removal with cross-validation, it trains the model once per round and uses the model’s own sense of importance — the size of coefficients (linear models) or feature_importances_ (trees) — to drop the weakest features. It repeats until the requested number of features is left, and gives every feature a ranking.',
    why: 'Sequential selection needs a full CV loop for every candidate feature at every step, which quickly becomes expensive. RFE needs only one fit per round, so it scales to hundreds of features. Refitting after each removal matters: once a redundant partner is gone, a feature’s importance can change.',
    how: [
      'Choose an estimator that exposes coef_ or feature_importances_ (logistic regression, linear SVM, random forest…).',
      'Scale features if the estimator is linear, so coefficient sizes are comparable.',
      'Fit the model on all current features and rank them by |coef| or importance.',
      'Remove the step weakest features (step=1 by default; a fraction like 0.1 removes 10% per round).',
      'Repeat until n_features_to_select remain; ranking_ records the elimination order.',
      'Tune n_features_to_select with cross-validation (or use RFECV) inside a Pipeline.'
    ],
    whenToUse: [
      'Tens to hundreds of features with a model that provides coefficients or importances',
      'You know roughly how many features you want',
      'Linear SVM / logistic regression pipelines on high-dimensional data (e.g. gene expression)'
    ],
    whenToAvoid: [
      'Unscaled linear models — coefficient size then reflects units, not importance',
      'Strongly correlated features with impurity importances (importance is split between them)',
      'Very large datasets with slow models — each round is a full fit'
    ],
    pros: [
      'Much cheaper than sequential feature selection',
      'Accounts for the model’s view of feature usefulness',
      'Returns a full ranking of features',
      'Works with any estimator exposing coef_ or feature_importances_'
    ],
    cons: [
      'Needs you to choose the number of features (unless using RFECV)',
      'Relies on importance measures that can be biased',
      'Still greedy',
      'Unstable when features are highly correlated'
    ],
    example: 'A diagnostics lab in Hyderabad predicts thyroid disorders from 60 blood markers. RFE with a scaled logistic regression, removing 5 features per round, narrows the panel to 12 markers with recall of 0.91 (vs 0.92 with all 60), saving about ₹700 per patient in test costs.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=800, n_features=25, n_informative=5,
                           n_redundant=3, random_state=42)

rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=6, step=2)
pipe = make_pipeline(StandardScaler(), rfe, LogisticRegression(max_iter=1000))
pipe.fit(X, y)
print("Selected feature indices:", rfe.get_support(indices=True))
print("Ranking (1 = selected):", rfe.ranking_)

for k in [3, 6, 10, 25]:
    pipe.set_params(rfe__n_features_to_select=k)
    print(f"k={k:2d}: CV accuracy = {cross_val_score(pipe, X, y, cv=5).mean():.3f}")`,
    output: 'Prints the indices of the 6 selected features, a ranking for all 25 (1 = kept, higher = removed earlier), and CV accuracy for 3, 6, 10 and 25 features — around 6 features match the full model.',
    pitfalls: [
      'Skipping scaling with linear estimators.',
      'Using training-set accuracy to choose the number of features.',
      'Interpreting ranking_ among eliminated features as precise importance.'
    ],
    related: ['rfecv', 'backward-elimination', 'tree-feature-importance', 'logistic-regression', 'linear-svm', 'standard-scaler'],
    next: ['rfecv', 's4-embedded'],
    nextText: 'RFECV chooses the number of features automatically with cross-validation.',
  },

  'rfecv': {
    summary: 'RFE combined with cross-validation: it scores every feature count and automatically picks the number of features with the best CV score.',
    simple: 'RFECV runs recursive feature elimination inside each cross-validation fold and records the validation score for every number of features. It then chooses the count with the best average score and refits RFE on all the data to select that many features. You get both the chosen subset and a curve showing score versus number of features.',
    why: 'Plain RFE needs you to guess how many features to keep. RFECV removes that guess by measuring it, and the score curve shows whether the choice is clear-cut or flat (in which case a smaller model is almost as good).',
    how: [
      'Choose an estimator with coef_ or feature_importances_ and a CV splitter (StratifiedKFold for classification).',
      'Set scoring, step and min_features_to_select.',
      'Fit RFECV; it runs RFE in each fold and records the score for every feature count.',
      'Read n_features_ and cv_results_["mean_test_score"] to see the curve.',
      'For an unbiased final estimate, evaluate the whole pipeline (scaler + RFECV + model) with an outer CV or test set.'
    ],
    whenToUse: [
      'You do not know how many features to keep',
      'Medium-sized feature sets with fast estimators',
      'You want a visual “score vs number of features” curve for stakeholders'
    ],
    whenToAvoid: [
      'Large datasets with slow models (cost ≈ folds × rounds fits)',
      'When the score curve is very flat — prefer the smallest count within one standard error instead of the exact maximum'
    ],
    pros: [
      'Chooses the feature count automatically',
      'Provides a score curve for every feature count',
      'Same API as RFE'
    ],
    cons: [
      'Several times slower than RFE',
      'The chosen count can vary between runs and folds',
      'Its best CV score is optimistic if used as the final estimate'
    ],
    example: 'A fintech app has 40 behavioural features for predicting UPI-autopay mandate failures. RFECV with logistic regression shows ROC-AUC rising until 9 features (0.842) and flat afterwards (0.843 at 40), so the team ships the 9-feature model, which is easier to monitor.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

X, y = make_classification(n_samples=600, n_features=15, n_informative=4,
                           n_redundant=0, class_sep=2.0, random_state=42)

rfecv = RFECV(LogisticRegression(max_iter=1000), step=1, min_features_to_select=1,
              cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc")
rfecv.fit(X, y)

print("Optimal number of features:", rfecv.n_features_)
print("Selected indices:", rfecv.get_support(indices=True))
for k, s in zip(rfecv.cv_results_["n_features"], rfecv.cv_results_["mean_test_score"]):
    print(f"{k:2d} features -> mean CV AUC {s:.3f}")`,
    output: 'Prints the optimal feature count (4, matching the 4 informative features), their indices, and the mean CV ROC-AUC for every count from 1 to 15: it climbs to about 0.88 at 4 features and then stays flat or dips slightly.',
    pitfalls: [
      'Reporting the best mean_test_score as the model’s expected performance.',
      'Using an unscaled linear estimator.',
      'Choosing the exact maximum when many counts are within noise of each other.'
    ],
    related: ['rfe', 'cross-validation', 'stratified-kfold', 'nested-cv', 'forward-selection'],
    next: ['s4-embedded', 'dec-multicollinearity'],
    nextText: 'Embedded methods achieve selection during a single training run.',
  },

  's4-embedded': {
    summary: 'Methods where feature selection happens as part of model training — L1 (Lasso) penalties and tree-based importances.',
    simple: 'Embedded methods get selection “for free” from the model. Lasso pushes the coefficients of useless features to exactly zero while training; tree ensembles report how much each feature was used to improve splits. You then keep the features the model found useful, usually with SelectFromModel. They are faster than wrappers and smarter than simple filters.',
  },

  'lasso-feature-selection': {
    summary: 'Using an L1-penalised model (Lasso, L1 logistic regression) whose zero coefficients mark features to drop, via SelectFromModel.',
    simple: 'Lasso adds a penalty equal to the sum of absolute coefficient values. To keep that penalty small, the optimiser sets the coefficients of weak or redundant features to exactly zero. Features with non-zero coefficients are “selected”. SelectFromModel wraps this so you can drop the zero-coefficient features and feed the rest into any final model.',
    why: 'With many features and limited data, ordinary regression overfits and keeps every feature. The L1 penalty performs selection and regularisation in one convex optimisation, which is fast and well understood. The strength alpha (or C = 1/alpha for logistic) controls how many features survive and can be tuned by cross-validation.',
    how: [
      'Scale features (StandardScaler) — the penalty treats all coefficients equally.',
      'Fit LassoCV (regression) or LogisticRegression with an L1 penalty and solver "liblinear" or "saga" (classification).',
      'Features with coefficient exactly 0 are discarded; SelectFromModel uses a small threshold (1e-5) for L1 models by default.',
      'Use SelectFromModel(estimator) inside a Pipeline, optionally followed by a different final model.',
      'Tune alpha / C with cross-validation; check selection stability across folds or bootstraps.'
    ],
    whenToUse: [
      'Many features relative to rows (p close to or larger than n)',
      'Mostly linear relationships',
      'You want a sparse, interpretable linear model',
      'As a fast pre-selection step before a more complex model'
    ],
    whenToAvoid: [
      'Groups of highly correlated features — Lasso picks one arbitrarily and the choice is unstable (consider Elastic Net)',
      'Strongly non-linear relationships that a linear model cannot capture',
      'Unscaled features'
    ],
    pros: [
      'Selection and fitting in one fast, convex optimisation',
      'Produces sparse, interpretable models',
      'Strength is tunable by cross-validation',
      'Works with p much larger than n'
    ],
    cons: [
      'Arbitrary choice among correlated features',
      'Shrinks surviving coefficients toward zero (biased estimates)',
      'Selects at most n features when p > n',
      'Captures only linear signal'
    ],
    math: {
      formulas: [{ label: 'Lasso objective', tex: String.raw`\min_{w}\ \frac{1}{2n}\sum_{i=1}^{n}(y_i - x_i^\top w)^2 + \alpha \sum_{j=1}^{p}|w_j|` }],
      symbols: [[String.raw`\alpha`, 'penalty strength; larger → more coefficients exactly zero'], ['w_j', 'coefficient of feature j']],
      notes: 'The |w| penalty has a corner at zero, which is why L1 produces exact zeros while L2 (Ridge) only shrinks.',
    },
    example: 'A real-estate portal in Mumbai models flat prices with 180 features (amenities, distances, building details). LassoCV keeps 34 non-zero coefficients; the resulting model has nearly the same CV RMSE (₹9.8 lakh vs ₹9.6 lakh) and is far easier to explain to listing agents.',
    code: String.raw`from sklearn.datasets import make_regression
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_regression(n_samples=300, n_features=60, n_informative=8,
                       noise=15, random_state=42)

lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42)).fit(X, y)
coef = lasso[-1].coef_
print(f"alpha chosen: {lasso[-1].alpha_:.3f}; non-zero coefs: {(coef != 0).sum()} of {X.shape[1]}")

pipe = make_pipeline(StandardScaler(),
                     SelectFromModel(LassoCV(cv=5, random_state=42)),
                     LinearRegression())
print(f"All features + OLS  CV R^2: {cross_val_score(LinearRegression(), X, y, cv=5).mean():.3f}")
print(f"Lasso-selected + OLS CV R^2: {cross_val_score(pipe, X, y, cv=5).mean():.3f}")`,
    output: 'Prints the alpha selected by LassoCV, how many of the 60 coefficients are non-zero (about 17 — the 8 truly informative ones plus some noise features, because CV-tuned Lasso errs on the side of keeping features), and that the Lasso-selected pipeline matches plain OLS on all features (R² ≈ 0.99) with far fewer inputs.',
    pitfalls: [
      'Forgetting to scale, so features with small units are penalised harder.',
      'Treating the selected set as “the true causes” — with correlated features the choice is arbitrary.',
      'Fitting SelectFromModel outside the CV loop.'
    ],
    related: ['lasso-regression', 'l1-regularization', 'elastic-net', 'logistic-regression', 'tree-feature-importance', 'multicollinearity'],
    next: ['tree-feature-importance', 'dec-multicollinearity'],
    nextText: 'For non-linear models, use tree-based importances instead.',
  },

  'tree-feature-importance': {
    summary: 'Impurity-based importance from tree ensembles (feature_importances_): how much each feature reduced impurity across all splits — fast but biased.',
    simple: 'Every time a decision tree splits on a feature, the node becomes “purer” (less mixed for classification, lower variance for regression). Summing that improvement per feature across all trees, weighted by how many samples reach each node, gives the mean decrease in impurity (MDI). Random forests and gradient boosting expose it as feature_importances_, and SelectFromModel can keep features above a threshold such as the median.',
    why: 'Tree ensembles are popular for tabular data and capture non-linear effects and interactions. Their built-in importance comes free with training, so it is a convenient embedded selection signal. But it is computed on training data and has known biases, so you need to understand them before trusting it.',
    how: [
      'Train a RandomForest, ExtraTrees or gradient-boosting model.',
      'Read feature_importances_ (normalised to sum to 1).',
      'Use SelectFromModel(model, threshold="median") or a fixed threshold to keep the strongest features.',
      'Cross-check with permutation importance on held-out data, especially when features differ in cardinality.',
      'Group or drop correlated features before interpreting, since importance is shared between them.'
    ],
    whenToUse: [
      'Quick first look at which features a tree model uses',
      'Pre-selection for tree models when features have similar types and cardinality',
      'Non-linear problems where linear filters miss signal'
    ],
    whenToAvoid: [
      'Comparing continuous or high-cardinality features against binary ones — MDI favours many-valued features',
      'Final explanations to stakeholders (use permutation importance or SHAP)',
      'Overfit trees (deep, unpruned) where importance reflects noise memorised in training data'
    ],
    pros: [
      'Free with training, no extra computation',
      'Captures non-linear and interaction effects',
      'Works for classification and regression',
      'Easy to plug into SelectFromModel'
    ],
    cons: [
      'Biased toward high-cardinality and continuous features (more possible split points)',
      'Computed on training data, so it can reward overfitting',
      'Splits importance among correlated features',
      'No direction (positive/negative effect) and no uncertainty'
    ],
    math: {
      formulas: [
        { label: 'Mean decrease in impurity', tex: String.raw`\text{MDI}(j) = \frac{1}{T}\sum_{t=1}^{T}\ \sum_{\substack{\text{nodes } m \in t \\ \text{split on } j}} \frac{N_m}{N}\Big(I(m) - \tfrac{N_{L}}{N_m} I(L) - \tfrac{N_{R}}{N_m} I(R)\Big)` },
        { label: 'Gini impurity', tex: String.raw`I_{\text{Gini}}(m) = 1 - \sum_c p_{mc}^2` }
      ],
      symbols: [['T', 'number of trees'], ['N_m', 'samples reaching node m'], ['L, R', 'left and right children'], ['p_{mc}', 'share of class c in node m']],
      notes: 'scikit-learn normalises the result so all importances sum to 1.',
    },
    example: 'A retail bank’s random forest for credit-card fraud ranks "transaction ID hash bucket" (5,000 values) as the 3rd most important feature. Permutation importance on a held-out month shows it is worthless — the forest memorised noise via its many split points. Dropping it improves out-of-time recall slightly.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=2000, n_features=4, n_informative=3,
                           n_redundant=0, random_state=42)
rng = np.random.default_rng(42)
noise_highcard = rng.random(len(y))                 # continuous noise: many split points
noise_binary = rng.integers(0, 2, len(y))           # binary noise: one split point
X = np.column_stack([X, noise_highcard, noise_binary])
names = ["f0", "f1", "f2", "f3", "noise_highcard", "noise_binary"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
perm = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=42)

print(f"{'feature':15s} {'MDI':>6s} {'perm(test)':>11s}")
for n, mdi, p in zip(names, rf.feature_importances_, perm.importances_mean):
    print(f"{n:15s} {mdi:6.3f} {p:11.3f}")`,
    output: 'The continuous noise column gets a clearly non-zero MDI importance (about 0.03, as much as the weak real feature f1) while binary noise gets almost none; permutation importance on the test set correctly shows both noise columns near 0.',
    pitfalls: [
      'Presenting MDI as “how much the model depends on the feature” to stakeholders.',
      'Comparing importances across differently trained models without normalisation.',
      'Dropping one of two correlated strong features because each looks only “medium” important.'
    ],
    related: ['permutation-importance', 'feature-importance', 'random-forest', 'gradient-boosting', 'shap', 'information-gain'],
    next: ['permutation-importance', 'dec-multicollinearity'],
    nextText: 'Confirm importances with permutation importance on held-out data, then check redundancy between features.',
  },

  's4-redundancy': {
    summary: 'Detecting features that duplicate each other (multicollinearity) and deciding whether to drop, combine or compress them.',
    simple: 'Even after selection, some features may tell the model almost the same thing. This section covers how to spot that redundancy (correlation, VIF), why it matters mostly for interpretable linear models, and how dimensionality reduction can replace many correlated columns with a few uncorrelated ones.',
  },

  'dec-multicollinearity': {
    summary: 'If features are strongly inter-correlated, choose between VIF-based pruning, regularised/tree models, or PCA — depending on whether you need interpretable coefficients.',
    simple: 'Strongly correlated features are not always a problem. If you need to read and trust individual coefficients (e.g. for a regulator), correlated inputs make those coefficients unstable, so measure them with VIF and drop or combine features. If you only care about accurate predictions, Ridge or tree models cope fine. If you have many correlated numeric columns, PCA can compress them into a few uncorrelated components.',
    why: 'Multicollinearity inflates the variance of linear coefficients: tiny changes in the data can swing a coefficient from positive to negative even though predictions barely change. Whether that matters depends entirely on your goal, so this decision avoids both ignoring a real interpretability problem and wasting effort on a harmless one.',
    how: [
      'Check the correlation heatmap; any |r| above about 0.8, or a feature that is (nearly) a sum of others? If not → No, continue to splitting.',
      'Will people interpret individual coefficients (pricing, credit scorecards, policy analysis)? → Yes, and I need interpretable coefficients: compute VIF and drop/combine features with VIF above 5–10.',
      'Is the goal purely predictive accuracy? → Yes, I only care about prediction: use Ridge (L2) or tree ensembles, which tolerate correlated inputs.',
      'Are there many correlated numeric features (sensors, survey items, spectra) and interpretation per feature is not needed? → PCA to get uncorrelated components.',
      'Whatever you pick, confirm with cross-validation that performance does not drop.'
    ],
    example: 'A state electricity board models household consumption with 12 features, including floor area, number of rooms and number of ACs (pairwise r ≈ 0.85). Because the coefficients feed a published tariff study, they compute VIF: floor area 9.4, rooms 8.7. They drop rooms (VIF of area falls to 3.1) and coefficient signs become stable across bootstrap samples. A separate demand-forecasting team using the same data simply uses gradient boosting and ignores the correlation.',
    pitfalls: [
      'Dropping correlated features for a tree ensemble “because multicollinearity is bad” — usually unnecessary.',
      'Using PCA and then trying to explain components as if they were original features.',
      'Checking only pairwise correlations and missing a feature that is a combination of three others (VIF catches this).'
    ],
    related: ['multicollinearity', 'vif', 'ridge-regression', 'pca', 'correlation-selection', 'coefficients-interpretation'],
    next: ['vif', 'ridge-regression', 'pca'],
  },

  multicollinearity: {
    summary: 'When two or more features are strongly linearly related, making linear-model coefficients unstable and hard to interpret, though predictions may still be fine.',
    simple: 'Multicollinearity means some features can be (almost) predicted from others — for example floor area and number of rooms. A linear model then cannot tell which one deserves the credit, so it can split the effect arbitrarily: a large positive coefficient on one and a negative one on the other. Predictions often stay good, but the coefficients become unreliable, their standard errors balloon, and small data changes flip their signs.',
    why: 'Many business decisions rely on reading coefficients (“each extra year of tenure lowers churn by X”). Multicollinearity silently undermines those readings. In the extreme (perfect collinearity, e.g. including all one-hot columns plus an intercept, or total = a + b), the least-squares solution is not unique at all.',
    how: [
      'Look at the correlation matrix for large pairwise |r|.',
      'Compute VIF for each feature to catch multi-feature dependencies.',
      'Check coefficient stability: refit on bootstrap samples and look at how much coefficients vary.',
      'Fix by dropping one of the related features, combining them (e.g. a ratio or average), using Ridge regularisation, or PCA.',
      'For one-hot encoding with an intercept, drop one category (drop="first") to avoid perfect collinearity.'
    ],
    whenToUse: [
      'Check whenever you interpret linear or logistic regression coefficients',
      'Before reporting p-values or confidence intervals of coefficients',
      'When coefficient signs contradict domain knowledge'
    ],
    whenToAvoid: [
      'Spending effort on it for purely predictive tree ensembles',
      'Treating moderate correlation (|r| ≈ 0.5) as a crisis'
    ],
    pros: [
      'Understanding it prevents wrong business conclusions',
      'Simple diagnostics (correlation, VIF) are cheap',
      'Several easy fixes (drop, combine, Ridge, PCA)'
    ],
    cons: [
      'No single threshold defines “too much”',
      'Fixes involve trade-offs (dropping loses information, Ridge biases coefficients)',
      'It also splits importance in importance-based explanations, not only in coefficients'
    ],
    math: {
      formulas: [
        { label: 'Variance of an OLS coefficient', tex: String.raw`\operatorname{Var}(\hat w_j) = \frac{\sigma^2}{(n-1)\operatorname{Var}(x_j)}\cdot\frac{1}{1-R_j^2}` }
      ],
      symbols: [[String.raw`\sigma^2`, 'noise variance'], ['R_j^2', 'R² from regressing feature j on all other features'], [String.raw`\frac{1}{1-R_j^2}`, 'the variance inflation factor (VIF)']],
      notes: 'As R²ⱼ → 1 the coefficient variance explodes; that factor is exactly the VIF.',
    },
    example: 'A FMCG company models monthly sales across 400 kirana stores using TV spend and digital spend, which always rise together during campaigns (r = 0.93). OLS says digital spend has a negative effect (−₹0.4 per ₹1). Bootstrapping shows the coefficient ranges from −1.2 to +1.5. Combining them into total media spend gives a stable +₹2.1 per ₹1.',
    code: String.raw`import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

rng = np.random.default_rng(42)
n = 200
tv = rng.normal(100, 20, n)
digital = tv + rng.normal(0, 1, n)               # nearly a copy of tv
sales = 2.0 * tv + 2.0 * digital + rng.normal(0, 30, n)
X = np.column_stack([tv, digital])

ols_coefs, ridge_coefs = [], []
for _ in range(200):                              # bootstrap resamples
    idx = rng.integers(0, n, n)
    ols_coefs.append(LinearRegression().fit(X[idx], sales[idx]).coef_)
    ridge_coefs.append(Ridge(alpha=1000).fit(X[idx], sales[idx]).coef_)
ols_coefs, ridge_coefs = np.array(ols_coefs), np.array(ridge_coefs)

print("Correlation tv-digital:", np.corrcoef(tv, digital)[0, 1].round(3))
print("OLS   coef mean:", ols_coefs.mean(0).round(2), " std:", ols_coefs.std(0).round(2))
print("Ridge coef mean:", ridge_coefs.mean(0).round(2), " std:", ridge_coefs.std(0).round(2))
print("Share of OLS fits with a negative digital coef:", (ols_coefs[:, 1] < 0).mean())
print("OLS sum of coefs std:", ols_coefs.sum(1).std().round(3))`,
    output: 'Shows correlation near 0.999, OLS coefficients with a bootstrap standard deviation above 2 (the digital coefficient is negative in roughly a third of resamples, although its true value is +2), Ridge coefficients that are much more stable, and that the sum of the two OLS coefficients is stable — the model knows the combined effect, not how to split it.',
    pitfalls: [
      'Concluding a feature “has a negative effect” from a coefficient distorted by collinearity.',
      'Using one-hot encoding with all categories plus an intercept in statsmodels OLS (dummy-variable trap).',
      'Dropping features to fix collinearity when you only need predictions.'
    ],
    related: ['vif', 'correlation-analysis', 'ridge-regression', 'pca', 'coefficients-interpretation', 'one-hot-encoding'],
    next: ['vif'],
    nextText: 'VIF quantifies multicollinearity for each feature.',
  },

  vif: {
    summary: 'Variance Inflation Factor: 1/(1−R²ⱼ), how much the variance of a coefficient is inflated because feature j is predictable from the other features.',
    simple: 'For each feature, VIF asks: "how well can the other features predict this one?" You regress feature j on all the others and take the R². If R² is 0.9, the feature is 90% explained by the rest and VIF = 1/(1−0.9) = 10, meaning its coefficient variance is 10 times larger than it would be with independent features. VIF = 1 means no collinearity; above 5 is worth a look; above 10 is usually a problem.',
    why: 'Pairwise correlation only spots pairs. A feature can be nearly a combination of three others with no single large correlation. VIF captures this multi-feature redundancy in one number per feature and directly tells you how much less precise its coefficient is.',
    how: [
      'Use only the numeric predictors (after encoding), on the training data.',
      'Add an intercept column (statsmodels add_constant) — VIF without a constant is misleading.',
      'For each feature j, regress it on all other features and compute R²ⱼ.',
      'VIFⱼ = 1/(1 − R²ⱼ); ignore the VIF of the constant column.',
      'Drop or combine the feature with the highest VIF, recompute, and repeat until all are below your threshold (5 or 10).',
      'Prefer removing features that are less important to the business or harder to collect.'
    ],
    whenToUse: [
      'Linear or logistic regression where coefficients will be interpreted',
      'Econometric, pricing, credit-scorecard and policy models',
      'Diagnosing unstable or counter-intuitive coefficient signs'
    ],
    whenToAvoid: [
      'Purely predictive tree models',
      'Interaction or polynomial terms — they naturally have high VIF with their parents (centre the features first)',
      'Very many features, where repeated regressions become slow (use correlation and PCA first)'
    ],
    pros: [
      'Detects multi-feature collinearity, not just pairs',
      'Directly interpretable in terms of coefficient variance',
      'Simple, standard diagnostic',
      'Guides which feature to drop iteratively'
    ],
    cons: [
      'Thresholds (5, 10) are rules of thumb',
      'Only measures linear dependence',
      'Does not tell you which feature to keep',
      'Sensitive to whether an intercept is included'
    ],
    math: {
      formulas: [
        { label: 'VIF', tex: String.raw`\text{VIF}_j = \frac{1}{1 - R_j^2}` },
        { label: 'Auxiliary regression', tex: String.raw`x_j = \beta_0 + \sum_{k \neq j}\beta_k x_k + \varepsilon` }
      ],
      symbols: [['R_j^2', 'R² of the auxiliary regression of feature j on all other features'], [String.raw`\text{VIF}_j`, '1 = no collinearity; >5 moderate; >10 severe']],
      notes: 'The square root of VIF tells how many times wider the coefficient’s confidence interval is than with uncorrelated features.',
    },
    example: 'A used-car marketplace in Delhi models resale price with age, kilometres driven, years since registration and engine CC. VIF: age 24.6, years since registration 24.1, km 2.3, CC 1.4. Dropping years since registration brings age to 2.4 and the age coefficient settles at −₹38,000 per year with a tight confidence interval.',
    code: String.raw`import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

rng = np.random.default_rng(42)
n = 500
age = rng.uniform(1, 12, n)
df = pd.DataFrame({
    "age_years": age,
    "years_since_reg": age + rng.normal(0, 0.3, n),   # almost the same as age
    "km_driven": age * 11_000 + rng.normal(0, 25_000, n),
    "engine_cc": rng.choice([1000, 1200, 1500, 2000], n),
})

def vif_table(frame):
    X = add_constant(frame)
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
                     index=frame.columns).round(2)

print("VIF with all features:\n", vif_table(df))
print("\nVIF after dropping years_since_reg:\n", vif_table(df.drop(columns="years_since_reg")))`,
    output: 'Shows very large VIFs (well above 10) for age_years and years_since_reg, a moderate VIF for km_driven and about 1 for engine_cc; after dropping years_since_reg all VIFs fall to low values.',
    pitfalls: [
      'Forgetting the constant, which produces misleadingly high VIFs for features with non-zero means.',
      'Computing VIF on one-hot columns with all categories plus intercept (infinite VIF).',
      'Dropping all high-VIF features at once instead of one at a time.'
    ],
    related: ['multicollinearity', 'r2', 'multiple-linear-regression', 'correlation-selection', 'ridge-regression', 'coefficients-interpretation'],
    next: ['dimensionality-reduction-overview', 's5'],
    nextText: 'If many features remain correlated, consider dimensionality reduction; otherwise move on to splitting and validation.',
  },

  'dimensionality-reduction-overview': {
    summary: 'Reducing the number of input features — by selecting a subset or by projecting onto fewer new axes — to fight the curse of dimensionality, noise and cost.',
    simple: 'Dimensionality reduction means describing your data with fewer columns. You can either keep a subset of the original features (feature selection) or create a smaller set of new features that summarise the old ones (feature extraction, like PCA). Fewer dimensions mean faster training, less overfitting and the ability to visualise data in 2-D or 3-D.',
    why: 'As the number of features grows, data becomes sparse: points are far apart, distances lose meaning, and models need exponentially more rows to cover the space — the “curse of dimensionality”. Redundant and noisy features also waste compute and raise overfitting risk. Reducing dimensions keeps the useful structure while discarding noise and redundancy.',
    how: [
      'Decide the goal: better model performance, speed, visualisation, or removing multicollinearity.',
      'Remove obvious junk first (constant, duplicate features).',
      'For interpretability, use feature selection (filter, wrapper, embedded).',
      'For compression of correlated numeric data, use PCA (or TruncatedSVD for sparse data) and choose the number of components by explained variance or CV score.',
      'For 2-D visualisation of clusters, use t-SNE or UMAP — not as model inputs without care.',
      'Fit the reducer on training data only, inside a Pipeline, and compare against the no-reduction baseline.'
    ],
    whenToUse: [
      'Hundreds or thousands of features, especially with relatively few rows',
      'Distance-based models (KNN, SVM, clustering) that suffer in high dimensions',
      'Many correlated numeric features',
      'Visualising high-dimensional data'
    ],
    whenToAvoid: [
      'Few, informative, mostly independent features',
      'When each original feature must remain explainable and PCA would obscure it',
      'Tree ensembles on moderate tabular data, which handle many features well'
    ],
    pros: [
      'Reduces overfitting and training time',
      'Removes noise and redundancy',
      'Enables visualisation',
      'Can improve distance-based methods'
    ],
    cons: [
      'Possible loss of predictive information',
      'Extracted features are hard to interpret',
      'Adds a fitted step to the pipeline',
      'Unsupervised reduction may discard target-relevant directions'
    ],
    math: {
      formulas: [{ label: 'PCA explained variance ratio', tex: String.raw`\text{EVR}_k = \frac{\lambda_k}{\sum_{j=1}^{p}\lambda_j}` }],
      symbols: [[String.raw`\lambda_k`, 'k-th eigenvalue of the covariance matrix (variance along component k)'], ['p', 'number of original features']],
      notes: 'A common rule is to keep the smallest number of components whose cumulative EVR reaches 90–95%.',
    },
    example: 'A pharma quality team has 1,050 near-infrared spectrum readings per tablet batch but only 600 batches. PCA compresses them to 15 components explaining 98% of variance; a regression on the components predicts active-ingredient content with RMSE 0.8%, whereas a model on all raw readings overfits badly.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, _ = load_breast_cancer(return_X_y=True)
Xs = StandardScaler().fit_transform(X)

pca = PCA().fit(Xs)
cum = np.cumsum(pca.explained_variance_ratio_)
for target in [0.80, 0.90, 0.95, 0.99]:
    k = int(np.searchsorted(cum, target) + 1)
    print(f"{target:.0%} of variance needs {k:2d} of {X.shape[1]} components")

pca95 = PCA(n_components=0.95).fit(Xs)          # pick k automatically
print("Shape after PCA(0.95):", pca95.transform(Xs).shape)`,
    output: 'Shows that 5 components keep 80% of the variance, 7 keep 90% and 10 keep 95% of the 30 breast-cancer features, and prints the reduced shape (569, 10).',
    pitfalls: [
      'Fitting PCA on train + test data.',
      'Not scaling before PCA.',
      'Feeding t-SNE coordinates into a predictive model (they are not consistent for new data).'
    ],
    related: ['selection-vs-extraction', 'pca', 'truncated-svd', 'umap', 'tsne', 'feature-extraction', 'dec-dr-algo'],
    next: ['selection-vs-extraction', 'pca'],
    nextText: 'Decide between selecting original features and extracting new ones.',
  },

  'selection-vs-extraction': {
    summary: 'Feature selection keeps a subset of original columns (interpretable); feature extraction builds new combined columns (compact but opaque).',
    simple: 'Both reduce the number of inputs, but differently. Selection says "keep income, age and tenure; drop the rest" — the remaining features are the same columns business people know. Extraction says "replace all 30 columns with 5 new ones, each a weighted mix of the originals" — more compact and decorrelated, but a component like "0.4·income − 0.3·age + …" has no plain meaning.',
    why: 'Choosing the wrong one costs either interpretability or performance. Regulators, product managers and debugging all benefit from original features, which favours selection. When signals are spread thinly across many correlated columns (pixels, sensors, word counts), extraction can keep more information in fewer dimensions.',
    how: [
      'Ask whether stakeholders must understand each input — if yes, prefer selection.',
      'Ask whether information is concentrated in a few features (selection) or spread across many correlated ones (extraction).',
      'Consider data-collection cost: selection can let you stop collecting dropped columns; extraction still needs all inputs.',
      'Try both inside Pipelines with the same CV and compare scores at equal dimensionality.',
      'Hybrid is fine: select first to remove junk, then extract from a correlated block.'
    ],
    whenToUse: [
      'Selection: regulated or explanation-heavy domains, costly features, sparse signal',
      'Extraction: correlated sensor/pixel/spectral data, text, need for decorrelated inputs',
      'Both: high-dimensional data where you want to compare approaches'
    ],
    whenToAvoid: [
      'Extraction when each feature’s effect must be reported',
      'Selection when every feature contributes a little and dropping any loses signal'
    ],
    pros: [
      'Selection: interpretable, cheaper to collect and serve',
      'Extraction: compact, decorrelated, keeps information from all inputs',
      'Both reduce overfitting and compute'
    ],
    cons: [
      'Selection: discards information in dropped columns',
      'Extraction: opaque features, still needs all raw inputs at serving time',
      'Both: must be fitted inside CV to avoid leakage'
    ],
    example: 'A hospital readmission model must be explainable to doctors, so the team uses Lasso selection (22 of 140 variables). A separate ICU monitoring model uses 300 correlated vital-sign statistics and applies PCA to 25 components, because accuracy matters more than per-feature explanations there.',
    code: String.raw`from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target
for k in [2, 5, 10]:
    sel = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(max_iter=1000))
    ext = make_pipeline(StandardScaler(), PCA(n_components=k), LogisticRegression(max_iter=1000))
    print(f"k={k:2d}  selection acc={cross_val_score(sel, X, y, cv=5).mean():.3f}"
          f"  extraction acc={cross_val_score(ext, X, y, cv=5).mean():.3f}")

sel.fit(X, y)
print("Selected (readable):", data.feature_names[sel[1].get_support()][:5].tolist(), "...")
ext.fit(X, y)
top = abs(ext[1].components_[0]).argsort()[::-1][:3]
print("PC1 mixes:", data.feature_names[top].tolist(), "...")`,
    output: 'Compares CV accuracy for 2, 5 and 10 selected features versus 2, 5 and 10 PCA components (here PCA wins by 1–3 points at every k, because the signal is spread over many correlated columns), then shows that selected features are readable column names while PC1 is a mixture of many columns.',
    pitfalls: [
      'Believing extraction reduces data-collection cost — PCA still needs every raw input.',
      'Comparing the two approaches with different CV splits or without pipelines.',
      'Explaining PCA components as if they were single business variables.'
    ],
    related: ['dimensionality-reduction-overview', 'feature-extraction', 'dec-feature-selection', 'pca', 'lasso-feature-selection'],
    next: ['s5'],
    nextText: 'With the feature set decided, move on to splitting the data and designing validation.',
  },
};
