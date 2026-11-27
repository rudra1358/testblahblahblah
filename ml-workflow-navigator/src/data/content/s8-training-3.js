// Stage 8 — Model improvement: features, data quality, class imbalance, calibration
export default {
  's8-improve': {
    summary: 'Targeted fixes after diagnosis: better features, cleaner data, handling class imbalance and calibrating predicted probabilities.',
    simple: 'Once a model is tuned, the biggest remaining gains usually come from the data rather than the algorithm. This group covers improving features, fixing data-quality issues, handling skewed classes (class weights, resampling, threshold tuning) and making predicted probabilities trustworthy (calibration). Each fix is checked with the same cross-validation setup so you know whether it really helped.',
  },

  'feature-improvement': {
    summary: 'Iteratively adding, transforming or removing features based on diagnosis and error analysis to give the model better signal.',
    simple: 'Feature improvement means going back to your inputs with fresh evidence. You look at where the model makes mistakes, ask "what information would a human expert use here that the model lacks?", and add it — a ratio, an aggregate over past behaviour, a date component. You also remove features that add noise or leak the answer. Each change is tested with cross-validation, keeping only what helps.',
    why: 'In tabular ML, better features beat better algorithms most of the time: a well-chosen ratio like "EMI / monthly income" can add more than days of tuning. When the diagnosis shows high bias, the model is missing information; when it shows high variance, there may be too many noisy features. Iterating on features with error analysis is the most reliable path to big improvements.',
    how: [
      'Run error analysis on validation predictions: which segments, classes or ranges have the largest errors?',
      'Brainstorm features that would separate those cases, using domain knowledge (ratios, aggregates, recency, interactions).',
      'Add them inside the Pipeline (FunctionTransformer / ColumnTransformer) so they are computed per fold without leakage.',
      'Re-run the same CV and compare scores with the previous version; keep only features that help beyond noise.',
      'Check importance (permutation importance, SHAP) to remove useless or suspicious features — a single dominant feature may be leakage.',
      'Repeat; log every experiment so you know which feature set produced which score.',
    ],
    whenToUse: [
      'Diagnosis shows high bias (model lacks information)',
      'Errors concentrate in specific segments that could be described by a new feature',
      'Tuning has plateaued',
    ],
    whenToAvoid: [
      'Features that will not be available at prediction time (leakage)',
      'Adding hundreds of features blindly on small data — it increases variance',
    ],
    pros: [
      'Often the biggest single source of improvement',
      'Domain features also improve interpretability',
      'Works with any algorithm',
    ],
    cons: [
      'Needs domain knowledge and time',
      'Risk of leakage if features use future information or the target',
      'Repeated testing on the same CV folds can overfit them',
    ],
    example: 'A Chandigarh two-wheeler lender predicts early default with CV ROC-AUC 0.71. Error analysis shows most misses are self-employed borrowers. Adding "EMI / declared income", "number of bounced payments in the last 6 months" and "months at current address" raises CV ROC-AUC to 0.78 — more than hyperparameter tuning (+0.01) achieved.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n = 2000
df = pd.DataFrame({"income": rng.uniform(15_000, 150_000, n),
                   "emi": rng.uniform(2_000, 60_000, n)})
# True risk depends on the EMI-to-income ratio, which the raw columns hide
p = 1 / (1 + np.exp(-(8 * (df.emi / df.income) - 3)))
y = (rng.uniform(size=n) < p).astype(int)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
base = cross_val_score(model, df[["income", "emi"]], y, cv=5, scoring="roc_auc").mean()
df["emi_to_income"] = df.emi / df.income
improved = cross_val_score(model, df[["income", "emi", "emi_to_income"]], y, cv=5, scoring="roc_auc").mean()
print(f"Raw features ROC-AUC:        {base:.3f}")
print(f"+ emi_to_income ROC-AUC:     {improved:.3f}")`,
    output: 'The ROC-AUC with the added emi_to_income ratio is noticeably higher than with the raw income and EMI columns alone.',
    pitfalls: [
      'Creating features with full-data statistics (e.g., target means) outside the CV loop.',
      'Using information not available at prediction time, such as "days until account closed".',
      'Keeping a feature after a tiny improvement within CV noise.',
    ],
    related: ['feature-engineering-overview', 'ratio-features', 'aggregation-features', 'error-analysis', 'permutation-importance', 'data-leakage'],
    next: ['data-quality-improvement', 'dec-imbalance'],
    nextText: 'Next check whether noisy or wrong data is limiting the model.',
  },

  'data-quality-improvement': {
    summary: 'Improving the model by fixing the data itself: wrong labels, inconsistent records, duplicates, bad joins and unrepresentative samples.',
    simple: 'Sometimes the model is fine and the data is the problem. Mislabelled examples, duplicate customers, wrong units, broken joins and missing segments all confuse training. Data-quality improvement means finding the records the model gets "confidently wrong", inspecting them, and fixing the pipeline that produced them. Clean, representative data raises the ceiling every model can reach.',
    why: 'Label noise sets a hard limit on accuracy: if 8% of labels are wrong, no model can be reliably better than that on those rows, and noisy labels push flexible models to overfit. Problems like duplicates across train and validation also inflate scores. Fixing the source often gives larger, more durable gains than any modelling trick.',
    how: [
      'Get out-of-fold predictions with cross_val_predict so every row is predicted by a model that did not train on it.',
      'Sort by "confidently wrong" rows (high predicted probability for the wrong class, or very large residuals).',
      'Inspect a sample with domain experts: wrong label, data-entry error, unit mismatch, duplicate, or a genuinely hard case?',
      'Fix the root cause upstream (labelling guidelines, join logic, validation rules) rather than just editing rows.',
      'Check representativeness: are important segments (regions, product lines) missing or under-sampled?',
      'Retrain with the same CV and compare; document every change for reproducibility.',
    ],
    whenToUse: [
      'Validation performance plateaus despite tuning and new features',
      'Labels come from manual processes or noisy proxies',
      'Error analysis shows nonsense rows among the top errors',
    ],
    whenToAvoid: [
      'Do not delete hard-but-correct examples just because the model gets them wrong',
      'Do not "clean" the test set using model predictions — that biases the evaluation',
    ],
    pros: [
      'Raises the performance ceiling for all models',
      'Fixes often help other teams and reports too',
      'Reduces overfitting caused by noisy labels',
    ],
    cons: [
      'Manual review is slow and expensive',
      'Requires domain experts',
      'Risk of biasing data if only "inconvenient" rows are removed',
    ],
    example: 'A Mysuru agri-insurance model classifies crop-damage claims from field reports. Reviewing the 300 most confidently wrong out-of-fold predictions reveals 110 claims labelled "rejected" that were later approved on appeal. Fixing the label source raises CV F1 from 0.71 to 0.79.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.linear_model import LogisticRegression

X, y_true = make_classification(n_samples=2000, n_features=10, n_informative=6,
                                class_sep=1.5, random_state=42)
rng = np.random.default_rng(42)
y_noisy = y_true.copy()
flip = rng.choice(len(y_noisy), size=200, replace=False)   # 10% wrong labels
y_noisy[flip] = 1 - y_noisy[flip]

model = LogisticRegression(max_iter=1000)
proba = cross_val_predict(model, X, y_noisy, cv=5, method="predict_proba")
conf_in_label = proba[np.arange(len(y_noisy)), y_noisy]  # prob given to the recorded label
suspects = np.argsort(conf_in_label)[:200]                  # most "confidently wrong"
print(f"Truly mislabelled among top-200 suspects: {np.isin(suspects, flip).mean():.0%}")

y_fixed = y_noisy.copy()
y_fixed[suspects] = 1 - y_fixed[suspects]   # in practice: send to experts for review
for name, labels in [("noisy labels", y_noisy), ("after review", y_fixed)]:
    print(f"{name:13s} CV accuracy vs true labels: "
          f"{(cross_val_predict(model, X, labels, cv=5) == y_true).mean():.3f}")`,
    output: 'Shows that a large share of the top-200 suspects are genuinely mislabelled, and that accuracy (measured against the true labels) improves after correcting them.',
    pitfalls: [
      'Automatically flipping or dropping suspicious labels without human review.',
      'Cleaning only the training data with rules that are not applied in production.',
      'Removing duplicates after splitting, leaving the same customer in train and validation.',
    ],
    related: ['data-quality-assessment', 'error-analysis', 'duplicate-removal', 'inconsistent-values', 'labeling-strategy', 'invalid-records'],
    next: ['dec-imbalance', 'model-calibration'],
    nextText: 'If errors concentrate in a rare class, handle class imbalance next.',
  },

  's8-imbalance': {
    summary: 'Techniques for when one class is rare: better metrics and thresholds, class weighting, and resampling inside training folds.',
    simple: 'In fraud, churn, defaults and disease detection, the class you care about is often only 1–10% of the data. Models then learn that "always say no" looks accurate. This group shows how to fix that: first change the metric and decision threshold, then weight the rare class more heavily or resample the training data. Resampling is done only inside training folds; the validation and test data always keep their real class balance.',
  },

  'dec-imbalance': {
    summary: 'Choose how to handle a rare class: always fix the metric and threshold first, then use class_weight if supported, or resample training folds.',
    simple: 'There are three main tools, and you usually combine them. First (always): stop using accuracy, use precision/recall/PR-AUC, and tune the decision threshold. Second, if your model has a `class_weight` option, set it to "balanced" so mistakes on the rare class cost more. Third, if you want to change the training data itself, use over-sampling, under-sampling or SMOTE — but only inside training folds via an imbalanced-learn Pipeline.',
    why: 'Imbalance fixes have very different costs and risks. Threshold tuning is free and directly matches the business trade-off; class weighting is one line and does not change the data; resampling can help some models but adds complexity and is easy to leak. Choosing in the right order avoids unnecessary complexity and invalid evaluations.',
    how: [
      'Always first: pick a metric that reflects the rare class (recall, precision, F1, PR-AUC) and agree the cost of false positives vs false negatives with the business.',
      'Then tune the decision threshold on validation data with precision_recall_curve or TunedThresholdClassifierCV — this alone often solves the problem.',
      'If the model supports class_weight (logistic regression, SVM, trees, forests, LightGBM) → try class_weight="balanced" and compare with CV.',
      'If the model does not support weights, or you want to change the training data → use RandomOverSampler, RandomUnderSampler or SMOTE inside an imblearn Pipeline.',
      'Never resample the validation or test set; evaluate on the real class distribution.',
      'Compare all options with the same stratified CV and metric, and keep the simplest one that meets the target.',
    ],
    example: 'A Jaipur payments company detects chargebacks (1.5% of 500,000 transactions). Step 1: switching from accuracy to PR-AUC and tuning the threshold raises recall from 0.18 to 0.62 at precision 0.30. Step 2: class_weight="balanced" on LightGBM adds a little (PR-AUC 0.41 → 0.43). Step 3: SMOTE inside the pipeline gives no further gain, so they keep the simpler weighted model.',
    pitfalls: [
      'Resampling before the train/test split — synthetic copies of test rows leak into training.',
      'Combining class weighting and heavy oversampling, which double-counts the rare class.',
      'Judging success by accuracy or ROC-AUC alone on very rare classes; check PR-AUC and recall.',
    ],
    related: ['class-distribution', 'dec-split-imbalanced', 'stratified-kfold', 'pr-auc', 'recall', 'precision'],
    next: ['threshold-tuning', 'class-weighting', 'sampling-techniques'],
  },

  'class-weighting': {
    summary: 'Make errors on the rare class cost more in the loss function (class_weight="balanced") so the model stops ignoring it, without changing the data.',
    simple: 'Class weighting tells the model: "a mistake on a fraud case is worth 20 mistakes on a normal case". Mathematically, each row\'s contribution to the loss is multiplied by its class weight. With `class_weight="balanced"`, scikit-learn sets weights inversely proportional to class frequency, so both classes contribute equally overall. The data stays exactly the same, which makes it simple and leakage-free.',
    why: 'Most algorithms minimise average loss, and when 98% of rows are negative, the cheapest way to reduce loss is to mostly predict negative. Weighting rebalances what the model "cares about" during training. It is often as effective as resampling, adds no extra rows, keeps training time the same and cannot leak information.',
    how: [
      'Check that your estimator has a class_weight parameter (LogisticRegression, SVC, DecisionTree, RandomForest, LightGBM) or accepts sample_weight in fit.',
      'Start with class_weight="balanced", which sets weight = n_samples / (n_classes × count of that class).',
      'Optionally use custom weights such as {0: 1, 1: 10} reflecting business costs, or tune the weight as a hyperparameter (model__class_weight).',
      'Train inside a Pipeline with stratified CV and score with recall, F1 or PR-AUC.',
      'Remember that weighting shifts predicted probabilities upward for the rare class — recalibrate if you need true probabilities.',
      'Finally tune the decision threshold on validation data.',
    ],
    whenToUse: [
      'The model supports class_weight or sample_weight',
      'Moderate to severe imbalance (e.g., 1–20% minority)',
      'You want a simple, leakage-free first fix',
    ],
    whenToAvoid: [
      'You need calibrated probabilities and cannot recalibrate afterwards',
      'Extremely rare classes with very few examples — weights cannot create information that is not there',
      'Models without weighting support (e.g., KNN) — use resampling instead',
    ],
    pros: [
      'One-line change, no data modification',
      'No leakage risk and no extra training time',
      'Can encode real business costs',
      'Works with most scikit-learn and boosting models',
    ],
    cons: [
      'Distorts predicted probabilities',
      'Very large weights can make training unstable or overfit the few minority rows',
      'Not available for every algorithm',
    ],
    math: {
      formulas: [
        { label: 'Balanced weight', tex: String.raw`w_c=\frac{n}{K\cdot n_c}` },
        { label: 'Weighted log-loss', tex: String.raw`L=-\frac{1}{n}\sum_{i=1}^{n} w_{y_i}\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big]` },
      ],
      symbols: [['n', 'total number of samples'], ['K', 'number of classes'], ['n_c', 'number of samples in class c'], ['w_{y_i}', 'weight of the class of sample i']],
      notes: 'With 1,000 negatives and 50 positives, the balanced weights are about 0.53 and 10.5.',
    },
    example: 'A Visakhapatnam port operator predicts container inspection failures (3% of 60,000). Unweighted logistic regression catches 21% of failures; with class_weight="balanced" recall rises to 74% at precision 0.12. After threshold tuning they settle on recall 0.65 at precision 0.18, which the inspection team can handle.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

X, y = make_classification(n_samples=4000, n_features=12, n_informative=5,
                           weights=[0.96, 0.04], class_sep=0.8, random_state=42)
print("Balanced weights:", compute_class_weight("balanced", classes=np.unique(y), y=y).round(2))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for cw in [None, "balanced"]:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight=cw, max_iter=1000))
    r = cross_validate(pipe, X, y, cv=cv, scoring=["recall", "precision", "average_precision"])
    print(f"class_weight={str(cw):9s} recall={r['test_recall'].mean():.2f} "
          f"precision={r['test_precision'].mean():.2f} PR-AUC={r['test_average_precision'].mean():.2f}")`,
    output: 'Prints balanced weights of about 0.52 and 12.5, then shows recall jumping sharply with class_weight="balanced" while precision drops; PR-AUC stays similar because weighting mostly shifts the threshold.',
    pitfalls: [
      'Reading weighted model probabilities as real-world risk without calibration.',
      'Combining "balanced" weights with heavy oversampling.',
      'Expecting weighting to improve ranking metrics like ROC-AUC much — it mainly moves the operating point.',
    ],
    related: ['sampling-techniques', 'threshold-tuning', 'logistic-regression', 'log-loss', 'recall', 'model-calibration'],
    next: ['threshold-tuning', 'sampling-techniques'],
    nextText: 'Tune the decision threshold to pick the exact precision/recall trade-off the business wants.',
  },

  'sampling-techniques': {
    summary: 'Rebalancing the training data by over-sampling the rare class, under-sampling the common class, or creating synthetic minority examples with SMOTE.',
    simple: 'Instead of reweighting the loss, you can change the training data. Random over-sampling duplicates rare-class rows; random under-sampling throws away some common-class rows; SMOTE creates new, synthetic rare-class rows by interpolating between neighbouring minority examples. The crucial rule: resample only the training folds, never the validation or test data. The `imblearn.pipeline.Pipeline` does this automatically during cross-validation.',
    why: 'Some algorithms (e.g., KNN) have no class_weight option, and for others a more balanced training set helps them learn the minority region. Under-sampling also makes training on huge datasets much faster. But resampling before splitting leaks copies or near-copies of evaluation rows into training, producing wildly optimistic scores — which is why the pipeline approach matters.',
    how: [
      'Split first; keep the test set at its natural class balance.',
      'Build an imblearn.pipeline.Pipeline: preprocessing → sampler (RandomOverSampler, RandomUnderSampler or SMOTE) → model.',
      'During fit, the sampler runs only on the training data of each fold; during predict/score, it is skipped.',
      'SMOTE: for each minority row, pick one of its k nearest minority neighbours and create a new point on the line between them.',
      'Set sampling_strategy (e.g., 0.3 = minority becomes 30% of majority) rather than always forcing 50/50.',
      'Compare against class_weight="balanced" and the plain model with the same stratified CV and metric (PR-AUC, recall).',
    ],
    whenToUse: [
      'Models without class_weight support (KNN, some ensembles)',
      'Very large majority class where under-sampling speeds training',
      'When CV shows resampling beats weighting for your model',
    ],
    whenToAvoid: [
      'Never before the train/test split or outside the CV pipeline',
      'SMOTE on high-dimensional sparse data (text) or many categorical features — interpolation is meaningless (use SMOTENC or weighting)',
      'When you need calibrated probabilities and cannot recalibrate',
    ],
    pros: [
      'Works with any classifier',
      'Under-sampling makes training on huge data faster',
      'SMOTE adds variety instead of exact duplicates',
      'imblearn Pipeline makes it leakage-safe',
    ],
    cons: [
      'Over-sampling duplicates can cause overfitting to minority rows',
      'Under-sampling throws away information',
      'SMOTE can create unrealistic points in overlapping regions',
      'Distorts probabilities, like weighting',
    ],
    example: 'A Thane hospital predicts sepsis (2% of 25,000 ICU stays). A KNN model cannot use class weights; with SMOTE(sampling_strategy=0.3) inside an imblearn Pipeline, CV recall rises from 0.31 to 0.64. An earlier attempt that applied SMOTE before splitting reported recall 0.92 — pure leakage, which collapsed on the untouched test set.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline          # imblearn's Pipeline, not sklearn's
from imblearn.over_sampling import SMOTE

X, y = make_classification(n_samples=4000, n_features=10, n_informative=5,
                           weights=[0.95, 0.05], class_sep=0.8, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
candidates = {
    "KNN plain": Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier())]),
    "KNN + SMOTE": Pipeline([("scale", StandardScaler()),
                             ("smote", SMOTE(sampling_strategy=0.5, random_state=42)),
                             ("model", KNeighborsClassifier())]),
    "LogReg balanced": Pipeline([("scale", StandardScaler()),
                                 ("model", LogisticRegression(class_weight="balanced", max_iter=1000))]),
}
for name, pipe in candidates.items():   # SMOTE runs only on each training fold
    r = cross_validate(pipe, X, y, cv=cv, scoring=["recall", "precision"])
    print(f"{name:16s} recall={r['test_recall'].mean():.2f} precision={r['test_precision'].mean():.2f}")`,
    output: 'Plain KNN has low minority recall; KNN + SMOTE raises recall substantially at some cost in precision; balanced logistic regression is shown for comparison.',
    pitfalls: [
      'Calling SMOTE().fit_resample(X, y) on the full dataset before splitting or CV.',
      'Using sklearn.pipeline.Pipeline with a sampler — it fails; use imblearn.pipeline.Pipeline.',
      'Evaluating on a resampled validation/test set, which misrepresents real precision.',
      'Forcing a 50/50 balance when a milder ratio works better.',
    ],
    related: ['class-weighting', 'threshold-tuning', 'data-leakage', 'stratified-kfold', 'knn', 'sklearn-pipeline'],
    next: ['threshold-tuning', 'model-calibration'],
    nextText: 'Whatever the training strategy, finish by choosing the decision threshold on validation data.',
  },

  'threshold-tuning': {
    summary: 'Choosing the probability cut-off that turns scores into yes/no decisions to match business costs, instead of the default 0.5.',
    simple: 'A classifier usually outputs a probability, and `predict` turns it into a label using a cut-off of 0.5. For a rare class, 0.5 is almost always the wrong cut-off: the model rarely gets that confident, so it rarely says "yes". Threshold tuning picks a better cut-off — say 0.18 — using validation data and a precision-recall curve, so you get the recall or cost trade-off the business wants. The model itself does not change, only the decision rule.',
    why: 'The 0.5 threshold assumes both kinds of mistakes cost the same and classes are balanced, which is rarely true. Missing a fraudster may cost ₹50,000 while a false alarm costs a ₹200 phone call. Tuning the threshold is free, does not touch the training data, and is the most direct way to align a model with business costs — which is why it should always be done first for imbalanced problems.',
    how: [
      'Train the model on training data; get predicted probabilities on a validation set (or out-of-fold predictions with cross_val_predict).',
      'Compute precision_recall_curve(y_val, proba) to see precision and recall at every possible threshold.',
      'Pick the threshold by a business rule: maximise F1, reach recall ≥ 0.8 with the best precision, or minimise expected cost.',
      'Or automate it: TunedThresholdClassifierCV(model, scoring=...) tunes the cut-off with internal CV (scikit-learn ≥ 1.5).',
      'Freeze the chosen value with FixedThresholdClassifier (or store it next to the model) so production uses the same cut-off.',
      'Report test-set precision/recall at that fixed threshold — never choose the threshold on the test set.',
    ],
    whenToUse: [
      'Always for imbalanced classification',
      'Different costs for false positives and false negatives',
      'Capacity limits (e.g., the team can review only 200 cases per day)',
    ],
    whenToAvoid: [
      'When you only need a ranking (e.g., top-N lists) — use the scores directly',
      'When you have too little validation data for a stable threshold; use out-of-fold predictions instead',
    ],
    pros: [
      'Free and very effective',
      'Directly encodes business costs',
      'No change to training data or model',
      'Easy to adjust later as costs or capacity change',
    ],
    cons: [
      'Needs good probability ranking from the model',
      'Threshold can drift when class balance changes in production',
      'Choosing it on too few validation rows overfits',
    ],
    math: {
      formulas: [{ label: 'Decision rule and expected cost', tex: String.raw`\hat y=\mathbb{1}[p(x)\ge t],\qquad \mathrm{Cost}(t)=C_{FN}\cdot FN(t)+C_{FP}\cdot FP(t)` }],
      symbols: [['t', 'decision threshold'], ['p(x)', 'predicted probability of the positive class'], [String.raw`C_{FN},\ C_{FP}`, 'cost of a missed positive / a false alarm']],
      notes: 'With calibrated probabilities, the cost-optimal threshold is $t^*=C_{FP}/(C_{FP}+C_{FN})$.',
    },
    example: 'A Pune credit-card issuer flags fraud for manual review. At the default 0.5, recall is 0.34. On validation data, a threshold of 0.12 gives recall 0.81 at precision 0.22; with a missed fraud costing ₹40,000 and a review ₹150, expected cost falls by 58%. The value is frozen and the test set confirms recall 0.79.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, TunedThresholdClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, recall_score, precision_score

X, y = make_classification(n_samples=6000, n_features=12, n_informative=5,
                           weights=[0.95, 0.05], class_sep=0.8, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
proba = model.predict_proba(X_val)[:, 1]

prec, rec, thr = precision_recall_curve(y_val, proba)
f1 = 2 * prec * rec / (prec + rec + 1e-12)
best_t = thr[np.argmax(f1[:-1])]
for name, t in [("default 0.5", 0.5), ("best-F1", best_t)]:
    pred = (proba >= t).astype(int)
    print(f"{name:12s} t={t:.2f} recall={recall_score(y_val, pred):.2f} precision={precision_score(y_val, pred):.2f}")

tuned = TunedThresholdClassifierCV(LogisticRegression(max_iter=1000), scoring="f1", cv=5).fit(X_tr, y_tr)
print(f"TunedThresholdClassifierCV picked t={tuned.best_threshold_:.2f}")`,
    output: 'At 0.5 the recall is low; the best-F1 threshold (well below 0.5) gives much higher recall with moderate precision; TunedThresholdClassifierCV picks a similar low threshold automatically.',
    pitfalls: [
      'Choosing the threshold on the test set — the reported precision/recall become optimistic.',
      'Forgetting to apply the tuned threshold in production (predict still uses 0.5).',
      'Not revisiting the threshold when the positive rate or business costs change.',
    ],
    related: ['pr-curve', 'precision', 'recall', 'f1-score', 'model-calibration', 'business-metric-alignment'],
    next: ['model-calibration', 's9'],
    nextText: 'If the probabilities themselves will be used (e.g., as risk scores), calibrate them next.',
  },

  'model-calibration': {
    summary: 'Adjusting predicted probabilities so that "70% risk" really means about 70% of such cases are positive, using Platt (sigmoid) or isotonic scaling.',
    simple: 'A model is calibrated if, among all cases it scores at 0.7, about 70% are actually positive. Many models are not: random forests and SVMs tend to be under-confident or over-confident, and class weighting or resampling inflates probabilities. `CalibratedClassifierCV` learns a mapping from raw scores to honest probabilities — a sigmoid curve (Platt scaling) or a flexible step function (isotonic regression). You check calibration with a reliability diagram and the Brier score.',
    why: 'Whenever a probability drives a decision — pricing a loan by default risk, estimating expected revenue, combining with costs to pick a threshold — wrong probabilities mean wrong money decisions, even if the ranking (ROC-AUC) is excellent. Calibration fixes the probability scale without retraining the underlying model, and is essential after class weighting or SMOTE.',
    how: [
      'Fit the base model; plot a reliability diagram (CalibrationDisplay / calibration_curve): predicted probability bins vs observed positive rate.',
      'Compute the Brier score (mean squared error of probabilities; lower is better).',
      'Wrap the model: CalibratedClassifierCV(base_model, method="sigmoid" or "isotonic", cv=5) and fit on training data — it uses internal CV so calibration data is separate from fitting data.',
      'Use "sigmoid" (Platt) for small datasets or S-shaped distortions; "isotonic" for larger data (roughly 1,000+ positives) and arbitrary monotone distortions.',
      'Compare Brier score and reliability diagrams before and after on validation data.',
      'Re-tune the decision threshold on calibrated probabilities if needed; evaluate once on the test set.',
    ],
    whenToUse: [
      'Probabilities are used directly (risk-based pricing, expected value, cost-based thresholds)',
      'After class weighting or resampling',
      'Models known to be poorly calibrated: SVM, random forest, naive Bayes, boosted trees',
    ],
    whenToAvoid: [
      'You only need a ranking or a fixed yes/no decision',
      'Very small datasets, where isotonic calibration overfits (use sigmoid or skip)',
      'Logistic regression without weighting is usually already well calibrated',
    ],
    pros: [
      'Makes probabilities trustworthy for business decisions',
      'Does not change the ranking much, so ROC-AUC is preserved',
      'Simple wrapper in scikit-learn with built-in CV',
    ],
    cons: [
      'Needs extra data or CV, increasing training time',
      'Isotonic can overfit on small data',
      'Calibration can drift in production and must be monitored',
    ],
    math: {
      formulas: [
        { label: 'Brier score', tex: String.raw`\mathrm{BS}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2` },
        { label: 'Platt (sigmoid) scaling', tex: String.raw`p_{\text{cal}}=\frac{1}{1+e^{A\,s(x)+B}}` },
      ],
      symbols: [['p_i', 'predicted probability for sample i'], ['y_i', 'true label (0 or 1)'], ['s(x)', 'raw model score'], ['A, B', 'parameters learned on calibration data']],
      notes: 'Isotonic regression replaces the sigmoid with any non-decreasing step function.',
    },
    example: 'An Indore NBFC prices personal loans by predicted default probability. A random forest says 10% for a group of 2,000 borrowers that actually defaults at 17%, underpricing risk. After isotonic calibration, predicted 16.5% vs observed 17%, the Brier score drops from 0.112 to 0.094, and interest rates for that band are corrected.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

X, y = make_classification(n_samples=6000, n_features=20, n_informative=6,
                           n_redundant=8, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

models = {
    "GaussianNB raw": GaussianNB(),
    "GaussianNB + sigmoid": CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5),
    "GaussianNB + isotonic": CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5),
    "RandomForest + isotonic": CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=100, random_state=42), method="isotonic", cv=3),
}
for name, m in models.items():
    p = m.fit(X_tr, y_tr).predict_proba(X_val)[:, 1]
    print(f"{name:24s} Brier={brier_score_loss(y_val, p):.4f}  ROC-AUC={roc_auc_score(y_val, p):.3f}")

frac_pos, mean_pred = calibration_curve(y_val, GaussianNB().fit(X_tr, y_tr).predict_proba(X_val)[:, 1], n_bins=5)
print("Raw NB reliability (predicted -> observed):",
      [f"{a:.2f}->{b:.2f}" for a, b in zip(mean_pred, frac_pos)])
# Plot: from sklearn.calibration import CalibrationDisplay; CalibrationDisplay.from_predictions(y_val, p)`,
    output: 'Calibrated versions have a clearly lower Brier score than raw Gaussian Naive Bayes while ROC-AUC barely changes; the reliability pairs for raw NB show predicted probabilities far from the observed positive rates (over-confident at the extremes).',
    pitfalls: [
      'Calibrating on the same data the model was trained on — use CalibratedClassifierCV with cv or a separate calibration split.',
      'Using isotonic with only a few hundred samples.',
      'Judging calibration by ROC-AUC, which ignores the probability scale; use Brier score and reliability diagrams.',
    ],
    related: ['brier-score', 'log-loss', 'threshold-tuning', 'class-weighting', 'probability-estimation', 'naive-bayes'],
    next: ['s9'],
    nextText: 'With a tuned, improved and calibrated model, move to stage 9 for the final evaluation on the untouched test set.',
  },
};
