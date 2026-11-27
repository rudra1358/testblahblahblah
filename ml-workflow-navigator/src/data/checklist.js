/**
 * Practical checklist for a real-world ML project. Each item links to the topic
 * that explains how to do it. `id`s are stable keys for saved progress.
 */
export const CHECKLIST = [
  { stage: 's1', items: [
    ['c1-problem', 'Write a one-paragraph problem statement agreed with stakeholders', 'problem-statement'],
    ['c1-objective', 'Translate the business objective into a measurable ML objective', 'technical-objectives'],
    ['c1-kpi', 'Choose the business KPI and the offline ML metric that proxies it', 'success-metrics'],
    ['c1-baseline-biz', 'Record the current (non-ML) baseline performance and cost', 'cost-benefit-analysis'],
    ['c1-ml-needed', 'Confirm that ML is needed (rules / SQL are not enough)', 'dec-ml-required'],
    ['c1-target', 'Define the target precisely, including the prediction time point', 'target-variable-definition'],
    ['c1-constraints', 'List constraints: latency, budget, privacy, interpretability', 'constraints-assumptions'],
    ['c1-mode', 'Decide batch vs real-time prediction', 'batch-vs-realtime-prediction'],
  ] },
  { stage: 's2', items: [
    ['c2-sources', 'Identify and get access to every data source', 'dec-data-source'],
    ['c2-dictionary', 'Write a data dictionary (column, meaning, type, unit, owner)', 'data-dictionary'],
    ['c2-shape', 'Check shape, dtypes, cardinality and target distribution', 'dataset-dimensions'],
    ['c2-quality', 'Assess quality: missing values, duplicates, outliers, invalid values', 'data-quality-assessment'],
    ['c2-eda-uni', 'Univariate EDA of every important feature', 'univariate-analysis'],
    ['c2-eda-bi', 'Bivariate EDA: each feature vs the target', 'bivariate-analysis'],
    ['c2-imbalance', 'Check class balance (classification)', 'dec-balanced'],
    ['c2-leak-check', 'Look for “too good to be true” features (possible leakage)', 'data-leakage'],
  ] },
  { stage: 's3', items: [
    ['c3-dupes', 'Remove duplicates and fix inconsistent / invalid values', 'duplicate-removal'],
    ['c3-types', 'Convert data types (dates, numbers stored as text, booleans)', 'data-type-conversion'],
    ['c3-missing', 'Choose an imputation strategy per column', 'dec-impute-method'],
    ['c3-outliers', 'Decide how to treat outliers', 'dec-outlier-treatment'],
    ['c3-encode', 'Choose an encoding for every categorical column', 'dec-native-categorical'],
    ['c3-scale', 'Scale features if the model needs it', 'dec-need-scaling'],
    ['c3-pipeline', 'Put all preprocessing into a Pipeline / ColumnTransformer', 'column-transformer'],
  ] },
  { stage: 's4', items: [
    ['c4-domain', 'Brainstorm domain features with a subject expert', 'domain-features'],
    ['c4-datetime', 'Extract date/time, lag and rolling features (past data only)', 'lag-features'],
    ['c4-interactions', 'Try ratio / interaction / aggregation features', 'ratio-features'],
    ['c4-redundancy', 'Check multicollinearity (VIF / correlation)', 'dec-multicollinearity'],
    ['c4-select', 'Run feature selection inside cross-validation', 'dec-feature-selection'],
  ] },
  { stage: 's5', items: [
    ['c5-strategy', 'Choose the split strategy (time / group / stratified)', 'dec-time-dependent'],
    ['c5-holdout', 'Create a final test set and do not touch it until the end', 'train-test-split'],
    ['c5-cv', 'Set up cross-validation on the training data', 'cross-validation'],
    ['c5-fit-train', 'Verify preprocessing is fitted on training folds only', 'fit-on-train-only'],
  ] },
  { stage: 's6', items: [
    ['c6-task', 'Confirm the task family (regression, classification, …)', 'dec-task-family'],
    ['c6-dummy', 'Train a dummy baseline (mean / majority class)', 'baseline-model'],
    ['c6-linear', 'Train a simple linear baseline', 'logistic-regression'],
    ['c6-trees', 'Train a tree ensemble (Random Forest / boosting)', 'random-forest'],
    ['c6-shortlist', 'Shortlist 2–3 candidates using cross-validation', 'model-comparison'],
  ] },
  { stage: 's8', items: [
    ['c8-curves', 'Plot learning curves and diagnose bias vs variance', 'dec-diagnosis'],
    ['c8-tune', 'Tune hyperparameters with CV (never on the test set)', 'dec-hpo-method'],
    ['c8-imbalance', 'Handle class imbalance if present', 'dec-imbalance'],
    ['c8-threshold', 'Tune the decision threshold for the business cost', 'threshold-tuning'],
    ['c8-calibrate', 'Calibrate probabilities if they are used directly', 'model-calibration'],
  ] },
  { stage: 's9', items: [
    ['c9-metric', 'Evaluate with the agreed metric(s) on the untouched test set', 'dec-eval-task'],
    ['c9-errors', 'Do error analysis: where does the model fail?', 'error-analysis'],
    ['c9-residuals', 'Check residuals (regression)', 'residual-analysis'],
    ['c9-business', 'Translate results into business impact', 'business-metric-alignment'],
    ['c9-fairness', 'Check performance across important groups (fairness)', 'fairness-evaluation'],
  ] },
  { stage: 's10', items: [
    ['c10-global', 'Explain the model globally (permutation importance / SHAP)', 'permutation-importance'],
    ['c10-local', 'Explain a few individual predictions (SHAP / LIME)', 'shap'],
    ['c10-review', 'Review explanations with domain experts for sanity', 'explainability-limitations'],
  ] },
  { stage: 's11', items: [
    ['c11-save', 'Save the full pipeline (preprocessing + model) with versions', 'joblib'],
    ['c11-api', 'Build the prediction API with input validation', 'fastapi'],
    ['c11-tests', 'Write API and model tests', 'api-testing'],
    ['c11-docker', 'Containerise the service', 'docker'],
    ['c11-cicd', 'Automate tests and builds with CI/CD', 'cicd'],
    ['c11-deploy', 'Deploy and smoke-test in production', 'cloud-deployment'],
  ] },
  { stage: 's12', items: [
    ['c12-track', 'Log experiments, data and model versions', 'experiment-tracking'],
    ['c12-registry', 'Register the model and its metadata', 'model-registry'],
    ['c12-monitor', 'Monitor inputs, predictions and performance', 'model-monitoring'],
    ['c12-drift', 'Set up drift detection and alerts', 'data-drift'],
    ['c12-release', 'Plan a safe release (shadow / canary / A-B) and rollback', 'canary-deployment'],
    ['c12-retrain', 'Define the retraining trigger and feedback loop', 'dec-feedback-loop'],
    ['c12-docs', 'Document the model (model card) and governance approvals', 'model-governance'],
  ] },
];

export const CHECKLIST_ITEMS = CHECKLIST.flatMap((g) => g.items.map(([id, label, topic]) => ({ id, label, topic, stage: g.stage })));
