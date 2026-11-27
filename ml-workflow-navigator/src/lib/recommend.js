/**
 * Project Builder recommendation engine.
 *
 * Input: the user's answers about the project.
 * Output: an ordered, conditional workflow — every step says WHY it applies to
 * these answers and links to the topics that explain HOW.
 *
 * The rules are deliberately explicit (no scoring magic) so each recommendation
 * can be read and checked by a human.
 */

export const QUESTIONS = [
  { id: 'problem', label: 'What do you need to predict or discover?', options: [
    ['classification', 'A category / class (fraud? churn? disease?)'],
    ['regression', 'A continuous number (price, demand, duration)'],
    ['forecasting', 'Future values of a time series'],
    ['clustering', 'Natural groups / segments (no labels)'],
    ['anomaly', 'Unusual / rare records'],
    ['recommendation', 'Items a user will like'],
  ] },
  { id: 'target', label: 'Is the target variable (label) available?', options: [
    ['yes', 'Yes — historical labels exist'],
    ['partial', 'Only for a small part of the data'],
    ['no', 'No labels'],
  ] },
  { id: 'dataType', label: 'What kind of features do you have?', options: [
    ['numerical', 'Mostly numerical'],
    ['categorical', 'Mostly categorical'],
    ['mixed', 'Mixed numerical + categorical (+ dates)'],
    ['text', 'Free text'],
    ['images', 'Images / audio'],
  ] },
  { id: 'size', label: 'How many rows?', options: [
    ['small', 'Small (< 1,000)'],
    ['medium', 'Medium (1k – 100k)'],
    ['large', 'Large (100k – 10M)'],
    ['huge', 'Huge (> 10M)'],
  ] },
  { id: 'features', label: 'How many features (columns)?', options: [
    ['few', 'Few (< 20)'],
    ['moderate', 'Moderate (20 – 200)'],
    ['many', 'Many (> 200)'],
  ] },
  { id: 'time', label: 'Is the data time-dependent (order in time matters)?', options: [['no', 'No'], ['yes', 'Yes']] },
  { id: 'groups', label: 'Are there several rows per entity (customer, patient, store)?', options: [['no', 'No'], ['yes', 'Yes']] },
  { id: 'imbalanced', label: 'Is the dataset imbalanced (a rare class)?', options: [['no', 'No / roughly balanced'], ['yes', 'Yes — rare class'], ['unknown', "Don't know yet"]], showIf: (a) => ['classification', 'anomaly'].includes(a.problem) },
  { id: 'missing', label: 'Are there missing values?', options: [['unknown', "Don't know yet"], ['yes', 'Yes'], ['no', 'No']] },
  { id: 'interpret', label: 'How important is explaining the model?', options: [['medium', 'Useful'], ['high', 'Critical (regulated, medical, credit)'], ['low', 'Accuracy matters most']] },
  { id: 'serving', label: 'How will predictions be used?', options: [['batch', 'Batch (daily / hourly scoring)'], ['realtime', 'Real-time API (user waits)']] },
];

export const DEFAULT_ANSWERS = {
  problem: 'classification', target: 'yes', dataType: 'mixed', size: 'medium', features: 'moderate',
  time: 'no', groups: 'no', imbalanced: 'yes', missing: 'unknown', interpret: 'medium', serving: 'batch',
};

export function recommend(a) {
  const steps = [];
  const warnings = [];
  const add = (stage, title, why, topics, conditional = false) => steps.push({ stage, title, why, topics, conditional });

  const supervised = ['classification', 'regression', 'forecasting'].includes(a.problem);
  const unsupervised = ['clustering'].includes(a.problem);
  const tiny = a.size === 'small';
  const big = a.size === 'large' || a.size === 'huge';
  const isClf = a.problem === 'classification';
  const isReg = a.problem === 'regression';
  const imbalanced = isClf && a.imbalanced === 'yes';

  // ---------- sanity warnings ----------
  if ((isClf || isReg) && a.target === 'no') {
    warnings.push({ text: 'Classification/regression needs a labelled target. Without labels, first create them (annotation, business rules, delayed outcomes) — or reframe as clustering / anomaly detection.', topics: ['labeling-strategy', 'data-annotation-labeling', 'dec-unsupervised-goal'] });
  }
  if ((isClf || isReg) && a.target === 'partial') {
    warnings.push({ text: 'With labels for only part of the data, start supervised on the labelled part; consider semi-supervised or active learning to use the rest efficiently.', topics: ['semi-supervised-learning', 'active-learning', 'self-training'] });
  }
  if (unsupervised && a.target === 'yes') {
    warnings.push({ text: 'You have labels. If the goal is to predict them, this is classification, not clustering. Clustering is for discovering groups you do not know yet.', topics: ['dec-learning-paradigm', 's6-clf'] });
  }
  if (a.dataType === 'images') {
    warnings.push({ text: 'Images and audio are usually handled with deep learning (CNNs, pretrained models). Classical ML works only on features extracted from them. Treat this as a reason to start Deep Learning after this workflow.', topics: ['image-audio-features', 'unstructured-data'] });
  }
  if (a.problem === 'forecasting' && a.time === 'no') {
    warnings.push({ text: 'Forecasting is by definition time-dependent — the split and features below assume time order.', topics: ['time-series-forecasting'] });
  }
  if (tiny && a.features === 'many') {
    warnings.push({ text: 'Fewer than 1,000 rows with more than 200 features is a high overfitting risk: prefer strong regularization, feature selection and repeated cross-validation.', topics: ['overfitting', 'lasso-regression', 'repeated-kfold'] });
  }
  if (a.time === 'yes' && a.groups === 'yes') {
    warnings.push({ text: 'Time order and grouped entities together: split by time first, and keep each entity’s future out of training (e.g. TimeSeriesSplit on dates, plus grouping checks).', topics: ['time-series-split', 'group-kfold'] });
  }

  // ---------- Stage 1-2 ----------
  add('s1', 'Frame the problem and define success',
    `Write the problem statement, the exact ${supervised ? 'target and the moment the prediction is made' : 'output the business will use'}, and agree on a business KPI before touching data.`,
    ['problem-statement', 'target-variable-definition', 'success-metrics']);
  add('s2', 'Inspect the dataset',
    'Check shape, data types, cardinality, missing values and duplicates; write a data dictionary.',
    ['dataset-dimensions', 'data-types-overview', 'data-quality-assessment', 'data-dictionary']);
  add('s2', 'Exploratory data analysis',
    `Univariate distributions, then each feature vs ${supervised ? 'the target' : 'the others'}, correlations and outliers.${isClf ? ' Plot the class distribution.' : ''}`,
    ['univariate-analysis', 'bivariate-analysis', 'correlation-analysis', ...(isClf ? ['class-distribution'] : [])]);

  // ---------- Stage 3: preprocessing ----------
  add('s3', 'Clean: duplicates, invalid values, types',
    'Remove duplicates (they also leak between train and test), fix inconsistent categories and data types.',
    ['duplicate-removal', 'inconsistent-values', 'data-type-conversion']);
  if (a.missing !== 'no') {
    add('s3', 'Handle missing values',
      a.missing === 'yes'
        ? 'Choose per column: median for skewed numbers, most-frequent or a "Missing" category for categoricals, and a missing indicator when missingness carries information. HistGradientBoosting, LightGBM and XGBoost can also handle NaN natively.'
        : 'Check missingness first; if present, choose an imputer per column type inside the pipeline.',
      ['dec-impute-method', 'median-imputation', 'missing-indicator', 'categorical-missing-values'], a.missing === 'unknown');
  }
  const needsEncoding = ['categorical', 'mixed'].includes(a.dataType);
  if (needsEncoding) {
    add('s3', 'Encode categorical features',
      'One-hot for low-cardinality nominal columns, ordinal encoding when order exists, target/frequency encoding for high cardinality — or use CatBoost/LightGBM native categorical support.',
      ['dec-native-categorical', 'one-hot-encoding', 'ordinal-encoding', 'target-encoding']);
  }
  if (a.dataType === 'text') {
    add('s3', 'Turn text into features',
      'Clean the text and start with TF-IDF (word + bigram) — a strong, fast baseline. Move to sentence embeddings only if meaning/similarity matters and the baseline is not enough.',
      ['text-cleaning', 'tf-idf', 'n-grams', 'dec-text-representation']);
  }
  if (a.time === 'yes' || a.problem === 'forecasting') {
    add('s3', 'Extract datetime features',
      'Calendar parts, holidays, cyclical encodings, and lag / rolling features built only from past values (shift before rolling) to avoid leakage.',
      ['datetime-components', 'holiday-features', 'cyclical-encoding', 'lag-features', 'rolling-window-features']);
  }
  if (a.dataType === 'mixed') {
    add('s3', 'Combine column-specific pipelines with ColumnTransformer',
      'Mixed data needs different preprocessing per column type. A ColumnTransformer inside a Pipeline keeps it reproducible and leakage-free.',
      ['column-transformer', 'sklearn-pipeline']);
  } else {
    add('s3', 'Wrap preprocessing in a Pipeline',
      'A Pipeline guarantees preprocessing is fitted on training data only — also inside cross-validation.',
      ['sklearn-pipeline', 'fit-on-train-only']);
  }

  // ---------- Stage 4 ----------
  add('s4', 'Engineer domain features',
    'Ratios, aggregations per entity and interaction features usually beat switching algorithms. Talk to a domain expert.',
    ['domain-features', 'ratio-features', 'aggregation-features']);
  if (a.features === 'many') {
    add('s4', 'Reduce or select features',
      'With > 200 features: remove near-constant and duplicated features, then use L1/Lasso or tree importance inside CV; PCA/TruncatedSVD if interpretability of individual features is not required.',
      ['variance-threshold', 'dec-feature-selection', 'lasso-feature-selection', a.dataType === 'text' ? 'truncated-svd' : 'pca'], true);
  }
  if (a.interpret === 'high' && (isReg || isClf)) {
    add('s4', 'Check multicollinearity',
      'Interpretable coefficients require features that are not strongly correlated — check VIF.',
      ['multicollinearity', 'vif'], true);
  }

  // ---------- Stage 5: split ----------
  let splitTopics; let splitWhy;
  if (a.time === 'yes' || a.problem === 'forecasting') {
    splitTopics = ['time-based-split', 'time-series-split'];
    splitWhy = 'Data is time-dependent: train on the past, validate on the future (TimeSeriesSplit). A random split would leak future information.';
  } else if (a.groups === 'yes') {
    splitTopics = ['group-split', 'group-kfold'];
    splitWhy = 'Several rows per entity: keep each entity entirely in train or test (GroupKFold), otherwise the model memorises entities and scores look too good.';
  } else if (isClf) {
    splitTopics = ['stratified-split', 'stratified-kfold'];
    splitWhy = `Classification${imbalanced ? ' with a rare class' : ''}: stratify so every split keeps the class ratio.`;
  } else if (unsupervised || a.problem === 'anomaly' || a.problem === 'recommendation') {
    splitTopics = a.problem === 'recommendation' ? ['time-based-split'] : ['why-split-data'];
    splitWhy = a.problem === 'recommendation'
      ? 'Hold out each user’s most recent interactions (time-based) to simulate recommending the future.'
      : 'Unsupervised: keep a hold-out sample to check that clusters / anomaly scores are stable on unseen data.';
  } else {
    splitTopics = ['train-test-split', 'kfold'];
    splitWhy = 'Independent rows, regression: random hold-out test set + K-Fold CV on the training part.';
  }
  if (tiny && supervised) { splitTopics.push('repeated-kfold'); splitWhy += ' With < 1,000 rows, use repeated K-Fold to get a stable estimate.'; }
  add('s5', 'Split the data correctly', splitWhy, splitTopics);

  // ---------- Stage 6: models ----------
  const models = [];
  if (isClf) {
    add('s6', 'Baseline first', 'A DummyClassifier (majority class) tells you the score you must beat — on imbalanced data it can look deceptively high.', ['baseline-model']);
    if (a.dataType === 'text') {
      models.push(['Linear model on TF-IDF', 'Logistic Regression / Linear SVM / Multinomial NB are the standard strong text baselines (high-dimensional sparse data).', ['logistic-regression', 'linear-svm', 'multinomial-nb']]);
    } else {
      models.push(['Interpretable linear baseline', 'Logistic Regression (scaled features) — fast, explainable, and gives calibrated-ish probabilities.', ['logistic-regression']]);
      models.push(['Random Forest', 'Robust non-linear model with little tuning; no scaling needed.', ['random-forest']]);
      models.push(['Gradient boosting', needsEncoding ? 'Usually the strongest on tabular data. CatBoost or LightGBM handle categorical columns natively.' : 'Usually the strongest on tabular data (LightGBM / XGBoost / HistGradientBoosting).', needsEncoding ? ['catboost', 'lightgbm', 'hist-gradient-boosting'] : ['lightgbm', 'xgboost', 'hist-gradient-boosting']]);
      if (tiny) models.push(['Kernel / distance methods', 'On small datasets SVM (RBF) or KNN can compete — scale features first.', ['svm', 'knn']]);
      if (a.size === 'huge') models.push(['Scalable learners', 'For > 10M rows: LightGBM, or linear models trained with SGD / partial_fit.', ['lightgbm', 'online-learning']]);
    }
  } else if (isReg) {
    add('s6', 'Baseline first', 'A DummyRegressor (predict the mean/median) is the minimum to beat.', ['baseline-model']);
    models.push(['Linear baseline with regularization', 'Linear / Ridge regression on scaled features — tells you how much non-linearity matters.', ['multiple-linear-regression', 'ridge-regression']]);
    if (a.features === 'many') models.push(['Sparse linear model', 'Lasso / Elastic Net select features automatically when there are many.', ['lasso-regression', 'elastic-net']]);
    models.push(['Random Forest', 'Strong non-linear baseline, little tuning, no scaling.', ['random-forest']]);
    models.push(['Gradient boosting', 'Typically best accuracy on tabular regression.', needsEncoding ? ['catboost', 'lightgbm', 'xgboost'] : ['lightgbm', 'xgboost', 'gradient-boosting']]);
    models.push(['Robust alternative if outliers dominate', 'Huber or quantile regression when a few extreme targets distort squared-error models.', ['huber-regression', 'quantile-regression']]);
    if (tiny) models.push(['Kernel methods for small data', 'SVR or Gaussian Process regression capture smooth non-linear patterns on small datasets.', ['svm', 'gaussian-process']]);
  } else if (a.problem === 'forecasting') {
    add('s6', 'Naive baselines first', 'Seasonal-naive ("same as last week") is surprisingly hard to beat and is the reference for every model.', ['naive-forecast']);
    models.push(['Classical statistical models', 'Exponential smoothing and (S)ARIMA for a few series with clear trend/seasonality.', ['exponential-smoothing', 'sarima', 'stationarity']]);
    models.push(['ML forecasting', 'Lag/rolling/calendar features + LightGBM — scales to many series (stores × products) and external drivers.', ['ml-forecasting', 'lightgbm']]);
    models.push(['Prophet', 'Quick strong baseline when there are holidays and multiple seasonalities.', ['prophet']]);
  } else if (a.problem === 'clustering') {
    add('s3', 'Scale features', 'Clustering is distance-based: unscaled features with large ranges dominate.', ['standard-scaler', 'dec-which-scaler']);
    models.push([a.size === 'huge' || a.size === 'large' ? 'Mini-Batch K-Means' : 'K-Means', 'Start with K-Means; choose k with the elbow and silhouette scores.', a.size === 'huge' || a.size === 'large' ? ['minibatch-kmeans', 'kmeans'] : ['kmeans']]);
    models.push(['Density-based clustering', 'HDBSCAN / DBSCAN when clusters have odd shapes or there is noise; no need to choose k.', ['hdbscan', 'dbscan']]);
    models.push(['Gaussian Mixture Models', 'Soft (probabilistic) membership and elliptical clusters; pick components with BIC.', ['gmm']]);
    if (a.features !== 'few') models.push(['Reduce dimensions first', 'PCA before clustering removes noise; t-SNE/UMAP only to visualise clusters.', ['pca', 'umap']]);
  } else if (a.problem === 'anomaly') {
    if (a.target === 'yes') {
      warnings.push({ text: 'You have labelled anomalies: treat it as an imbalanced classification problem (usually more accurate than unsupervised detection) and keep an unsupervised detector for new, unseen anomaly types.', topics: ['dec-imbalance', 'pr-auc'] });
    }
    models.push(['Isolation Forest', 'Fast, scales well, works on many features; good default.', ['isolation-forest']]);
    models.push(['Local Outlier Factor', 'Finds local anomalies in regions of different density.', ['local-outlier-factor']]);
    if (!big) models.push(['One-Class SVM', 'For small/medium data with a clean "normal" training set; needs scaling.', ['one-class-svm']]);
  } else if (a.problem === 'recommendation') {
    models.push(['Popularity baseline', 'Recommend the most popular items — the baseline every recommender must beat.', ['popularity-recommender']]);
    models.push(['Collaborative filtering', 'Item-based nearest neighbours or matrix factorization from the user-item interaction matrix.', ['collaborative-filtering', 'matrix-factorization']]);
    models.push(['Content-based / hybrid', 'Item features solve the cold-start problem for new items/users.', ['content-based-filtering', 'hybrid-recommender']]);
    if (big) models.push(['ALS for large implicit data', 'Alternating Least Squares scales matrix factorization to millions of interactions.', ['als']]);
  }
  if (a.interpret === 'high' && (isClf || isReg)) {
    models.unshift(['Prefer an interpretable model', 'Regulated / high-stakes use: a well-tuned linear model or shallow decision tree may be preferred even at a small accuracy cost; explain any complex model with SHAP.', ['decision-tree', isClf ? 'logistic-regression' : 'ridge-regression']]);
  }
  models.forEach(([title, why, topics]) => add('s6', title, why, topics));

  const needScaling = steps.some((s) => s.stage === 's6' && s.topics.some((t) => ['logistic-regression', 'linear-svm', 'svm', 'knn', 'ridge-regression', 'multiple-linear-regression', 'lasso-regression', 'elastic-net', 'one-class-svm', 'gaussian-process', 'huber-regression'].includes(t)));
  if (needScaling && a.problem !== 'clustering') {
    add('s3', 'Scale numerical features (for linear / distance models only)',
      'Linear, SVM and KNN models need scaled features; tree models (Random Forest, boosting) do not. Put the scaler inside the pipeline of the models that need it.',
      ['dec-need-scaling', 'standard-scaler', 'robust-scaler']);
  }

  // ---------- Stage 8 ----------
  if (imbalanced) {
    add('s8', 'Handle class imbalance',
      'First use appropriate metrics and threshold tuning; then class_weight="balanced"; resampling (SMOTE) only inside training folds. Never resample the test set.',
      ['dec-imbalance', 'class-weighting', 'sampling-techniques', 'threshold-tuning']);
  }
  if (supervised) {
    add('s8', 'Cross-validate and diagnose',
      'Compare candidates with the same CV splits; use learning curves to see whether you are under- or overfitting.',
      ['cv-scores', 'learning-curves', 'dec-diagnosis']);
    add('s8', 'Tune hyperparameters',
      big ? 'Large data: use RandomizedSearchCV / Optuna with a time budget, or successive halving.' : 'RandomizedSearchCV or Optuna over the 3–5 most important hyperparameters of the best 1–2 models.',
      big ? ['random-search', 'optuna', 'successive-halving'] : ['dec-hpo-method', 'random-search', 'optuna']);
  } else if (a.problem === 'clustering') {
    add('s8', 'Choose the clustering hyperparameters',
      'There is no target to cross-validate against: pick k (K-Means/GMM) with elbow, silhouette and BIC, or eps/min_cluster_size (DBSCAN/HDBSCAN) with a k-distance plot — then check the clusters are stable on different samples.',
      ['inertia', 'silhouette-score', 'dbscan']);
  } else if (a.problem === 'anomaly') {
    add('s8', 'Set the contamination / alert threshold',
      'Decide how many alerts the team can review per day and set the score threshold (or contamination) to match; validate on any confirmed cases.',
      ['isolation-forest', 'threshold-tuning']);
  } else if (a.problem === 'recommendation') {
    add('s8', 'Tune factors and regularization',
      'Tune the number of latent factors, regularization and neighbourhood size on a time-based validation split using ranking metrics.',
      ['matrix-factorization', 'hyperparameter-tuning']);
  }
  if (isClf) {
    add('s8', 'Tune the decision threshold & calibrate',
      'The default 0.5 threshold is rarely optimal for business costs. Calibrate if probabilities are shown to users or used in calculations.',
      ['threshold-tuning', 'model-calibration'], !imbalanced);
  }

  // ---------- Stage 9: metrics ----------
  if (isClf) {
    const m = imbalanced
      ? ['pr-auc', 'recall', 'precision', 'f1-score', 'mcc', 'confusion-matrix']
      : ['accuracy', 'roc-auc', 'f1-score', 'confusion-matrix', 'log-loss'];
    add('s9', 'Evaluate with the right classification metrics',
      imbalanced
        ? 'Accuracy is misleading with a rare class (predicting "no fraud" always can be 99% accurate). Use PR-AUC, recall/precision at the chosen threshold, F1 and MCC.'
        : 'Balanced classes: accuracy is meaningful; add ROC-AUC for ranking quality, F1 and the confusion matrix for error types.',
      m);
  } else if (isReg || a.problem === 'forecasting') {
    add('s9', 'Evaluate with regression metrics',
      'MAE in business units is easiest to communicate; RMSE punishes large errors; R² vs a mean baseline. MAPE only if the target is never zero.',
      a.problem === 'forecasting' ? ['mae', 'rmse', 'mape', 'smape'] : ['mae', 'rmse', 'r2', 'residual-analysis']);
  } else if (a.problem === 'clustering') {
    add('s9', 'Evaluate clusters', 'Internal scores (silhouette, Davies-Bouldin) + stability across samples + whether the business can act on the segments.', ['silhouette-score', 'davies-bouldin', 'inertia']);
  } else if (a.problem === 'anomaly') {
    add('s9', 'Evaluate anomaly scores', 'If some confirmed anomalies exist, measure precision@k / PR-AUC on them; otherwise have experts review the top-ranked cases.', ['pr-auc', 'precision', 'error-analysis']);
  } else if (a.problem === 'recommendation') {
    add('s9', 'Evaluate rankings', 'Precision@k, recall@k, NDCG and MAP on held-out future interactions; then an online A/B test.', ['ranking-metrics', 'ab-testing']);
  }
  add('s9', 'Error analysis & business check',
    'Inspect the worst errors by segment, check fairness across important groups, and translate the metric into money/time saved.',
    ['error-analysis', 'business-metric-alignment', ...(supervised ? ['fairness-evaluation'] : [])]);

  // ---------- Stage 10 ----------
  if (supervised) {
    add('s10', 'Explain the model',
      a.interpret === 'high' ? 'Explainability is critical: global (permutation importance, PDP) and local (SHAP) explanations, reviewed with domain experts.' : 'Permutation importance and SHAP to confirm the model uses sensible signals (and to catch leakage).',
      ['permutation-importance', 'shap', ...(a.interpret === 'high' ? ['partial-dependence', 'model-transparency'] : [])], a.interpret === 'low');
  }

  // ---------- Stage 11-12 ----------
  add('s11', 'Save the full pipeline', 'Serialize preprocessing + model together with joblib and record library versions.', ['joblib', 'model-serialization', 'model-versioning']);
  if (a.serving === 'realtime') {
    add('s11', 'Serve a real-time API', 'FastAPI with Pydantic input validation, containerised with Docker; measure latency.', ['realtime-inference', 'fastapi', 'input-validation', 'docker']);
  } else {
    add('s11', 'Schedule batch scoring', 'A scheduled job loads the pipeline, scores new rows and writes results to a table — simpler and cheaper than an API.', ['batch-inference', 'pipeline-orchestration']);
  }
  add('s12', 'Monitor and close the loop',
    `Track data drift, prediction drift and${supervised ? ' performance once true labels arrive' : ' stability of outputs'}; alert, and retrain when needed.`,
    ['model-monitoring', 'data-drift', 'concept-drift', 'retraining', 'dec-feedback-loop']);

  // order by stage number, keep insertion order within a stage
  const num = (s) => Number(s.slice(1));
  steps.forEach((s, i) => (s._i = i));
  steps.sort((x, y) => num(x.stage) - num(y.stage) || x._i - y._i);
  return { steps, warnings };
}
