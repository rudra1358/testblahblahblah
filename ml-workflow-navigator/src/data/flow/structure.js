/**
 * FLOWCHART STRUCTURE — the single source of truth for the ML workflow graph.
 *
 * This file contains NO explanations. It only defines:
 *   - which nodes exist (stages, groups, decisions, topics, algorithms, metrics, math, tools)
 *   - how they are nested (tree = layout + expand/collapse)
 *   - decision branches (labelled edges) and "jump" links to other parts of the graph
 *
 * Explanations live in src/data/content/<stage>-*.js keyed by the same ids.
 *
 * Helpers:
 *   T  topic            A  algorithm        M  metric
 *   X  math concept     L  tool/library     O  output / milestone
 *   G  group (collapsible container)
 *   D  decision (question with labelled branches)
 *   R  reference to a topic whose canonical home is elsewhere (avoids duplicate content)
 *   B  a decision branch: B(label, nodeOrJumpId, reason)
 *        - if the 2nd arg is a node object  -> it is drawn as a child of the decision
 *        - if the 2nd arg is a string id    -> it is a "jump" link to that node elsewhere
 *
 * Options: { adv: true } marks a node as Advanced (hidden in Beginner mode).
 */

const node = (kind) => (id, title, o = {}) => ({ id, title, kind, ...o });
export const T = node('topic');
export const A = node('algorithm');
export const M = node('metric');
export const X = node('math');
export const L = node('tool');
export const O = node('output');
export const G = (id, title, children, o = {}) => ({ id, title, kind: 'group', children, ...o });
export const D = (id, title, branches, o = {}) => ({ id, title, kind: 'decision', branches, ...o });
export const R = (ref, title, o = {}) => ({ ref, title, ...o });
export const B = (label, target, reason = '') => ({ label, target, reason });

/* ------------------------------------------------------------------ */
/* STAGES                                                              */
/* ------------------------------------------------------------------ */

export const STAGES = [
  { id: 's1', num: 1, title: 'Business Understanding & Problem Definition', short: 'Business', color: '#7c8cff', icon: 'Briefcase' },
  { id: 's2', num: 2, title: 'Data Collection & Data Understanding', short: 'Data & EDA', color: '#38bdf8', icon: 'Database' },
  { id: 's3', num: 3, title: 'Data Cleaning & Preprocessing', short: 'Preprocessing', color: '#2dd4bf', icon: 'Eraser' },
  { id: 's4', num: 4, title: 'Feature Engineering & Feature Selection', short: 'Features', color: '#4ade80', icon: 'Wand2' },
  { id: 's5', num: 5, title: 'Data Splitting & Validation', short: 'Splitting', color: '#a3e635', icon: 'Split' },
  { id: 's6', num: 6, title: 'Algorithm Selection — ML Algorithm Library', short: 'Algorithms', color: '#facc15', icon: 'Cpu' },
  { id: 's7', num: 7, title: 'Mathematics Behind Machine Learning', short: 'Mathematics', color: '#fb923c', icon: 'Sigma' },
  { id: 's8', num: 8, title: 'Model Training & Optimization', short: 'Training', color: '#f87171', icon: 'Dumbbell' },
  { id: 's9', num: 9, title: 'Model Evaluation', short: 'Evaluation', color: '#f472b6', icon: 'Gauge' },
  { id: 's10', num: 10, title: 'Model Interpretation & Explainability', short: 'Explainability', color: '#c084fc', icon: 'Lightbulb' },
  { id: 's11', num: 11, title: 'Model Deployment', short: 'Deployment', color: '#818cf8', icon: 'Rocket' },
  { id: 's12', num: 12, title: 'MLOps & Model Monitoring', short: 'MLOps', color: '#22d3ee', icon: 'Activity' },
];

/* ------------------------------------------------------------------ */
/* STAGE 1 — BUSINESS UNDERSTANDING                                    */
/* ------------------------------------------------------------------ */

const s1 = [
  G('s1-framing', 'Problem framing', [
    T('business-problem-identification', 'Business problem identification'),
    T('problem-statement', 'Problem statement formulation'),
    T('business-objectives', 'Business objectives'),
    T('technical-objectives', 'Technical objectives'),
    T('stakeholder-requirements', 'Stakeholder requirements'),
    T('constraints-assumptions', 'Constraints & assumptions'),
  ]),
  G('s1-data-target', 'Data & target definition', [
    T('available-data-understanding', 'Understanding the available data'),
    T('data-availability-assessment', 'Data availability assessment'),
    T('target-variable-definition', 'Defining the target variable'),
    T('independent-dependent-variables', 'Independent & dependent variables'),
    T('input-output-identification', 'Input & output identification'),
  ]),
  G('s1-success', 'Success & feasibility', [
    T('success-metrics', 'Defining success metrics'),
    T('business-kpis', 'Business KPIs'),
    T('ml-feasibility-assessment', 'ML feasibility assessment'),
    T('cost-benefit-analysis', 'Cost-benefit analysis'),
    T('batch-vs-realtime-prediction', 'Batch vs real-time prediction'),
  ]),
  D('dec-ml-required', 'Is machine learning actually required?', [
    B('No — rules, SQL or a dashboard solve it', T('non-ml-alternatives', 'Non-ML alternatives (rules, SQL, BI)'),
      'If the logic can be written as clear rules, ML adds cost and risk without benefit.'),
    B('Yes — complex patterns, enough data, errors tolerable',
      D('dec-learning-paradigm', 'Supervised, unsupervised or reinforcement learning?', [
        B('Supervised — we have examples with known answers',
          D('dec-target-available', 'Is a reliable target variable available?', [
            B('Yes — labelled history exists',
              D('dec-problem-type', 'What type of problem is it?', [
                B('Continuous number (price, demand, time)', 's6-reg', 'Predicting a quantity → Regression.'),
                B('Category / class (fraud? churn? species)', 's6-clf', 'Predicting a label → Classification.'),
                B('Future values of a time-ordered series', 's6-ts', 'Order in time matters → Time Series Forecasting.'),
                B('Order items by relevance', 's6-rank', 'Output is an ordering → Learning to Rank.'),
                B('User–item preferences', 's6-recsys', 'Suggest items per user → Recommendation System.'),
                B('Time until an event (with censoring)', 's6-surv', 'Some events not yet observed → Survival Analysis.'),
                B('Calibrated probability of an outcome', 's6-prob', 'The probability itself is the product → Probability Estimation.'),
              ])),
            B('No — labels missing or unreliable', T('labeling-strategy', 'Getting labels: labelling strategy'),
              'Without a target you must create labels (annotation, weak labels) or reframe the problem.'),
          ])),
        B('Unsupervised — no labels, find structure',
          D('dec-unsupervised-goal', 'What do you want to discover?', [
            B('Natural groups / segments', 's6-clu', 'Group similar records → Clustering.'),
            B('Rare, unusual records', 's6-anomaly', 'Find what does not fit → Anomaly Detection.'),
            B('Fewer features / 2-D visualisation', 's6-dr', 'Compress features → Dimensionality Reduction.'),
            B('Items that occur together', 's6-assoc', 'Basket patterns → Association Rule Mining.'),
          ])),
        B('Few labels + lots of unlabelled data', 's6-paradigms', 'Semi-supervised, self-supervised or active learning.'),
        B('Agent learns by trial, error and reward', 'reinforcement-learning', 'Sequential decisions with feedback → Reinforcement Learning.'),
      ])),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 2 — DATA COLLECTION & UNDERSTANDING                           */
/* ------------------------------------------------------------------ */

const s2 = [
  D('dec-data-source', 'Where will the data come from?', [
    B('Files & public datasets', G('s2-src-files', 'Files & public data', [
      T('csv-excel-files', 'CSV & Excel files'),
      T('public-datasets', 'Public datasets'),
    ])),
    B('Company databases & storage', G('s2-src-storage', 'Databases & storage', [
      T('sql-databases', 'SQL databases'),
      T('data-warehouses', 'Data warehouses'),
      T('data-lakes', 'Data lakes'),
      T('cloud-storage', 'Cloud storage'),
    ])),
    B('External / live sources', G('s2-src-live', 'APIs, web & streams', [
      T('apis-data-source', 'APIs'),
      T('web-data', 'Web data & scraping'),
      T('data-streams', 'Data streams'),
      T('sensors-iot', 'Sensors & IoT'),
    ])),
    B('Labels must be created by people (annotation)', T('data-annotation-labeling', 'Data annotation & labelling')),
  ]),
  D('dec-structured', 'Is the dataset structured or unstructured?', [
    B('Structured (rows & columns)', G('s2-understanding', 'Data understanding', [
      T('dataset-dimensions', 'Dataset dimensions (shape)'),
      T('data-types-overview', 'Data types'),
      T('data-dictionary', 'Data dictionary'),
      T('unique-values-cardinality', 'Unique values & cardinality'),
      T('target-distribution', 'Target distribution'),
      T('class-distribution', 'Class distribution'),
      T('data-quality-assessment', 'Data quality assessment'),
    ])),
    B('Unstructured (text, images, audio)', T('unstructured-data', 'Working with unstructured data'),
      'Unstructured data must first be turned into numeric features (or handled by deep learning).'),
  ]),
  D('dec-feature-types', 'What kind of features do I have?', [
    B('Numerical', T('numerical-features', 'Numerical features'), 'Continuous or discrete numbers.'),
    B('Categorical', G('s2-cat-kinds', 'Categorical features', [
      T('categorical-features', 'Categorical features'),
      T('nominal-features', 'Nominal features'),
      T('ordinal-features', 'Ordinal features'),
      T('boolean-features', 'Boolean features'),
    ])),
    B('Datetime', T('datetime-features', 'Datetime features')),
    B('Text', T('text-features', 'Text features')),
    B('Location', T('geographical-features', 'Geographical features')),
    B('Images / audio', T('image-audio-features', 'Image & audio features'), 'Usually requires deep learning (CNNs, audio models).'),
    B('Mixed types (most real projects)', 'column-transformer', 'Different column types need different pipelines combined with ColumnTransformer.'),
  ]),
  G('s2-eda', 'Exploratory Data Analysis (EDA)', [
    T('eda-overview', 'What is EDA?'),
    T('univariate-analysis', 'Univariate analysis'),
    T('bivariate-analysis', 'Bivariate analysis'),
    T('multivariate-analysis', 'Multivariate analysis'),
    T('distribution-analysis', 'Distribution analysis'),
    T('correlation-analysis', 'Correlation analysis'),
    T('covariance-analysis', 'Covariance analysis', { adv: true }),
    T('target-analysis', 'Target vs feature analysis'),
    T('class-imbalance-visualization', 'Class imbalance visualisation'),
  ]),
  G('s2-plots', 'EDA plots — which chart when?', [
    T('histograms', 'Histograms'),
    T('box-plots', 'Box plots'),
    T('violin-plots', 'Violin plots'),
    T('scatter-plots', 'Scatter plots'),
    T('pair-plots', 'Pair plots'),
    T('heatmaps', 'Correlation heatmaps'),
    T('count-plots', 'Count plots'),
    T('bar-charts', 'Bar charts'),
    T('qq-plots', 'Q-Q plots', { adv: true }),
  ]),
  G('s2-health', 'Data health checks', [
    D('dec-balanced', 'Is the dataset balanced?', [
      B('Yes — classes roughly equal', 's3', 'Continue to preprocessing; accuracy is still not enough on its own.'),
      B('No — a rare class (<10–20%)', 's8-imbalance', 'Use stratified splits, class weights / resampling and PR-AUC, F1 or recall.'),
    ]),
    D('dec-missing', 'Are there missing values?', [
      B('No', 's3', 'Still re-check after joins and in production data.'),
      B('Yes — numerical columns', 's3-num-missing'),
      B('Yes — categorical columns', 's3-cat-missing'),
      B('Yes — huge share (> ~60%) of a column', 'drop-missing', 'Consider dropping the column or adding an indicator.'),
    ]),
    D('dec-outliers', 'Are there outliers?', [
      B('No', 's3'),
      B('Yes — data entry errors', 'invalid-records', 'Fix or remove impossible values.'),
      B('Yes — genuine extreme values', 's3-num-outliers', 'Cap, transform or use robust models.'),
      B('Yes — and they are what we want to find', 's6-anomaly', 'Fraud, faults → the outliers are the signal.'),
    ]),
    D('dec-duplicates', 'Are there duplicate records?', [
      B('No', 's3'),
      B('Yes', 'duplicate-removal', 'Duplicates inflate scores and can leak between train and test.'),
    ]),
    D('dec-suspicious', 'Are there suspicious or inconsistent values?', [
      B('No', 's3'),
      B('Inconsistent spellings / units', 'inconsistent-values'),
      B('Impossible values (age = 250)', 'invalid-records'),
      B('Wrong data types (numbers as text)', 'data-type-conversion'),
      B('A feature looks “too good”', 'data-leakage', 'Suspiciously predictive features are often leakage.'),
    ]),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 3 — CLEANING & PREPROCESSING                                  */
/* ------------------------------------------------------------------ */

const s3 = [
  G('s3-general', 'General cleaning (do this first)', [
    T('duplicate-removal', 'Duplicate removal'),
    T('inconsistent-values', 'Fixing inconsistent values'),
    T('invalid-records', 'Invalid records'),
    T('data-type-conversion', 'Data type conversion'),
    T('drop-missing', 'Dropping rows / columns with missing data'),
    T('data-leakage', 'Data leakage prevention'),
    T('train-test-contamination', 'Train-test contamination'),
    T('sklearn-pipeline', 'Pipeline-based preprocessing (sklearn Pipeline)'),
    T('column-transformer', 'ColumnTransformer (mixed data types)'),
  ]),
  D('dec-preprocess-type', 'Which column type are you preprocessing?', [
    B('Numerical', G('s3-num', 'A. Numerical data', [
      G('s3-num-missing', 'Missing numerical values', [
        T('missing-value-identification', 'Missing value identification'),
        T('missing-mechanisms', 'Why is it missing? MCAR / MAR / MNAR', { adv: true }),
        D('dec-impute-method', 'Which imputation method?', [
          B('Few missing, symmetric distribution', 'mean-imputation'),
          B('Skewed data or outliers', 'median-imputation'),
          B('Discrete / repeated values', 'mode-imputation'),
          B('Missing means “none” / “zero”', 'constant-imputation'),
          B('Value depends on similar rows', 'knn-imputation'),
          B('Value predictable from other columns', 'iterative-imputation'),
          B('Missingness itself is informative', 'missing-indicator'),
        ]),
        T('mean-imputation', 'Mean imputation'),
        T('median-imputation', 'Median imputation'),
        T('mode-imputation', 'Mode (most frequent) imputation'),
        T('constant-imputation', 'Constant imputation'),
        T('knn-imputation', 'KNN imputation'),
        T('iterative-imputation', 'Iterative imputation', { adv: true }),
        T('multivariate-imputation', 'Multivariate imputation (MICE)', { adv: true }),
        T('missing-indicator', 'Missing indicators'),
      ]),
      G('s3-num-outliers', 'Outlier handling', [
        D('dec-outlier-treatment', 'What should I do with this outlier?', [
          B('It is an error (typo, sensor glitch)', 'trimming', 'Remove or correct it.'),
          B('Real but extreme, hurts a linear model', 'capping', 'Cap / winsorize or transform.'),
          B('Heavy right skew (income, prices)', 'log-transform'),
          B('Many outliers, keep all rows', 'robust-methods', 'Use robust scalers / losses / tree models.'),
          B('It is the signal (fraud)', 's6-anomaly'),
        ]),
        T('iqr-method', 'IQR method'),
        T('z-score-method', 'Z-score method'),
        T('modified-z-score', 'Modified Z-score (MAD)', { adv: true }),
        T('winsorization', 'Winsorization'),
        T('capping', 'Capping (clipping)'),
        T('trimming', 'Trimming (removing outliers)'),
        R('log-transform', 'Log transformation'),
        R('power-transformer', 'Power transformation'),
        T('robust-methods', 'Robust methods'),
      ]),
      G('s3-num-scaling', 'Feature scaling', [
        D('dec-need-scaling', 'Does my model need scaling?', [
          B('Distance / gradient / penalty based (KNN, SVM, LogReg, Ridge, PCA, K-Means)', 'dec-which-scaler', 'Features on bigger scales dominate distances and penalties.'),
          B('Tree-based (Decision Tree, Random Forest, XGBoost)', 's4', 'Trees split on thresholds; scaling does not change them.'),
        ]),
        D('dec-which-scaler', 'Which scaler should I use?', [
          B('Roughly normal features — default choice', 'standard-scaler'),
          B('Need a fixed 0–1 range, few outliers', 'minmax-scaler'),
          B('Many outliers', 'robust-scaler'),
          B('Sparse data (TF-IDF, one-hot)', 'maxabs-scaler'),
          B('Each row should have length 1 (text, cosine)', 'normalizer'),
          B('Strongly skewed, want Gaussian-like', 'power-transformer'),
          B('Any shape → uniform / normal ranks', 'quantile-transformer'),
        ]),
        T('standard-scaler', 'StandardScaler'),
        T('minmax-scaler', 'MinMaxScaler'),
        T('robust-scaler', 'RobustScaler'),
        T('maxabs-scaler', 'MaxAbsScaler', { adv: true }),
        T('normalizer', 'Normalizer (row-wise)'),
        T('quantile-transformer', 'QuantileTransformer', { adv: true }),
        T('power-transformer', 'PowerTransformer'),
      ]),
      G('s3-num-transform', 'Distribution transformation', [
        T('log-transform', 'Log transformation'),
        T('sqrt-transform', 'Square-root transformation'),
        T('box-cox', 'Box-Cox transformation', { adv: true }),
        T('yeo-johnson', 'Yeo-Johnson transformation', { adv: true }),
      ]),
    ])),
    B('Categorical', G('s3-cat', 'B. Categorical data', [
      G('s3-cat-missing', 'Missing categorical values', [
        T('categorical-missing-values', 'Missing categorical values'),
        R('mode-imputation', 'Mode imputation for categories'),
        R('constant-imputation', 'Constant category (“Missing”)'),
      ]),
      D('dec-native-categorical', 'Does the model handle categories natively?', [
        B('Yes — CatBoost, LightGBM, HistGradientBoosting', T('native-categorical-support', 'Native categorical support')),
        B('No — most sklearn models need numbers',
          D('dec-ordinal', 'Is there a natural order (nominal vs ordinal)?', [
            B('Yes — ordinal (low < medium < high)', T('ordinal-encoding', 'Ordinal encoding')),
            B('No — nominal (city, colour)',
              D('dec-cardinality', 'Low or high cardinality?', [
                B('Low (≲ 15 categories)', T('one-hot-encoding', 'One-hot encoding')),
                B('High (hundreds+ categories)', G('s3-highcard', 'High-cardinality encoders', [
                  T('high-cardinality-handling', 'High-cardinality handling'),
                  T('target-encoding', 'Target encoding'),
                  T('frequency-encoding', 'Frequency encoding'),
                  T('count-encoding', 'Count encoding'),
                  T('binary-encoding', 'Binary encoding', { adv: true }),
                  T('hash-encoding', 'Hash encoding (hashing trick)', { adv: true }),
                  T('rare-category-grouping', 'Rare category grouping'),
                ])),
              ])),
          ])),
      ]),
      T('label-encoding', 'Label encoding (for the target)'),
    ])),
    B('Datetime', G('s3-datetime', 'C. Datetime data', [
      T('date-parsing', 'Date parsing'),
      T('datetime-components', 'Day, month, year & time extraction'),
      T('weekday-weekend', 'Weekday & weekend flags'),
      T('quarter-features', 'Quarter'),
      T('holiday-features', 'Holiday features'),
      T('time-differences', 'Time differences (durations)'),
      T('time-aggregation', 'Time-based aggregation (resampling)'),
      T('cyclical-encoding', 'Cyclical encoding (sin / cos)'),
      T('seasonal-features', 'Seasonal features'),
      T('lag-features', 'Lag features'),
      T('rolling-window-features', 'Rolling window features'),
    ])),
    B('Text', G('s3-text', 'D. Text data', [
      D('dec-text-representation', 'How should I represent text?', [
        B('Fast, strong baseline for classification', 'tf-idf'),
        B('Word counts for Naive Bayes', 'bag-of-words'),
        B('Meaning / similarity matters, little data', 'sentence-embeddings'),
        B('Best accuracy, GPU available', 'transformer-representations', 'Requires deep learning (fine-tuning).'),
      ]),
      T('text-cleaning', 'Text cleaning'),
      T('lowercasing', 'Lowercasing'),
      T('tokenization', 'Tokenization'),
      T('stopword-removal', 'Stopword removal'),
      T('stemming', 'Stemming'),
      T('lemmatization', 'Lemmatization'),
      T('n-grams', 'N-grams'),
      T('bag-of-words', 'Bag of Words'),
      T('tf-idf', 'TF-IDF'),
      T('word-embeddings', 'Word embeddings (Word2Vec, GloVe)', { adv: true }),
      T('sentence-embeddings', 'Sentence embeddings', { adv: true }),
      T('transformer-representations', 'Transformer-based representations', { adv: true }),
    ])),
    B('Mixed types', 'column-transformer', 'Build one pipeline per type and join them with ColumnTransformer.'),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 4 — FEATURE ENGINEERING & SELECTION                           */
/* ------------------------------------------------------------------ */

const s4 = [
  G('s4-engineering', 'Feature engineering', [
    T('feature-engineering-overview', 'What is feature engineering?'),
    T('mathematical-transformations', 'Mathematical transformations'),
    T('interaction-features', 'Interaction features'),
    T('polynomial-features', 'Polynomial features'),
    T('binning-discretization', 'Binning & discretization'),
    T('domain-features', 'Domain-specific features'),
    T('aggregation-features', 'Aggregation (group-by) features'),
    T('ratio-features', 'Ratio features'),
    R('datetime-components', 'Date-derived features'),
    R('lag-features', 'Lag features'),
    R('rolling-window-features', 'Rolling features'),
    R('cyclical-encoding', 'Cyclical features'),
    T('feature-crosses', 'Feature crosses', { adv: true }),
    T('feature-extraction', 'Feature extraction'),
  ]),
  D('dec-feature-selection', 'Which feature selection approach?', [
    B('Fast, model-agnostic screening', G('s4-filter', 'Filter methods', [
      T('correlation-selection', 'Correlation-based selection'),
      T('variance-threshold', 'Variance Threshold'),
      T('chi-square-selection', 'Chi-square test'),
      T('anova-f-test', 'ANOVA F-test'),
      T('mutual-information', 'Mutual Information'),
      T('information-gain', 'Information Gain'),
    ]), 'Score each feature independently of the model — cheap, but ignores interactions.'),
    B('Best subset for one model (more compute)', G('s4-wrapper', 'Wrapper methods', [
      T('forward-selection', 'Forward selection'),
      T('backward-elimination', 'Backward elimination'),
      T('rfe', 'Recursive Feature Elimination (RFE)'),
      T('rfecv', 'RFECV', { adv: true }),
    ]), 'Train the model repeatedly on subsets — accurate but slow and can overfit the validation set.'),
    B('Selection happens while training', G('s4-embedded', 'Embedded methods', [
      R('l1-regularization', 'L1 regularization'),
      T('lasso-feature-selection', 'Lasso-based selection (SelectFromModel)'),
      T('tree-feature-importance', 'Tree-based feature importance'),
      R('tree-feature-importance', 'Random Forest importance'),
      R('tree-feature-importance', 'Gradient Boosting importance'),
    ]), 'The model itself shrinks or ranks features — a good balance of speed and quality.'),
  ]),
  G('s4-redundancy', 'Redundancy, importance & reduction', [
    D('dec-multicollinearity', 'Are some features strongly correlated with each other?', [
      B('Yes, and I need interpretable coefficients', 'vif', 'Measure with VIF; drop or combine features.'),
      B('Yes, I only care about prediction', 'ridge-regression', 'Ridge / tree models tolerate correlated features.'),
      B('Many correlated numeric features', 'pca', 'PCA turns them into uncorrelated components.'),
      B('No', 's5'),
    ]),
    T('multicollinearity', 'Multicollinearity'),
    T('vif', 'Variance Inflation Factor (VIF)'),
    T('dimensionality-reduction-overview', 'Dimensionality reduction'),
    T('selection-vs-extraction', 'Feature selection vs feature extraction'),
    R('pca', 'PCA'),
    R('feature-importance', 'Feature importance'),
    R('permutation-importance', 'Permutation importance'),
    R('shap', 'SHAP'),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 5 — SPLITTING & VALIDATION                                    */
/* ------------------------------------------------------------------ */

const s5 = [
  G('s5-why', 'Why and how to split safely', [
    T('why-split-data', 'Why data splitting is necessary'),
    T('fit-on-train-only', 'Fit preprocessing on training data only'),
    R('data-leakage', 'Data leakage'),
    R('sklearn-pipeline', 'Scikit-learn Pipelines'),
    R('column-transformer', 'ColumnTransformer'),
  ]),
  D('dec-time-dependent', 'Is the data time-dependent?', [
    B('Yes — order matters (sales, prices, sensors)', 'time-series-split', 'Never train on the future; split by time.'),
    B('No',
      D('dec-entity-groups', 'Are multiple rows linked to the same entity?', [
        B('Yes — many rows per patient / user / store', 'group-kfold', 'Keep each entity entirely in train OR test.'),
        B('No — rows are independent',
          D('dec-split-task', 'Is the target classification or regression?', [
            B('Classification',
              D('dec-split-imbalanced', 'Is the dataset imbalanced?', [
                B('Yes — rare class', 'stratified-kfold', 'Stratify so every fold has the rare class; report PR-AUC / F1.'),
                B('No — balanced', 'stratified-split', 'Stratifying is still a safe default.'),
              ])),
            B('Regression', 'kfold', 'Plain (shuffled) K-Fold; optionally stratify on binned target.'),
          ])),
      ])),
  ]),
  G('s5-holdout', 'Hold-out splits', [
    T('train-test-split', 'Train-test split'),
    T('train-val-test-split', 'Train-validation-test split'),
    T('random-split', 'Random splitting'),
    T('stratified-split', 'Stratified splitting'),
    T('group-split', 'Group-based splitting'),
    T('time-based-split', 'Time-based splitting'),
  ]),
  G('s5-cv', 'Cross-validation', [
    D('dec-dataset-size', 'Is the dataset very small?', [
      B('Yes — a few hundred rows or fewer', 'repeated-kfold', 'One K-Fold run is noisy on tiny data; repeat it with different shuffles (keep stratification / groups).'),
      B('Tiny (dozens of rows) and a cheap model', 'loocv', 'Leave-One-Out uses almost all data for training each time — but its estimate has high variance.'),
      B('Also tuning hyperparameters on small data', 'nested-cv', 'Tuning and scoring on the same folds is optimistic; nested CV separates them.'),
      B('No — thousands of rows or more', 'cross-validation', 'A single 5- or 10-fold CV (with the right splitter) is enough.'),
    ]),
    T('cross-validation', 'Cross-validation'),
    T('kfold', 'K-Fold'),
    T('stratified-kfold', 'Stratified K-Fold'),
    T('loocv', 'Leave-One-Out (LOOCV)', { adv: true }),
    T('leave-p-out', 'Leave-P-Out', { adv: true }),
    T('repeated-kfold', 'Repeated K-Fold'),
    T('group-kfold', 'Group K-Fold'),
    T('time-series-split', 'TimeSeriesSplit'),
    T('nested-cv', 'Nested cross-validation', { adv: true }),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 6 — ALGORITHMS                                                */
/* ------------------------------------------------------------------ */

const s6 = [
  D('dec-task-family', 'Which kind of model do I need?', [
    B('Regression', G('s6-reg', 'A. Regression', [
      D('dec-reg-algo', 'Which regression model?', [
        B('Start here — simple, interpretable baseline', G('s6-reg-linear', 'Linear family', [
          A('simple-linear-regression', 'Simple Linear Regression'),
          A('multiple-linear-regression', 'Multiple Linear Regression'),
          A('polynomial-regression', 'Polynomial Regression'),
          A('ridge-regression', 'Ridge Regression'),
          A('lasso-regression', 'Lasso Regression'),
          A('elastic-net', 'Elastic Net Regression'),
          A('bayesian-ridge', 'Bayesian Ridge Regression', { adv: true }),
        ]), 'Always fit a linear baseline first — fast, explainable, and it tells you how much non-linear models add.'),
        B('Outliers / heavy tails / need quantiles', G('s6-reg-robust', 'Robust & quantile regression', [
          A('huber-regression', 'Huber Regression'),
          A('quantile-regression', 'Quantile Regression'),
          A('ransac-regression', 'RANSAC Regression', { adv: true }),
          A('theil-sen-regression', 'Theil-Sen Regression', { adv: true }),
        ]), 'Squared error is dominated by outliers; these losses are not.'),
        B('Non-linear tabular data (most real projects)', G('s6-reg-trees', 'Trees & ensembles', [
          R('decision-tree', 'Decision Tree Regressor'),
          R('random-forest', 'Random Forest Regressor'),
          R('extra-trees', 'Extra Trees Regressor'),
          R('gradient-boosting', 'Gradient Boosting Regressor'),
          R('adaboost', 'AdaBoost Regressor'),
          R('xgboost', 'XGBoost Regressor'),
          R('lightgbm', 'LightGBM Regressor'),
          R('catboost', 'CatBoost Regressor'),
        ]), 'Boosted trees are usually the strongest choice for tabular data.'),
        B('Small data, smooth non-linear relationships', G('s6-reg-kernel', 'Kernel & instance-based', [
          R('svm', 'Support Vector Regression (SVR)'),
          R('kernel-svm', 'Kernel SVR (RBF / polynomial kernel)'),
          R('knn', 'KNN Regression'),
          R('gaussian-process', 'Gaussian Process Regression'),
        ]), 'Work well on small/medium data; scale poorly to very large datasets.'),
        B('Combine several models', 's6-ens', 'Stacking / voting several regressors often gives a small, reliable gain.'),
      ]),
    ])),
    B('Classification', G('s6-clf', 'B. Classification', [
      D('dec-clf-algo', 'Which classification model?', [
        B('Start here — linear / probabilistic baseline', G('s6-clf-linear', 'Linear & discriminant classifiers', [
          A('logistic-regression', 'Logistic Regression'),
          A('linear-svm', 'Linear SVM'),
          A('lda', 'Linear Discriminant Analysis'),
          A('qda', 'Quadratic Discriminant Analysis', { adv: true }),
          A('perceptron', 'Perceptron'),
          A('passive-aggressive', 'Passive Aggressive Classifier', { adv: true }),
        ])),
        B('Text / count features, very fast baseline', G('s6-clf-nb', 'Naive Bayes family', [
          A('naive-bayes', 'Naive Bayes (overview)'),
          A('gaussian-nb', 'Gaussian Naive Bayes'),
          A('multinomial-nb', 'Multinomial Naive Bayes'),
          A('bernoulli-nb', 'Bernoulli Naive Bayes'),
          A('complement-nb', 'Complement Naive Bayes', { adv: true }),
          A('categorical-nb', 'Categorical Naive Bayes', { adv: true }),
        ])),
        B('Non-linear tabular data (most real projects)', G('s6-clf-trees', 'Trees & boosting', [
          A('decision-tree', 'Decision Tree'),
          A('random-forest', 'Random Forest'),
          A('extra-trees', 'Extra Trees'),
          A('gradient-boosting', 'Gradient Boosting'),
          A('hist-gradient-boosting', 'HistGradientBoosting'),
          A('adaboost', 'AdaBoost'),
          A('xgboost', 'XGBoost'),
          A('lightgbm', 'LightGBM'),
          A('catboost', 'CatBoost'),
        ])),
        B('Similarity / kernel methods, small–medium data', G('s6-clf-kernel', 'Distance & kernel methods', [
          A('knn', 'K-Nearest Neighbors'),
          A('svm', 'Support Vector Machine (SVM / SVR)'),
          A('kernel-svm', 'Kernel SVM (RBF, polynomial)'),
          A('gaussian-process', 'Gaussian Process (GPC / GPR)', { adv: true }),
        ])),
        B('Combine several models', 's6-ens'),
      ]),
    ])),
    B('Clustering', G('s6-clu', 'C. Clustering', [
      D('dec-clu-algo', 'Which clustering algorithm?', [
        B('I know roughly how many groups; compact clusters', G('s6-clu-centroid', 'Centroid-based', [
          A('kmeans', 'K-Means'),
          A('minibatch-kmeans', 'Mini-Batch K-Means'),
          A('kmedoids', 'K-Medoids', { adv: true }),
          A('fuzzy-cmeans', 'Fuzzy C-Means', { adv: true }),
        ])),
        B('Unknown number of clusters, odd shapes, noise', G('s6-clu-density', 'Density-based', [
          A('dbscan', 'DBSCAN'),
          A('hdbscan', 'HDBSCAN'),
          A('optics', 'OPTICS', { adv: true }),
          A('mean-shift', 'Mean Shift', { adv: true }),
        ])),
        B('I want a hierarchy / dendrogram', G('s6-clu-hier', 'Hierarchical', [
          A('hierarchical-clustering', 'Hierarchical clustering'),
          A('agglomerative-clustering', 'Agglomerative clustering'),
          A('birch', 'BIRCH', { adv: true }),
        ])),
        B('Soft membership or graph structure', G('s6-clu-model', 'Model & graph-based', [
          A('gmm', 'Gaussian Mixture Models'),
          R('fuzzy-cmeans', 'Fuzzy C-Means (soft memberships)'),
          A('spectral-clustering', 'Spectral clustering', { adv: true }),
          A('affinity-propagation', 'Affinity Propagation', { adv: true }),
        ])),
      ]),
    ])),
    B('Dimensionality reduction', G('s6-dr', 'D. Dimensionality reduction', [
      D('dec-dr-algo', 'Why are you reducing dimensions?', [
        B('Compress features before a model (linear)', G('s6-dr-linear', 'Linear projections', [
          A('pca', 'PCA'),
          A('incremental-pca', 'Incremental PCA', { adv: true }),
          A('sparse-pca', 'Sparse PCA', { adv: true }),
          A('truncated-svd', 'Truncated SVD'),
          A('random-projection', 'Random Projection', { adv: true }),
        ])),
        B('Find latent factors / independent signals', G('s6-dr-latent', 'Latent factor models', [
          A('factor-analysis', 'Factor Analysis', { adv: true }),
          A('ica', 'Independent Component Analysis (ICA)', { adv: true }),
        ])),
        B('Non-linear structure / 2-D visualisation', G('s6-dr-nonlinear', 'Non-linear methods', [
          A('kernel-pca', 'Kernel PCA', { adv: true }),
          A('tsne', 't-SNE'),
          A('umap', 'UMAP'),
        ])),
      ]),
    ])),
    B('Ensembles', G('s6-ens', 'E. Ensemble learning', [
      T('ensemble-learning', 'Ensemble learning — overview'),
      A('bagging', 'Bagging (BaggingClassifier / Regressor)'),
      A('boosting', 'Boosting'),
      A('stacking', 'Stacking (StackingClassifier)'),
      A('voting', 'Voting (VotingClassifier)'),
      A('blending', 'Blending', { adv: true }),
      R('random-forest', 'Random Forest'),
      R('adaboost', 'AdaBoost'),
      R('gradient-boosting', 'Gradient Boosting'),
      R('xgboost', 'XGBoost'),
      R('lightgbm', 'LightGBM'),
      R('catboost', 'CatBoost'),
    ])),
    B('Other problem types', G('s6-other', 'F. Other ML problem categories', [
      G('s6-anomaly', 'Anomaly detection', [
        T('anomaly-detection', 'Anomaly detection — overview'),
        A('isolation-forest', 'Isolation Forest'),
        A('one-class-svm', 'One-Class SVM'),
        A('local-outlier-factor', 'Local Outlier Factor'),
        A('elliptic-envelope', 'Elliptic Envelope', { adv: true }),
      ]),
      G('s6-recsys', 'Recommendation systems', [
        T('recommendation-systems', 'Recommendation systems — overview'),
        A('popularity-recommender', 'Popularity baseline'),
        A('content-based-filtering', 'Content-based filtering'),
        A('collaborative-filtering', 'Collaborative filtering (user/item KNN)'),
        A('matrix-factorization', 'Matrix factorization (SVD)'),
        A('als', 'Alternating Least Squares (ALS)', { adv: true }),
        A('hybrid-recommender', 'Hybrid recommenders', { adv: true }),
      ]),
      G('s6-assoc', 'Association rule mining', [
        T('association-rules', 'Association rules — support, confidence, lift'),
        A('apriori', 'Apriori'),
        A('fp-growth', 'FP-Growth'),
        A('eclat', 'ECLAT', { adv: true }),
      ]),
      G('s6-rank', 'Ranking & learning to rank', [
        T('learning-to-rank', 'Learning to rank — overview'),
        A('pointwise-ranking', 'Pointwise ranking'),
        A('pairwise-ranking', 'Pairwise ranking (RankNet, RankSVM)', { adv: true }),
        A('lambdamart', 'Listwise ranking (LambdaMART)', { adv: true }),
      ]),
      G('s6-ts', 'Time series forecasting', [
        T('time-series-forecasting', 'Time series forecasting — overview'),
        T('stationarity', 'Stationarity & differencing'),
        A('naive-forecast', 'Naive & seasonal-naive baselines'),
        A('exponential-smoothing', 'Exponential smoothing (Holt-Winters)'),
        A('arima', 'ARIMA'),
        A('sarima', 'SARIMA / SARIMAX'),
        A('prophet', 'Prophet'),
        A('ml-forecasting', 'ML forecasting (lags + gradient boosting)'),
      ]),
      G('s6-surv', 'Survival analysis', [
        T('survival-analysis', 'Survival analysis — overview', { adv: true }),
        A('kaplan-meier', 'Kaplan-Meier estimator', { adv: true }),
        A('cox-ph', 'Cox Proportional Hazards', { adv: true }),
        A('random-survival-forest', 'Random Survival Forest', { adv: true }),
      ]),
      G('s6-prob', 'Probability estimation', [
        T('probability-estimation', 'Probability estimation — overview'),
        A('kernel-density-estimation', 'Kernel Density Estimation', { adv: true }),
        R('model-calibration', 'Calibrated classifiers'),
        R('gmm', 'Gaussian Mixture density'),
      ]),
      G('s6-paradigms', 'Other learning paradigms', [
        T('semi-supervised-learning', 'Semi-supervised learning'),
        A('label-propagation', 'Label Propagation / Spreading', { adv: true }),
        A('self-training', 'Self-training classifier', { adv: true }),
        T('self-supervised-learning', 'Self-supervised learning', { adv: true }),
        T('active-learning', 'Active learning'),
        T('online-learning', 'Online learning (partial_fit)'),
        T('reinforcement-learning', 'Reinforcement learning'),
        A('multi-armed-bandits', 'Multi-armed bandits', { adv: true }),
        A('q-learning', 'Q-Learning', { adv: true }),
      ]),
    ])),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 7 — MATHEMATICS                                               */
/* ------------------------------------------------------------------ */

const s7 = [
  G('s7-linalg', 'Linear algebra', [
    X('scalars-vectors-matrices', 'Scalars, vectors, matrices & tensors'),
    X('dot-product', 'Dot product'),
    X('matrix-multiplication', 'Matrix multiplication'),
    X('transpose', 'Transpose'),
    X('matrix-inverse', 'Matrix inverse'),
    X('determinant', 'Determinant', { adv: true }),
    X('norms', 'Norms (L1, L2)'),
    X('orthogonality', 'Orthogonality', { adv: true }),
    X('eigen', 'Eigenvalues & eigenvectors'),
    X('svd-math', 'Singular Value Decomposition', { adv: true }),
  ]),
  G('s7-calculus', 'Calculus', [
    X('functions', 'Functions'),
    X('limits', 'Limits', { adv: true }),
    X('derivatives', 'Derivatives'),
    X('partial-derivatives', 'Partial derivatives'),
    X('chain-rule', 'Chain rule'),
    X('gradients', 'Gradients'),
    X('jacobian', 'Jacobian', { adv: true }),
    X('hessian', 'Hessian', { adv: true }),
    X('gradient-based-optimization', 'Gradient-based optimization'),
  ]),
  G('s7-stats', 'Descriptive statistics', [
    X('central-tendency', 'Mean, median & mode'),
    X('variance-std', 'Variance & standard deviation'),
    X('covariance', 'Covariance'),
    X('correlation', 'Correlation (Pearson & Spearman)'),
  ]),
  G('s7-prob', 'Probability', [
    X('conditional-probability', 'Conditional probability'),
    X('bayes-theorem', "Bayes' theorem"),
    X('probability-distributions', 'Probability distributions'),
    X('normal-distribution', 'Normal distribution'),
    X('bernoulli-distribution', 'Bernoulli distribution'),
    X('binomial-distribution', 'Binomial distribution'),
    X('poisson-distribution', 'Poisson distribution'),
    X('uniform-distribution', 'Uniform distribution'),
    X('mle', 'Maximum Likelihood Estimation', { adv: true }),
    X('map-estimation', 'Maximum A Posteriori (MAP)', { adv: true }),
    X('central-limit-theorem', 'Central Limit Theorem'),
  ]),
  G('s7-inference', 'Statistical inference', [
    X('hypothesis-testing', 'Hypothesis testing'),
    X('p-values', 'p-values'),
    X('confidence-intervals', 'Confidence intervals'),
  ]),
  G('s7-optim', 'Optimization & gradient descent', [
    X('cost-function', 'Cost functions'),
    X('loss-functions', 'Loss functions'),
    X('empirical-risk-minimization', 'Empirical Risk Minimization', { adv: true }),
    X('gradient-descent', 'Gradient descent'),
    D('dec-gd-variant', 'Batch, stochastic or mini-batch gradient descent?', [
      B('Small dataset fits in memory, want stable steps', 'batch-gradient-descent'),
      B('Huge or streaming data, one sample at a time', 'stochastic-gradient-descent'),
      B('Default for almost everything (and all deep learning)', 'mini-batch-gradient-descent'),
    ]),
    X('batch-gradient-descent', 'Batch gradient descent'),
    X('stochastic-gradient-descent', 'Stochastic gradient descent (SGD)'),
    X('mini-batch-gradient-descent', 'Mini-batch gradient descent'),
    X('learning-rate', 'Learning rate'),
    X('learning-rate-scheduling', 'Learning rate scheduling', { adv: true }),
    X('momentum', 'Momentum', { adv: true }),
    X('nesterov-momentum', 'Nesterov momentum', { adv: true }),
    X('adagrad', 'AdaGrad', { adv: true }),
    X('rmsprop', 'RMSProp', { adv: true }),
    X('adam', 'Adam', { adv: true }),
    X('adamw', 'AdamW', { adv: true }),
    X('convergence', 'Convergence'),
    X('local-minima', 'Local minima', { adv: true }),
    X('saddle-points', 'Saddle points', { adv: true }),
    X('vanishing-gradients', 'Vanishing gradients', { adv: true }),
    X('exploding-gradients', 'Exploding gradients', { adv: true }),
  ]),
  G('s7-regularization', 'Regularization & model complexity', [
    X('l1-regularization', 'L1 regularization'),
    X('l2-regularization', 'L2 regularization'),
    R('elastic-net', 'Elastic Net'),
    R('ridge-regression', 'Ridge regression'),
    R('lasso-regression', 'Lasso regression'),
    X('bias-variance-tradeoff', 'Bias-variance tradeoff'),
    X('underfitting', 'Underfitting'),
    X('overfitting', 'Overfitting'),
    X('model-complexity', 'Model complexity'),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 8 — TRAINING & OPTIMIZATION                                   */
/* ------------------------------------------------------------------ */

const s8 = [
  G('s8-training', 'Training workflow', [
    T('baseline-model', 'Baseline model'),
    T('model-initialization', 'Model initialization'),
    T('model-fitting', 'Model fitting (.fit)'),
    T('training-workflow', 'End-to-end training workflow'),
    T('train-vs-validation', 'Training vs validation performance'),
    T('learning-curves', 'Learning curves'),
    T('validation-curves', 'Validation curves'),
    T('bias-variance-diagnosis', 'Bias-variance diagnosis'),
  ]),
  D('dec-diagnosis', 'What do training and validation scores tell you?', [
    B('Both scores poor → underfitting', 'underfitting', 'Add features, use a more flexible model, reduce regularization.'),
    B('Train great, validation poor → overfitting', 'overfitting', 'More data, regularization, simpler model, early stopping.'),
    B('Both good and close', 's9', 'Move to evaluation on the untouched test set.'),
    B('Good overall, but the rare class is missed', 'dec-imbalance', 'Overall scores hide minority-class errors — handle the imbalance.'),
  ]),
  G('s8-hpo', 'Hyperparameter tuning', [
    T('hyperparameter-tuning', 'Hyperparameter tuning — overview'),
    D('dec-hpo-method', 'Which tuning method?', [
      B('2–3 hyperparameters, cheap model', 'grid-search'),
      B('Many hyperparameters, limited budget', 'random-search'),
      B('Expensive model, want smart search', 'bayesian-optimization'),
      B('Want a practical library for that', 'optuna'),
      B('Huge search space, stop bad trials early', 'successive-halving'),
    ]),
    T('grid-search', 'GridSearchCV'),
    T('random-search', 'RandomizedSearchCV'),
    T('bayesian-optimization', 'Bayesian optimization'),
    L('optuna', 'Optuna'),
    L('hyperopt', 'Hyperopt', { adv: true }),
    T('successive-halving', 'Successive Halving (HalvingGridSearchCV)', { adv: true }),
    T('hyperband', 'Hyperband', { adv: true }),
    T('population-based-training', 'Population-Based Training', { adv: true }),
  ]),
  G('s8-improve', 'Model improvement', [
    T('feature-improvement', 'Feature improvement'),
    T('data-quality-improvement', 'Data quality improvement'),
    R('hyperparameter-tuning', 'Hyperparameter optimization'),
    R('l2-regularization', 'Regularization'),
    R('ensemble-learning', 'Ensemble methods'),
    G('s8-imbalance', 'Class imbalance handling', [
      D('dec-imbalance', 'How should I handle class imbalance?', [
        B('First: change metric & threshold (always)', 'threshold-tuning', 'Accuracy hides a rare class; tune the decision threshold.'),
        B('Model supports class_weight', 'class-weighting'),
        B('Want to change the training data', 'sampling-techniques', 'Resample only inside training folds.'),
      ]),
      T('class-weighting', 'Class weighting'),
      T('sampling-techniques', 'Sampling (over/under-sampling, SMOTE)'),
      T('threshold-tuning', 'Decision threshold tuning'),
    ]),
    T('model-calibration', 'Model calibration'),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 9 — EVALUATION                                                */
/* ------------------------------------------------------------------ */

const s9 = [
  D('dec-eval-task', 'Which task are you evaluating?', [
    B('Regression', G('s9-reg', 'Regression metrics', [
      D('dec-reg-metric', 'Which regression metric?', [
        B('Error in original units, robust to outliers', 'mae'),
        B('Large errors are especially bad', 'rmse'),
        B('Explain variance vs a mean baseline', 'r2'),
        B('Stakeholders think in percentages (no zeros in target)', 'mape'),
        B('Target spans orders of magnitude; under-prediction costly', 'rmsle'),
      ]),
      M('mae', 'MAE — Mean Absolute Error'),
      M('mse', 'MSE — Mean Squared Error'),
      M('rmse', 'RMSE — Root Mean Squared Error'),
      M('r2', 'R² — Coefficient of determination'),
      M('adjusted-r2', 'Adjusted R²'),
      M('mape', 'MAPE'),
      M('smape', 'SMAPE', { adv: true }),
      M('median-absolute-error', 'Median Absolute Error'),
      M('explained-variance', 'Explained Variance', { adv: true }),
      M('msle', 'MSLE', { adv: true }),
      M('rmsle', 'RMSLE'),
    ])),
    B('Classification', G('s9-clf', 'Classification metrics', [
      D('dec-clf-metric', 'Which classification metric?', [
        B('Balanced classes, equal error costs', 'accuracy'),
        B('False positives are costly (spam filter)', 'precision'),
        B('False negatives are costly (cancer, fraud)', 'recall'),
        B('Need one number balancing P & R', 'f1-score'),
        B('Rank quality on balanced data', 'roc-auc'),
        B('Rank quality with a rare positive class', 'pr-auc'),
        B('Quality of predicted probabilities', 'log-loss'),
        B('Imbalanced, want a single robust score', 'mcc'),
      ]),
      M('confusion-matrix', 'Confusion matrix'),
      M('accuracy', 'Accuracy'),
      M('precision', 'Precision'),
      M('recall', 'Recall (Sensitivity)'),
      R('recall', 'Sensitivity'),
      M('specificity', 'Specificity'),
      M('f1-score', 'F1-score'),
      M('metric-averaging', 'Macro, micro & weighted averages'),
      M('roc-curve', 'ROC curve'),
      M('roc-auc', 'ROC-AUC'),
      M('pr-curve', 'Precision-Recall curve'),
      M('pr-auc', 'PR-AUC (Average Precision)'),
      M('log-loss', 'Log loss'),
      M('brier-score', 'Brier score', { adv: true }),
      M('mcc', 'Matthews Correlation Coefficient'),
      M('cohens-kappa', "Cohen's Kappa", { adv: true }),
      M('balanced-accuracy', 'Balanced accuracy'),
    ])),
    B('Clustering', G('s9-clu', 'Clustering metrics', [
      M('silhouette-score', 'Silhouette score'),
      M('davies-bouldin', 'Davies-Bouldin index'),
      M('calinski-harabasz', 'Calinski-Harabasz index', { adv: true }),
      M('inertia', 'Inertia (WCSS) & elbow method'),
      M('adjusted-rand-index', 'Adjusted Rand Index', { adv: true }),
      M('nmi', 'Normalized Mutual Information', { adv: true }),
    ])),
    B('Forecasting', 's9-reg', 'Use MAE / RMSE / (s)MAPE, but computed with time-based backtesting (rolling-origin), never random CV.'),
    B('Anomaly detection', 'pr-auc', 'If some anomalies are confirmed, use PR-AUC / precision@k on them; otherwise expert review of the top-ranked cases.'),
    B('Ranking / recommendation', M('ranking-metrics', 'Ranking metrics (NDCG, MAP, Precision@k)', { adv: true })),
  ]),
  G('s9-general', 'Evaluation practice', [
    T('cv-scores', 'Cross-validation scores'),
    T('generalization', 'Generalization'),
    T('error-analysis', 'Error analysis'),
    T('residual-analysis', 'Residual analysis'),
    R('threshold-tuning', 'Threshold selection'),
    R('model-calibration', 'Probability calibration'),
    T('model-comparison', 'Model comparison'),
    T('statistical-significance', 'Statistical significance of results', { adv: true }),
    T('business-metric-alignment', 'Business metric alignment'),
    T('fairness-evaluation', 'Fairness evaluation'),
    T('robustness-evaluation', 'Robustness evaluation', { adv: true }),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 10 — INTERPRETATION                                           */
/* ------------------------------------------------------------------ */

const s10 = [
  D('dec-explain', 'What do you need to explain?', [
    B('Which features matter overall (global)', G('s10-global', 'Global explanations', [
      T('feature-importance', 'Feature importance'),
      T('coefficients-interpretation', 'Interpreting coefficients'),
      T('permutation-importance', 'Permutation importance'),
      T('partial-dependence', 'Partial Dependence Plots (PDP)'),
      T('ale-plots', 'Accumulated Local Effects (ALE)', { adv: true }),
    ])),
    B('Why this one prediction (local)', G('s10-local', 'Local explanations', [
      T('shap', 'SHAP'),
      T('lime', 'LIME'),
      T('ice-plots', 'Individual Conditional Expectation (ICE)', { adv: true }),
    ])),
  ]),
  G('s10-principles', 'Principles & responsibility', [
    T('global-vs-local', 'Global vs local explanations'),
    T('model-transparency', 'Model transparency'),
    T('explainability-limitations', 'Limitations of explainability'),
    T('fairness-bias-analysis', 'Fairness & bias analysis'),
  ]),
];

/* ------------------------------------------------------------------ */
/* STAGE 11 — DEPLOYMENT                                               */
/* ------------------------------------------------------------------ */

const s11 = [
  G('s11-serialization', 'Saving the model', [
    T('model-serialization', 'Model serialization'),
    L('pickle', 'Pickle'),
    L('joblib', 'Joblib'),
    L('onnx', 'ONNX', { adv: true }),
  ]),
  D('dec-inference-mode', 'How will predictions be consumed?', [
    B('Scores needed nightly / hourly for many rows', T('batch-inference', 'Batch inference')),
    B('A user or app waits for each answer', T('realtime-inference', 'Real-time inference')),
    B('Continuous event stream (clicks, transactions)', T('streaming-inference', 'Streaming inference', { adv: true })),
  ]),
  G('s11-api', 'Serving through an API', [
    T('rest-api', 'REST APIs'),
    L('fastapi', 'FastAPI'),
    L('flask', 'Flask'),
    T('model-serving', 'Model serving'),
    T('input-validation', 'Input validation'),
    T('authentication', 'Authentication'),
    T('api-testing', 'API testing'),
  ]),
  G('s11-infra', 'Infrastructure & release', [
    L('docker', 'Docker'),
    T('cloud-deployment', 'Cloud deployment'),
    L('aws', 'AWS (SageMaker, Lambda, ECS)'),
    L('azure', 'Azure ML'),
    L('gcp', 'Google Cloud (Vertex AI, Cloud Run)'),
    T('cicd', 'CI/CD for ML'),
    T('model-versioning', 'Model versioning'),
    T('artifact-management', 'Artifact management'),
    T('production-infrastructure', 'Production infrastructure', { adv: true }),
  ]),
  O('deployed-model', 'Model deployed ✔'),
];

/* ------------------------------------------------------------------ */
/* STAGE 12 — MLOPS & MONITORING                                       */
/* ------------------------------------------------------------------ */

const s12 = [
  G('s12-tracking', 'Tracking & reproducibility', [
    T('experiment-tracking', 'Experiment tracking'),
    L('mlflow', 'MLflow'),
    L('wandb', 'Weights & Biases'),
    L('dvc', 'DVC'),
    T('data-versioning', 'Data versioning'),
    T('model-registry', 'Model registry'),
    T('reproducibility', 'Reproducibility'),
  ]),
  G('s12-orchestration', 'Pipeline orchestration', [
    T('pipeline-orchestration', 'Pipeline orchestration'),
    L('airflow', 'Apache Airflow'),
    L('kubeflow', 'Kubeflow', { adv: true }),
    L('prefect', 'Prefect'),
  ]),
  G('s12-monitoring', 'Monitoring', [
    T('model-monitoring', 'Model monitoring'),
    T('data-drift', 'Data drift'),
    T('concept-drift', 'Concept drift'),
    T('prediction-drift', 'Prediction drift'),
    T('performance-degradation', 'Performance degradation'),
    T('ml-logging', 'Logging'),
    T('alerts', 'Alerts'),
  ]),
  G('s12-release', 'Safe releases', [
    T('ab-testing', 'A/B testing'),
    T('shadow-deployment', 'Shadow deployment'),
    T('canary-deployment', 'Canary deployment'),
    T('blue-green-deployment', 'Blue-green deployment'),
    T('rollback-strategies', 'Rollback strategies'),
  ]),
  G('s12-governance', 'Governance', [
    T('model-governance', 'Model governance'),
    T('retraining', 'Retraining strategies'),
  ]),
  D('dec-feedback-loop', 'Monitoring raised an alert — where do I go back to?', [
    B('Input data distribution shifted (data drift)', 's2', 'Re-inspect new data, re-run EDA, then retrain.'),
    B('Pipeline broke: new categories, nulls, schema change', 's3', 'Fix preprocessing and add input validation.'),
    B('Relationship between X and y changed (concept drift)', 's4', 'Revisit features, then retrain on recent data.'),
    B('Slow, gradual decay with same features', 'retraining', 'Scheduled or triggered retraining.'),
    B('Business goal or KPI changed', 's1', 'Re-define the problem and success metric.'),
    B('All healthy', T('continuous-monitoring', 'Continuous monitoring ✔')),
  ]),
];

const STAGE_CHILDREN = { s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12 };

/** Full tree: start node -> stages (spine). */
export const TREE = STAGES.map((s) => ({ ...s, kind: 'stage', children: STAGE_CHILDREN[s.id] }));

export const START_NODE = { id: 'start', title: 'New ML project received', kind: 'start' };

/** Extra edges drawn on the spine (feedback loop). */
export const SPINE_FEEDBACK = [
  { from: 's12', to: 's2', label: 'feedback loop' },
];
