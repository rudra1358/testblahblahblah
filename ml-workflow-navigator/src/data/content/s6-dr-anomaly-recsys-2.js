// Stage 6 — F. Other problem categories: anomaly detection + association rule mining
export default {
  's6-other': {
    summary: 'Problem types beyond plain regression/classification/clustering: anomalies, recommendations, association rules, ranking and more.',
    simple: 'Many real business problems do not fit "predict a number" or "predict a class". Pick the group by the question you are answering: "Which records are unusual?" → anomaly detection; "What should this user see next?" → recommendation systems; "Which products are bought together?" → association rule mining; "In what order should we show these results?" → learning to rank. Time series, survival and probability estimation live here too.',
    why: 'Each of these problems has its own data shape (transactions, user–item interactions, query–document groups) and its own evaluation (precision@k, lift, NDCG), so forcing them into a standard classifier usually gives misleading results.',
    how: [
      'Write the business question as one sentence and identify its output: a flag, a list of items, a rule, or an ordering.',
      'Check the data shape: rows of features (anomaly), user–item matrix (recsys), baskets (association), queries with candidate items (ranking).',
      'Pick the matching group and start with its simplest baseline.',
      'Use the evaluation metric of that problem type, not plain accuracy.',
    ],
    example: 'An online grocery in Bengaluru has four asks: flag fraudulent orders (anomaly detection), suggest "you may also like" items (recommendation), design combo offers (association rules), and order search results for "atta" (learning to rank).',
    related: ['anomaly-detection', 'recommendation-systems', 'association-rules', 'learning-to-rank', 'time-series-forecasting', 'survival-analysis'],
    next: ['s6-anomaly', 's6-recsys', 's6-rank'],
  },

  's6-anomaly': {
    summary: 'Algorithms that score how unusual each record is — fraud, defects, intrusions, sensor faults.',
    simple: 'All four methods give each row an "outlier score". Isolation Forest is the default for tabular data of any size. Local Outlier Factor finds points that are unusual relative to their local neighbourhood (good when density varies). One-Class SVM learns a flexible boundary around normal data on small/medium, scaled data. Elliptic Envelope assumes normal data is roughly one Gaussian blob and is fast and simple when that holds.',
    related: ['anomaly-detection', 'isolation-forest', 'local-outlier-factor', 'one-class-svm', 'elliptic-envelope'],
    next: ['anomaly-detection'],
  },

  'anomaly-detection': {
    summary: 'Finding rare records that differ markedly from the majority — usually with few or no labels.',
    simple: 'Anomaly detection asks "which of these records look unlike the rest?". Because fraud, machine failures or intrusions are rare and constantly changing, you usually do not have enough labelled examples to train a normal classifier. Instead, the model learns what "normal" looks like and gives every new record a score for how far it is from normal. You then pick a threshold that sends a manageable number of cases for review.',
    why: 'Rare bad events are expensive (a single fraudulent loan can cost ₹10 lakh), labels arrive late or never, and new attack patterns appear that no past label describes. Unsupervised scoring catches the unknown unknowns.',
    how: [
      'Define "anomaly" with the business: fraud? data-entry error? defect? This decides features and the cost of misses vs false alarms.',
      'Engineer behaviour features (amount vs customer\'s usual amount, transactions per hour, distance from home). Good features matter more than the algorithm.',
      'Decide the setting: outlier detection (training data is contaminated with some anomalies) vs novelty detection (training data is clean, score new data).',
      'Scale features if the method uses distances or kernels (LOF, One-Class SVM, Elliptic Envelope).',
      'Fit one or more detectors and compute continuous anomaly scores (`score_samples` / `decision_function`) rather than only hard labels.',
      'Choose a threshold from review capacity (e.g. top 0.5 % per day) or the expected contamination rate.',
      'Evaluate: if you have even a few labelled anomalies, compute precision@k, recall@k, PR-AUC and ROC-AUC on them; otherwise have analysts review a sample of the top-k and track the hit rate.',
      'Monitor and feed investigated cases back — once enough labels exist, a supervised classifier often outperforms unsupervised scores.',
    ],
    whenToUse: ['Labels are scarce, delayed or missing', 'Anomalies are rare (< 1–5 %) and varied', 'Need to catch new, previously unseen patterns', 'Data-quality checks and monitoring'],
    whenToAvoid: ['You have plenty of labelled positives — a supervised imbalanced classifier is usually better', 'The "anomaly" is just a rare but well-defined class', 'You cannot act on the alerts (no review process)'],
    pros: ['Needs no or few labels', 'Can detect novel patterns', 'Scores enable ranking cases by priority'],
    cons: ['Evaluation is hard without labels', '"Unusual" is not always "bad" — many false alarms', 'Threshold choice is a business decision', 'Sensitive to feature engineering and scaling'],
    math: {
      formulas: [
        { label: 'Precision@k (with some labels)', tex: String.raw`\text{P@}k=\frac{\#\{\text{true anomalies among the }k\text{ highest scores}\}}{k}` },
        { label: 'Thresholding a score', tex: String.raw`\hat y_i = \mathbb 1\big[s(x_i) > \tau\big],\ \ \tau = \text{quantile}_{1-c}\big(s(X_{train})\big)` },
      ],
      symbols: [['s(x)', 'anomaly score (higher = more anomalous)'], [String.raw`\tau`, 'decision threshold'], ['c', 'contamination: expected fraction of anomalies']],
    },
    example: 'A payments company processes 5 lakh UPI transactions a day and its fraud team can review 500. An Isolation Forest on 15 behaviour features ranks transactions; the top 500 (0.1 %) go to review. Using last month\'s 300 confirmed frauds, precision@500 is 0.42 versus 0.06 for "largest amounts first", so the model is adopted.',
    code: String.raw`import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

rng = np.random.RandomState(42)
normal = rng.normal(0, 1, size=(2000, 4))
anoms = rng.uniform(-6, 6, size=(40, 4))                      # 2% anomalies
X = StandardScaler().fit_transform(np.vstack([normal, anoms]))
y = np.r_[np.zeros(2000), np.ones(40)]                          # labels used ONLY for evaluation

def precision_at_k(y_true, scores, k):
    return y_true[np.argsort(scores)[::-1][:k]].mean()

detectors = {
    "IsolationForest": IsolationForest(contamination=0.02, random_state=42).fit(X),
    "OneClassSVM": OneClassSVM(nu=0.02, gamma="scale").fit(X),
    "EllipticEnvelope": EllipticEnvelope(contamination=0.02, random_state=42).fit(X),
}
for name, det in detectors.items():
    s = -det.score_samples(X)                                   # higher = more anomalous
    print(f"{name:17s} P@40={precision_at_k(y, s, 40):.2f}  PR-AUC={average_precision_score(y, s):.2f}  ROC-AUC={roc_auc_score(y, s):.2f}")
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02).fit(X)
s = -lof.negative_outlier_factor_
print(f"{'LOF':17s} P@40={precision_at_k(y, s, 40):.2f}  PR-AUC={average_precision_score(y, s):.2f}  ROC-AUC={roc_auc_score(y, s):.2f}")`,
    output: 'Prints precision@40, PR-AUC and ROC-AUC for four detectors on data with 2 % injected anomalies. Isolation Forest, Elliptic Envelope and LOF reach P@40 ≈ 0.9; One-Class SVM has a high ROC-AUC but a much lower P@40, because with the RBF kernel all far-away points get near-identical scores (ties) — a reminder to check top-k metrics, not just ROC-AUC.',
    pitfalls: [
      'Reporting accuracy — predicting "normal" for everything is 99 % accurate.',
      'Using hard `predict` labels from a guessed contamination instead of ranking by score.',
      'Not scaling features for distance/kernel-based detectors.',
      'Treating every statistical outlier as fraud without domain review.',
      'Never revisiting thresholds as volumes and behaviour drift.',
    ],
    related: ['isolation-forest', 'local-outlier-factor', 'one-class-svm', 'elliptic-envelope', 'dec-outliers', 'pr-auc', 'sampling-techniques'],
    next: ['isolation-forest', 'pr-auc'],
    nextText: 'Start with Isolation Forest as a baseline, then evaluate rankings with precision@k / PR-AUC on whatever labels you have.',
    advanced: 'With a handful of labels, semi-supervised setups work well: train detectors on (mostly) normal data, use labels only to choose features, thresholds and models. Combining scores from several detectors after rank-normalisation is a robust ensemble. For time series, compute anomalies on residuals of a forecast model.',
  },

  'isolation-forest': {
    summary: 'Ensemble of random trees that isolates points with random splits; anomalies get isolated in fewer splits.',
    simple: 'Imagine playing "20 questions" with random yes/no questions like "is amount > ₹7,340?". A weird transaction gets singled out after just a few questions, while a normal one hiding among thousands of similar ones takes many. Isolation Forest builds many random trees and scores each point by how quickly, on average, it gets isolated — the shorter the path, the more anomalous.',
    why: 'Distance- and density-based detectors get slow and unreliable in high dimensions and large data. Isolation Forest never computes distances, scales linearly, needs no scaling, and works well out of the box on tabular data.',
    how: [
      'Draw a random subsample of ψ rows (default 256) for each tree.',
      'Grow an isolation tree: pick a random feature and a random split value between its min and max; recurse until each point is alone or a depth limit (≈ log₂ψ) is reached.',
      'Repeat for n_estimators trees (default 100).',
      'For a point x, record the path length h(x) (number of splits to isolate it) in each tree, adding an adjustment c(size) for unfinished leaves.',
      'Average the path length E[h(x)] over trees and convert it to a score s = 2^(−E[h(x)]/c(ψ)): close to 1 → anomaly, around 0.5 or less → normal.',
      'Choose a threshold via `contamination` or, better, by taking the top-k scores your team can review.',
    ],
    whenToUse: ['Default first detector for tabular data', 'Large datasets (millions of rows) and many features', 'Mixed-scale numeric features without wanting to scale', 'Global outliers (extreme values or rare combinations)'],
    whenToAvoid: ['Local anomalies inside dense regions next to sparse regions (LOF may be better)', 'Anomalies defined by subtle correlations across many features', 'Purely categorical data (needs encoding; random splits on one-hot columns are weak)'],
    pros: ['Linear time, low memory, parallel', 'No scaling or distance metric needed', 'Few hyperparameters; robust defaults', 'Handles high dimensions reasonably'],
    cons: ['Axis-parallel splits can miss anomalies only visible along diagonal directions', 'Scores are relative; contamination guess affects labels', 'Less precise for local/contextual anomalies', 'Random — results vary slightly with seed'],
    math: {
      formulas: [
        { label: 'Anomaly score', tex: String.raw`s(x,\psi)=2^{-\frac{\mathbb E[h(x)]}{c(\psi)}}` },
        { label: 'Average path length of an unsuccessful BST search', tex: String.raw`c(\psi)=2H(\psi-1)-\frac{2(\psi-1)}{\psi},\quad H(i)\approx\ln i+0.5772` },
      ],
      symbols: [['h(x)', 'path length (number of edges) from root to the leaf isolating x'], [String.raw`\mathbb E[h(x)]`, 'average path length over all trees'], [String.raw`c(\psi)`, 'normaliser: expected path length for ψ points'], [String.raw`\psi`, 'subsample size per tree (max_samples)']],
      notes: 's → 1 when E[h] → 0 (very easy to isolate = anomaly); s ≈ 0.5 when E[h] ≈ c(ψ) (typical point). sklearn\'s `score_samples` returns −s, so lower means more abnormal.',
    },
    example: 'An insurer screens 2 lakh motor claims a year using features like claim amount relative to vehicle value, days since policy start, number of prior claims and garage claim frequency. Isolation Forest flags the top 1 % for investigation; on 600 historically confirmed frauds it achieves precision@2000 of 0.21 versus a 0.3 % base rate (≈ 70× lift).',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

rng = np.random.RandomState(42)
n = 5000
df = pd.DataFrame({
    "amount": rng.lognormal(7, 0.6, n),               # typical ~ Rs 1,100
    "txn_per_hour": rng.poisson(2, n),
    "km_from_home": rng.exponential(5, n),
})
fraud_idx = rng.choice(n, 50, replace=False)           # 1% fraud with odd combinations
df.loc[fraud_idx, "amount"] *= rng.uniform(5, 20, 50)
df.loc[fraud_idx, "txn_per_hour"] += rng.poisson(10, 50)
df.loc[fraud_idx, "km_from_home"] += rng.uniform(200, 1500, 50)
y = np.zeros(n); y[fraud_idx] = 1                      # only for evaluation

iso = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=42)
iso.fit(df)                                            # no scaling needed
score = -iso.score_samples(df)                         # = s(x): higher means more anomalous

k = 100
top_k = np.argsort(score)[::-1][:k]
print(f"Precision@{k}: {y[top_k].mean():.2f}   Recall@{k}: {y[top_k].sum() / y.sum():.2f}")
print("PR-AUC:", round(average_precision_score(y, score), 3), " (base rate 0.01)")
print("Score range normal vs fraud:", score[y == 0].mean().round(3), score[y == 1].mean().round(3))`,
    output: 'Prints precision@100 ≈ 0.50 (all 50 frauds are in the top 100, so recall@100 = 1.0), a PR-AUC near 1 against a 0.01 base rate, and average scores ≈ 0.43 for normal vs ≈ 0.83 for fraud rows.',
    pitfalls: [
      'Trusting `contamination` labels blindly — rank by score and set k from review capacity.',
      'Feeding raw IDs or timestamps as features (they make random rows easy to isolate).',
      'Expecting it to find anomalies only visible as broken correlations (try Elliptic Envelope / PCA reconstruction error).',
      'Evaluating with accuracy on an imbalanced label set.',
    ],
    related: ['anomaly-detection', 'local-outlier-factor', 'random-forest', 'extra-trees', 'decision-tree', 'pr-auc'],
    next: ['pr-auc', 'threshold-tuning'],
    nextText: 'Evaluate the ranking with precision@k / PR-AUC on known cases and set the alert threshold from review capacity.',
    mathConcepts: ['uniform-distribution', 'central-tendency', 'probability-distributions'],
    algo: {
      tasks: ['anomaly-detection'],
      family: 'ensemble',
      principle: 'Anomalies are few and different, so random axis-parallel splits isolate them in shorter paths; score = 2^(−E[h(x)]/c(ψ)).',
      dataTypes: 'Numerical; categorical after ordinal/one-hot encoding',
      dataRequirements: 'Hundreds to millions of rows; anomalies ideally < 10 %',
      scaling: 'not-needed',
      scalingNote: 'Splits are chosen uniformly between each feature\'s min and max, so the score is invariant to monotonic rescaling of a feature.',
      assumptions: ['Anomalies are rare and differ in feature values', 'Features are informative of abnormality'],
      hyperparams: [
        ['n_estimators', 'Number of trees. Too low → noisy scores; 100–300 is usually enough.'],
        ['max_samples', 'Subsample per tree (ψ, default 256). Too small → under-informed trees; too large → anomalies get masked by "swamping" of normal points, slower.'],
        ['contamination', 'Expected anomaly fraction; only sets the threshold for predict(), not the scores.'],
        ['max_features', 'Features per tree; < 1.0 adds randomness and can help with many irrelevant features.'],
      ],
      complexity: 'Training O(t·ψ·log ψ); scoring O(n·t·log ψ)',
      overfitting: 'Low; main risk is misleading features (IDs, leakage) or too-large max_samples masking clusters of anomalies.',
      evaluation: 'Precision@k / recall@k and PR-AUC on labelled anomalies; analyst hit-rate on reviewed top-k when unlabeled.',
      trainSpeed: 5, predictSpeed: 5, interpretability: 3,
      library: 'sklearn.ensemble.IsolationForest',
    },
  },

  'one-class-svm': {
    summary: 'Learns a smooth boundary that encloses most of the normal training data; points outside are flagged as novelties.',
    simple: 'One-Class SVM draws a flexible "fence" around your normal data using a kernel (usually RBF). Anything outside the fence is called abnormal. You tell it roughly what fraction of training points may lie outside with the parameter ν (nu). It works best when trained on clean, normal-only data and then used to check new records.',
    why: 'In novelty detection — e.g. you have plenty of examples of a machine running normally but none of failures — you need a model of "normal" only. One-Class SVM gives a flexible, non-linear boundary for that.',
    how: [
      'Collect (mostly) normal training data and scale it (StandardScaler).',
      'Map data implicitly into a high-dimensional space via the RBF kernel.',
      'Find the hyperplane that separates the data from the origin with maximum margin, allowing at most a fraction ν of points to be on the wrong side.',
      'The decision function f(x) is a weighted sum of kernel similarities to support vectors minus an offset ρ; f(x) < 0 → outside → anomaly.',
      'Tune ν and γ using a small validation set with known anomalies, or by checking the false-alarm rate on held-out normal data.',
    ],
    whenToUse: ['Novelty detection with clean normal training data', 'Small to medium datasets (≤ ~50k rows)', 'Non-linear normal regions in a few to moderate dimensions'],
    whenToAvoid: ['Large datasets (kernel SVM scales poorly — use SGDOneClassSVM with kernel approximation or Isolation Forest)', 'Training data heavily contaminated with anomalies', 'Unscaled or high-dimensional sparse data'],
    pros: ['Flexible non-linear boundary', 'Clear parameter ν bounding the training outlier fraction', 'Good for novelty detection'],
    cons: ['O(n²)–O(n³) training', 'Very sensitive to γ, ν and scaling', 'Scores are not probabilities and are hard to interpret'],
    math: {
      formulas: [
        { label: 'Primal objective', tex: String.raw`\min_{w,\xi,\rho}\ \tfrac12\lVert w\rVert^2+\frac{1}{\nu n}\sum_{i=1}^{n}\xi_i-\rho\quad\text{s.t. } w\cdot\phi(x_i)\ge\rho-\xi_i,\ \xi_i\ge 0` },
        { label: 'Decision function', tex: String.raw`f(x)=\sum_{i}\alpha_i\,k(x_i,x)-\rho` },
      ],
      symbols: [[String.raw`\nu`, 'upper bound on the fraction of training outliers and lower bound on the fraction of support vectors'], [String.raw`\phi`, 'implicit kernel feature map'], [String.raw`\xi_i`, 'slack for points outside the boundary'], [String.raw`\rho`, 'offset of the boundary']],
    },
    example: 'A cement plant has 6 months of normal kiln sensor readings (temperature, pressure, fan speed; 30,000 rows) and almost no failure records. A One-Class SVM with ν = 0.01 trained on the normal period alerts engineers when new readings leave the learned normal region, catching a refractory-lining issue 2 days early.',
    code: String.raw`import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score

rng = np.random.RandomState(42)
# normal operation: temperature (C) and pressure (bar) follow a curved relationship
temp = rng.uniform(1300, 1450, 3000)
pressure = 2 + 0.00002 * (temp - 1300) ** 2 + rng.normal(0, 0.05, 3000)
X_train = np.c_[temp, pressure]                             # clean, normal-only data

# new data: 300 normal + 15 faulty readings off the curve
t_new = rng.uniform(1300, 1450, 300)
X_new_normal = np.c_[t_new, 2 + 0.00002 * (t_new - 1300) ** 2 + rng.normal(0, 0.05, 300)]
X_new_fault = np.c_[rng.uniform(1300, 1450, 15), rng.uniform(2.6, 3.0, 15)]
X_new = np.vstack([X_new_normal, X_new_fault])
y_new = np.r_[np.zeros(300), np.ones(15)]

for nu in [0.01, 0.1]:
    oc = make_pipeline(StandardScaler(), OneClassSVM(kernel="rbf", nu=nu, gamma="scale")).fit(X_train)
    pred = (oc.predict(X_new) == -1).astype(int)            # -1 means outside the boundary
    print(f"nu={nu}: precision={precision_score(y_new, pred):.2f} recall={recall_score(y_new, pred):.2f} "
          f"false-alarm rate on normal={pred[:300].mean():.3f}")`,
    output: 'With ν = 0.01 the detector catches the faulty readings with few false alarms; with ν = 0.1 recall stays high but about 10 % of normal readings are flagged, lowering precision.',
    pitfalls: ['Forgetting to scale — the RBF kernel then only sees the largest-unit feature.', 'Setting ν far above the real anomaly rate (floods of false alarms).', 'Training on contaminated data and expecting a clean boundary.', 'Running on 1M rows and waiting forever.'],
    related: ['anomaly-detection', 'kernel-svm', 'svm', 'isolation-forest', 'elliptic-envelope'],
    next: ['threshold-tuning', 'precision'],
    nextText: 'Tune ν and γ against the false-alarm rate on held-out normal data and recall on any known faults.',
    mathConcepts: ['dot-product', 'norms', 'gradients', 'loss-functions'],
    algo: {
      tasks: ['anomaly-detection'],
      family: 'kernel',
      principle: 'Separate the (kernel-mapped) normal data from the origin with maximum margin; points on the origin side are anomalies.',
      dataTypes: 'Numerical (scaled); categorical only after encoding',
      dataRequirements: 'Small–medium data, ideally clean normal-only training set',
      scaling: 'required',
      scalingNote: 'The RBF kernel depends on Euclidean distances; unscaled features distort the boundary.',
      assumptions: ['Training data represents normal behaviour', 'Normal region is reasonably compact in kernel space'],
      hyperparams: [
        ['nu', 'Upper bound on the fraction of training points left outside (0–1]. Too low → boundary too loose, subtle anomalies missed (low recall); too high → boundary too tight, many false alarms.'],
        ['gamma', 'RBF width. Too high → boundary hugs each point (overfit, many false alarms on new data); too low → overly smooth blob (misses anomalies).'],
        ['kernel', '"rbf" (default), "poly", "linear", "sigmoid".'],
      ],
      complexity: 'Training O(n²)–O(n³); prediction O(n_SV·p) per row',
      overfitting: 'High γ or tiny ν overfits the training cloud; validate false-alarm rate on held-out normal data.',
      evaluation: 'False-alarm rate on held-out normal data; recall/precision@k on labelled anomalies; PR-AUC of the decision function.',
      trainSpeed: 2, predictSpeed: 3, interpretability: 1,
      library: 'sklearn.svm.OneClassSVM (large data: sklearn.linear_model.SGDOneClassSVM)',
    },
  },

  'local-outlier-factor': {
    summary: 'Flags points whose local density is much lower than that of their neighbours, using k-nearest-neighbour reachability distances.',
    simple: 'LOF compares how crowded each point\'s neighbourhood is with how crowded its neighbours\' neighbourhoods are. A point sitting in a sparse spot next to a dense cluster gets a high score, even if globally it is not extreme. This makes LOF good at finding "local" anomalies when different regions of the data have different densities.',
    why: 'Global methods miss a ₹5,000 order from a customer segment that always spends ₹200, because ₹5,000 is normal overall. LOF judges each point relative to its own neighbourhood.',
    how: [
      'Scale the features and pick k (n_neighbors, e.g. 20).',
      'For each point find its k nearest neighbours and its k-distance (distance to the k-th neighbour).',
      'Reachability distance from A to neighbour B = max(k-distance(B), d(A, B)) — this smooths out tiny distances inside dense clusters.',
      'Local reachability density (lrd) of A = 1 / mean reachability distance from A to its neighbours.',
      'LOF(A) = average lrd of A\'s neighbours ÷ lrd(A). ≈ 1 → similar density to neighbours (normal); ≫ 1 → much sparser than neighbours (outlier).',
      'Use `fit_predict` / `negative_outlier_factor_` for outlier detection on the training set, or `novelty=True` to score new data.',
    ],
    whenToUse: ['Clusters of different densities', 'Local / contextual anomalies', 'Small–medium datasets in low–moderate dimensions'],
    whenToAvoid: ['Very large datasets (k-NN search cost)', 'High-dimensional data where distances concentrate', 'You need to score streaming data quickly'],
    pros: ['Detects local anomalies that global methods miss', 'Score is interpretable relative to 1', 'No assumption about the data distribution'],
    cons: ['Sensitive to k and to scaling', 'O(n²) without index structures', 'Default mode cannot score new points (need novelty=True)', 'Score thresholds vary between datasets'],
    math: {
      formulas: [
        { label: 'Reachability distance', tex: String.raw`\operatorname{reach}_k(A,B)=\max\{k\text{-dist}(B),\ d(A,B)\}` },
        { label: 'Local reachability density', tex: String.raw`\operatorname{lrd}_k(A)=\left(\frac{1}{|N_k(A)|}\sum_{B\in N_k(A)}\operatorname{reach}_k(A,B)\right)^{-1}` },
        { label: 'Local outlier factor', tex: String.raw`\operatorname{LOF}_k(A)=\frac{1}{|N_k(A)|}\sum_{B\in N_k(A)}\frac{\operatorname{lrd}_k(B)}{\operatorname{lrd}_k(A)}` },
      ],
      symbols: [['N_k(A)', 'the k nearest neighbours of A'], [String.raw`k\text{-dist}(B)`, 'distance from B to its k-th nearest neighbour'], ['d(A,B)', 'distance between A and B']],
      notes: 'sklearn stores −LOF in `negative_outlier_factor_`, so more negative = more anomalous.',
    },
    example: 'A quick-commerce company monitors dark-store delivery times. Store A in a dense city area normally delivers in 10–12 minutes; store B in a suburb in 25–30. A 22-minute delivery from store A is anomalous locally but would look normal globally. LOF on (store-level features, delivery time) catches it.',
    code: String.raw`import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

rng = np.random.RandomState(42)
dense = rng.normal([0, 11], [0.3, 0.6], size=(400, 2))       # city stores: ~11 min
sparse = rng.normal([5, 27], [1.5, 2.5], size=(100, 2))      # suburban stores: ~27 min
local_anoms = np.array([[0.2, 16.0], [-0.3, 15.5], [0.1, 17.0]])  # slow for a city store
X = StandardScaler().fit_transform(np.vstack([dense, sparse, local_anoms]))
anom_idx = np.arange(500, 503)

lof = LocalOutlierFactor(n_neighbors=20)
lof.fit_predict(X)
lof_score = -lof.negative_outlier_factor_
iso_score = -IsolationForest(random_state=42).fit(X).score_samples(X)

for name, s in [("LOF", lof_score), ("IsolationForest", iso_score)]:
    rank = (-s).argsort().argsort()                          # 0 = most anomalous
    print(f"{name:16s} ranks of the 3 local anomalies: {rank[anom_idx].tolist()}")
print("LOF values of local anomalies:", lof_score[anom_idx].round(2), " typical:", np.median(lof_score).round(2))`,
    output: 'LOF ranks the three slow city-store deliveries as its top 3 (LOF ≈ 5–8 vs a typical ≈ 1.0). Isolation Forest also catches them on this easy 2-D example but ranks one of them below some suburban points; the gap widens when density differences are larger or subtler.',
    pitfalls: ['Calling `predict` on new data without `novelty=True`.', 'Using novelty=True and then scoring the training data (leaks).', 'k smaller than the size of small anomaly groups — they then look normal to each other.', 'Skipping scaling.'],
    related: ['anomaly-detection', 'knn', 'dbscan', 'isolation-forest', 'optics'],
    next: ['pr-auc', 'threshold-tuning'],
    nextText: 'Rank by LOF score, review the top cases and evaluate with precision@k where labels exist.',
    mathConcepts: ['norms', 'central-tendency'],
    algo: {
      tasks: ['anomaly-detection'],
      family: 'instance',
      principle: 'Compare each point\'s local reachability density with that of its k nearest neighbours.',
      dataTypes: 'Numerical (any metric usable with nearest neighbours)',
      dataRequirements: 'Up to ~100k rows in low–moderate dimensions',
      scaling: 'required',
      scalingNote: 'Neighbours and densities come from distances, which large-scale features dominate.',
      assumptions: ['Normal points have neighbourhoods of similar density to their neighbours', 'Distance is meaningful in the feature space'],
      hyperparams: [
        ['n_neighbors', 'k. Too small → noisy, small anomaly groups mask each other; too large → local structure washed out, slower. 20 is a good default; k should exceed the size of anomaly clusters.'],
        ['contamination', 'Only sets the label threshold.'],
        ['novelty', 'False for outlier detection on training data; True to score new data with predict/score_samples.'],
        ['metric', 'Distance metric (default Minkowski p=2).'],
      ],
      complexity: 'O(n²·p) brute force; ~O(n log n·p) with trees in low dimensions',
      overfitting: 'Small k overreacts to noise; check stability of rankings across k.',
      evaluation: 'Precision@k / PR-AUC on labelled anomalies; stability of top-k across n_neighbors values; analyst review hit-rate.',
      trainSpeed: 3, predictSpeed: 2, interpretability: 3,
      library: 'sklearn.neighbors.LocalOutlierFactor',
    },
  },

  'elliptic-envelope': {
    summary: 'Fits a robust Gaussian (ellipse) to the data and flags points with large Mahalanobis distance.',
    simple: 'Elliptic Envelope assumes normal data forms one oval-shaped cloud (a multivariate Gaussian). It estimates the centre and shape of that cloud robustly — ignoring the most extreme points while fitting — and then measures each point\'s Mahalanobis distance: how many "standard deviations" away it is, taking correlations into account. Far-away points are outliers.',
    why: 'Some anomalies are not extreme in any single feature but break the usual correlation (e.g. high income but very low spend). Mahalanobis distance catches these, and the robust fit (Minimum Covariance Determinant) stops the outliers from distorting the ellipse.',
    how: [
      'Scale the features (helps numerics; Mahalanobis itself is scale-invariant in theory).',
      'Run the Minimum Covariance Determinant (MCD) estimator: find the subset of h points whose covariance has the smallest determinant, i.e. the tightest core of the data.',
      'Use that subset\'s mean μ and covariance Σ (with a consistency correction).',
      'Compute each point\'s squared Mahalanobis distance d² = (x − μ)ᵀ Σ⁻¹ (x − μ).',
      'Flag the top `contamination` fraction, or compare d² with a chi-square quantile with p degrees of freedom.',
    ],
    whenToUse: ['Features roughly jointly Gaussian (one blob)', 'Anomalies that break correlations', 'Low–moderate dimensions with n ≫ p', 'Quality control on continuous measurements'],
    whenToAvoid: ['Multi-modal data (several clusters)', 'Heavily skewed features without transformation', 'p large relative to n (covariance becomes unstable)'],
    pros: ['Fast and simple', 'Captures correlation-breaking anomalies', 'Robust to contamination via MCD', 'Distances have a statistical interpretation (chi-square)'],
    cons: ['Strong Gaussian, single-cluster assumption', 'Breaks down in high dimensions', 'Sensitive to skewed features'],
    math: {
      formulas: [
        { label: 'Squared Mahalanobis distance', tex: String.raw`d^2(x)=(x-\hat\mu)^\top\hat\Sigma^{-1}(x-\hat\mu)` },
        { label: 'MCD estimate', tex: String.raw`H^*=\arg\min_{|H|=h}\det\big(\operatorname{Cov}(X_H)\big)` },
        { label: 'Gaussian threshold', tex: String.raw`d^2(x) > \chi^2_{p,\,1-\alpha}\ \Rightarrow\ \text{outlier}` },
      ],
      symbols: [[String.raw`\hat\mu,\ \hat\Sigma`, 'robust mean and covariance'], ['h', 'size of the core subset (support_fraction · n)'], ['p', 'number of features']],
    },
    example: 'A pharmaceutical plant measures tablet weight, thickness and hardness. Normally heavier tablets are thicker. A tablet with normal weight but unusually thin profile is within individual limits but has a large Mahalanobis distance — Elliptic Envelope flags it for QC.',
    code: String.raw`import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler

rng = np.random.RandomState(42)
cov = [[1.0, 0.9], [0.9, 1.0]]                       # weight and thickness strongly correlated
normal = rng.multivariate_normal([0, 0], cov, size=1000)
breakers = np.array([[1.5, -1.5], [-1.2, 1.4], [1.8, -1.0]])   # not extreme alone, but break correlation
X = StandardScaler().fit_transform(np.vstack([normal, breakers]))

ee = EllipticEnvelope(contamination=0.01, random_state=42).fit(X)
d2 = ee.mahalanobis(X)
print("Max |z| of the breakers per feature:", np.abs(X[-3:]).max(0).round(2), "(not extreme individually)")
print("Mahalanobis d^2 of breakers:", d2[-3:].round(1), " median normal d^2:", np.median(d2[:-3]).round(2))
print("Predicted labels for breakers (-1 = outlier):", ee.predict(X[-3:]))
print("Robust covariance estimate:\n", ee.covariance_.round(2))`,
    output: 'The three correlation-breaking points have |z| < 2 in each feature but Mahalanobis d² in the tens versus a median ≈1.4 for normal points, and are predicted as outliers (−1).',
    pitfalls: ['Using it on multi-cluster data — everything between clusters looks normal and cluster edges look abnormal.', 'Applying to skewed amounts without a log transform.', 'Many features with few rows (singular covariance warnings).'],
    related: ['anomaly-detection', 'gmm', 'z-score-method', 'covariance-analysis', 'one-class-svm'],
    next: ['pr-auc', 'threshold-tuning'],
    nextText: 'Check the Gaussian assumption with Q-Q plots, then evaluate flagged points against known defects.',
    mathConcepts: ['covariance', 'normal-distribution', 'matrix-inverse', 'determinant'],
    algo: {
      tasks: ['anomaly-detection'],
      family: 'probabilistic',
      principle: 'Robustly fit one multivariate Gaussian (MCD) and flag points with large Mahalanobis distance.',
      dataTypes: 'Continuous numerical features',
      dataRequirements: 'n ≫ p (at least 5–10× more rows than features)',
      scaling: 'recommended',
      scalingNote: 'Mahalanobis distance accounts for scale in theory, but standardising improves numerical stability of the covariance estimate.',
      assumptions: ['Normal data is approximately multivariate Gaussian', 'Single cluster', 'Anomalies are a minority (< support_fraction)'],
      hyperparams: [
        ['contamination', 'Expected outlier fraction; sets the threshold. Too low → misses outliers; too high → flags normal tail points.'],
        ['support_fraction', 'Fraction of points used for the robust core. Too low → unstable estimate; too high → outliers distort the ellipse.'],
      ],
      complexity: 'FastMCD roughly O(n·p² + p³) per iteration',
      overfitting: 'Low; unstable when p is close to n.',
      evaluation: 'Q-Q plot of d² against chi-square; precision@k / recall on labelled anomalies; false-alarm rate on clean data.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.covariance.EllipticEnvelope',
    },
  },

  's6-assoc': {
    summary: 'Mining "if A then B" rules from transactions — market-basket analysis.',
    simple: 'Association rule mining finds items that frequently appear together in baskets, then turns them into rules scored by support, confidence and lift. Apriori is the classic, easy-to-understand algorithm; FP-Growth gives the same results much faster on large data; ECLAT uses a vertical "which baskets contain this item" layout and is fast for dense data. Start by understanding the metrics, then use FP-Growth for anything non-tiny.',
    related: ['association-rules', 'apriori', 'fp-growth', 'eclat'],
    next: ['association-rules'],
  },

  'association-rules': {
    summary: 'Rules like {bread, butter} → {jam} scored by support, confidence and lift, used for cross-selling and store layout.',
    simple: 'An association rule says "customers who buy A also tend to buy B". Support tells you how common the itemset is overall, confidence tells you how often B appears when A is in the basket, and lift tells you whether A actually makes B more likely than usual (lift > 1) or it is just that B is popular anyway (lift ≈ 1).',
    why: 'Retailers want combo offers, "frequently bought together" widgets, shelf placement and promotion planning. Association rules turn millions of receipts into a short list of actionable item relationships without any labels.',
    how: [
      'Convert transactions to a one-hot basket matrix: one row per basket, one True/False column per item.',
      'Find frequent itemsets: all item combinations whose support ≥ min_support (Apriori, FP-Growth or ECLAT).',
      'Generate rules A → B from each frequent itemset by splitting it into antecedent A and consequent B.',
      'Compute confidence, lift (and optionally leverage, conviction) for each rule.',
      'Filter: confidence ≥ threshold and lift > 1 (e.g. ≥ 1.2), then sort by lift or expected revenue.',
      'Review with domain experts; validate by A/B testing the recommendation or promotion.',
    ],
    whenToUse: ['Market-basket analysis in retail / grocery / e-commerce', 'Cross-sell and bundle design', 'Finding co-occurring symptoms, events or log errors'],
    whenToAvoid: ['You need personalised per-user recommendations (use collaborative filtering)', 'Very sparse catalogues with millions of rare items', 'Quantities or sequence order matter (use sequential pattern mining)'],
    pros: ['Fully unsupervised and easy to explain', 'Rules are directly actionable', 'Metrics have clear meanings'],
    cons: ['Explosion of rules at low support', 'Correlation, not causation', 'Ignores quantity, price and time order', 'Rare but valuable items are missed by high min_support'],
    math: {
      formulas: [
        { label: 'Support', tex: String.raw`\operatorname{supp}(A)=\frac{\#\{\text{baskets containing }A\}}{N}` },
        { label: 'Confidence', tex: String.raw`\operatorname{conf}(A\Rightarrow B)=\frac{\operatorname{supp}(A\cup B)}{\operatorname{supp}(A)}=P(B\mid A)` },
        { label: 'Lift', tex: String.raw`\operatorname{lift}(A\Rightarrow B)=\frac{\operatorname{conf}(A\Rightarrow B)}{\operatorname{supp}(B)}=\frac{P(A\cap B)}{P(A)P(B)}` },
      ],
      symbols: [['N', 'total number of baskets'], [String.raw`A\cup B`, 'itemset containing both A and B (both bought)']],
      notes: 'Lift = 1 means independence; lift > 1 positive association; lift < 1 the items are substitutes or rarely bought together.',
    },
    example: 'A kirana chain analyses 10,000 baskets. {bread} appears in 2,000 (supp 0.20), {butter} in 1,500 (0.15), both in 900 (0.09). conf(bread → butter) = 0.09/0.20 = 0.45; lift = 0.45/0.15 = 3.0, so bread buyers are 3× more likely to buy butter — a strong case for a bread-butter combo at ₹85.',
    code: String.raw`import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

baskets = [
    ["bread", "butter", "milk"], ["bread", "butter"], ["bread", "jam", "butter"],
    ["milk", "tea", "sugar"], ["tea", "sugar"], ["tea", "sugar", "biscuits"],
    ["bread", "milk"], ["milk", "tea", "sugar", "biscuits"], ["bread", "butter", "jam"],
    ["rice", "dal"], ["rice", "dal", "ghee"], ["bread", "butter", "milk", "jam"],
]
te = TransactionEncoder()
df = pd.DataFrame(te.fit_transform(baskets), columns=te.columns_)

itemsets = fpgrowth(df, min_support=0.15, use_colnames=True)
rules = association_rules(itemsets, num_itemsets=len(df), metric="lift", min_threshold=1.2)
rules = rules[rules["confidence"] >= 0.6].sort_values("lift", ascending=False)
cols = ["antecedents", "consequents", "support", "confidence", "lift"]
print(rules[cols].head(8).round(2).to_string(index=False))`,
    output: 'A table of rules sorted by lift, led by {rice} → {dal} (lift 6.0) and {sugar} → {tea} (confidence 1.0, lift 3.0).',
    pitfalls: [
      'Ranking by confidence alone — {anything} → {milk} has high confidence just because milk is in every second basket. Always check lift.',
      'min_support too low → millions of rules; too high → only obvious staples.',
      'Reading rules as causal ("buying bread causes butter purchases").',
      'Ignoring business value: a lift-5 rule on two ₹10 items may matter less than a lift-1.5 rule on electronics.',
    ],
    related: ['apriori', 'fp-growth', 'eclat', 'recommendation-systems', 'conditional-probability'],
    next: ['fp-growth', 'ab-testing'],
    nextText: 'Mine itemsets efficiently with FP-Growth, then A/B-test the most promising rules as offers or widgets.',
  },

  apriori: {
    summary: 'Classic level-wise frequent-itemset algorithm that grows itemsets one item at a time and prunes using the Apriori property.',
    simple: 'Apriori counts single items first, keeps the frequent ones, then builds pairs only from frequent items, then triples only from frequent pairs, and so on. It relies on a simple fact: if {bread, butter} is rare, then {bread, butter, jam} must be rare too, so it never needs to be counted. This pruning keeps the search manageable.',
    why: 'Counting every possible item combination is impossible (2^1000 itemsets for 1,000 products). Apriori\'s pruning makes frequent-itemset mining feasible and is the easiest algorithm to understand.',
    how: [
      'Scan all baskets and count each single item; keep items with support ≥ min_support (L₁).',
      'Generate candidate k-itemsets by joining frequent (k−1)-itemsets that share k−2 items.',
      'Prune any candidate that has an infrequent (k−1)-subset (Apriori property: every subset of a frequent itemset is frequent).',
      'Scan the database again to count the surviving candidates; keep those with support ≥ min_support (L_k).',
      'Repeat until no new frequent itemsets appear.',
      'Generate rules from frequent itemsets and filter by confidence and lift.',
    ],
    whenToUse: ['Teaching and small/medium transaction sets', 'When you need the simplest, most explainable method', 'Few distinct items or high min_support'],
    whenToAvoid: ['Large databases or low support thresholds (many scans, huge candidate sets) — use FP-Growth', 'Very long transactions'],
    pros: ['Easy to understand and explain', 'Exact results', 'Widely available (mlxtend)'],
    cons: ['Multiple passes over the data', 'Candidate generation explodes at low support', 'Memory heavy for many items'],
    math: {
      formulas: [
        { label: 'Apriori (anti-monotone) property', tex: String.raw`A\subseteq B\ \Rightarrow\ \operatorname{supp}(A)\ge\operatorname{supp}(B)` },
        { label: 'Frequent itemsets at level k', tex: String.raw`L_k=\{c\in C_k:\ \operatorname{supp}(c)\ge s_{\min}\}` },
      ],
      symbols: [['C_k', 'candidate k-itemsets'], ['L_k', 'frequent k-itemsets'], [String.raw`s_{\min}`, 'minimum support threshold']],
    },
    example: 'A college canteen analyses 3,000 orders over a month. Apriori with min_support = 0.02 finds {samosa, chai} (support 0.18, lift 2.4) and {maggi, cold coffee} (support 0.05, lift 3.1), leading to two combo meals at ₹40 and ₹90.',
    code: String.raw`import time
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

rng = np.random.RandomState(42)
items = ["samosa", "chai", "maggi", "cold_coffee", "sandwich", "juice", "vada_pav", "lassi"]
rows = []
for _ in range(3000):
    basket = set(rng.choice(items, size=rng.randint(1, 4), replace=False))
    if "samosa" in basket and rng.rand() < 0.7: basket.add("chai")
    if "maggi" in basket and rng.rand() < 0.6: basket.add("cold_coffee")
    rows.append({it: it in basket for it in items})
df = pd.DataFrame(rows)

t0 = time.time()
freq = apriori(df, min_support=0.03, use_colnames=True, max_len=2)   # pairs only, for readable combos
print(f"{len(freq)} frequent itemsets in {time.time() - t0:.2f}s")
rules = association_rules(freq, num_itemsets=len(df), metric="lift", min_threshold=1.3)
print(rules.sort_values("lift", ascending=False)[["antecedents", "consequents", "support", "confidence", "lift"]].head(5).round(2).to_string(index=False))`,
    output: 'Prints the number of frequent itemsets and the top rules by lift, led by {samosa} ↔ {chai} and {maggi} ↔ {cold_coffee} with lift around 2.',
    pitfalls: ['Running Apriori with min_support = 0.001 on 100k baskets (memory blow-up).', 'Passing non-boolean (count) data — encode as True/False first.', 'Forgetting num_itemsets in newer mlxtend versions of association_rules.'],
    related: ['association-rules', 'fp-growth', 'eclat'],
    next: ['fp-growth'],
    nextText: 'For larger data switch to FP-Growth, which returns the same itemsets faster.',
    mathConcepts: ['conditional-probability', 'probability-distributions'],
    algo: {
      tasks: ['association'],
      family: 'rule',
      principle: 'Breadth-first candidate generation with pruning by the anti-monotone property of support.',
      dataTypes: 'Transactions / one-hot boolean basket matrix',
      dataRequirements: 'Small–medium transaction sets; feasible support thresholds',
      scaling: 'not-needed',
      scalingNote: 'Works on presence/absence of items; there are no numeric magnitudes to scale.',
      assumptions: ['Item co-occurrence in baskets is meaningful', 'Order and quantity within a basket do not matter'],
      hyperparams: [
        ['min_support', 'Too low → explosion of itemsets and runtime; too high → only obvious, popular combinations.'],
        ['max_len', 'Maximum itemset size; limits runtime.'],
        ['min_threshold (rules)', 'Confidence or lift cut-off for rules.'],
      ],
      complexity: 'Worst case exponential in the number of items; one database scan per level',
      overfitting: 'Low support finds coincidental rules in small data; validate on another period.',
      evaluation: 'Support/confidence/lift of rules, stability on a later time period, and business validation via A/B tests of offers.',
      trainSpeed: 2, predictSpeed: 5, interpretability: 5,
      library: 'mlxtend.frequent_patterns.apriori',
    },
  },

  'fp-growth': {
    summary: 'Finds the same frequent itemsets as Apriori without candidate generation by compressing baskets into an FP-tree.',
    simple: 'FP-Growth reads the data twice and stores all baskets in a compact prefix tree (the FP-tree), where baskets sharing common items share branches. It then mines frequent itemsets directly from this tree by recursively looking at "conditional" sub-trees. No huge candidate lists are generated, so it is usually much faster than Apriori.',
    why: 'Apriori\'s repeated scans and candidate explosion make it slow on real retail data (millions of baskets, thousands of SKUs). FP-Growth gives identical results in a fraction of the time and memory.',
    how: [
      'Scan 1: count item supports; drop infrequent items; sort the remaining items by descending frequency.',
      'Scan 2: insert every basket (items in that sorted order) into the FP-tree; shared prefixes share nodes and increment counts. A header table links all nodes of each item.',
      'For each item (from least frequent), collect its conditional pattern base: the prefix paths leading to it, with counts.',
      'Build a conditional FP-tree from that base and recursively mine it, appending the item to each found pattern.',
      'Output all frequent itemsets with supports; generate rules as usual.',
    ],
    whenToUse: ['Default choice for frequent itemset mining on medium–large data', 'Low support thresholds', 'Many repeated co-occurrence patterns (tree compresses well)'],
    whenToAvoid: ['Tiny datasets where Apriori is equally fine and simpler to explain', 'Very sparse data with few shared prefixes (tree barely compresses)', 'Data that does not fit in memory (use distributed versions like Spark MLlib FPGrowth)'],
    pros: ['Only two database scans', 'No candidate generation', 'Much faster than Apriori at low support'],
    cons: ['FP-tree can be large for sparse, diverse data', 'Harder to explain than Apriori', 'Recursive mining still exponential in the worst case'],
    math: {
      formulas: [
        { label: 'Support of an itemset from the tree', tex: String.raw`\operatorname{supp}(\{i\}\cup P)=\frac{1}{N}\sum_{\text{paths }\pi\ni i}\operatorname{count}_\pi(i)\ \ \text{in the conditional tree of }P` },
      ],
      symbols: [['P', 'current suffix pattern'], [String.raw`\pi`, 'a prefix path in the FP-tree'], ['N', 'number of baskets']],
      notes: 'The frequent itemsets returned are exactly the same as Apriori\'s for the same min_support.',
    },
    example: 'An online fashion store mines 2 million orders across 5,000 SKUs. Apriori at min_support = 0.001 runs out of memory; Spark FP-Growth finishes in minutes and surfaces {kurta, palazzo} → {dupatta} with lift 4.2, used in the "complete the look" widget.',
    code: String.raw`import time
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

rng = np.random.RandomState(42)
items = [f"sku_{i}" for i in range(40)]
rows = []
for _ in range(4000):
    basket = set(rng.choice(items, size=rng.randint(2, 7), replace=False))
    if "sku_1" in basket and rng.rand() < 0.6: basket.update(["sku_2", "sku_3"])
    rows.append({it: it in basket for it in items})
df = pd.DataFrame(rows)

for name, algo in [("apriori", apriori), ("fpgrowth", fpgrowth)]:
    t0 = time.time()
    fi = algo(df, min_support=0.01, use_colnames=True)
    print(f"{name:9s}: {len(fi)} itemsets in {time.time() - t0:.2f}s")

rules = association_rules(fi, num_itemsets=len(df), metric="lift", min_threshold=2)
print(rules.sort_values("lift", ascending=False)[["antecedents", "consequents", "confidence", "lift"]].head(4).round(2).to_string(index=False))`,
    output: 'Both algorithms report the same 320 itemsets (on data this small both finish in well under a second — FP-Growth\'s advantage shows on large data at low support); the top rules link sku_1, sku_2 and sku_3 with lift 6–8.',
    pitfalls: ['Expecting different itemsets from Apriori — only speed differs.', 'Very low min_support still produces huge outputs; the bottleneck moves to rule generation.', 'Not de-duplicating repeated items in a basket.'],
    related: ['apriori', 'eclat', 'association-rules', 'recommendation-systems'],
    next: ['ab-testing'],
    nextText: 'Turn the top rules into offers or widgets and validate their impact with an A/B test.',
    mathConcepts: ['conditional-probability', 'probability-distributions'],
    algo: {
      tasks: ['association'],
      family: 'rule',
      principle: 'Compress baskets into a frequency-ordered prefix tree and mine frequent patterns recursively from conditional trees.',
      dataTypes: 'Transactions / one-hot boolean basket matrix',
      dataRequirements: 'Medium–large transaction sets (millions with distributed implementations)',
      scaling: 'not-needed',
      scalingNote: 'Uses item presence only; no numeric magnitudes.',
      assumptions: ['Item co-occurrence is meaningful', 'Order and quantity within a basket do not matter'],
      hyperparams: [
        ['min_support', 'Too low → huge trees and outputs; too high → misses niche but valuable combos.'],
        ['max_len', 'Maximum itemset length; caps recursion depth.'],
      ],
      complexity: 'Two scans to build the tree; mining cost depends on tree size (often far less than Apriori)',
      overfitting: 'Same as Apriori: coincidental rules at low support in small data.',
      evaluation: 'Rule support/confidence/lift, stability across time periods, A/B test of resulting recommendations.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 5,
      library: 'mlxtend.frequent_patterns.fpgrowth; pyspark.ml.fpm.FPGrowth',
    },
  },

  eclat: {
    summary: 'Depth-first frequent-itemset mining on a vertical layout: each item stores the set of basket IDs containing it; supports come from set intersections.',
    simple: 'Instead of storing "basket → items", ECLAT stores "item → list of baskets it appears in" (a tid-list). The support of {bread, butter} is just the size of the intersection of bread\'s and butter\'s basket lists. It explores itemsets depth-first, intersecting lists as it goes, which is fast when lists fit in memory.',
    why: 'Intersecting sets (or bitmaps) is very cheap on modern hardware. For dense datasets with moderate numbers of items, ECLAT can be faster and simpler than both Apriori and FP-Growth.',
    how: [
      'Convert data to vertical format: for each item, the set of transaction IDs (TIDs) containing it.',
      'Keep items whose tid-list size / N ≥ min_support.',
      'For each frequent itemset, extend it with another item from the same prefix class: new tid-list = intersection of the two tid-lists.',
      'If the intersection is large enough, record the itemset and recurse depth-first; otherwise prune.',
      'Optionally use diffsets (differences instead of intersections) to save memory on dense data.',
    ],
    whenToUse: ['Dense data with moderate number of items', 'When tid-lists/bitmaps fit in memory', 'Fast support counting via bitset intersections'],
    whenToAvoid: ['Very large sparse data where tid-lists are huge (FP-Growth or distributed)', 'You want a well-maintained library implementation (mlxtend has none — use FP-Growth)'],
    pros: ['Simple, fast support counting', 'Only one scan to build tid-lists', 'Depth-first search uses little candidate memory'],
    cons: ['Tid-lists can be memory heavy', 'Fewer mature Python implementations', 'Does not directly produce rules (compute confidence/lift afterwards)'],
    math: {
      formulas: [
        { label: 'Support via tid-list intersection', tex: String.raw`\operatorname{supp}(A\cup B)=\frac{|T(A)\cap T(B)|}{N}` },
      ],
      symbols: [['T(A)', 'set of transaction IDs containing itemset A'], ['N', 'number of transactions']],
    },
    example: 'A pharmacy chain with 300 frequently sold medicines and 50,000 prescriptions uses ECLAT with bitset tid-lists to find co-prescribed medicines in seconds, informing which items to stock together in small outlets.',
    code: String.raw`import itertools
from collections import defaultdict

baskets = [
    {"paracetamol", "cough_syrup", "vitamin_c"}, {"paracetamol", "cough_syrup"},
    {"antacid", "ors"}, {"paracetamol", "vitamin_c"}, {"ors", "antacid", "probiotic"},
    {"paracetamol", "cough_syrup", "vitamin_c"}, {"probiotic", "antacid"}, {"cough_syrup", "vitamin_c"},
]
N, min_sup = len(baskets), 0.25

# vertical layout: item -> set of transaction ids
tid = defaultdict(set)
for t, b in enumerate(baskets):
    for item in b:
        tid[item].add(t)

def eclat(prefix, candidates, out):
    for i, (item, tids) in enumerate(candidates):
        if len(tids) / N >= min_sup:
            itemset = prefix + [item]
            out[frozenset(itemset)] = len(tids) / N
            suffix = [(o, tids & otids) for o, otids in candidates[i + 1:]]   # intersect tid-lists
            eclat(itemset, suffix, out)

freq = {}
eclat([], sorted(tid.items()), freq)
for s, sup in sorted(freq.items(), key=lambda kv: (-len(kv[0]), -kv[1])):
    print(f"{sorted(s)}: support={sup:.2f}")

# derive one rule's confidence and lift from supports
A, B = frozenset({"cough_syrup"}), frozenset({"paracetamol"})
conf = freq[A | B] / freq[A]
print(f"cough_syrup -> paracetamol: confidence={conf:.2f}, lift={conf / freq[B]:.2f}")`,
    output: 'Lists frequent itemsets with supports (e.g. [cough_syrup, paracetamol, vitamin_c]: 0.25) and computes confidence 0.75 and lift 1.5 for cough_syrup → paracetamol.',
    pitfalls: ['Running on millions of transactions with Python sets (use bitsets / NumPy, or FP-Growth).', 'Forgetting that ECLAT only finds itemsets — rules and lift must be computed separately.'],
    related: ['apriori', 'fp-growth', 'association-rules'],
    next: ['association-rules'],
    nextText: 'Turn frequent itemsets into rules with confidence and lift and review them with the business.',
    mathConcepts: ['conditional-probability'],
    algo: {
      tasks: ['association'],
      family: 'rule',
      principle: 'Depth-first search over itemsets with supports computed by intersecting transaction-ID sets.',
      dataTypes: 'Transactions (vertical tid-list / bitmap format)',
      dataRequirements: 'Tid-lists must fit in memory; best for dense, moderate-size data',
      scaling: 'not-needed',
      scalingNote: 'Works on item presence only.',
      assumptions: ['Co-occurrence is meaningful', 'Order and quantity within a basket do not matter'],
      hyperparams: [
        ['min_support', 'Too low → deep recursion and many itemsets; too high → only obvious combos.'],
        ['max_len', 'Optional cap on itemset size.'],
      ],
      complexity: 'Exponential worst case; each extension costs O(|T(A)| + |T(B)|) for the intersection',
      overfitting: 'Same as other itemset miners: spurious patterns at low support in small samples.',
      evaluation: 'Supports and derived confidence/lift; temporal stability; business A/B tests.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 5,
      library: 'No sklearn/mlxtend implementation; pyECLAT or a custom NumPy/bitset implementation',
    },
  },
};
