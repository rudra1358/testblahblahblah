// Stage 6 — Other learning paradigms (partition: algos-ts-paradigms)
export default {
  's6-paradigms': {
    summary: 'Ways of learning beyond "fit once on a fully labelled table": using unlabelled data, choosing what to label, learning from streams, and learning by trial and error.',
    simple: 'If you have few labels but lots of unlabelled data, try semi-supervised methods (label propagation, self-training) — or active learning if you can pay a human to label a few more smartly chosen rows. If data arrives continuously or does not fit in memory, use online learning. If your model takes actions and only sees a reward afterwards (which offer, which price), you are in reinforcement learning territory — start with multi-armed bandits before full Q-learning.',
  },

  'semi-supervised-learning': {
    summary: 'Learning from a small labelled set plus a large unlabelled set, using the structure of the unlabelled data to improve the classifier.',
    simple: 'Labels are expensive (a doctor must read each scan, an agent must tag each ticket) but raw data is cheap. Semi-supervised learning uses the few labelled examples together with the many unlabelled ones, assuming that points close together or in the same cluster probably share a label. In scikit-learn, unlabelled rows simply get the label -1.',
    why: 'Training only on 200 labelled rows ignores the information in the other 20,000 rows about where the clusters and boundaries are. If the assumptions hold, semi-supervised methods reach the accuracy of a much larger labelled set at a fraction of the labelling cost.',
    how: [
      'Mark unlabelled rows with y = -1 (scikit-learn convention) and keep a separate, fully labelled test set for honest evaluation.',
      'Check the core assumptions: smoothness (nearby points share labels), cluster (each cluster mostly one class), low-density separation (class boundaries pass through sparse regions).',
      'Choose a method: graph-based (Label Propagation / Label Spreading) for low-dimensional data with clear clusters; self-training to wrap any probabilistic classifier; pre-trained embeddings or self-supervised representations for text/images.',
      'Train and compare against a supervised baseline trained only on the labelled rows — semi-supervised learning must beat it to be worth it.',
      'Tune hyperparameters (graph kernel, confidence threshold) on labelled validation data only.',
    ],
    whenToUse: [
      'Labels are scarce or costly but unlabelled data is plentiful',
      'Data has visible cluster structure that aligns with classes',
      'Bootstrapping a classifier for a new category (new product line, new language)',
    ],
    whenToAvoid: [
      'Classes overlap heavily, or clusters do not match classes — unlabelled data can make the model worse',
      'Labelled data is not a representative sample (pseudo-labels amplify the bias)',
      'You can cheaply get more labels — just label more',
    ],
    pros: ['Cuts labelling cost', 'Uses all available data', 'Simple wrappers in scikit-learn'],
    cons: ['Relies on assumptions that can silently fail', 'Errors in pseudo-labels can reinforce themselves', 'Harder to validate (need labelled hold-out)'],
    example: 'A bank\'s customer-support team in Pune has 300 tagged complaints (fraud, card block, KYC, loan) and 40,000 untagged ones. A TF-IDF + logistic regression trained on the 300 gets 71% accuracy; wrapping it in self-training over the 40,000 untagged complaints raises accuracy to 80% without paying for more tagging.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
rng = np.random.default_rng(42)
y_partial = y_tr.copy()
unlabelled = rng.random(len(y_tr)) > 0.05          # keep only ~5% of labels
y_partial[unlabelled] = -1
print("Labelled rows:", (y_partial != -1).sum(), "of", len(y_partial))

base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
sup = base.fit(X_tr[~unlabelled], y_tr[~unlabelled])
print("Supervised on labelled only:", round(sup.score(X_te, y_te), 3))

semi = SelfTrainingClassifier(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                              threshold=0.9).fit(X_tr, y_partial)
print("Self-training with unlabelled:", round(semi.score(X_te, y_te), 3))`,
    output: 'With only ~60 labelled digits, the supervised baseline scores about 0.84 on the test set; self-training that also uses the ~1,200 unlabelled digits scores slightly higher (about 0.84–0.85). Gains are modest here because logistic regression is already strong — they are larger when clusters are clear.',
    pitfalls: [
      'Evaluating on pseudo-labelled data instead of a truly labelled hold-out set.',
      'Labelled examples not representative of the unlabelled pool (e.g. only easy cases labelled).',
      'Forgetting to compare with the plain supervised baseline.',
    ],
    related: ['label-propagation', 'self-training', 'active-learning', 'self-supervised-learning', 'labeling-strategy', 'data-annotation-labeling'],
    next: ['label-propagation', 'self-training', 'active-learning'],
    nextText: 'Try graph-based label propagation or self-training; if you can label a few more rows, combine with active learning.',
  },

  'label-propagation': {
    summary: 'Graph-based semi-supervised method: build a similarity graph over all points and let known labels "flow" along edges to unlabelled neighbours until stable.',
    simple: 'Imagine every data point is a person in a social network, and close points are friends. A few people wear a red or blue badge (labelled). Repeatedly, every unlabelled person adopts the most common badge colour among their friends, weighted by how close they are. After a few rounds the colours settle — that is label propagation. Label Spreading is a softer version that also lets the original labels change a little, which helps when some labels are wrong.',
    why: 'When classes form clear clusters or manifolds, a handful of labels per cluster is enough to label the whole cluster. Graph methods exploit exactly this, often beating supervised models trained on the few labels alone.',
    how: [
      'Build a similarity graph over labelled AND unlabelled points: RBF kernel weights wᵢⱼ = exp(−γ‖xᵢ − xⱼ‖²), or a k-nearest-neighbour graph.',
      'Normalise the weights into a transition matrix T (each row sums to 1) — or a symmetric normalised Laplacian for Label Spreading.',
      'Initialise a label-distribution matrix Y: one-hot rows for labelled points, zeros (or uniform) for unlabelled ones.',
      'Iterate: F ← T·F (each point takes the weighted average of neighbours\' label distributions).',
      'Label Propagation: after each step, clamp labelled rows back to their true labels. Label Spreading: blend with the original labels via α, F ← αSF + (1−α)Y.',
      'Stop when F changes less than tol; predict argmax of each row.',
    ],
    whenToUse: [
      'Low-to-moderate dimensional numeric data with clear cluster/manifold structure',
      'Very few labels (even 1–5 per class)',
      'Transductive tasks: you mainly want labels for the given unlabelled pool',
    ],
    whenToAvoid: [
      'Very large n with RBF kernel — the dense n×n graph is O(n²) memory (use kernel="knn")',
      'High-dimensional sparse data where Euclidean distances are not meaningful (use embeddings first)',
      'Overlapping classes without cluster structure',
    ],
    pros: ['Works with extremely few labels', 'Intuitive, few hyperparameters', 'Label Spreading tolerates noisy labels', 'Gives class probability distributions'],
    cons: ['O(n²) memory/time with dense RBF graphs', 'Sensitive to distance metric, scaling and γ / k', 'Fails when cluster assumption fails', 'Mainly transductive (new points use the kernel against training points)'],
    math: {
      formulas: [
        { label: 'Edge weights (RBF)', tex: String.raw`w_{ij} = \exp\big(-\gamma\,\lVert x_i - x_j\rVert^2\big)` },
        { label: 'Transition matrix', tex: String.raw`T_{ij} = \frac{w_{ij}}{\sum_k w_{ik}}` },
        { label: 'Propagation iteration', tex: String.raw`F^{(t+1)} = T\,F^{(t)},\quad F^{(t+1)}_{L} \leftarrow Y_L` },
        { label: 'Label Spreading', tex: String.raw`F^{(t+1)} = \alpha\,S\,F^{(t)} + (1-\alpha)\,Y,\quad S = D^{-1/2} W D^{-1/2}` },
      ],
      symbols: [['F', 'n × C matrix of label scores'], ['Y', 'initial labels (one-hot for labelled rows)'], [String.raw`\alpha`, 'how much a point trusts neighbours vs its initial label (Label Spreading)'], ['D', 'diagonal degree matrix'], [String.raw`\gamma`, 'RBF width']],
      notes: 'Label Spreading converges to the closed form F* = (1−α)(I − αS)⁻¹Y.',
    },
    example: 'An agri-tech firm in Nashik classifies 15,000 farm plots into crop types from 6 satellite vegetation-index features. Field agents surveyed only 120 plots. Label Spreading with a 10-nearest-neighbour graph labels the rest with 88% accuracy on a held-out surveyed set, versus 79% for a random forest trained on the 120 plots alone.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_moons
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC

X, y = make_moons(n_samples=600, noise=0.08, random_state=42)
rng = np.random.default_rng(42)
y_partial = np.full_like(y, -1)
for c in [0, 1]:                                     # only 3 labels per class
    idx = rng.choice(np.where(y == c)[0], 3, replace=False)
    y_partial[idx] = c
mask = y_partial != -1

svm = SVC(kernel="rbf", gamma=1.0).fit(X[mask], y[mask])
print("Supervised SVM on 6 labels   :", round((svm.predict(X[~mask]) == y[~mask]).mean(), 3))

ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.9, max_iter=1000).fit(X, y_partial)
print("Label Spreading (6 + 594 unl.):", round((ls.transduction_[~mask] == y[~mask]).mean(), 3))`,
    output: 'On the two-moons dataset with only 6 labels, the supervised SVM gets the curved boundary partly wrong (accuracy ≈ 0.79), while Label Spreading follows the moon shapes through the unlabelled points and labels almost everything correctly (≈ 0.99).',
    pitfalls: [
      'Forgetting to scale features — distances, and therefore the graph, are dominated by large-unit features.',
      'Using kernel="rbf" on tens of thousands of rows (memory blow-up); switch to kernel="knn".',
      'Too large γ or too small k disconnects the graph so labels cannot reach some components.',
      'A small alpha in Label Spreading (strong clamping) with few labels propagates slowly — with only a handful of labels, alpha around 0.8–0.99 usually works better.',
    ],
    related: ['semi-supervised-learning', 'self-training', 'knn', 'spectral-clustering', 'standard-scaler'],
    next: ['self-training', 'cross-validation'],
    nextText: 'Compare with self-training, and tune γ / n_neighbors on a labelled validation set.',
    mathConcepts: ['matrix-multiplication', 'norms', 'eigen', 'convergence'],
    algo: {
      tasks: ['semi-supervised', 'classification'],
      family: 'instance',
      principle: 'Spread known labels over a similarity graph by repeated neighbour averaging until convergence.',
      dataTypes: 'Numerical features (or embeddings); categorical after encoding',
      dataRequirements: 'A few labels per class plus unlabelled data; n up to ~10⁴ with RBF, more with kNN graphs',
      scaling: 'required',
      scalingNote: 'The graph is built from Euclidean distances, so features must share a scale.',
      assumptions: ['Smoothness: nearby points share labels', 'Cluster/manifold assumption', 'Labelled points cover every class/cluster'],
      hyperparams: [
        ['kernel', 'rbf (dense) or knn (sparse graph)'],
        ['gamma', 'RBF width — larger = only very close points connect'],
        ['n_neighbors', 'k for the kNN graph'],
        ['alpha', 'Label Spreading clamping factor (0 = keep original labels, closer to 1 = trust neighbours)'],
        ['max_iter, tol', 'Iteration limits'],
      ],
      complexity: 'Dense RBF: O(n²) memory, O(n²·C) per iteration; kNN graph: O(n·k·C) per iteration',
      overfitting: 'Low with few hyperparameters, but wrong γ/k or noisy labels propagate errors widely (use Label Spreading).',
      evaluation: 'Accuracy / F1 on a held-out labelled set; compare to supervised baseline on the same labels',
      trainSpeed: 3, predictSpeed: 3, interpretability: 3,
      library: 'sklearn.semi_supervised.LabelPropagation; sklearn.semi_supervised.LabelSpreading',
    },
  },

  'self-training': {
    summary: 'Wraps any probabilistic classifier: train on labelled data, pseudo-label the unlabelled points it is most confident about, add them to training, repeat.',
    simple: 'Self-training is a model teaching itself. It learns from the few labelled rows, predicts the unlabelled rows, and keeps only the predictions it is very sure about (say probability ≥ 0.9) as new "pseudo-labels". It retrains on the bigger set and repeats until nothing confident is left. It works with any classifier that outputs probabilities.',
    why: 'Graph methods need meaningful distances; self-training instead reuses whatever classifier already works best on your data (logistic regression on TF-IDF, gradient boosting on tabular data) and lets it exploit unlabelled data with almost no extra code.',
    how: [
      'Train the base classifier on the labelled rows.',
      'Predict probabilities for all unlabelled rows.',
      'Select rows whose top-class probability exceeds the threshold (or the k most confident rows).',
      'Assign them their predicted class as a pseudo-label and add them to the training set.',
      'Retrain and repeat until no new rows pass the threshold or max_iter is reached.',
      'Evaluate on a truly labelled hold-out set and compare with the supervised-only baseline.',
    ],
    whenToUse: [
      'You already have a decent probabilistic classifier and lots of unlabelled data',
      'Text or tabular problems where distance-based graphs are awkward',
      'The initial model is reasonably accurate (> ~70%) and well calibrated',
    ],
    whenToAvoid: [
      'The initial model is poor or over-confident — wrong pseudo-labels reinforce themselves (confirmation bias)',
      'Severe class imbalance — the majority class dominates pseudo-labels',
      'Distribution of unlabelled data differs from labelled data',
    ],
    pros: ['Works with any classifier exposing predict_proba', 'Very simple to implement', 'Scales to large unlabelled sets', 'Threshold gives direct control over risk'],
    cons: ['Confirmation bias: errors become training data', 'Depends on calibration of the base model', 'Many retraining rounds can be slow', 'No guarantee of improvement'],
    math: {
      formulas: [
        { label: 'Pseudo-label selection', tex: String.raw`\tilde y_i = \arg\max_c\, \hat p(c\mid x_i)\quad \text{if}\ \max_c \hat p(c\mid x_i) \ge \tau` },
        { label: 'Objective', tex: String.raw`\min_\theta\ \sum_{i\in L}\ell(y_i, f_\theta(x_i)) + \sum_{i\in U_\tau}\ell(\tilde y_i, f_\theta(x_i))` },
      ],
      symbols: [[String.raw`\tau`, 'confidence threshold'], ['L', 'labelled set'], [String.raw`U_\tau`, 'unlabelled rows that passed the threshold'], [String.raw`\ell`, 'classification loss (e.g. log loss)']],
      notes: 'Pseudo-labelling is equivalent to entropy minimisation: it pushes the decision boundary away from dense unlabelled regions.',
    },
    example: 'An e-commerce marketplace in Jaipur categorises 500,000 new seller listings into 30 categories. 8,000 listings are manually categorised. A logistic regression on TF-IDF of titles reaches 84% accuracy; self-training with threshold 0.95 adds 310,000 pseudo-labelled listings and reaches 88%, saving roughly ₹6 lakh of manual tagging.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

X, y = make_classification(n_samples=5000, n_features=20, n_informative=8,
                           n_clusters_per_class=1, class_sep=1.2, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
rng = np.random.default_rng(42)
y_partial = y_tr.copy()
y_partial[rng.random(len(y_tr)) > 0.02] = -1         # keep ~2% labels
labelled = y_partial != -1
print("Labelled:", labelled.sum(), " unlabelled:", (~labelled).sum())

sup = LogisticRegression(max_iter=1000).fit(X_tr[labelled], y_tr[labelled])
print("Supervised only :", round(sup.score(X_te, y_te), 3))
for tau in [0.7, 0.9, 0.99]:
    st = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=tau, max_iter=20)
    st.fit(X_tr, y_partial)
    added = (st.labeled_iter_ > 0).sum()
    print(f"Self-training tau={tau}: acc={st.score(X_te, y_te):.3f}  pseudo-labelled rows={added}")`,
    output: 'Prints the supervised baseline accuracy with ~60 labels (about 0.92) and the self-training accuracy and number of pseudo-labelled rows for three thresholds; lower thresholds add more rows but also more wrong pseudo-labels, so the best threshold must be chosen on labelled validation data (here all three improve slightly, to about 0.92–0.93).',
    pitfalls: [
      'Threshold too low — many wrong pseudo-labels; too high — almost nothing is added.',
      'Using an uncalibrated base model (e.g. SVC without probability calibration) whose "confidence" is meaningless.',
      'Not checking class balance among pseudo-labels.',
    ],
    related: ['semi-supervised-learning', 'label-propagation', 'active-learning', 'model-calibration', 'logistic-regression'],
    next: ['active-learning', 'model-calibration'],
    nextText: 'Calibrate the base model so its confidence is trustworthy, or combine with active learning to label the uncertain rows.',
    mathConcepts: ['loss-functions', 'conditional-probability', 'empirical-risk-minimization'],
    algo: {
      tasks: ['semi-supervised', 'classification'],
      family: 'other',
      principle: 'Iteratively add the base classifier\'s most confident predictions on unlabelled data as training labels.',
      dataTypes: 'Whatever the base classifier accepts (tabular, TF-IDF text, embeddings)',
      dataRequirements: 'Enough labels for a reasonable initial model (tens per class) plus many unlabelled rows',
      scaling: 'recommended',
      scalingNote: 'Depends on the base estimator — scale for linear/kernel models, not for trees.',
      assumptions: ['Confident predictions are mostly correct', 'Labelled and unlabelled data share a distribution', 'Base model is reasonably calibrated'],
      hyperparams: [
        ['base_estimator', 'Any classifier with predict_proba'],
        ['threshold', 'Confidence needed to accept a pseudo-label'],
        ['criterion / k_best', 'Accept by threshold or the k most confident each round'],
        ['max_iter', 'Maximum self-training rounds'],
      ],
      complexity: 'About max_iter × cost of fitting the base model on a growing dataset',
      overfitting: 'Moderate — confirmation bias can lock in early mistakes; use high thresholds and validate.',
      evaluation: 'Accuracy / F1 on a labelled hold-out set vs supervised-only baseline',
      trainSpeed: 3, predictSpeed: 4, interpretability: 3,
      library: 'sklearn.semi_supervised.SelfTrainingClassifier',
    },
  },

  'self-supervised-learning': {
    summary: 'Creating labels from the data itself (predict a hidden part from the rest) to learn useful representations without human annotation, then fine-tuning on a small labelled task.',
    simple: 'Self-supervised learning invents its own homework. Hide a word in a sentence and predict it; hide a column in a table and predict it from the others; take two crops of the same photo and learn that they belong together. Solving these "pretext" tasks forces the model to learn what the data means. The learned representation (embedding) is then reused for the real task with only a few labels. This is how large language models like GPT and BERT are pre-trained.',
    why: 'Human labels are scarce, but raw text, images, logs and transactions are nearly unlimited. Self-supervision turns that raw data into a supervised signal, producing general-purpose features (embeddings) that make downstream models far more label-efficient.',
    how: [
      'Collect a large pool of unlabelled data from your domain.',
      'Design a pretext task where the label comes from the data: masked-token prediction (text), next-step prediction (time series), predicting a masked feature from the other features (tabular), or contrastive learning (two augmented views of the same item should have similar embeddings, different items should not).',
      'Train an encoder (in practice usually a neural network) on the pretext task.',
      'Throw away the pretext-specific output layer and keep the encoder, which maps raw input to an embedding vector.',
      'Downstream: use embeddings as features for a simple model (logistic regression, gradient boosting) or fine-tune the encoder on the small labelled set.',
      'Evaluate by "linear probe" accuracy: how well a simple linear model performs on frozen embeddings.',
    ],
    whenToUse: [
      'Huge amounts of unlabelled domain data, few labels',
      'Text, images, audio, logs or sequences where good representations matter',
      'You can reuse public pre-trained models (sentence embeddings, image encoders) — the cheapest form of self-supervision',
    ],
    whenToAvoid: [
      'Small tabular datasets — feature engineering + gradient boosting is usually better',
      'No compute budget for pre-training and no suitable pre-trained model exists',
      'You already have plenty of labels for the task',
    ],
    pros: ['Uses unlimited unlabelled data', 'Representations transfer to many tasks', 'Large label-efficiency gains (foundation of modern NLP/vision)'],
    cons: ['Pre-training is compute-heavy and usually requires deep learning', 'Pretext task design matters a lot', 'Embeddings are hard to interpret', 'Can inherit biases from raw data'],
    math: {
      formulas: [
        { label: 'Masked prediction', tex: String.raw`\min_\theta\ \mathbb{E}_x\big[\ell\big(x_M,\ g_\theta(x_{\setminus M})\big)\big]` },
        { label: 'Contrastive (InfoNCE)', tex: String.raw`\ell_i = -\log\frac{\exp(\mathrm{sim}(z_i, z_i^{+})/\tau)}{\sum_{k}\exp(\mathrm{sim}(z_i, z_k)/\tau)}` },
      ],
      symbols: [['M', 'masked (hidden) part of the input'], [String.raw`g_\theta`, 'model predicting the hidden part'], [String.raw`z_i,\ z_i^{+}`, 'embeddings of two views of the same item'], [String.raw`\tau`, 'temperature']],
      notes: 'The "labels" (xₘ or which pair is positive) come from the data itself — no human annotation.',
    },
    example: 'A logistics company in Chennai has 2 million unlabelled delivery-route GPS traces but only 3,000 labelled as "fraudulent detour". A sequence encoder pre-trained to predict masked segments of routes produces embeddings; logistic regression on these embeddings detects fraud with 0.86 ROC-AUC versus 0.74 using hand-crafted features alone.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, LogisticRegression

# Pretext task without labels: predict the hidden bottom half of each digit image from the top half.
X, y = load_digits(return_X_y=True)
X = X / 16.0
X_unl, X_lab, _, y_lab = train_test_split(X, y, test_size=0.1, random_state=42)  # 90% "unlabelled"
top, bottom = slice(0, 32), slice(32, 64)

pretext = Ridge(alpha=1.0).fit(X_unl[:, top], X_unl[:, bottom])   # labels come from the data itself
encoder = lambda Z: np.hstack([Z[:, top], pretext.predict(Z[:, top])])  # learned representation

# Downstream: only the TOP half of each image is available at prediction time, few labels.
Xtr, Xte, ytr, yte = train_test_split(X_lab, y_lab, test_size=0.5, random_state=42)
raw = LogisticRegression(max_iter=3000).fit(Xtr[:, top], ytr)
ssl = LogisticRegression(max_iter=3000).fit(encoder(Xtr), ytr)
print("Labelled examples:", len(ytr))
print("Top-half pixels only      :", round(raw.score(Xte[:, top], yte), 3))
print("+ self-supervised features:", round(ssl.score(encoder(Xte), yte), 3))`,
    output: 'A toy linear illustration: a pretext model learned from unlabelled images predicts the hidden half from the visible half; adding these learned features nudges downstream accuracy up slightly (about 0.76 → 0.77) with only 90 labels. Real self-supervised learning uses deep networks, but the idea — labels created from the data itself — is the same.',
    pitfalls: [
      'Pre-training on data from a different domain than the downstream task.',
      'Leaking downstream test data into pre-training in ways that inflate results.',
      'Assuming embeddings need no evaluation — always measure with a linear probe or downstream task.',
    ],
    related: ['semi-supervised-learning', 'sentence-embeddings', 'word-embeddings', 'transformer-representations', 'feature-extraction'],
    next: ['transformer-representations', 'semi-supervised-learning'],
    nextText: 'In practice, start with pre-trained embeddings (sentence/transformer representations) and train a simple model on top.',
  },

  'active-learning': {
    summary: 'The model chooses which unlabelled examples a human should label next — usually the ones it is most uncertain about — to reach high accuracy with far fewer labels.',
    simple: 'Instead of labelling random rows, you let the model ask questions. After training on the few labels you have, it looks at the unlabelled pool and picks the examples it is most confused about (probability near 50/50). A human labels just those, the model retrains, and the loop repeats. Each label is spent where it teaches the model the most.',
    why: 'Labelling budgets are limited (a radiologist\'s hour costs thousands of rupees). Random labelling wastes effort on easy, redundant examples the model already gets right. Active learning typically reaches the same accuracy with 2–10× fewer labels.',
    how: [
      'Start with a small labelled seed set (ideally a few examples per class) and a large unlabelled pool.',
      'Train a model on the labelled set.',
      'Score every unlabelled example with a query strategy: least confidence (1 − max probability), margin (difference between top two class probabilities), entropy, or disagreement among an ensemble (query-by-committee).',
      'Send the top-k most informative examples to human annotators.',
      'Add the newly labelled rows to the training set and retrain.',
      'Repeat until the labelling budget is used or validation accuracy plateaus; track a learning curve vs random sampling.',
      'Mix in some random or diversity-based samples to avoid querying only near-duplicate outliers.',
    ],
    whenToUse: [
      'Labels are expensive (experts, legal review, medical images) and unlabelled data is abundant',
      'You control the labelling process and can label in batches',
      'Building a dataset for a new classification task from scratch',
    ],
    whenToAvoid: [
      'Labels are cheap or already exist',
      'Annotators are slow to turn around, making iterative loops impractical',
      'You need an unbiased random sample for estimating prevalence (actively chosen labels are not representative)',
    ],
    pros: ['Large savings in labelling cost', 'Finds hard and boundary cases early', 'Works with any probabilistic model'],
    cons: ['Labelled set becomes non-representative (biased towards hard cases)', 'Requires an annotation workflow and repeated retraining', 'Uncertainty sampling can pick outliers or noise', 'Cold start with very few labels'],
    math: {
      formulas: [
        { label: 'Least confidence', tex: String.raw`x^* = \arg\max_x\ \big(1 - \max_c \hat p(c\mid x)\big)` },
        { label: 'Margin', tex: String.raw`x^* = \arg\min_x\ \big(\hat p(c_1\mid x) - \hat p(c_2\mid x)\big)` },
        { label: 'Entropy', tex: String.raw`x^* = \arg\max_x\ -\sum_c \hat p(c\mid x)\log \hat p(c\mid x)` },
      ],
      symbols: [[String.raw`c_1, c_2`, 'most and second-most likely classes'], [String.raw`\hat p(c\mid x)`, 'model probability of class c']],
      notes: 'All three pick examples near the current decision boundary, where a label changes the model most.',
    },
    example: 'A legal-tech startup in Delhi needs to classify 200,000 contract clauses as "risky" or "standard"; a lawyer charges ₹400 per clause. Random labelling reaches 90% F1 after 4,000 clauses (₹16 lakh). Uncertainty-sampling active learning reaches the same F1 after 1,200 clauses (₹4.8 lakh).',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=4000, n_features=20, n_informative=6, flip_y=0.02, random_state=42)
X_pool, X_te, y_pool, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
rng = np.random.default_rng(42)
seed = rng.choice(len(X_pool), 20, replace=False)

def run(strategy, rounds=15, batch=10):
    labelled = list(seed)
    for _ in range(rounds):
        model = LogisticRegression(max_iter=1000).fit(X_pool[labelled], y_pool[labelled])
        unl = np.setdiff1d(np.arange(len(X_pool)), labelled)
        if strategy == "uncertainty":
            p = model.predict_proba(X_pool[unl])[:, 1]
            pick = unl[np.argsort(np.abs(p - 0.5))[:batch]]     # closest to 50/50
        else:
            pick = rng.choice(unl, batch, replace=False)
        labelled += list(pick)                                   # "human" labels them
    model = LogisticRegression(max_iter=1000).fit(X_pool[labelled], y_pool[labelled])
    return len(labelled), model.score(X_te, y_te)

for s in ["random", "uncertainty"]:
    n, acc = run(s)
    print(f"{s:<12} labels used={n}  test accuracy={acc:.3f}")`,
    output: 'With the same budget of 170 labels, uncertainty sampling reaches a higher test accuracy than random sampling (about 0.86 vs 0.83); the gap is larger on harder problems and at small budgets.',
    pitfalls: [
      'Using actively labelled data to estimate class prevalence or calibrate probabilities — it is biased towards hard cases.',
      'Pure uncertainty sampling picking noisy/outlier points; add diversity or random samples.',
      'Not keeping a random, untouched test set to measure real progress.',
    ],
    related: ['labeling-strategy', 'data-annotation-labeling', 'semi-supervised-learning', 'self-training', 'learning-curves'],
    next: ['labeling-strategy', 'learning-curves'],
    nextText: 'Plan the annotation workflow, and track learning curves to decide when more labels stop helping.',
  },

  'online-learning': {
    summary: 'Updating a model incrementally, one sample or mini-batch at a time (partial_fit), so it can learn from streams, adapt to drift and handle data larger than memory.',
    simple: 'Normal training loads all data and fits once. Online learning instead updates the model a little every time new data arrives — like a student who revises notes after every lecture instead of cramming once. In scikit-learn, estimators with `partial_fit` (SGDClassifier, SGDRegressor, MultinomialNB, MiniBatchKMeans, IncrementalPCA) support this.',
    why: 'Click streams, transactions and sensor readings arrive continuously, patterns change (concept drift), and data may be far too large to fit in RAM. Retraining from scratch every hour is slow and expensive; online learning keeps the model fresh cheaply.',
    how: [
      'Choose an estimator that supports `partial_fit` (stochastic gradient descent based models, Naive Bayes, MiniBatchKMeans).',
      'Fit preprocessing incrementally too: `StandardScaler.partial_fit`, or stateless transforms like `HashingVectorizer` (no fixed vocabulary).',
      'On the first call pass `classes=` with all possible labels, because later batches may not contain every class.',
      'For each incoming mini-batch: first predict and record the error (prequential / "test-then-train" evaluation), then call `partial_fit` with the true labels once they arrive.',
      'Tune the learning rate schedule: a constant or slowly decaying rate keeps adapting to drift; a fast-decaying rate converges but stops adapting.',
      'Monitor rolling accuracy; alert or reset on sudden drops (drift).',
    ],
    whenToUse: [
      'Streaming data (clicks, transactions, IoT) with labels arriving continuously',
      'Data larger than memory (out-of-core learning from chunks on disk)',
      'Non-stationary environments where recent data matters most (spam, fraud patterns, prices)',
    ],
    whenToAvoid: [
      'Data is static and fits in memory — batch training is simpler and usually more accurate',
      'You need tree ensembles (most do not support partial_fit; retrain periodically instead)',
      'Labels arrive with long delays, so incremental updates add little',
    ],
    pros: ['Constant memory, handles unbounded data', 'Adapts to drift', 'Fast, cheap updates; no full retraining', 'Natural fit for streaming systems'],
    cons: ['Usually less accurate than batch models on static data', 'Sensitive to learning rate and data order', 'A bad batch (poisoned or buggy data) immediately affects the model', 'Harder to reproduce and version'],
    math: {
      formulas: [
        { label: 'SGD update per sample', tex: String.raw`w_{t+1} = w_t - \eta_t\,\nabla_w\,\ell\big(y_t,\ w_t^\top x_t\big)` },
        { label: 'Prequential error', tex: String.raw`E_T = \frac{1}{T}\sum_{t=1}^{T}\ell\big(y_t,\ \hat y_t\big),\quad \hat y_t \text{ predicted before training on } (x_t, y_t)` },
      ],
      symbols: [[String.raw`\eta_t`, 'learning rate at step t'], [String.raw`\ell`, 'loss (log loss, hinge, squared error)'], ['w_t', 'weights after t updates']],
      notes: 'Regret — the gap between the online learner\'s cumulative loss and the best fixed model in hindsight — is the theoretical yardstick for online algorithms.',
    },
    example: 'A UPI payments app in Bengaluru scores transactions for fraud. Fraud patterns change weekly as attackers adapt. An SGDClassifier with log-loss is updated every 10 minutes with newly confirmed fraud labels via partial_fit; its prequential AUC stays above 0.90, whereas a model retrained monthly decays to 0.82 by the end of each month.',
    code: String.raw`import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
def batch(n, drift):                       # concept drift: the important feature changes
    X = rng.normal(size=(n, 5))
    w = np.array([2, -1, 0, 0, 0]) if not drift else np.array([0, 0, 2, -1, 1])
    y = (X @ w + rng.normal(0, 0.5, n) > 0).astype(int)
    return X, y

model = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=0.01, random_state=42)
scaler = StandardScaler()
history = []
for step in range(60):
    X, y = batch(200, drift=step >= 30)    # drift happens at step 30
    scaler.partial_fit(X)
    Xs = scaler.transform(X)
    if step > 0:
        history.append(model.score(Xs, y))  # test-then-train (prequential)
    model.partial_fit(Xs, y, classes=[0, 1])
h = np.array(history)
print("Accuracy steps 20-29 (before drift):", h[19:29].mean().round(3))
print("Accuracy steps 30-32 (just after)  :", h[29:32].mean().round(3))
print("Accuracy steps 50-59 (adapted)     :", h[49:].mean().round(3))`,
    output: 'Prequential accuracy is high before the drift (~0.92), drops to ~0.59 right after the concept changes at step 30, then recovers to ~0.94 as partial_fit adapts the weights to the new pattern.',
    pitfalls: [
      'Forgetting `classes=` on the first partial_fit call.',
      'Fitting a scaler on all data up-front (leakage, and impossible in a real stream).',
      'Using a learning rate that decays to almost zero — the model stops adapting to drift.',
      'Evaluating on a fixed old test set instead of prequential (test-then-train) evaluation.',
    ],
    related: ['stochastic-gradient-descent', 'concept-drift', 'data-streams', 'streaming-inference', 'minibatch-kmeans', 'incremental-pca', 'retraining'],
    next: ['concept-drift', 'streaming-inference'],
    nextText: 'Learn how to detect concept drift and serve predictions from a streaming model.',
  },

  'reinforcement-learning': {
    summary: 'An agent learns by trial and error which actions to take in an environment to maximise long-term cumulative reward, without labelled "right answers".',
    simple: 'In reinforcement learning (RL) nobody tells the model the correct answer. An agent tries an action, the environment responds with a new situation (state) and a reward (good or bad), and the agent gradually learns a policy — a rule for which action to take in each state — that collects the most reward over time. It is how you would train a dog with treats, or how a game-playing AI learns to win.',
    why: 'Many business problems are sequential decisions where each action changes what happens next and the payoff is delayed: dynamic pricing, inventory replenishment, ad bidding, recommendation sequences, robotics. Supervised learning needs a correct label per decision, which does not exist here; RL learns from the consequences instead.',
    how: [
      'Frame the problem as a Markov Decision Process: states S (what the agent observes), actions A, transition dynamics (how actions change the state), rewards R, and discount factor γ (how much future rewards count).',
      'Define the reward carefully — the agent will exploit any loophole in it.',
      'Balance exploration (trying new actions to learn) and exploitation (using the best-known action), e.g. ε-greedy.',
      'Learn a value function (how good a state/action is long-term: Q-learning, SARSA) or a policy directly (policy gradient methods); deep RL uses neural networks for large state spaces.',
      'Start simple: if there is no state (each decision is independent), use a multi-armed bandit; if there is a small discrete state space, use tabular Q-learning.',
      'Evaluate with cumulative reward per episode in simulation, then carefully in production (offline policy evaluation, A/B tests), with safety constraints.',
    ],
    whenToUse: [
      'Sequential decisions with delayed consequences',
      'A simulator exists or interaction is cheap and safe (games, simulated warehouses)',
      'Online decisions with immediate feedback (bandits for recommendations, pricing)',
    ],
    whenToAvoid: [
      'You have labelled examples of correct decisions — use supervised learning',
      'Exploration is dangerous or very costly (medical treatment, credit approval) without a simulator',
      'Small data and no simulator — RL is notoriously sample-hungry',
    ],
    pros: ['Optimises long-term outcomes, not just immediate accuracy', 'Learns from interaction without labels', 'Adapts to changing environments'],
    cons: ['Sample-hungry and unstable to train', 'Reward design is hard; agents exploit loopholes', 'Exploration has real costs in production', 'Hard to evaluate offline and to debug'],
    math: {
      formulas: [
        { label: 'Return (discounted cumulative reward)', tex: String.raw`G_t = \sum_{k=0}^{\infty}\gamma^k\,r_{t+k+1}` },
        { label: 'Bellman optimality equation', tex: String.raw`Q^*(s,a) = \mathbb{E}\big[r + \gamma\max_{a'} Q^*(s',a') \,\big|\, s,a\big]` },
      ],
      symbols: [[String.raw`\gamma`, 'discount factor in [0,1): how much future rewards matter'], ['Q*(s,a)', 'best achievable expected return after taking action a in state s'], [String.raw`s'`, 'next state']],
      notes: 'The optimal policy picks, in every state, the action with the largest Q*(s,a).',
    },
    example: 'A quick-commerce company in Mumbai decides every hour how many riders to move between 12 dark stores. Each move costs ₹80 and late deliveries cost ₹150 in refunds. An RL agent trained in a simulator built from 6 months of order data learns a repositioning policy that cuts late deliveries by 18% compared with the rule "move riders when queue > 10".',
    code: String.raw`import numpy as np

# The RL loop in miniature: a 1-D corridor of 6 cells, goal at the right end.
rng = np.random.default_rng(42)
n_states, actions = 6, [-1, +1]              # move left / move right
def step(s, a):
    s2 = int(np.clip(s + a, 0, n_states - 1))
    return s2, (1.0 if s2 == n_states - 1 else -0.1), s2 == n_states - 1

for policy_name, policy in [("random", lambda s: rng.choice(actions)),
                            ("always right", lambda s: +1)]:
    returns = []
    for episode in range(200):
        s, G, done, t = 0, 0.0, False, 0
        while not done and t < 50:
            s, r, done = step(s, policy(s))
            G += (0.9 ** t) * r
            t += 1
        returns.append(G)
    print(f"{policy_name:<13} average discounted return = {np.mean(returns):.3f}")`,
    output: 'Shows the agent–environment loop (state → action → reward → next state) and that a good policy ("always right") earns a much higher average discounted return than a random policy (about 0.31 vs −0.69); algorithms such as Q-learning discover such policies automatically.',
    pitfalls: [
      'Badly designed rewards (reward hacking) — the agent optimises the metric, not the intent.',
      'Deploying exploration directly on customers without safety limits.',
      'Evaluating only in a simulator that differs from reality (sim-to-real gap).',
      'Reaching for deep RL when a bandit or a supervised model would do.',
    ],
    related: ['multi-armed-bandits', 'q-learning', 'online-learning', 'ab-testing', 'dec-learning-paradigm'],
    next: ['multi-armed-bandits', 'q-learning'],
    nextText: 'Start with multi-armed bandits (no state), then tabular Q-learning for small sequential problems.',
  },

  'multi-armed-bandits': {
    summary: 'Repeatedly choose among K options with unknown payoffs, balancing exploration and exploitation to maximise total reward (ε-greedy, UCB, Thompson sampling).',
    simple: 'Imagine a row of slot machines ("one-armed bandits") with unknown payout rates. Each pull, you pick one. If you only play the one that looks best so far, you might miss a better machine; if you keep trying all of them, you waste pulls. Bandit algorithms balance this exploration vs exploitation automatically. In business, the "machines" are offers, banner designs, prices or push-notification texts.',
    why: 'A classic A/B test splits traffic evenly for weeks, sending half the users to the worse option the whole time. Bandits shift traffic towards the winner as evidence accumulates, reducing the cost of experimentation (regret) — especially useful for short campaigns, many variants or constantly changing content.',
    how: [
      'Define the arms (options) and the reward (click = 1, no click = 0; or revenue).',
      'Keep, for each arm, the number of pulls Nₐ and the average reward Q̂ₐ.',
      'ε-greedy: with probability ε pick a random arm (explore), otherwise pick the arm with the highest Q̂ₐ (exploit).',
      'UCB (Upper Confidence Bound): pick the arm with the highest Q̂ₐ + c·√(ln t / Nₐ) — "optimism in the face of uncertainty"; rarely tried arms get a bonus.',
      'Thompson sampling: keep a Beta(successes+1, failures+1) posterior per arm, draw one sample from each, pick the arm with the largest draw.',
      'After observing the reward, update Nₐ and Q̂ₐ incrementally: Q̂ₐ ← Q̂ₐ + (r − Q̂ₐ)/Nₐ.',
      'Evaluate by cumulative regret: total reward lost compared to always playing the best arm. Contextual bandits extend this by using user features to pick arms per user.',
    ],
    whenToUse: [
      'Choosing among a few variants where each decision is independent (no long-term state)',
      'Short-lived campaigns where a long A/B test would waste too much traffic',
      'Continuous optimisation of headlines, banners, recommendations, prices',
    ],
    whenToAvoid: [
      'You need a clean, unbiased estimate of effect size and statistical significance for a decision (classic A/B test)',
      'Rewards are heavily delayed (e.g. 90-day retention)',
      'Actions change future states (use full RL)',
    ],
    pros: ['Lower regret than fixed-split A/B tests', 'Simple to implement and run online', 'Adapts as arms change (with discounting)', 'Contextual versions personalise decisions'],
    cons: ['Biased effect estimates (unequal sample sizes)', 'Assumes rewards are observed quickly', 'Hyperparameters (ε, c, priors) matter', 'Non-stationary rewards need special variants'],
    math: {
      formulas: [
        { label: 'Incremental mean update', tex: String.raw`\hat Q_a \leftarrow \hat Q_a + \frac{1}{N_a}\big(r - \hat Q_a\big)` },
        { label: 'UCB1 action choice', tex: String.raw`a_t = \arg\max_a\Big[\hat Q_a + c\sqrt{\frac{\ln t}{N_a}}\Big]` },
        { label: 'Cumulative regret', tex: String.raw`R_T = T\,\mu^* - \sum_{t=1}^{T}\mu_{a_t}` },
      ],
      symbols: [[String.raw`\hat Q_a`, 'estimated mean reward of arm a'], ['N_a', 'number of times arm a was chosen'], ['c', 'exploration strength'], [String.raw`\mu^*`, 'true mean reward of the best arm'], [String.raw`\varepsilon`, 'exploration probability in ε-greedy']],
      notes: 'UCB and Thompson sampling achieve regret growing only logarithmically in T; fixed ε-greedy grows linearly because it never stops exploring.',
    },
    example: 'A food-delivery app in Hyderabad tests 4 push-notification texts for a weekend offer. True click-through rates (unknown) are 3.0%, 3.4%, 4.1% and 2.5%. Over 100,000 notifications, an even 4-way A/B split earns about 3,250 clicks; Thompson sampling routes most traffic to the 4.1% text after a few thousand sends and earns about 4,000 clicks — 750 extra clicks from the same audience.',
    code: String.raw`import numpy as np

true_ctr = np.array([0.030, 0.034, 0.041, 0.025])   # unknown to the algorithm
T, K = 50_000, len(true_ctr)

def simulate(policy, seed=42, eps=0.1, c=0.2):
    rng = np.random.default_rng(seed)
    N, Q = np.zeros(K), np.zeros(K)
    alpha, beta = np.ones(K), np.ones(K)
    regret = 0.0
    for t in range(1, T + 1):
        if policy == "uniform":
            a = rng.integers(K)
        elif policy == "eps-greedy":
            a = rng.integers(K) if rng.random() < eps else int(np.argmax(Q))
        elif policy == "ucb":
            a = t - 1 if t <= K else int(np.argmax(Q + c * np.sqrt(np.log(t) / N)))
        else:  # thompson
            a = int(np.argmax(rng.beta(alpha, beta)))
        r = float(rng.random() < true_ctr[a])
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        alpha[a] += r
        beta[a] += 1 - r
        regret += true_ctr.max() - true_ctr[a]
    return regret, N / T

for p in ["uniform", "eps-greedy", "ucb", "thompson"]:
    reg, share = simulate(p)
    print(f"{p:<11} cumulative regret={reg:7.1f} clicks  traffic share={np.round(share, 2)}")`,
    output: 'Uniform splitting (an A/B/C/D test) has by far the highest cumulative regret (~425 lost clicks); ε-greedy and UCB (~65) and Thompson sampling (~100 in this run) send 75–88% of traffic to the best text (arm index 2) and lose far fewer clicks. Which adaptive method wins varies by seed and tuning.',
    pitfalls: [
      'Using bandit traffic splits to report effect sizes and p-values — the samples are adaptively biased.',
      'Fixed ε forever: keeps wasting ε of traffic on bad arms; decay ε over time.',
      'Ignoring delayed or batched rewards (updating as if every reward is instant).',
      'Non-stationary arms (novelty effects) with plain averages — use sliding windows or discounting.',
    ],
    related: ['reinforcement-learning', 'q-learning', 'ab-testing', 'online-learning', 'statistical-significance'],
    next: ['ab-testing', 'q-learning'],
    nextText: 'Compare bandits with classic A/B testing for release decisions, or move to Q-learning when actions change future states.',
    mathConcepts: ['bernoulli-distribution', 'confidence-intervals', 'bayes-theorem', 'central-tendency'],
    algo: {
      tasks: ['reinforcement'],
      family: 'probabilistic',
      principle: 'Track estimated reward per arm and pick arms by a rule (ε-greedy, UCB, Thompson) that trades off exploring uncertain arms and exploiting the best one.',
      dataTypes: 'Stream of (chosen arm, reward) pairs; contextual bandits add user/context features',
      dataRequirements: 'Hundreds to thousands of interactions per arm to separate small differences',
      scaling: 'not-needed',
      scalingNote: 'Rewards should be on a consistent scale (e.g. 0/1 or normalised revenue) for UCB bonuses to make sense.',
      assumptions: ['Rewards for each arm are i.i.d. from a fixed (or slowly changing) distribution', 'Reward observed soon after the action', 'Actions do not change future states'],
      hyperparams: [
        ['epsilon (ε)', 'Exploration probability in ε-greedy (e.g. 0.05–0.1, often decayed)'],
        ['c', 'UCB exploration bonus strength'],
        ['prior (α, β)', 'Beta prior for Thompson sampling'],
        ['discount / window', 'Forgetting factor for non-stationary rewards'],
      ],
      complexity: 'O(K) per decision and O(1) per update',
      overfitting: 'Not applicable in the usual sense; risk is premature convergence to a sub-optimal arm when exploration is too low.',
      evaluation: 'Cumulative regret / cumulative reward in simulation; offline replay evaluation on logged data; online comparison with A/B test',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'numpy (custom); vowpalwabbit / mabwiser for contextual bandits',
    },
  },

  'q-learning': {
    summary: 'Model-free RL algorithm that learns the value Q(s,a) of each action in each state from experience via the Bellman update, then acts greedily on Q.',
    simple: 'Q-learning keeps a table with a score for every (situation, action) pair: "how much total future reward can I expect if I do this here?". Each time the agent acts, it nudges that score towards "the reward I just got + the best score available from where I landed". After many episodes the table becomes accurate, and the best policy is simply: in each state, pick the action with the highest score.',
    why: 'It learns optimal sequential decisions without needing a model of how the environment works — only experience. It is the conceptual foundation of deep Q-networks (DQN) that learned to play Atari games, and in tabular form it is easy to understand and implement.',
    how: [
      'Initialise a table Q(s, a) = 0 for all states and actions.',
      'At the start of each episode, observe the starting state s.',
      'Choose an action with ε-greedy: random with probability ε, otherwise argmaxₐ Q(s, a).',
      'Take the action; observe reward r and next state s′.',
      'Update: Q(s,a) ← Q(s,a) + α·[r + γ·maxₐ′ Q(s′,a′) − Q(s,a)]. The bracket is the "temporal-difference error" — the surprise.',
      'Set s ← s′ and repeat until the episode ends; run many episodes, gradually decaying ε.',
      'The learned policy is π(s) = argmaxₐ Q(s, a). Q-learning is "off-policy": it learns the greedy policy\'s values even while exploring.',
    ],
    whenToUse: [
      'Small, discrete state and action spaces (inventory levels, grid positions, queue lengths)',
      'A simulator is available for many cheap episodes',
      'Learning the fundamentals before deep RL',
    ],
    whenToAvoid: [
      'Large or continuous state spaces — the table explodes (use function approximation / deep Q-networks)',
      'Continuous actions (use policy-gradient / actor-critic methods)',
      'No simulator and costly real-world exploration',
      'Stateless decisions — a bandit is simpler',
    ],
    pros: ['Model-free: no need to know transition probabilities', 'Proven convergence to the optimal Q in the tabular case', 'Simple to implement', 'Off-policy: can learn from logged/explorative data'],
    cons: ['Tabular version does not scale to big state spaces', 'Needs many episodes; sensitive to α, γ, ε', 'Max operator causes overestimation bias', 'Reward design and state definition are hard'],
    math: {
      formulas: [
        { label: 'Q-learning update', tex: String.raw`Q(s,a) \leftarrow Q(s,a) + \alpha\Big[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\Big]` },
        { label: 'Bellman optimality (fixed point)', tex: String.raw`Q^*(s,a) = \mathbb{E}\big[r + \gamma\max_{a'}Q^*(s',a')\big]` },
        { label: 'Greedy policy', tex: String.raw`\pi(s) = \arg\max_a Q(s,a)` },
      ],
      symbols: [
        [String.raw`\alpha`, 'learning rate (0–1): how far to move towards the new estimate'],
        [String.raw`\gamma`, 'discount factor (0–1): weight of future rewards'],
        [String.raw`\varepsilon`, 'exploration rate in ε-greedy action selection'],
        [String.raw`r + \gamma\max_{a'}Q(s',a')`, 'TD target: reward now plus best estimated future value'],
      ],
      notes: 'With every state-action pair visited infinitely often and a suitably decaying α, tabular Q-learning converges to Q*.',
    },
    example: 'A kirana-store chain in Lucknow uses a simulator of daily demand for a perishable product (bread). State = units in stock (0–20), action = order 0, 5, 10 or 15 units; reward = ₹ margin on sales − ₹ cost of spoiled units − penalty for stock-outs. Tabular Q-learning learns an ordering policy that increases simulated weekly profit by 14% over the fixed "order 10 every day" rule.',
    code: String.raw`import numpy as np

# Tiny inventory problem: stock 0..10, order 0/3/6 units each day, random demand 0..5.
rng = np.random.default_rng(42)
MAX, orders = 10, [0, 3, 6]
def step(stock, a):
    stock = min(MAX, stock + orders[a])
    demand = rng.integers(0, 6)
    sold = min(stock, demand)
    left = stock - sold
    reward = 10 * sold - 2 * orders[a] - 1 * left - 8 * (demand - sold)  # margin, cost, holding, stock-out
    return left, reward

Q = np.zeros((MAX + 1, len(orders)))
alpha, gamma, eps = 0.1, 0.9, 0.2
s = 5
for t in range(100_000):
    a = rng.integers(len(orders)) if rng.random() < eps else int(np.argmax(Q[s]))
    s2, r = step(s, a)
    Q[s, a] += alpha * (r + gamma * Q[s2].max() - Q[s, a])   # Q-learning update
    s = s2
    eps = max(0.01, eps * 0.99995)

policy = [orders[int(np.argmax(Q[s]))] for s in range(MAX + 1)]
print("Learned order quantity by stock level:", policy)

def evaluate(rule, days=20_000):
    s, total = 5, 0.0
    for _ in range(days):
        s, r = step(s, rule(s))
        total += r
    return total / days
print("Avg daily profit  Q-policy :", round(evaluate(lambda s: int(np.argmax(Q[s]))), 2))
print("Avg daily profit  always 3 :", round(evaluate(lambda s: 1), 2))`,
    output: 'Prints the learned policy (order more when stock is low, little or nothing when stock is high) and shows that its average simulated daily profit (about ₹16.5) beats the fixed rule "always order 3 units" (about ₹12.8).',
    pitfalls: [
      'Never decaying ε — the agent keeps acting randomly at evaluation time.',
      'γ too close to 1 with long episodes, making learning slow and unstable.',
      'States that omit information the optimal decision needs (violates the Markov property).',
      'Evaluating with the same exploration noise used in training.',
    ],
    related: ['reinforcement-learning', 'multi-armed-bandits', 'online-learning', 'learning-rate'],
    next: ['reinforcement-learning', 'model-monitoring'],
    nextText: 'Revisit the RL framing to scale up (function approximation), and monitor any deployed policy closely.',
    advanced: 'Deep Q-Networks replace the table with a neural network Q(s,a;θ), stabilised with experience replay and a target network. Double Q-learning reduces the overestimation bias of the max operator. SARSA is the on-policy cousin that uses the action actually taken next instead of the max.',
    mathConcepts: ['conditional-probability', 'learning-rate', 'convergence', 'probability-distributions'],
    algo: {
      tasks: ['reinforcement'],
      family: 'other',
      principle: 'Iteratively move Q(s,a) toward reward + discounted best next-state value (temporal-difference learning), then act greedily.',
      dataTypes: 'Discrete states and actions; experience tuples (s, a, r, s′) from an environment or simulator',
      dataRequirements: 'Many episodes — typically thousands+ visits per state-action pair',
      scaling: 'not-needed',
      scalingNote: 'Tabular states are indices; keep rewards on a sensible scale for stable learning.',
      assumptions: ['Markov property (the state contains all relevant information)', 'Discrete, reasonably small state/action spaces', 'Stationary environment', 'Sufficient exploration of all state-action pairs'],
      hyperparams: [
        ['alpha (α)', 'Learning rate for the update (e.g. 0.05–0.5)'],
        ['gamma (γ)', 'Discount factor (e.g. 0.9–0.99)'],
        ['epsilon (ε) and decay', 'Exploration rate and its schedule'],
        ['episodes', 'Amount of training experience'],
      ],
      complexity: 'O(|A|) per update; memory O(|S|·|A|)',
      overfitting: 'Can overfit to the simulator (sim-to-real gap) rather than to data points; validate the policy on held-out simulator seeds or real pilots.',
      evaluation: 'Average (discounted) return per episode on fresh simulations without exploration; compare against heuristic baselines',
      trainSpeed: 3, predictSpeed: 5, interpretability: 3,
      library: 'numpy (tabular); gymnasium environments; stable-baselines3 for deep RL',
    },
  },
};
