// Stage 6: Naive Bayes family, and distance & kernel methods (KNN, SVM/SVR, kernel SVM, Gaussian Processes).
export default {
  // ───────────────────────────── Naive Bayes family ─────────────────────────────
  'naive-bayes': {
    summary: 'A family of fast probabilistic classifiers that apply Bayes’ theorem with the “naive” assumption that features are independent given the class.',
    simple: "Naive Bayes asks: 'Given that this email contains the words free, offer and click, how likely is it to be spam?' It answers by multiplying how common each word is in spam (and separately in non-spam), and pretends each word appears independently of the others. That assumption is almost always false, yet the method ranks classes surprisingly well, trains in a single pass, and needs very little data.",
    why: "Many problems — especially text — have thousands of features and limited labelled data. Estimating how all features interact is impossible, but estimating each feature's behaviour per class separately is easy and fast. Naive Bayes turns that into a working classifier that is often a strong baseline for spam filtering, ticket tagging and sentiment analysis.",
    how: [
      "Estimate the prior P(class) from class frequencies in the training data.",
      "For each feature and each class, estimate the likelihood P(feature value | class). The variant decides how: a Gaussian for continuous values (GaussianNB), word-count frequencies (MultinomialNB), presence/absence (BernoulliNB), category frequencies (CategoricalNB).",
      "Apply Bayes' theorem with the independence assumption: P(class | x) ∝ P(class) × Π P(xⱼ | class).",
      "Work in log space (sum of log-probabilities) to avoid multiplying many tiny numbers down to zero.",
      "Use Laplace/additive smoothing (alpha) so a word never seen with a class does not make the probability exactly 0.",
      "Predict the class with the highest posterior. The ranking is usually good, but the probabilities are often too extreme (over-confident).",
      "Choosing a variant: continuous numbers → Gaussian; counts/TF-IDF → Multinomial (Complement if classes are imbalanced); binary flags or short texts → Bernoulli; label-encoded categories → Categorical.",
    ],
    whenToUse: [
      "Text classification baselines (spam, sentiment, topic tagging)",
      "Very small training sets or very high-dimensional data",
      "When training/prediction must be extremely fast or incremental (partial_fit)",
    ],
    whenToAvoid: [
      "You need well-calibrated probabilities (calibrate, or use logistic regression)",
      "Features are strongly dependent and that dependence carries the signal",
      "Large tabular datasets where boosted trees will clearly win",
    ],
    pros: [
      "Trains in one pass: O(n·p) — among the fastest classifiers",
      "Works with tiny data and huge vocabularies",
      "Naturally multi-class; supports online learning",
      "Few hyperparameters (mainly smoothing)",
    ],
    cons: [
      "Independence assumption rarely true; correlated features are 'double counted'",
      "Over-confident, poorly calibrated probabilities",
      "Usually beaten by logistic regression / linear SVM when data is plentiful",
    ],
    math: {
      formulas: [
        { label: "Bayes' theorem", tex: String.raw`P(y\mid x)=\frac{P(y)\,P(x\mid y)}{P(x)}` },
        { label: 'Naive independence + decision rule', tex: String.raw`\hat y=\arg\max_{k}\ \Big[\log P(y=k)+\sum_{j=1}^{p}\log P(x_j\mid y=k)\Big]` },
      ],
      symbols: [
        ['P(y=k)', 'prior: share of class k in the training data'],
        [String.raw`P(x_j\mid y=k)`, 'likelihood of feature j’s value within class k'],
        [String.raw`P(y\mid x)`, 'posterior: probability of the class given the features'],
        ['P(x)', 'evidence — the same for every class, so it can be ignored for the argmax'],
      ],
      notes: 'The independence assumption turns one impossible p-dimensional density into p easy one-dimensional ones.',
    },
    example: "A Jaipur handicrafts marketplace auto-tags 8,000 new product descriptions per day into 25 categories. Multinomial NB trained on 60,000 labelled listings reaches 86% accuracy, trains in under 2 seconds, and is retrained every night. The tags go to a human reviewer only when the top probability is below 0.6.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

# 1) Continuous features -> Gaussian NB
X, y = load_breast_cancer(return_X_y=True)
print(f"GaussianNB on numeric data: CV accuracy = {cross_val_score(GaussianNB(), X, y, cv=5).mean():.3f}")

# 2) Word counts -> Multinomial NB (synthetic spam/ham messages)
rng = np.random.default_rng(42)
spam_words = "free offer win cash prize click now loan urgent limited".split()
ham_words = "meeting project lunch report family call tomorrow invoice team update".split()
common = "the a to you and for please is".split()
def message(words):
    return " ".join(rng.choice(words + common, size=rng.integers(6, 15)))
texts = [message(spam_words) for _ in range(300)] + [message(ham_words) for _ in range(300)]
labels = np.r_[np.ones(300), np.zeros(300)]
# add some overlap so the task is not trivial
texts = [t + " " + " ".join(rng.choice(spam_words + ham_words, 2)) for t in texts]

mnb = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
print(f"MultinomialNB on text: CV accuracy = {cross_val_score(mnb, texts, labels, cv=5).mean():.3f}")`,
    output: 'Prints GaussianNB CV accuracy ≈ 0.94 on the breast-cancer data and MultinomialNB CV accuracy close to 1.0 on the synthetic spam/ham messages.',
    pitfalls: [
      "Feeding negative values (e.g. standardized features) to MultinomialNB — it needs non-negative counts or TF-IDF.",
      "Using predict_proba values directly as risk scores — calibrate them first.",
      "Setting alpha = 0 — unseen words then zero out a class entirely.",
    ],
    related: ['gaussian-nb', 'multinomial-nb', 'bernoulli-nb', 'complement-nb', 'categorical-nb', 'bayes-theorem', 'logistic-regression'],
    next: ['multinomial-nb', 'model-calibration'],
    nextText: 'Pick the variant that matches your feature type, then calibrate probabilities if decisions depend on them.',
    mathConcepts: ['bayes-theorem', 'conditional-probability', 'probability-distributions', 'mle'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Bayes’ theorem with class-conditional feature independence: multiply per-feature likelihoods by the class prior.',
      dataTypes: 'Depends on variant: continuous (Gaussian), counts/TF-IDF (Multinomial/Complement), binary (Bernoulli), categorical (Categorical)',
      dataRequirements: 'Works with very little data (tens of rows per class); scales to millions',
      scaling: 'not-needed',
      scalingNote: 'Each feature is modelled separately per class; scaling does not help (and negative values break count-based variants).',
      assumptions: ['Features conditionally independent given the class', 'Feature distribution matches the chosen variant'],
      hyperparams: [
        ['alpha (count-based variants)', 'Additive smoothing. Too small → zero probabilities and over-confidence; too large → washes out real word evidence'],
        ['var_smoothing (Gaussian)', 'Adds a small variance for numerical stability'],
        ['fit_prior / class_prior', 'Learn or set class priors'],
      ],
      complexity: 'Training O(n·p); prediction O(K·p)',
      overfitting: 'Low (high bias, low variance)',
      evaluation: 'Accuracy / macro-F1 with stratified CV; log-loss / Brier score and calibration curve if probabilities matter',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.naive_bayes',
    },
  },

  'gaussian-nb': {
    summary: 'Naive Bayes for continuous features: each feature is modelled as a normal distribution per class.',
    simple: "For every class, Gaussian NB records the mean and spread (variance) of each numeric feature. To classify a new point, it checks how typical each feature value is under each class's bell curve, multiplies those 'typicality' scores together with the class prior, and picks the best class.",
    why: "It is the quickest probabilistic classifier for numeric data — no iterations and no tuning — and it is surprisingly competitive on small datasets. It is ideal as a sanity-check baseline.",
    how: [
      "For each class k and feature j, compute the mean μⱼₖ and variance σ²ⱼₖ from the training rows of that class.",
      "For a new x, compute the Gaussian density of each xⱼ under each class's (μⱼₖ, σ²ⱼₖ).",
      "Sum the log-densities plus the log-prior per class and pick the largest.",
      "var_smoothing adds a small fraction of the largest feature variance to all variances, so a near-constant feature does not cause division by ~0.",
      "partial_fit updates the means and variances incrementally for streaming data.",
    ],
    whenToUse: [
      "Small numeric datasets needing a fast baseline",
      "Real-time or embedded settings with tight compute",
      "Features that are roughly bell-shaped within each class",
    ],
    whenToAvoid: [
      "Heavily skewed or multi-modal features (transform them first, or use another model)",
      "Strongly correlated features (double counting — LDA/logistic regression handle correlation)",
      "Count or binary data (use Multinomial / Bernoulli NB)",
    ],
    pros: [
      "No tuning, trains instantly, supports partial_fit",
      "Handles many features and multi-class natively",
      "Gives a simple per-feature, per-class summary (means/variances)",
    ],
    cons: [
      "Gaussian and independence assumptions are often violated",
      "Over-confident probabilities",
      "Correlated features distort results",
    ],
    math: {
      formulas: [
        { label: 'Per-feature likelihood', tex: String.raw`P(x_j\mid y=k)=\frac{1}{\sqrt{2\pi\sigma_{jk}^2}}\exp\!\Big(-\frac{(x_j-\mu_{jk})^2}{2\sigma_{jk}^2}\Big)` },
      ],
      symbols: [
        [String.raw`\mu_{jk}`, 'mean of feature j in class k'],
        [String.raw`\sigma_{jk}^2`, 'variance of feature j in class k (plus var_smoothing)'],
      ],
      notes: 'Because each class has its own variances, the boundary is quadratic — Gaussian NB is like QDA with diagonal covariance matrices.',
    },
    example: "A wearable start-up classifies 5-second motion windows into 'walking', 'running' or 'cycling' on the device itself, using 12 accelerometer summary features. Gaussian NB fits into a few kilobytes of memory, scores in microseconds, and reaches 89% accuracy — good enough to trigger the right workout mode.",
    code: String.raw`from sklearn.datasets import load_wine
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, StratifiedKFold

X, y = load_wine(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "GaussianNB": GaussianNB(),
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}
for name, m in models.items():
    res = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "neg_log_loss"])
    print(f"{name:18s} accuracy={res['test_accuracy'].mean():.3f}  "
          f"log-loss={-res['test_neg_log_loss'].mean():.3f}  fit time={res['fit_time'].mean()*1000:.1f} ms")`,
    output: 'Prints CV accuracy ≈ 0.97 for both models; GaussianNB usually has a worse (higher) log-loss because its probabilities are over-confident, while its fit time is a fraction of a millisecond.',
    pitfalls: [
      "Feeding skewed features (incomes, counts) without a log/power transform.",
      "Assuming the probabilities are reliable — check log-loss / calibration.",
    ],
    related: ['naive-bayes', 'qda', 'lda', 'normal-distribution', 'power-transformer'],
    next: ['model-calibration', 'accuracy'],
    nextText: 'Check calibration if you use the probabilities; compare accuracy with logistic regression.',
    mathConcepts: ['bayes-theorem', 'normal-distribution', 'variance-std', 'mle'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Each feature is modelled as an independent Gaussian per class; Bayes’ rule combines them.',
      dataTypes: 'Continuous numerical features',
      dataRequirements: 'Works from tens of rows per class',
      scaling: 'not-needed',
      scalingNote: 'Means and variances are estimated per feature, so scale does not matter.',
      assumptions: ['Features independent given the class', 'Each feature roughly normal within each class'],
      hyperparams: [
        ['var_smoothing', 'Variance added for stability (default 1e-9). Larger → smoother, less confident probabilities'],
        ['priors', 'Fixed class priors instead of training frequencies'],
      ],
      complexity: 'Training O(n·p); prediction O(K·p)',
      overfitting: 'Low',
      evaluation: 'Accuracy / F1 and log-loss with stratified CV; calibration curve',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.naive_bayes.GaussianNB',
    },
  },

  'multinomial-nb': {
    summary: 'Naive Bayes for count data (word counts, TF-IDF): models how often each feature occurs in each class — the classic text classifier.',
    simple: "Multinomial NB treats a document as a bag of words drawn from a class-specific 'word lottery'. In spam, 'free' and 'offer' have high odds; in normal mail, 'meeting' and 'invoice' do. To classify a new email, it adds up the log-odds of all its words under each class — words that appear several times count several times.",
    why: "For text, it is the fastest reasonable classifier: one pass over the counts, no iterations, and very strong performance on short documents and small training sets. It is a staple baseline for spam filtering, news categorisation and support-ticket tagging.",
    how: [
      "Turn text into a document-term matrix of counts (CountVectorizer) or TF-IDF weights.",
      "For each class k, add up the counts of every word j over all training documents of that class.",
      "Estimate word probabilities with Laplace smoothing: θₖⱼ = (countₖⱼ + α) / (total countₖ + α·V).",
      "Score a new document as log P(k) + Σⱼ xⱼ·log θₖⱼ; pick the highest.",
      "Tune alpha by CV (typical values 0.01–1).",
    ],
    whenToUse: [
      "Text classification with bag-of-words or TF-IDF features",
      "Other count data: page-view counts, event counts, product-category purchase counts",
      "Very fast, retrain-often baselines",
    ],
    whenToAvoid: [
      "Features with negative values (standardized data)",
      "Strongly imbalanced text classes (try Complement NB)",
      "When you have lots of data and need top accuracy (try logistic regression / linear SVM on TF-IDF)",
    ],
    pros: [
      "Excellent speed/accuracy trade-off on text",
      "Handles vocabularies of 100k+ words",
      "Works with sparse matrices; supports partial_fit",
      "Interpretable: the top log-probability words per class",
    ],
    cons: [
      "Over-confident probabilities",
      "Ignores word order and correlation",
      "Biased towards majority classes when data is imbalanced",
    ],
    math: {
      formulas: [
        { label: 'Smoothed word probability', tex: String.raw`\hat\theta_{kj}=\frac{N_{kj}+\alpha}{N_k+\alpha V}` },
        { label: 'Class score', tex: String.raw`\log P(y=k)+\sum_{j=1}^{V}x_j\log\hat\theta_{kj}` },
      ],
      symbols: [
        ['N_{kj}', 'total count of word j in class-k documents'],
        ['N_k', 'total count of all words in class k'],
        ['V', 'vocabulary size'],
        [String.raw`\alpha`, 'additive (Laplace) smoothing; 1 = Laplace, < 1 = Lidstone'],
        ['x_j', 'count (or TF-IDF weight) of word j in the new document'],
      ],
      notes: 'In log space the classifier is linear in the counts — Multinomial NB is a linear classifier with weights log θₖⱼ.',
    },
    example: "An Indian telecom operator classifies 2 lakh customer SMS complaints per month into 'network', 'billing', 'recharge failed', 'porting' and 'other'. A TF-IDF + Multinomial NB pipeline with alpha = 0.1 reaches 88% accuracy and retrains in 3 seconds each night, so new slang ('net nahi chal raha') is picked up quickly.",
    code: String.raw`import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report

rng = np.random.default_rng(42)
topics = {
    "network": "signal tower call drop internet slow 4g no network coverage",
    "billing": "bill charged extra amount invoice payment refund wrong plan",
    "recharge": "recharge failed balance deducted upi wallet pending top-up",
}
filler = "i my the is not please help since yesterday sir".split()
texts, labels = [], []
for label, words in topics.items():
    vocab = words.split()
    for _ in range(200):
        n = rng.integers(5, 12)
        texts.append(" ".join(rng.choice(vocab, n // 2).tolist() + rng.choice(filler, n - n // 2).tolist()))
        labels.append(label)

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, stratify=labels, random_state=42)
pipe = Pipeline([("tfidf", TfidfVectorizer()), ("nb", MultinomialNB())])
search = GridSearchCV(pipe, {"nb__alpha": [0.01, 0.1, 0.5, 1.0]}, cv=5, scoring="f1_macro").fit(X_train, y_train)
print("Best alpha:", search.best_params_["nb__alpha"])
print(classification_report(y_test, search.predict(X_test), digits=3))

nb, vec = search.best_estimator_["nb"], search.best_estimator_["tfidf"]
vocab = np.array(vec.get_feature_names_out())
for k, cls in enumerate(nb.classes_):
    print(cls, "->", ", ".join(vocab[np.argsort(nb.feature_log_prob_[k])[-4:]]))`,
    output: 'Prints the CV-chosen alpha, a classification report with near-perfect precision/recall for the three complaint types, and the four most indicative words for each class.',
    pitfalls: [
      "Fitting the vectorizer on all data before splitting (vocabulary leakage) — keep it in the Pipeline.",
      "Passing standardized (negative) features.",
      "Judging on accuracy when categories are imbalanced — use macro-F1.",
    ],
    related: ['naive-bayes', 'complement-nb', 'bernoulli-nb', 'tf-idf', 'bag-of-words', 'linear-svm'],
    next: ['f1-score', 'metric-averaging'],
    nextText: 'Evaluate with macro-F1 for multi-class text, and compare against a linear SVM / logistic regression on TF-IDF.',
    mathConcepts: ['bayes-theorem', 'probability-distributions', 'mle', 'conditional-probability'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Each class is a multinomial distribution over features (words); score = log-prior + Σ count × log word-probability.',
      dataTypes: 'Non-negative counts or TF-IDF (sparse text)',
      dataRequirements: 'Works with a few hundred documents; scales to millions',
      scaling: 'not-needed',
      scalingNote: 'Requires non-negative inputs; standard scaling would create negatives and break it.',
      assumptions: ['Word occurrences independent given the class', 'Count-like, non-negative features'],
      hyperparams: [
        ['alpha', 'Smoothing. Too small → over-confident and unstable on rare words; too large → all classes look alike. Try 0.01–1.'],
        ['fit_prior', 'Learn class priors (True) or use uniform priors'],
      ],
      complexity: 'Training O(nnz) (non-zero entries); prediction O(K·nnz)',
      overfitting: 'Low',
      evaluation: 'Macro-F1 / accuracy with stratified CV; per-class report',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.naive_bayes.MultinomialNB',
    },
  },

  'bernoulli-nb': {
    summary: 'Naive Bayes for binary features: models whether each feature is present or absent — and explicitly penalizes missing expected features.',
    simple: "Bernoulli NB only cares whether a word (or flag) is present, not how many times it appears. Unlike Multinomial NB, it also uses absence as evidence: if spam emails almost always contain 'unsubscribe' and this email does not, that counts against spam.",
    why: "For short texts (SMS, tweets, search queries) and yes/no feature sets (survey answers, symptom checklists, app permissions), presence/absence carries most of the information, and modelling absence explicitly often helps.",
    how: [
      "Binarize features (binarize=0.0 turns any positive count into 1).",
      "For each class k and feature j, estimate pₖⱼ = P(xⱼ = 1 | k) with smoothing.",
      "Score: log P(k) + Σⱼ [xⱼ·log pₖⱼ + (1 − xⱼ)·log(1 − pₖⱼ)] — absent features contribute too.",
      "Pick the class with the highest score.",
    ],
    whenToUse: [
      "Short texts where words rarely repeat",
      "Binary/boolean feature sets (checklists, flags, permissions)",
      "Small datasets needing a fast baseline",
    ],
    whenToAvoid: [
      "Long documents where word frequency matters (use Multinomial NB)",
      "Continuous features (use Gaussian NB)",
    ],
    pros: [
      "Uses absence as evidence",
      "Very fast, low memory, partial_fit support",
      "Good on short texts and binary data",
    ],
    cons: [
      "Throws away count information",
      "Independence and calibration issues as with all NB",
      "Absence evidence can hurt with very large vocabularies (every missing word contributes)",
    ],
    math: {
      formulas: [
        { label: 'Bernoulli likelihood', tex: String.raw`P(x\mid y=k)=\prod_{j=1}^{p}p_{kj}^{\,x_j}\,(1-p_{kj})^{1-x_j}` },
      ],
      symbols: [
        ['x_j', '1 if feature j is present, 0 if absent'],
        ['p_{kj}', 'probability that feature j is present in class k (smoothed)'],
      ],
      notes: 'The (1 − xⱼ) term is what distinguishes it from Multinomial NB: missing features change the score.',
    },
    example: "A health-insurance helpline triages callers using a 30-question yes/no symptom checklist into 'self-care', 'tele-consult' or 'urgent'. Bernoulli NB trained on 4,000 nurse-labelled calls gets 84% accuracy. The absence of 'fever' correctly lowers the probability of an infection-related tele-consult.",
    code: String.raw`import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(42)
spam = "win free cash prize claim offer now".split()
ham = "hi are we meeting at lunch call me later".split()
shared = "ok today the you".split()
def sms(words):
    return " ".join(rng.choice(words + shared, size=rng.integers(3, 7)))
texts = [sms(spam) for _ in range(250)] + [sms(ham) for _ in range(250)]
texts = [t + " " + rng.choice(spam + ham) for t in texts]          # a bit of noise
y = np.r_[np.ones(250), np.zeros(250)]

bnb = make_pipeline(CountVectorizer(binary=True), BernoulliNB(alpha=1.0))
mnb = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
for name, m in [("BernoulliNB", bnb), ("MultinomialNB", mnb)]:
    print(f"{name:13s} CV F1 = {cross_val_score(m, texts, y, cv=5, scoring='f1').mean():.3f}")`,
    output: 'Prints CV F1 ≈ 0.97–0.98 for both Bernoulli NB and Multinomial NB on short synthetic SMS messages — on very short texts, where words rarely repeat, presence/absence carries almost all the information.',
    pitfalls: [
      "Passing raw continuous values — they are binarized at 0 by default, which may be meaningless.",
      "Using it for long documents where repetition carries information.",
    ],
    related: ['naive-bayes', 'multinomial-nb', 'boolean-features', 'bag-of-words', 'bernoulli-distribution'],
    next: ['f1-score', 'naive-bayes'],
    nextText: 'Evaluate with F1 and compare to Multinomial NB on the same split.',
    mathConcepts: ['bernoulli-distribution', 'bayes-theorem', 'mle', 'conditional-probability'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Each feature is an independent yes/no (Bernoulli) variable per class; presence and absence both contribute.',
      dataTypes: 'Binary / boolean features; binarized text',
      dataRequirements: 'Works with very small data',
      scaling: 'not-needed',
      scalingNote: 'Features are binarized; scale is irrelevant.',
      assumptions: ['Binary features', 'Conditional independence given the class'],
      hyperparams: [
        ['alpha', 'Smoothing; too small → extreme probabilities for rare features; too large → weak evidence'],
        ['binarize', 'Threshold for converting values to 0/1 (None if already binary)'],
      ],
      complexity: 'Training O(n·p); prediction O(K·p)',
      overfitting: 'Low',
      evaluation: 'F1 / accuracy with stratified CV',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.naive_bayes.BernoulliNB',
    },
  },

  'complement-nb': {
    summary: 'A Multinomial NB variant that learns word statistics from all OTHER classes (the complement), making it more robust on imbalanced text data.',
    simple: "Ordinary Multinomial NB learns what each class looks like from that class's own documents, so small classes get noisy estimates and are under-predicted. Complement NB flips the question: for each class, it learns what the documents NOT in that class look like, which uses far more data. It then picks the class whose complement fits the document worst.",
    why: "Real text datasets are imbalanced: 70% of tickets are 'general enquiry' and 2% are 'legal complaint'. Complement NB corrects Multinomial NB's bias towards big classes and often matches much heavier models on text classification benchmarks.",
    how: [
      "For each class k, count word occurrences in all documents NOT in class k (the complement).",
      "Estimate smoothed complement word probabilities θ̃ₖⱼ and convert them to weights wₖⱼ = log θ̃ₖⱼ (optionally normalized with norm=True).",
      "Score a document by Σⱼ xⱼ·wₖⱼ and choose the class with the LOWEST complement match (sklearn handles the sign for you).",
      "Typically used on TF-IDF features.",
    ],
    whenToUse: [
      "Imbalanced multi-class text classification",
      "As a drop-in improvement over Multinomial NB",
    ],
    whenToAvoid: [
      "Non-count / continuous features",
      "Binary tasks with balanced classes (little gain over Multinomial NB)",
    ],
    pros: [
      "More robust to class imbalance than Multinomial NB",
      "Same speed and simplicity",
      "Often competitive with linear SVMs on text",
    ],
    cons: [
      "Probabilities are not meaningful (it is a scoring rule)",
      "Same independence assumption",
    ],
    math: {
      formulas: [
        { label: 'Complement word probability', tex: String.raw`\tilde\theta_{kj}=\frac{\alpha+\sum_{i:\,y_i\ne k}x_{ij}}{\alpha V+\sum_{i:\,y_i\ne k}\sum_{l}x_{il}}` },
        { label: 'Decision rule', tex: String.raw`\hat y=\arg\min_k\ \sum_j x_j\log\tilde\theta_{kj}` },
      ],
      symbols: [
        [String.raw`\tilde\theta_{kj}`, 'probability of word j in documents NOT of class k'],
        ['x_{ij}', 'count / TF-IDF of word j in document i'],
        [String.raw`\alpha`, 'smoothing'],
        ['V', 'vocabulary size'],
      ],
      notes: 'Using the complement means every class’s parameters are estimated from (almost) the whole dataset, which removes much of the bias towards large classes.',
    },
    example: "An e-governance grievance portal receives 40,000 complaints per month across 18 departments, and the smallest department gets only 1% of them. Switching from Multinomial NB to Complement NB raises macro-F1 from 0.61 to 0.70, mostly through better recall on the small departments, so fewer complaints are misrouted.",
    code: String.raw`import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

rng = np.random.default_rng(42)
depts = {
    "water": ("pipe leak supply tanker water pressure", 600),
    "roads": ("pothole road repair traffic signal footpath", 300),
    "power": ("electricity outage transformer meter voltage", 80),
    "legal": ("notice court encroachment property dispute", 30),
}
generic = "please resolve issue urgent ward area complaint since week".split()
texts, y = [], []
for dept, (words, n) in depts.items():
    for _ in range(n):
        w = rng.choice(words.split(), 1).tolist() + rng.choice(generic, 6).tolist()
        if rng.random() < 0.3:                      # citizens often mention another dept's words too
            other = depts[rng.choice([d for d in depts if d != dept])][0].split()
            w.append(rng.choice(other))
        texts.append(" ".join(w)); y.append(dept)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, clf in [("MultinomialNB", MultinomialNB(alpha=1.0)), ("ComplementNB", ComplementNB(alpha=1.0))]:
    f1 = cross_val_score(make_pipeline(TfidfVectorizer(), clf), texts, y, cv=cv, scoring="f1_macro").mean()
    print(f"{name:13s} macro-F1 = {f1:.3f}")`,
    output: 'Prints the cross-validated macro-F1 on an imbalanced 4-department complaint dataset: about 0.46 for Multinomial NB (it almost never predicts the tiny classes) versus about 0.81 for Complement NB.',
    pitfalls: [
      "Using predict_proba outputs as probabilities.",
      "Evaluating with accuracy on imbalanced data — use macro-F1 or balanced accuracy.",
    ],
    related: ['multinomial-nb', 'naive-bayes', 'class-imbalance-visualization', 'metric-averaging', 'tf-idf'],
    next: ['metric-averaging', 'f1-score'],
    nextText: 'Compare with macro-averaged F1 so the small classes count.',
    mathConcepts: ['bayes-theorem', 'probability-distributions', 'mle'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Multinomial NB estimated on each class’s complement; choose the class whose complement fits the document worst.',
      dataTypes: 'Non-negative counts / TF-IDF (text)',
      dataRequirements: 'Hundreds+ documents; designed for imbalanced classes',
      scaling: 'not-needed',
      scalingNote: 'Needs non-negative count-like inputs; no scaling.',
      assumptions: ['Conditional independence of words', 'Non-negative count features'],
      hyperparams: [
        ['alpha', 'Smoothing; tune 0.01–1'],
        ['norm', 'Second weight normalization (sometimes helps on long documents)'],
      ],
      complexity: 'Training O(nnz); prediction O(K·nnz)',
      overfitting: 'Low',
      evaluation: 'Macro-F1 / balanced accuracy with stratified CV',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.naive_bayes.ComplementNB',
    },
  },

  'categorical-nb': {
    summary: 'Naive Bayes for categorical features: estimates the frequency of each category value within each class.',
    simple: "Categorical NB is for columns such as 'city', 'payment method' or 'device type'. For each class it counts how often each category appears — for example, 'COD' appears in 60% of returned orders but 25% of kept orders — and multiplies these frequencies together, naive-Bayes style. There is no need for one-hot encoding; just give each category an integer code.",
    why: "With purely categorical data, one-hot encoding plus logistic regression can create thousands of sparse columns. Categorical NB models each column directly, is tiny and fast, and works well on small datasets.",
    how: [
      "Encode each categorical column as integers 0 … (number of categories − 1) with OrdinalEncoder.",
      "For each class k, feature j and category c, estimate P(xⱼ = c | k) = (count + α) / (class count + α·number of categories of j).",
      "Score: log P(k) + Σⱼ log P(xⱼ | k); pick the best class.",
      "Set min_categories (or use handle_unknown in the encoder) so categories unseen in training do not crash prediction.",
    ],
    whenToUse: [
      "Datasets dominated by categorical features (demographics, product attributes, survey answers)",
      "Small data needing a quick, interpretable baseline",
    ],
    whenToAvoid: [
      "Continuous features (bin them or use Gaussian NB / other models)",
      "Very high-cardinality categories with few samples each (estimates are noisy)",
      "Interactions between categories that drive the outcome (use trees / CatBoost)",
    ],
    pros: [
      "No one-hot encoding required",
      "Very fast, compact, interpretable frequency tables",
      "Handles multi-class naturally",
    ],
    cons: [
      "Ignores order in ordinal categories",
      "Independence assumption; poor calibration",
      "Unseen categories need special handling",
    ],
    math: {
      formulas: [
        { label: 'Smoothed category likelihood', tex: String.raw`P(x_j=c\mid y=k)=\frac{N_{kjc}+\alpha}{N_k+\alpha\,n_j}` },
      ],
      symbols: [
        ['N_{kjc}', 'number of class-k rows where feature j equals category c'],
        ['N_k', 'number of class-k rows'],
        ['n_j', 'number of categories of feature j'],
        [String.raw`\alpha`, 'smoothing'],
      ],
      notes: 'This is just a smoothed frequency table per feature and class.',
    },
    example: "An online fashion store predicts whether an order will be returned from purely categorical fields: payment mode (COD/UPI/card), city tier, product category, size bucket and first-order flag. Categorical NB trained on 30,000 orders gives ROC-AUC 0.72. Flagged COD orders get a 'confirm via WhatsApp' step, cutting returns by 9%.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

rng = np.random.default_rng(42)
n = 3000
df = pd.DataFrame({
    "payment": rng.choice(["COD", "UPI", "card"], n, p=[0.4, 0.45, 0.15]),
    "city_tier": rng.choice(["tier1", "tier2", "tier3"], n),
    "category": rng.choice(["kurta", "jeans", "saree", "shoes"], n),
    "first_order": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
})
# Return probability depends on payment mode and first-order flag
p = 0.08 + 0.20 * (df.payment == "COD") + 0.10 * (df.first_order == "yes") + 0.05 * (df.category == "shoes")
y = (rng.random(n) < p).astype(int)

model = make_pipeline(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                      CategoricalNB(alpha=1.0, min_categories=5))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"CV ROC-AUC = {cross_val_score(model, df, y, cv=cv, scoring='roc_auc').mean():.3f}")

model.fit(df, y)
nb, enc = model[-1], model[0]
pay = list(enc.categories_[0])
print("P(payment | returned):", dict(zip(pay, np.exp(nb.feature_log_prob_[0][1][:3]).round(2))))
print("P(payment | kept):    ", dict(zip(pay, np.exp(nb.feature_log_prob_[0][0][:3]).round(2))))`,
    output: 'Prints a CV ROC-AUC around 0.65–0.70, then the learned payment-mode frequency tables showing COD is far more common among returned orders than kept ones.',
    pitfalls: [
      "Passing one-hot encoded columns — use ordinal integer codes instead.",
      "Crashing on unseen categories at prediction time — set handle_unknown in the encoder and min_categories in the model (the unknown_value of −1 still needs mapping to a valid code in production).",
      "Using it on continuous features without binning.",
    ],
    related: ['naive-bayes', 'categorical-features', 'ordinal-encoding', 'catboost', 'one-hot-encoding'],
    next: ['roc-auc', 'naive-bayes'],
    nextText: 'Evaluate with ROC-AUC and compare against CatBoost or one-hot logistic regression.',
    mathConcepts: ['bayes-theorem', 'conditional-probability', 'mle', 'probability-distributions'],
    algo: {
      tasks: ['classification'],
      family: 'probabilistic',
      principle: 'Per-class frequency tables of each categorical feature, combined with Bayes’ rule under independence.',
      dataTypes: 'Categorical features encoded as integers',
      dataRequirements: 'Enough rows per category per class (≈ 5+) for stable frequencies',
      scaling: 'not-needed',
      scalingNote: 'Inputs are category codes, not magnitudes.',
      assumptions: ['Features conditionally independent given the class', 'Categories seen in training (or handled explicitly)'],
      hyperparams: [
        ['alpha', 'Smoothing; larger values help rare categories but blur real differences'],
        ['min_categories', 'Reserve slots for categories that may appear later'],
      ],
      complexity: 'Training O(n·p); prediction O(K·p)',
      overfitting: 'Low; rare categories can be noisy',
      evaluation: 'ROC-AUC / F1 with stratified CV',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.naive_bayes.CategoricalNB',
    },
  },

  // ───────────────────────────── Distance & kernel methods ─────────────────────────────
  knn: {
    summary: 'K-Nearest Neighbors: predicts from the k most similar training examples — majority vote for classification, average for regression.',
    simple: "KNN has no real training step; it simply remembers all the training data. To predict for a new point, it finds the k closest stored points (usually by straight-line distance) and lets them decide. For classification they vote on the class; for regression it averages their values. 'Tell me who your neighbours are and I'll tell you who you are.'",
    why: "Some patterns are easiest to express as 'similar things behave similarly' — similar houses have similar prices, similar customers buy similar products. KNN captures arbitrarily shaped, local patterns without assuming any formula, which makes it a useful non-linear baseline and the basis of recommendation ('customers like you') and imputation (KNNImputer).",
    how: [
      "Store the scaled training data (fit just memorizes it, optionally building a KD-tree or ball-tree index for fast search).",
      "For a new point, compute its distance to the training points — Euclidean by default (Minkowski with p = 2); p = 1 gives Manhattan distance.",
      "Select the k nearest neighbours.",
      "Classification (KNeighborsClassifier): majority vote; predict_proba is the share of neighbours in each class.",
      "Regression (KNeighborsRegressor): average of the neighbours' targets.",
      "With weights='distance', closer neighbours count more (weight = 1/distance).",
      "Choose k by CV. Small k (1–3) gives jagged boundaries that follow noise (overfitting, high variance); large k gives over-smoothed predictions that drift towards the majority class / global mean (underfitting, high bias). Odd k avoids ties in binary voting.",
    ],
    whenToUse: [
      "Small-to-medium datasets (up to ~100k rows) with a few dozen numeric features",
      "Irregular, local decision boundaries",
      "A quick non-parametric baseline; similarity-based recommendations; explaining a prediction with 'these 5 similar cases'",
    ],
    whenToAvoid: [
      "High-dimensional data (> ~30–50 features): distances become similar for all points (curse of dimensionality)",
      "Very large datasets with tight latency limits — every prediction searches the training set",
      "Many irrelevant or unscaled features",
      "Mostly categorical data without a meaningful distance",
    ],
    pros: [
      "Simple, no training time, no assumptions about the data shape",
      "Naturally multi-class; handles both classification and regression",
      "Adapts instantly to new data (just add points)",
      "Predictions are explainable by showing the neighbours",
    ],
    cons: [
      "Slow and memory-hungry at prediction time (stores all data)",
      "Requires feature scaling; sensitive to irrelevant features",
      "Suffers from the curse of dimensionality",
      "Struggles with imbalanced classes (the majority dominates votes)",
      "Cannot extrapolate beyond the range of the training targets (regression)",
    ],
    math: {
      formulas: [
        { label: 'Minkowski distance', tex: String.raw`d(x,x')=\Big(\sum_{j=1}^{p}|x_j-x'_j|^{q}\Big)^{1/q}\quad(q=2:\ \text{Euclidean})` },
        { label: 'Classification (majority vote)', tex: String.raw`\hat y=\arg\max_{c}\ \sum_{i\in N_k(x)} w_i\,\mathbb 1[y_i=c]` },
        { label: 'Regression (weighted average)', tex: String.raw`\hat y=\frac{\sum_{i\in N_k(x)} w_i\,y_i}{\sum_{i\in N_k(x)} w_i}` },
      ],
      symbols: [
        ['N_k(x)', 'the k training points nearest to x'],
        ['w_i', 'neighbour weight: 1 (uniform) or 1/d(x, xᵢ) (distance)'],
        ['q', "Minkowski power (sklearn's p parameter): 1 = Manhattan, 2 = Euclidean"],
        [String.raw`\mathbb 1[\cdot]`, 'indicator: 1 if true, 0 otherwise'],
      ],
      notes: 'Distances add up squared differences across features, so a feature in ₹ lakhs completely drowns one measured in years unless you standardize.',
    },
    example: "A used-car platform in Ahmedabad estimates resale prices from age, kilometres driven, engine cc and brand tier for 9,000 listings. KNN regression with k = 7 and distance weights gives MAE ₹38,000, and each estimate comes with the 7 most similar recently sold cars — sellers trust 'cars like yours sold for…'. The same team uses KNeighborsClassifier to tag listings as 'likely to sell within 15 days' (F1 0.74).",
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error

# ---------- Classification ----------
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
clf = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
grid = {"knn__n_neighbors": [1, 3, 5, 9, 15, 25, 51], "knn__weights": ["uniform", "distance"]}
cs = GridSearchCV(clf, grid, cv=5, scoring="f1").fit(X_tr, y_tr)
print("Classifier best params:", cs.best_params_)
print(f"Test F1 = {f1_score(y_te, cs.predict(X_te)):.3f}, "
      f"ROC-AUC = {roc_auc_score(y_te, cs.predict_proba(X_te)[:, 1]):.3f}")

# Why scaling matters
raw = KNeighborsClassifier(n_neighbors=cs.best_params_["knn__n_neighbors"]).fit(X_tr, y_tr)
print(f"Same k WITHOUT scaling: F1 = {f1_score(y_te, raw.predict(X_te)):.3f}")

# ---------- Regression ----------
Xr, yr = load_diabetes(return_X_y=True)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=42)
reg = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())])
rs = GridSearchCV(reg, {"knn__n_neighbors": [1, 5, 10, 20, 40], "knn__weights": ["uniform", "distance"]},
                  cv=5, scoring="neg_mean_absolute_error").fit(Xr_tr, yr_tr)
print("Regressor best params:", rs.best_params_)
print(f"Test MAE = {mean_absolute_error(yr_te, rs.predict(Xr_te)):.1f}")
for k in [1, 20, 200]:
    m = Pipeline([("s", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=k))]).fit(Xr_tr, yr_tr)
    print(f"  k={k:3d}: train MAE={mean_absolute_error(yr_tr, m.predict(Xr_tr)):5.1f}  "
          f"test MAE={mean_absolute_error(yr_te, m.predict(Xr_te)):5.1f}")`,
    output: 'Prints the best k and weighting for the classifier with test F1 ≈ 0.97 and ROC-AUC ≈ 0.99, a lower F1 (≈ 0.96) for the same k without scaling, then the best regressor settings with test MAE ≈ 43, and a table showing k = 1 (train MAE 0, high test MAE = overfitting) versus k = 200 (both errors high = underfitting).',
    pitfalls: [
      "Forgetting to scale features — the largest-unit feature decides everything.",
      "Choosing k by training accuracy (k = 1 always scores 100% on training data).",
      "Using KNN on hundreds of features without dimensionality reduction.",
      "Ignoring prediction latency: it grows with the training set size.",
      "Imbalanced classes — consider weights='distance', resampling or threshold tuning on predict_proba.",
    ],
    related: ['svm', 'kernel-svm', 'knn-imputation', 'standard-scaler', 'dimensionality-reduction-overview', 'bias-variance-tradeoff'],
    next: ['hyperparameter-tuning', 'validation-curves'],
    nextText: 'Tune k (and the weighting) with cross-validation; a validation curve over k shows the bias–variance trade-off clearly.',
    mathConcepts: ['norms', 'bias-variance-tradeoff', 'model-complexity', 'central-tendency'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'instance',
      principle: 'Lazy learning: store the data, then predict from the k closest training points (vote or average).',
      dataTypes: 'Numerical (scaled); categorical only with a suitable distance or after encoding',
      dataRequirements: 'Small–medium n (≤ ~100k) and low-to-moderate p (≤ ~30)',
      scaling: 'required',
      scalingNote: 'Distances sum differences across features; unscaled features with large ranges dominate the neighbour search.',
      assumptions: ['Nearby points (in the chosen distance) have similar targets', 'All features are relevant and comparably scaled'],
      hyperparams: [
        ['n_neighbors (k)', 'Too small → noisy, jagged boundary, overfits; too large → over-smoothed, biased towards the majority/mean. Tune by CV (often 5–30).'],
        ['weights', "'uniform' or 'distance' (closer neighbours count more)"],
        ['p / metric', 'Distance: p=2 Euclidean, p=1 Manhattan; cosine for text-like data'],
        ['algorithm', "'auto', 'kd_tree', 'ball_tree', 'brute' — speed only, not accuracy"],
      ],
      complexity: 'Training O(1) (or O(n log n) to build a tree index); prediction O(n·p) brute force per query, faster with trees in low dimensions',
      overfitting: 'High for small k; reduced by larger k and good feature selection',
      evaluation: 'Classification: F1 / ROC-AUC with stratified CV; Regression: MAE / RMSE with K-Fold CV; validation curve over k',
      trainSpeed: 5, predictSpeed: 2, interpretability: 3,
      library: 'sklearn.neighbors.KNeighborsClassifier / KNeighborsRegressor',
    },
  },

  svm: {
    summary: 'Support Vector Machines: maximum-margin models — SVC for classification and SVR (ε-insensitive tube) for regression — with optional kernels for non-linearity.',
    simple: "An SVM classifier (SVC) draws the boundary that leaves the widest possible gap ('margin') between classes. Only the closest points, called support vectors, determine it. SVR is the regression version: it fits a tube of width ε around a function, ignores errors inside the tube, and penalizes points outside it. Both can use kernels to bend the boundary or function into curves.",
    why: "Maximizing the margin is a principled way to generalize well. Before deep learning and boosted trees took over, SVMs were the top performers on many problems, and they remain excellent on small-to-medium, high-dimensional, clean numeric datasets (bio-signals, spectra, text) where trees overfit and there is not enough data for neural networks.",
    how: [
      "SVC: find w, b so that the classes are separated by the widest margin, allowing some violations with slack variables ξᵢ and penalty C (soft margin).",
      "Only the points on or inside the margin (support vectors) get non-zero weight in the solution; the rest could be deleted without changing the model.",
      "SVR: fit f(x) = w·x + b with the ε-insensitive loss — errors smaller than ε cost nothing, larger errors cost linearly — while keeping w small (flat).",
      "The problem is usually solved in its dual form, where data appears only through dot products xᵢ·xⱼ. Replacing these with a kernel K(xᵢ, xⱼ) gives non-linear SVMs (see Kernel SVM).",
      "Prediction: f(x) = Σᵢ αᵢyᵢK(xᵢ, x) + b over the support vectors; the sign gives the class (SVC) or the value is the prediction (SVR).",
      "Tune C (and ε for SVR, gamma for the RBF kernel) with cross-validation on standardized features.",
      "Probabilities: SVC(probability=True) adds internal Platt scaling with 5-fold CV (slower); otherwise use decision_function for ranking.",
    ],
    whenToUse: [
      "Small-to-medium datasets (up to ~10–50k rows) with numeric features",
      "High-dimensional data with fewer samples than features (text, genomics, spectra)",
      "Clear margins between classes; regression where small errors are acceptable (SVR's ε tube)",
    ],
    whenToAvoid: [
      "Large datasets (> ~100k rows) with kernel SVC/SVR — training time grows between n² and n³ (use LinearSVC / boosting)",
      "Heavy class overlap and noise",
      "When calibrated probabilities or easy interpretation are required",
      "Mixed-type tabular data with missing values (trees are easier)",
    ],
    pros: [
      "Strong generalization from the max-margin principle",
      "Effective in high dimensions; memory-efficient (support vectors only)",
      "Kernels give flexible non-linear models with few hyperparameters",
      "SVR's ε tube is robust to small noise",
    ],
    cons: [
      "Slow to train on large n",
      "Requires careful scaling and C/gamma/ε tuning",
      "No native probabilities; hard to interpret with kernels",
      "Sensitive to noisy, overlapping classes",
    ],
    math: {
      formulas: [
        { label: 'SVC (soft margin) primal', tex: String.raw`\min_{w,b,\xi}\ \frac12\lVert w\rVert^2+C\sum_{i=1}^{n}\xi_i\quad\text{s.t. } y_i(w^\top\phi(x_i)+b)\ge 1-\xi_i,\ \xi_i\ge 0` },
        { label: 'SVR ε-insensitive objective', tex: String.raw`\min_{w,b}\ \frac12\lVert w\rVert^2+C\sum_{i=1}^{n}\max\big(0,\ |y_i-f(x_i)|-\varepsilon\big)` },
        { label: 'Decision / prediction function', tex: String.raw`f(x)=\sum_{i\in SV}\alpha_i y_i K(x_i,x)+b` },
      ],
      symbols: [
        ['w, b', 'hyperplane weights and bias'],
        [String.raw`\xi_i`, 'slack: how far point i violates the margin'],
        ['C', 'cost of violations (inverse regularization): large C = narrow margin / tight fit'],
        [String.raw`\varepsilon`, 'SVR tube half-width: errors below ε are ignored'],
        [String.raw`\alpha_i`, 'dual coefficients, non-zero only for support vectors (SV)'],
        [String.raw`K(x_i,x)`, 'kernel = dot product in a transformed space; linear kernel = xᵢ·x'],
        [String.raw`\phi(x)`, 'feature map implied by the kernel'],
      ],
      notes: 'Margin width = 2/‖w‖. Minimizing ‖w‖² maximizes the margin; C trades margin width against violations.',
    },
    example: "Classification: a diagnostics lab classifies 900 blood-sample spectra (400 wavelengths each) as normal/abnormal. An RBF SVC reaches 0.95 ROC-AUC, while random forest gets 0.89. Regression: a solar-power company predicts next-hour output (kW) of a 2 MW rooftop plant from irradiance, temperature and cloud cover on 6,000 hourly rows. SVR with ε = 5 kW ignores small sensor jitter and gets MAE 21 kW.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.metrics import roc_auc_score, classification_report, mean_absolute_error, r2_score

# ---------- SVC: classification ----------
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
svc = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf"))])
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]}
cs = GridSearchCV(svc, grid, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                  scoring="roc_auc").fit(X_tr, y_tr)
best = cs.best_estimator_
print("SVC best params:", cs.best_params_)
print(f"Test ROC-AUC = {roc_auc_score(y_te, best.decision_function(X_te)):.3f}")
print(f"Support vectors: {best[-1].n_support_.sum()} of {len(X_tr)} training rows")
print(classification_report(y_te, best.predict(X_te), digits=3))

# ---------- SVR: regression ----------
Xr, yr = make_regression(n_samples=600, n_features=8, noise=10, random_state=42)
yr = yr + 0.002 * yr ** 2                         # add mild non-linearity
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=42)
svr = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))])
rs = GridSearchCV(svr, {"svr__C": [10, 100, 1000], "svr__epsilon": [1, 5, 10], "svr__gamma": ["scale", 0.05]},
                  cv=5, scoring="neg_mean_absolute_error").fit(Xr_tr, yr_tr)
pred = rs.predict(Xr_te)
print("SVR best params:", rs.best_params_)
print(f"SVR test MAE = {mean_absolute_error(yr_te, pred):.1f}, R² = {r2_score(yr_te, pred):.3f}")`,
    output: 'Prints the best SVC C/gamma with test ROC-AUC ≈ 0.99, the number of support vectors (a minority of the training rows), and a classification report; then the best SVR C/epsilon/gamma with its test MAE and an R² above 0.9.',
    pitfalls: [
      "Not scaling features — the RBF kernel and margin depend on distances.",
      "Using SVC on 500k rows and waiting hours — use LinearSVC, SGDClassifier or boosting.",
      "Setting probability=True and then trusting predict_proba to agree with predict (they can disagree slightly).",
      "For SVR, forgetting that ε is in target units — scale it to your noise level (or scale y).",
      "Tuning C and gamma separately — they interact; search them together on log grids.",
    ],
    related: ['kernel-svm', 'linear-svm', 'knn', 'gaussian-process', 'standard-scaler', 'grid-search', 'one-class-svm'],
    next: ['grid-search', 'roc-auc'],
    nextText: 'Tune C, gamma (and ε for SVR) jointly with a grid or random search, then evaluate with ROC-AUC (SVC) or MAE/RMSE (SVR).',
    mathConcepts: ['dot-product', 'norms', 'loss-functions', 'l2-regularization', 'gradient-based-optimization'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'kernel',
      principle: 'Maximum-margin hyperplane (SVC) or flattest function within an ε-tube (SVR), defined only by support vectors; kernels allow non-linearity.',
      dataTypes: 'Numerical (scaled); text features; categorical after one-hot encoding',
      dataRequirements: 'Best for n up to ~10–50k rows; handles p > n well',
      scaling: 'required',
      scalingNote: 'The margin and RBF/polynomial kernels use distances or dot products, so features must share a scale.',
      assumptions: ['A (possibly kernel-transformed) separating boundary / smooth function exists', 'Reasonably clean labels'],
      hyperparams: [
        ['C', 'Too small → wide margin, underfits (SVR: very flat function); too large → tiny margin, fits noise, overfits. Search 10⁻²…10³.'],
        ['kernel', "'rbf' (default), 'linear', 'poly', 'sigmoid'"],
        ['gamma (RBF/poly)', 'Too small → nearly linear, underfits; too large → each point is an island, overfits'],
        ['epsilon (SVR)', 'Tube width in target units. Too small → many support vectors, fits noise; too large → ignores real signal'],
        ['class_weight (SVC)', "'balanced' for imbalanced classes"],
      ],
      complexity: 'Training between O(n²·p) and O(n³) (libsvm); prediction O(n_SV·p)',
      overfitting: 'Moderate — controlled by C, gamma and ε; risky with large C and gamma',
      evaluation: 'SVC: ROC-AUC (via decision_function), F1 with stratified CV. SVR: MAE / RMSE / R² with K-Fold CV',
      trainSpeed: 2, predictSpeed: 3, interpretability: 2,
      library: 'sklearn.svm.SVC / SVR (LinearSVC / LinearSVR for large linear problems)',
    },
  },

  'kernel-svm': {
    summary: 'SVM with a kernel (RBF, polynomial) that implicitly maps data into a higher-dimensional space, giving curved, non-linear decision boundaries.',
    simple: "Some data cannot be split by a straight line — for example, one class forming a ring around the other. The kernel trick imagines lifting the data into a higher dimension where a flat cut works, without ever computing those extra coordinates. The SVM only needs a similarity score between pairs of points (the kernel), and the boundary looks curved back in the original space.",
    why: "A linear SVM can only draw straight lines. Manually engineering x², x·y, … features is tedious and explodes in size. Kernels give a flexible, non-linear, max-margin model with just two main knobs (C and gamma) and no explicit feature expansion.",
    how: [
      "Choose a kernel K(x, x′) measuring similarity: RBF (Gaussian) exp(−γ‖x − x′‖²) is the default; polynomial (γx·x′ + r)ᵈ; linear x·x′.",
      "The dual SVM problem uses data only through dot products, so replace each dot product with K — this is the 'kernel trick'. RBF corresponds to an infinite-dimensional feature space.",
      "Solve for dual coefficients αᵢ (sklearn's libsvm uses SMO); points with αᵢ > 0 are the support vectors.",
      "Predict with f(x) = Σ αᵢyᵢK(xᵢ, x) + b: the new point's similarity to each support vector, weighted.",
      "gamma sets the reach of each support vector. Small gamma means far reach and smooth, almost linear boundaries; large gamma means tiny bubbles around each point (overfitting).",
      "C trades margin width against training errors; tune C and gamma together on a log grid (e.g. C ∈ 10⁻¹…10³, gamma ∈ 10⁻⁴…10¹).",
    ],
    whenToUse: [
      "Non-linear boundaries on small-to-medium numeric data (< ~20k rows)",
      "Data with few, well-scaled features and complex geometry (rings, spirals, clusters)",
      "When boosted trees overfit a small dataset",
    ],
    whenToAvoid: [
      "Large n (training time and kernel memory grow quadratically or worse)",
      "Need for interpretability (there are no feature coefficients)",
      "Tabular data with many categorical features and missing values (trees are better)",
    ],
    pros: [
      "Very flexible non-linear boundaries with only 2–3 hyperparameters",
      "Max-margin principle generalizes well on small data",
      "Works well in moderately high dimensions",
    ],
    cons: [
      "Training is O(n²)–O(n³); kernel cache uses lots of memory",
      "Very sensitive to C and gamma; requires scaling",
      "Black box; no native probabilities",
    ],
    math: {
      formulas: [
        { label: 'RBF (Gaussian) kernel', tex: String.raw`K(x,x')=\exp\!\big(-\gamma\lVert x-x'\rVert^2\big)` },
        { label: 'Polynomial kernel', tex: String.raw`K(x,x')=(\gamma\,x^\top x'+r)^{d}` },
        { label: 'Dual problem', tex: String.raw`\max_{\alpha}\ \sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i,x_j)\quad\text{s.t. }0\le\alpha_i\le C,\ \sum_i\alpha_i y_i=0` },
      ],
      symbols: [
        [String.raw`\gamma`, 'kernel width: larger = more local, wigglier boundary'],
        ['d, r', 'polynomial degree and constant (coef0)'],
        [String.raw`\alpha_i`, 'dual weight of training point i (0 for non-support vectors)'],
        ['C', 'upper bound on αᵢ — limits how much any single point can influence the boundary'],
      ],
      notes: "sklearn's gamma='scale' uses 1/(p·Var(X)), a sensible starting point on standardized data.",
    },
    example: "A cement plant classifies kiln states as 'stable' or 'about to choke' from 6 temperature and pressure sensors, using 4,000 labelled hours. The unstable states form a crescent-shaped region in sensor space. Linear SVM gets F1 0.62, while an RBF SVM with C = 10 and gamma = 0.3 gets 0.88, giving operators about 20 minutes of warning.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score

X, y = make_moons(n_samples=800, noise=0.25, random_state=42)    # crescent-shaped classes
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

for kernel in ["linear", "poly", "rbf"]:
    m = Pipeline([("s", StandardScaler()), ("svc", SVC(kernel=kernel, degree=3))]).fit(X_tr, y_tr)
    print(f"{kernel:6s} kernel: test F1 = {f1_score(y_te, m.predict(X_te)):.3f}")

pipe = Pipeline([("s", StandardScaler()), ("svc", SVC(kernel="rbf"))])
grid = {"svc__C": np.logspace(-1, 3, 5), "svc__gamma": np.logspace(-2, 2, 5)}
search = GridSearchCV(pipe, grid, cv=5, scoring="f1").fit(X_tr, y_tr)
print("Best:", {k: round(v, 3) for k, v in search.best_params_.items()},
      f"CV F1 = {search.best_score_:.3f}, test F1 = {f1_score(y_te, search.predict(X_te)):.3f}")

# Effect of gamma: train vs test accuracy
for g in [0.01, 1, 100]:
    m = Pipeline([("s", StandardScaler()), ("svc", SVC(C=1, gamma=g))]).fit(X_tr, y_tr)
    print(f"gamma={g:>6}: train acc={m.score(X_tr, y_tr):.3f}, test acc={m.score(X_te, y_te):.3f}")`,
    output: 'Prints test F1 ≈ 0.89 for the linear and polynomial kernels versus ≈ 0.95 for RBF, the best C/gamma from the grid search (test F1 ≈ 0.97), and a gamma table: 0.01 underfits (train 0.86 / test 0.90), 1 is balanced (0.95 / 0.97), and 100 overfits (train 0.98, test drops to about 0.92).',
    pitfalls: [
      "Searching C and gamma on linear grids or one at a time.",
      "Forgetting to scale — gamma then means different things for different features.",
      "Using polynomial kernels with high degree without scaling (numerical blow-up).",
      "Running kernel SVM on 1M rows — consider approximate kernels (Nystroem + LinearSVC) instead.",
    ],
    related: ['svm', 'linear-svm', 'kernel-pca', 'gaussian-process', 'knn', 'grid-search'],
    next: ['grid-search', 'f1-score'],
    nextText: 'Tune C and gamma together on a log grid, then evaluate F1 / ROC-AUC on the test set.',
    mathConcepts: ['dot-product', 'norms', 'loss-functions', 'model-complexity', 'overfitting'],
    algo: {
      tasks: ['classification', 'regression'],
      family: 'kernel',
      principle: 'Max-margin SVM in an implicit high-dimensional feature space defined by a kernel similarity function (the kernel trick).',
      dataTypes: 'Numerical (scaled), low-to-moderate dimension',
      dataRequirements: 'Small–medium n (≤ ~20k for comfortable training)',
      scaling: 'required',
      scalingNote: 'RBF and polynomial kernels depend on distances / dot products; unscaled features distort similarity.',
      assumptions: ['A smooth boundary exists in kernel space', 'Similar points (by kernel) share labels'],
      hyperparams: [
        ['C', 'Too small → over-smooth, underfits; too large → fits noise, overfits'],
        ['gamma', 'Too small → almost linear (underfits); too large → islands around points (overfits)'],
        ['kernel', "'rbf' default; 'poly' with degree/coef0 for polynomial interactions"],
        ['degree, coef0 (poly)', 'Higher degree = more flexible and less stable'],
      ],
      complexity: 'Training O(n²·p)–O(n³); memory O(n²) kernel cache; prediction O(n_SV·p)',
      overfitting: 'Moderate to high if C and gamma are too large; low when tuned',
      evaluation: 'F1 / ROC-AUC with stratified CV; validation curves over gamma and C',
      trainSpeed: 2, predictSpeed: 3, interpretability: 1,
      library: 'sklearn.svm.SVC(kernel="rbf" | "poly") / SVR',
    },
  },

  'gaussian-process': {
    summary: 'A Bayesian, kernel-based model that predicts a full probability distribution — mean plus uncertainty — for regression (GPR) and classification (GPC).',
    simple: "A Gaussian Process does not learn a fixed formula. It defines a probability distribution over smooth functions, described by a kernel that says 'points close together should have similar outputs'. After seeing the training data, it gives, for any new input, a best guess and an honest uncertainty band: narrow near the data, wide where it has no data. GPR does regression; GPC does classification with calibrated probabilities.",
    why: "In small-data settings — expensive lab experiments, sensor calibration, hyperparameter tuning (Bayesian optimization) — knowing how sure the model is matters as much as the prediction. GPs give principled uncertainty, learn their kernel hyperparameters from the data, and fit smooth functions very well with only tens to a few thousand points.",
    how: [
      "Choose a kernel (covariance function): RBF for smooth functions, Matern for rougher ones, plus WhiteKernel for noise, and ConstantKernel for overall scale. Kernels can be added and multiplied (e.g. trend + seasonality).",
      "Prior: any finite set of function values is jointly Gaussian with covariance given by the kernel matrix K.",
      "Fit: maximize the log marginal likelihood to learn the kernel hyperparameters (length-scale, noise level). This is automatic tuning and automatic Occam's razor.",
      "GPR prediction: the posterior is Gaussian with a closed-form mean and variance (formulas below); return_std=True gives the uncertainty.",
      "GPC: a latent GP is passed through a sigmoid (Laplace approximation in sklearn) to give class probabilities; multi-class uses one-vs-rest.",
      "Cost: inverting the n × n kernel matrix is O(n³) time and O(n²) memory — fine for ≤ ~5,000 rows, impractical beyond that.",
    ],
    whenToUse: [
      "Small datasets (≤ a few thousand rows) where uncertainty matters (experiments, calibration, risk)",
      "Smooth relationships in a few numeric dimensions",
      "Bayesian optimization / active learning (choose where to sample next)",
      "When calibrated probabilities on small data are needed (GPC)",
    ],
    whenToAvoid: [
      "More than ~10,000 rows (cubic cost)",
      "Many features (> ~20) or many categorical features — kernels lose meaning",
      "Discontinuous, threshold-like relationships (trees are better)",
    ],
    pros: [
      "Principled predictive uncertainty",
      "Kernel hyperparameters learned from data (marginal likelihood)",
      "Flexible, composable kernels encode domain knowledge (periodicity, trends)",
      "Excellent accuracy on small, smooth problems",
    ],
    cons: [
      "O(n³) training, O(n²) memory — does not scale",
      "Kernel choice matters; optimizer can get stuck in local optima (use n_restarts_optimizer)",
      "Hard to interpret beyond length-scales",
      "GPC is approximate and slower than GPR",
    ],
    math: {
      formulas: [
        { label: 'Prior', tex: String.raw`f(x)\sim\mathcal{GP}\big(0,\ k(x,x')\big),\qquad k_{\text{RBF}}(x,x')=\sigma_f^2\exp\!\Big(-\frac{\lVert x-x'\rVert^2}{2\ell^2}\Big)` },
        { label: 'Posterior mean (GPR)', tex: String.raw`\mu_*=k_*^\top\,(K+\sigma_n^2 I)^{-1}\,y` },
        { label: 'Posterior variance (GPR)', tex: String.raw`\sigma_*^2=k(x_*,x_*)-k_*^\top(K+\sigma_n^2 I)^{-1}k_*` },
      ],
      symbols: [
        ['K', 'n × n kernel matrix between training points'],
        ['k_*', 'vector of kernel values between the new point x* and the training points'],
        [String.raw`\ell`, 'length-scale: how far apart points must be before they stop influencing each other'],
        [String.raw`\sigma_f^2`, 'signal variance (overall vertical scale)'],
        [String.raw`\sigma_n^2`, 'noise variance (learned via WhiteKernel)'],
        [String.raw`\mu_*,\ \sigma_*^2`, 'predicted mean and variance at x*'],
      ],
      notes: 'Variance shrinks near training points (k* large) and returns to the prior variance far from data — that is the "honest uncertainty".',
    },
    example: "Regression: a specialty-chemicals firm in Vadodara optimizes reaction yield over temperature and catalyst concentration. Each experiment costs ₹1.5 lakh. A GPR on 25 runs predicts yield with uncertainty, and Bayesian optimization picks the next 8 runs where the upper confidence bound is highest, finding a 7% higher yield than the grid plan would have. Classification: a GPC on 300 labelled sensor windows gives calibrated 'machine fault' probabilities with wide uncertainty in unexplored operating regimes, prompting engineers to collect data there.",
    code: String.raw`import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import make_moons
from sklearn.metrics import mean_absolute_error

# ---------- GPR: regression with uncertainty ----------
rng = np.random.default_rng(42)
X = np.sort(rng.uniform(0, 10, 40)).reshape(-1, 1)            # 40 expensive experiments
y = np.sin(X[:, 0]) * 10 + 50 + rng.normal(0, 0.8, 40)          # yield %
kernel = C(10.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
gpr.fit(X_tr, y_tr)
print("Learned kernel:", gpr.kernel_)
mean, std = gpr.predict(X_te, return_std=True)
print(f"Test MAE = {mean_absolute_error(y_te, mean):.2f}, "
      f"95% interval coverage = {np.mean(np.abs(y_te - mean) <= 1.96 * std):.0%}")
for x_new in [5.0, 15.0]:                                         # inside vs far outside the data
    m, s = gpr.predict([[x_new]], return_std=True)
    print(f"x={x_new:>4}: prediction {m[0]:.1f} ± {1.96 * s[0]:.1f}")

# ---------- GPC: classification with probabilities ----------
Xc, yc = make_moons(n_samples=150, noise=0.25, random_state=42)
gpc = make_pipeline(StandardScaler(), GaussianProcessClassifier(1.0 * RBF(1.0), random_state=42))
print(f"GPC CV ROC-AUC = {cross_val_score(gpc, Xc, yc, cv=3, scoring='roc_auc').mean():.3f}")`,
    output: 'Prints the learned kernel (signal scale, length-scale near 1–2, small noise level), a test MAE around 0.6, interval coverage near 90%, a narrow interval at x = 5 (about ± 1.4, inside the data) versus a very wide one at x = 15 (about ± 24, extrapolation), and a GPC CV ROC-AUC around 0.95–0.98.',
    pitfalls: [
      "Running GPs on tens of thousands of rows — memory and time explode.",
      "Forgetting WhiteKernel (or alpha) on noisy data — the GP will interpolate the noise exactly.",
      "Not scaling inputs / not setting normalize_y=True — length-scales become meaningless.",
      "Using a single optimizer start (n_restarts_optimizer=0) and getting a poor local optimum.",
      "Trusting extrapolations: far from data, the mean falls back to the prior mean (often 0 or the target mean).",
    ],
    related: ['bayesian-ridge', 'svm', 'kernel-svm', 'bayesian-optimization', 'normal-distribution', 'active-learning'],
    next: ['bayesian-optimization', 'model-calibration'],
    nextText: 'See how GPs power Bayesian optimization for tuning, and check probability calibration for GPC.',
    mathConcepts: ['normal-distribution', 'bayes-theorem', 'matrix-inverse', 'covariance', 'mle'],
    algo: {
      tasks: ['regression', 'classification'],
      family: 'probabilistic',
      principle: 'Bayesian distribution over functions defined by a kernel; conditioning on data gives a predictive mean and variance.',
      dataTypes: 'Numerical (scaled), low dimension (≲ 20 features)',
      dataRequirements: 'Small data: tens to a few thousand rows',
      scaling: 'required',
      scalingNote: 'Stationary kernels (RBF, Matern) measure distances; features need comparable scales (or per-feature length-scales).',
      assumptions: ['The function is smooth as encoded by the kernel', 'Gaussian noise (GPR)', 'Stationarity for standard kernels'],
      hyperparams: [
        ['kernel', 'Shape of functions: RBF (very smooth), Matern (rougher), RationalQuadratic, ExpSineSquared (periodic); add WhiteKernel for noise'],
        ['length_scale (inside kernel)', 'Learned; if forced too small → wiggly overfit; too large → flat underfit'],
        ['alpha / WhiteKernel noise', 'Too small → interpolates noise; too large → over-smooth'],
        ['n_restarts_optimizer', 'More restarts → better chance of a good marginal-likelihood optimum'],
        ['normalize_y (GPR)', 'Centre/scale the target; usually True'],
      ],
      complexity: 'Training O(n³) time, O(n²) memory per optimizer step; prediction O(n) mean, O(n²) variance per point',
      overfitting: 'Low when hyperparameters are learned by marginal likelihood with a noise term; high if noise is forced to ~0',
      evaluation: 'GPR: MAE / RMSE plus interval coverage and negative log predictive density; GPC: ROC-AUC, log-loss / Brier score with CV',
      trainSpeed: 1, predictSpeed: 2, interpretability: 2,
      library: 'sklearn.gaussian_process.GaussianProcessRegressor / GaussianProcessClassifier',
    },
  },
};
