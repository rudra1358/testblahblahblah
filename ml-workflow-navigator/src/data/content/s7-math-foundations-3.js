// Stage 7 — Mathematics foundations, part 3: probability + statistical inference
export default {
  's7-prob': {
    summary: 'The mathematics of uncertainty — conditional probability, Bayes’ theorem, common distributions, likelihood-based estimation and the Central Limit Theorem.',
    simple: 'Real data is noisy and the future is uncertain, so models speak in probabilities: "this customer has a 23% chance of churning". Probability gives the rules for such statements, distributions describe typical patterns of randomness (coin flips, counts, bell curves), and MLE/MAP explain how models pick parameters that make the observed data most plausible.',
    next: ['conditional-probability'],
  },

  'conditional-probability': {
    summary: 'The probability of an event given that another event has happened — P(A | B) — the basis of classifiers and of precision/recall.',
    simple: 'Out of 1,000 app users, 200 used a coupon and 50 of those churned. The chance a user churns is unknown from this alone, but the chance a user churns *given* they used a coupon is 50/200 = 25%. Conditioning means "zoom into the rows where B is true and count A there". Every classifier is estimating P(class | features).',
    why: 'Business questions are almost always conditional: "probability of default given this credit profile", "probability of purchase given the user clicked an ad". Conditional probability is also what precision (P(actually positive | predicted positive)) and recall (P(predicted positive | actually positive)) mean — and confusing the two directions is one of the most common reasoning errors.',
    how: [
      'Restrict attention to the cases where B happened.',
      'Within them, compute the fraction where A also happened: P(A | B) = P(A and B) / P(B).',
      'Product rule: P(A and B) = P(A | B)·P(B).',
      'Independence: A and B are independent if P(A | B) = P(A) — knowing B tells you nothing about A.',
      'Law of total probability: P(A) = P(A | B)P(B) + P(A | not B)P(not B).',
      'Direction matters: P(A | B) is generally not equal to P(B | A).',
    ],
    whenToUse: [
      'Where you meet it in ML: every probabilistic classifier outputs P(y | x) (`predict_proba`)',
      'Naive Bayes multiplies conditional probabilities P(feature | class)',
      'Precision = P(y = 1 | ŷ = 1), recall = P(ŷ = 1 | y = 1), specificity = P(ŷ = 0 | y = 0)',
      'Association rules: confidence of "bread → butter" is P(butter | bread)',
      'Conditional independence assumptions in Naive Bayes and Markov models',
    ],
    whenToAvoid: [
      'Common misreading (the "prosecutor’s fallacy"): P(positive test | disease) is not P(disease | positive test)',
      'Limitation: estimates of P(A | B) for rare B rest on few rows and are noisy — use smoothing or more data',
      'Conditional ≠ causal: P(recovery | took medicine) can be high because healthier people chose the medicine',
    ],
    pros: ['Matches how business questions are phrased', 'Simple counting interpretation', 'Foundation of Bayes, Naive Bayes and evaluation metrics'],
    cons: ['Easy to reverse the direction by mistake', 'Sparse conditions give unreliable estimates'],
    math: {
      formulas: [
        { label: 'Definition', tex: String.raw`P(A\mid B) = \frac{P(A\cap B)}{P(B)},\quad P(B) > 0` },
        { label: 'Law of total probability', tex: String.raw`P(A) = P(A\mid B)P(B) + P(A\mid B^c)P(B^c)` },
        { label: 'Independence', tex: String.raw`A \perp B \iff P(A\mid B) = P(A) \iff P(A\cap B) = P(A)P(B)` },
      ],
      symbols: [
        [String.raw`P(A\mid B)`, 'probability of A given B'],
        [String.raw`P(A\cap B)`, 'probability that both A and B happen'],
        [String.raw`B^c`, 'complement: B does not happen'],
        [String.raw`\perp`, 'independent of'],
      ],
      notes: 'Coupon example: P(churn ∩ coupon) = 50/1000 = 0.05, P(coupon) = 0.2, so P(churn | coupon) = 0.05 / 0.2 = 0.25.',
    },
    example: 'A bank’s fraud model flags 1,000 transactions; 150 are truly fraudulent, so precision = P(fraud | flagged) = 15%. Of 200 frauds in total, 150 were flagged, so recall = P(flagged | fraud) = 75%. Same 150 transactions, two different conditional probabilities answering two different business questions.',
    code: String.raw`import pandas as pd
import numpy as np

rng = np.random.default_rng(42)
n = 10_000
coupon = rng.random(n) < 0.2
churn = np.where(coupon, rng.random(n) < 0.25, rng.random(n) < 0.10)
df = pd.DataFrame({"coupon": coupon, "churn": churn})

p_churn = df.churn.mean()
p_churn_given_coupon = df.loc[df.coupon, "churn"].mean()
p_coupon_given_churn = df.loc[df.churn, "coupon"].mean()
print(f"P(churn)          = {p_churn:.3f}")
print(f"P(churn | coupon) = {p_churn_given_coupon:.3f}")
print(f"P(coupon | churn) = {p_coupon_given_churn:.3f}  (different direction!)")
print(pd.crosstab(df.coupon, df.churn, normalize="index").round(3))

# Precision and recall are conditional probabilities
y_true = np.array([1, 1, 0, 0, 1, 0, 0, 1, 0, 0])
y_pred = np.array([1, 0, 1, 0, 1, 0, 0, 1, 1, 0])
print("precision P(y=1 | pred=1):", y_true[y_pred == 1].mean())
print("recall    P(pred=1 | y=1):", y_pred[y_true == 1].mean())`,
    output: 'Prints P(churn) ≈ 0.12, P(churn | coupon) ≈ 0.25 and the reversed P(coupon | churn) ≈ 0.4 (a different number), a row-normalised crosstab, then precision 0.6 and recall 0.75 computed as conditional probabilities.',
    pitfalls: [
      'Swapping P(A | B) and P(B | A).',
      'Treating conditional association as a causal effect.',
      'Estimating conditional probabilities from tiny subgroups without smoothing.',
    ],
    related: ['bayes-theorem', 'naive-bayes', 'precision', 'recall', 'association-rules', 'logistic-regression'],
    next: ['bayes-theorem'],
    nextText: 'Bayes’ theorem is the rule for flipping the direction of a conditional probability correctly.',
  },

  'bayes-theorem': {
    summary: 'A rule for updating beliefs with evidence: posterior ∝ likelihood × prior — it flips P(evidence | cause) into P(cause | evidence).',
    simple: 'A disease affects 1% of people. A test catches 99% of cases but also gives a false positive for 5% of healthy people. If you test positive, what is the chance you are sick? Out of 10,000 people: 100 are sick and 99 test positive; 9,900 are healthy and 495 test positive. So P(sick | positive) = 99 / (99 + 495) ≈ 17%, not 99%. Bayes’ theorem is this calculation written as a formula.',
    why: 'We usually know how evidence behaves given a cause (how often fraud transactions are at night) but need the reverse (how likely fraud is given a night transaction). Bayes’ theorem does the flip correctly by accounting for the base rate (prior). It powers Naive Bayes classifiers, Bayesian models and the "prior" view of regularization, and it explains why rare-event classifiers produce many false alarms.',
    how: [
      'Prior P(H): how likely the hypothesis is before seeing evidence (base rate).',
      'Likelihood P(E | H): how likely the evidence is if the hypothesis is true.',
      'Evidence P(E): overall probability of the evidence (total probability over all hypotheses).',
      'Posterior P(H | E) = P(E | H)·P(H) / P(E).',
      'For classification, compare posteriors across classes; P(E) is the same for all classes so it can be dropped when picking the max.',
      'Repeat as new evidence arrives — today’s posterior becomes tomorrow’s prior.',
    ],
    whenToUse: [
      'Where you meet it in ML: Naive Bayes (Gaussian, Multinomial, Bernoulli) classifies with P(class | features) ∝ P(features | class)·P(class)',
      'MAP estimation and Bayesian Ridge treat regularization as a prior on weights',
      'Bayesian optimisation (hyperparameter tuning) updates a belief about the score surface',
      'Interpreting alerts and screening tests where the positive class is rare (fraud, disease, defects)',
      'Adjusting predicted probabilities when class balance differs between training and production (prior shift)',
    ],
    whenToAvoid: [
      'Limitation: results depend on the prior — a poorly chosen prior biases the posterior, especially with little data',
      'Computing P(E) exactly is often intractable for complex models (needs approximations like MCMC)',
      'Common misreading: Naive Bayes’ "naive" independence assumption is a modelling shortcut, not part of Bayes’ theorem itself',
    ],
    pros: ['Combines prior knowledge with data in a principled way', 'Explains base-rate effects clearly', 'Gives full probability statements, not just point estimates'],
    cons: ['Prior choice can be subjective', 'Exact posteriors are often expensive', 'Easy to forget the base rate when reasoning informally'],
    math: {
      formulas: [
        { label: "Bayes' theorem", tex: String.raw`P(H\mid E) = \frac{P(E\mid H)\,P(H)}{P(E)}` },
        { label: 'Evidence (two hypotheses)', tex: String.raw`P(E) = P(E\mid H)P(H) + P(E\mid \neg H)P(\neg H)` },
        { label: 'Bayes classifier', tex: String.raw`\hat y = \arg\max_{c}\; P(\mathbf x\mid y=c)\,P(y=c)` },
      ],
      symbols: [
        ['H', 'hypothesis / cause (e.g. "is fraud", "has disease")'],
        ['E', 'evidence / observed data'],
        [String.raw`P(H)`, 'prior probability'],
        [String.raw`P(E\mid H)`, 'likelihood of the evidence under H'],
        [String.raw`P(H\mid E)`, 'posterior probability after seeing E'],
        [String.raw`\neg H`, 'H is false'],
        ['c', 'a class label'],
        [String.raw`\mathbf x`, 'feature vector'],
      ],
      notes: 'Test example: P(E) = 0.99·0.01 + 0.05·0.99 = 0.0594; posterior = 0.0099 / 0.0594 ≈ 0.167.',
    },
    example: 'An email provider’s spam filter sees the word "lottery". Historically 40% of mail is spam (prior), 8% of spam contains "lottery" but only 0.2% of genuine mail does. P(spam | "lottery") = 0.08·0.4 / (0.08·0.4 + 0.002·0.6) ≈ 0.96. Multinomial Naive Bayes does exactly this, multiplied across all the words.',
    code: String.raw`import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_iris

prior, sens, false_pos = 0.01, 0.99, 0.05
evidence = sens * prior + false_pos * (1 - prior)
print(f"P(sick | positive) = {sens * prior / evidence:.3f}")

# Simulation agrees
rng = np.random.default_rng(42)
sick = rng.random(1_000_000) < prior
positive = np.where(sick, rng.random(sick.size) < sens, rng.random(sick.size) < false_pos)
print(f"simulated           = {sick[positive].mean():.3f}")

# GaussianNB = Bayes' theorem with Gaussian likelihoods
X, y = load_iris(return_X_y=True)
nb = GaussianNB().fit(X, y)
x0 = X[[70]]
lik = np.prod(np.exp(-(x0 - nb.theta_) ** 2 / (2 * nb.var_)) / np.sqrt(2 * np.pi * nb.var_), axis=1)
post = lik * nb.class_prior_ / np.sum(lik * nb.class_prior_)
print("manual posterior :", np.round(post, 4))
print("sklearn posterior:", np.round(nb.predict_proba(x0)[0], 4))`,
    output: 'Prints P(sick | positive) = 0.167 by formula and ≈ 0.167 by simulating a million people, then shows a posterior computed by hand (Gaussian likelihood × prior, normalised) matching GaussianNB.predict_proba for one iris flower.',
    pitfalls: [
      'Ignoring the base rate (prior) — "the test is 99% accurate" does not mean a positive is 99% likely to be real.',
      'Training on balanced data and then reading probabilities as if production had the same balance.',
    ],
    related: ['naive-bayes', 'gaussian-nb', 'multinomial-nb', 'conditional-probability', 'map-estimation', 'bayesian-ridge', 'bayesian-optimization'],
    next: ['probability-distributions'],
    nextText: 'Bayes needs likelihoods — which come from probability distributions.',
  },

  'probability-distributions': {
    summary: 'A probability distribution describes all possible values of a random variable and how likely each is — discrete (PMF) or continuous (PDF).',
    simple: 'Roll a fair die: each face has probability 1/6 — that table is a distribution. Daily orders at a café follow a different pattern (counts around an average), and heights follow a bell curve. Discrete variables (counts, yes/no) have a probability mass function; continuous ones (time, amount) have a density whose area over a range gives the probability.',
    why: 'Distributions are the vocabulary for "what does randomness look like here?". They let you choose the right loss (log-loss for Bernoulli targets, Poisson loss for counts), pick sensible transformations, simulate scenarios, detect anomalies (values improbable under the distribution) and build generative models like Naive Bayes and GMMs.',
    how: [
      'Identify the variable type: binary, count, continuous, bounded…',
      'Discrete: PMF P(X = k), probabilities sum to 1. Continuous: PDF f(x) ≥ 0, total area 1; P(a ≤ X ≤ b) = area under f between a and b.',
      'CDF F(x) = P(X ≤ x) works for both and gives percentiles.',
      'Summarise with expected value (mean) E[X] and variance Var(X).',
      'Match common shapes: Bernoulli (one yes/no), binomial (count of yeses), Poisson (event counts), normal (sums of many effects), uniform (equally likely), log-normal/exponential (positive, skewed).',
      'Check the fit with histograms and Q-Q plots, and estimate parameters (e.g. by MLE).',
    ],
    whenToUse: [
      'Where you meet it in ML: choosing a loss — log-loss (Bernoulli), squared error (normal), Poisson deviance (counts)',
      'Generative classifiers (Naive Bayes variants) and mixture models (GMM) are built from distributions',
      'Kernel density estimation estimates a distribution non-parametrically',
      'Hyperparameter search samples from distributions (`scipy.stats.loguniform`, `randint`)',
      'Monitoring: data drift is a change in a feature’s distribution',
    ],
    whenToAvoid: [
      'Limitation: real data rarely follows a textbook distribution exactly — use them as approximations and check the fit',
      'Common misreading: a PDF value is not a probability (it can exceed 1); only areas under the density are probabilities',
      'Assuming normality for heavy-tailed data (returns, claim sizes) underestimates extreme events',
    ],
    pros: ['Compact description of randomness with few parameters', 'Enables simulation, likelihoods and principled losses', 'Shared language across statistics and ML'],
    cons: ['Wrong distributional assumptions lead to wrong conclusions', 'Multimodal/heavy-tailed data needs more complex models'],
    math: {
      formulas: [
        { label: 'Discrete (PMF)', tex: String.raw`P(X=k) = p(k),\qquad \sum_k p(k) = 1` },
        { label: 'Continuous (PDF)', tex: String.raw`P(a\le X\le b) = \int_a^b f(x)\,dx,\qquad \int_{-\infty}^{\infty} f(x)\,dx = 1` },
        { label: 'Expectation and variance', tex: String.raw`\mathbb E[X] = \sum_k k\,p(k)\ \text{or}\ \int x f(x)\,dx,\qquad \operatorname{Var}(X) = \mathbb E\big[(X-\mathbb E[X])^2\big]` },
      ],
      symbols: [
        ['X', 'random variable'],
        ['p(k)', 'probability mass at value k'],
        ['f(x)', 'probability density at x'],
        ['a, b', 'interval limits'],
        [String.raw`\mathbb E[X]`, 'expected value (long-run average)'],
        [String.raw`\operatorname{Var}(X)`, 'variance'],
        [String.raw`F(x) = P(X\le x)`, 'cumulative distribution function (CDF)'],
      ],
      notes: 'Fair die: E[X] = (1 + 2 + … + 6)/6 = 3.5, Var(X) = 35/12 ≈ 2.92.',
    },
    example: 'An insurance analytics team models three things: whether a policy has a claim (Bernoulli), how many claims a fleet has per year (Poisson) and claim amount in ₹ (log-normal, heavily right-skewed). Each choice drives a different model and loss: logistic regression, Poisson regression, and a regression on log-amount.',
    code: String.raw`import numpy as np
from scipy import stats

die = np.arange(1, 7)
print("die E[X] =", die.mean(), "Var =", round(die.var(), 3))

dists = {
    "Bernoulli(p=0.3)": stats.bernoulli(0.3),
    "Binomial(n=10,p=0.3)": stats.binom(10, 0.3),
    "Poisson(lam=4)": stats.poisson(4),
    "Normal(100,15)": stats.norm(100, 15),
    "Uniform(0,10)": stats.uniform(0, 10),
}
for name, d in dists.items():
    print(f"{name:22s} mean={d.mean():7.2f} var={d.var():7.2f}")

n = stats.norm(0, 0.1)
print("PDF of N(0, 0.1) at 0 =", round(n.pdf(0), 3), "(> 1: a density, not a probability)")
print("P(-0.1 <= X <= 0.1) =", round(n.cdf(0.1) - n.cdf(-0.1), 4))`,
    output: 'Prints the die’s mean 3.5 and variance ≈ 2.917, the mean/variance of five common distributions (e.g. Poisson mean = variance = 4), a normal density value of ≈ 3.989 at 0 (showing densities can exceed 1) and the probability ≈ 0.6827 for ±1 std.',
    pitfalls: [
      'Reading density values as probabilities.',
      'Assuming every continuous variable is normal.',
      'Fitting a distribution and never checking it with a histogram or Q-Q plot.',
    ],
    related: ['normal-distribution', 'bernoulli-distribution', 'poisson-distribution', 'kernel-density-estimation', 'distribution-analysis', 'gmm', 'mle', 'data-drift'],
    next: ['normal-distribution', 'bernoulli-distribution'],
    nextText: 'Meet the most important distributions one by one, starting with the normal and the Bernoulli.',
  },

  'normal-distribution': {
    summary: 'The bell-shaped distribution defined by a mean μ and standard deviation σ — the default model for continuous noise and averages.',
    simple: 'Many measurements cluster around an average with symmetric, thinning tails: heights, measurement errors, average order values over many orders. That bell curve is the normal (Gaussian) distribution. With mean 100 and std 15, about 68% of values fall between 85 and 115, 95% between 70 and 130, and 99.7% between 55 and 145.',
    why: 'The normal distribution appears whenever many small independent effects add up (thanks to the Central Limit Theorem), it is fully described by just two numbers, and it has convenient mathematical properties. That is why it underlies least-squares regression (normal errors), z-scores, Gaussian Naive Bayes, GMMs, LDA/QDA and most classical statistical tests.',
    how: [
      'Parameters: mean μ (centre) and standard deviation σ (width).',
      'Symmetric: mean = median = mode.',
      '68–95–99.7 rule: within 1, 2, 3 σ of μ.',
      'Standardise any normal value with z = (x − μ)/σ to compare with the standard normal N(0, 1).',
      'Multivariate normal: a mean vector and covariance matrix describe elliptical clouds in many dimensions.',
      'Check normality with histograms and Q-Q plots (formal tests like Shapiro–Wilk reject trivial deviations on big data).',
    ],
    whenToUse: [
      'Where you meet it in ML: Gaussian Naive Bayes models each feature per class as normal',
      'GMMs, LDA and QDA assume (multivariate) normal clusters/classes',
      'Linear regression’s least squares = maximum likelihood under normal errors; residual Q-Q plots check it',
      'Z-score outlier detection and StandardScaler’s interpretation',
      'Confidence intervals and t-tests rely on (approximately) normal sampling distributions',
      'Weight initialisation and noise models in many algorithms',
    ],
    whenToAvoid: [
      'Limitation: thin tails — it badly underestimates extremes in finance, insurance claims or web traffic (use heavy-tailed or log-normal models)',
      'Bounded or skewed data (prices, durations, counts) are not normal; transform (log, Box-Cox) or use another distribution',
      'Common misreading: StandardScaler does not make data normal — it only shifts and rescales; the shape stays the same',
      'Common misreading: ML models (trees, most classifiers) do not require normally distributed features',
    ],
    pros: ['Only two parameters', 'Arises naturally from sums/averages (CLT)', 'Mathematically convenient (closed forms everywhere)'],
    cons: ['Underestimates extreme events', 'Symmetric — wrong for skewed data', 'Normality tests are oversensitive on big data'],
    math: {
      formulas: [
        { label: 'Density', tex: String.raw`f(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)` },
        { label: 'Standardisation', tex: String.raw`Z = \frac{X-\mu}{\sigma} \sim \mathcal N(0,1)` },
      ],
      symbols: [
        [String.raw`\mu`, 'mean (centre of the bell)'],
        [String.raw`\sigma`, 'standard deviation (width)'],
        [String.raw`\sigma^2`, 'variance'],
        ['x', 'a value of the variable'],
        [String.raw`\mathcal N(\mu,\sigma^2)`, 'normal distribution with mean μ and variance σ²'],
        ['Z', 'standard normal variable (mean 0, std 1)'],
        [String.raw`\pi, \exp`, 'the constant π ≈ 3.1416 and the exponential function'],
      ],
      notes: 'IQ-style scores N(100, 15²): P(X > 130) = P(Z > 2) ≈ 2.3%.',
    },
    example: 'A packaged-foods factory fills 500 g atta bags with fill weight ~ N(502 g, 3 g²). The chance a bag is under the legal 495 g is P(Z < −2.33) ≈ 1%. Raising the target mean to 504 g cuts that to ≈ 0.1%, at a known cost in extra flour.',
    code: String.raw`import numpy as np
from scipy import stats

d = stats.norm(loc=100, scale=15)
for k in (1, 2, 3):
    print(f"P(within {k} sd) = {d.cdf(100 + 15 * k) - d.cdf(100 - 15 * k):.4f}")
print(f"P(X > 130) = {d.sf(130):.4f}")

bag = stats.norm(502, 3)
print(f"P(bag < 495 g) = {bag.cdf(495):.4f}; with mean 504: {stats.norm(504, 3).cdf(495):.4f}")

# Skewed data is NOT made normal by standard scaling
rng = np.random.default_rng(42)
spend = rng.lognormal(8, 1, 5000)
z = (spend - spend.mean()) / spend.std()
print(f"skew raw={stats.skew(spend):.2f} after scaling={stats.skew(z):.2f} after log={stats.skew(np.log(spend)):.2f}")
print("Gaussian NB/GMM/z-score methods assume roughly normal features")`,
    output: 'Prints the 68–95–99.7 probabilities (0.6827, 0.9545, 0.9973), P(X > 130) ≈ 0.0228, the underweight-bag probability ≈ 0.0098 falling to ≈ 0.0013 with a higher mean, and shows that standard scaling leaves the skewness unchanged while a log transform removes it.',
    pitfalls: [
      'Assuming features must be normal for every ML model.',
      'Thinking StandardScaler "normalises" the distribution shape.',
      'Using z > 3 outlier rules on heavily skewed data.',
    ],
    related: ['gaussian-nb', 'gmm', 'z-score-method', 'standard-scaler', 'qq-plots', 'lda', 'central-limit-theorem', 'elliptic-envelope'],
    next: ['central-limit-theorem', 'bernoulli-distribution'],
    nextText: 'The Central Limit Theorem explains why averages are normal; the Bernoulli covers yes/no outcomes.',
  },

  'bernoulli-distribution': {
    summary: 'The distribution of a single yes/no trial: 1 with probability p, 0 with probability 1 − p — the model behind binary classification.',
    simple: 'Will this customer click the ad? Yes (1) or no (0). If the click probability is p = 0.03, that single outcome follows a Bernoulli(0.03) distribution. Its mean is p (the average of many 0/1 outcomes is the click rate) and its variance is p(1 − p), which is largest at p = 0.5 (most uncertain).',
    why: 'Every binary target — churn, default, fraud, click, conversion — is a Bernoulli variable. Logistic regression models its p as a function of features, and maximising the Bernoulli likelihood is exactly minimising log-loss (binary cross-entropy). Understanding this explains where the log-loss formula comes from.',
    how: [
      'Outcome X ∈ {0, 1}; P(X = 1) = p, P(X = 0) = 1 − p.',
      'Compact PMF: P(X = x) = pˣ(1 − p)¹⁻ˣ.',
      'Mean E[X] = p; variance p(1 − p).',
      'For n independent trials, the likelihood is the product of these terms; its negative log, averaged, is log-loss.',
      'A classifier makes p depend on features: p = σ(w·x + b) in logistic regression.',
      'Sum of n independent Bernoulli(p) trials → binomial(n, p).',
    ],
    whenToUse: [
      'Where you meet it in ML: the target model of logistic regression and of any binary classifier with `predict_proba`',
      'Log-loss / binary cross-entropy is the Bernoulli negative log-likelihood',
      'Bernoulli Naive Bayes models binary features (word present / absent)',
      'Brier score and calibration evaluate predicted Bernoulli probabilities',
    ],
    whenToAvoid: [
      'Limitation: only two outcomes — use categorical/multinomial for more classes',
      'Assumes independent trials; repeated actions by the same user are correlated (use grouped splits/models)',
      'Common misreading: a predicted p = 0.7 does not mean "70% of this customer will churn" — it means 70% of similar customers would',
    ],
    pros: ['Simplest possible probability model', 'Directly gives log-loss and logistic regression', 'Mean equals the success rate — easy to explain'],
    cons: ['Binary outcomes only', 'Independence assumption often violated in practice'],
    math: {
      formulas: [
        { label: 'PMF', tex: String.raw`P(X=x) = p^{x}(1-p)^{1-x},\quad x\in\{0,1\}` },
        { label: 'Mean and variance', tex: String.raw`\mathbb E[X] = p,\qquad \operatorname{Var}(X) = p(1-p)` },
        { label: 'Negative log-likelihood = log-loss', tex: String.raw`-\frac1n\sum_{i=1}^{n}\big[y_i\ln p_i + (1-y_i)\ln(1-p_i)\big]` },
      ],
      symbols: [
        ['X', 'binary random variable'],
        ['x', 'observed value, 0 or 1'],
        ['p', 'probability of success (X = 1)'],
        ['y_i', 'true label of sample i'],
        ['p_i', 'predicted probability for sample i'],
        ['n', 'number of samples'],
      ],
      notes: 'p = 0.03 → variance 0.0291; p = 0.5 → variance 0.25 (maximum uncertainty).',
    },
    example: 'A lending app predicts loan default. For one applicant with predicted p = 0.08 who did not default, their log-loss contribution is −ln(0.92) ≈ 0.083; another with p = 0.08 who did default contributes −ln(0.08) ≈ 2.53. The model is punished heavily for being confidently wrong.',
    code: String.raw`import numpy as np
from scipy import stats
from sklearn.metrics import log_loss

b = stats.bernoulli(0.03)
print("mean, var:", b.mean(), round(b.var(), 4))
rng = np.random.default_rng(42)
clicks = b.rvs(size=100_000, random_state=42)
print("simulated click rate:", clicks.mean())

# Log-loss is the average Bernoulli negative log-likelihood
y = np.array([0, 1, 1, 0, 1])
p = np.array([0.08, 0.08, 0.9, 0.3, 0.6])
nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
print(f"manual NLL = {nll:.4f}  sklearn log_loss = {log_loss(y, p):.4f}")
print(f"cost if p=0.08 and y=0: {-np.log(0.92):.3f}, y=1: {-np.log(0.08):.3f}")`,
    output: 'Prints mean 0.03 and variance 0.0291, a simulated click rate close to 0.03, a manual Bernoulli negative log-likelihood equal to sklearn’s log_loss, and the per-sample costs 0.083 vs 2.526.',
    pitfalls: [
      'Treating repeated events from the same user as independent Bernoulli trials.',
      'Evaluating probability models only with accuracy instead of log-loss/Brier score.',
    ],
    related: ['logistic-regression', 'bernoulli-nb', 'log-loss', 'binomial-distribution', 'mle', 'brier-score'],
    next: ['binomial-distribution'],
    nextText: 'Add up many Bernoulli trials and you get the binomial distribution — the basis of conversion-rate tests.',
  },

  'binomial-distribution': {
    summary: 'The number of successes in n independent yes/no trials with the same success probability p.',
    simple: 'If 100 visitors each convert with probability 5%, how many conversions will you see? Not always exactly 5: the count follows a Binomial(100, 0.05) distribution with mean 5 and standard deviation about 2.2. Seeing 9 conversions happens (≈ 6% of the time) — which is why small A/B tests are so noisy.',
    why: 'Conversion counts, defect counts in a batch, the number of correct predictions on a test set — all are binomial. Knowing its spread tells you how much a rate can vary by pure chance, which is the basis of A/B testing, confidence intervals for accuracy, and deciding how big a sample you need.',
    how: [
      'Set-up: n independent trials, each with success probability p.',
      'P(exactly k successes) = C(n, k)·pᵏ(1 − p)ⁿ⁻ᵏ, where C(n, k) counts the ways to choose which trials succeed.',
      'Mean np, variance np(1 − p).',
      'The observed rate k/n has standard error √(p(1 − p)/n) — shrinking with √n.',
      'For large n (np and n(1 − p) both ≳ 10), it is approximately normal — used for z-tests on proportions.',
      'Use `scipy.stats.binom` for exact probabilities and `binomtest` for exact tests.',
    ],
    whenToUse: [
      'Where you meet it in ML: A/B tests on conversion rates (two binomial samples)',
      'Confidence interval for test-set accuracy: correct predictions ~ Binomial(n_test, accuracy)',
      'Comparing two classifiers on the same test set (McNemar’s test uses binomial counts)',
      'Sample-size planning for labelling and experiments',
    ],
    whenToAvoid: [
      'Limitation: assumes independent trials with a constant p — clustered data (same user many times) is over-dispersed',
      'Not for counts without a fixed number of trials (use Poisson)',
      'Common misreading: an observed 6/100 vs 4/100 difference is well within binomial noise — not evidence of a better variant',
    ],
    pros: ['Exact model for counts of successes', 'Gives standard errors for rates and accuracies', 'Well supported in scipy/statsmodels'],
    cons: ['Independence and constant-p assumptions are often violated', 'Normal approximation fails for small n or extreme p'],
    math: {
      formulas: [
        { label: 'PMF', tex: String.raw`P(K=k) = \binom{n}{k}p^{k}(1-p)^{n-k},\quad k = 0,1,\dots,n` },
        { label: 'Mean, variance, standard error of the rate', tex: String.raw`\mathbb E[K] = np,\quad \operatorname{Var}(K) = np(1-p),\quad \operatorname{SE}(\hat p) = \sqrt{\frac{p(1-p)}{n}}` },
      ],
      symbols: [
        ['K', 'number of successes'],
        ['n', 'number of trials'],
        ['p', 'success probability per trial'],
        ['k', 'a specific count'],
        [String.raw`\binom{n}{k}`, '"n choose k" = n! / (k!(n − k)!)'],
        [String.raw`\hat p = K/n`, 'observed success rate'],
        [String.raw`\operatorname{SE}`, 'standard error'],
      ],
      notes: 'n = 100, p = 0.05: mean 5, std √4.75 ≈ 2.18. A model with 90% accuracy on 200 test rows has SE ≈ √(0.09/200) ≈ 2.1 percentage points.',
    },
    example: 'An ed-tech landing page converts 5% of visitors. The marketing team sees 9 sign-ups from the first 100 visitors of a new design and wants to celebrate. Under the old 5% rate, P(K ≥ 9) ≈ 6.3% — not rare enough to conclude anything; they keep the test running.',
    code: String.raw`import numpy as np
from scipy import stats

d = stats.binom(n=100, p=0.05)
print("mean, std:", d.mean(), round(d.std(), 3))
print(f"P(K = 5) = {d.pmf(5):.4f}  P(K >= 9) = {d.sf(8):.4f}")

# Simulation: sum of Bernoulli trials
rng = np.random.default_rng(42)
sims = (rng.random((100_000, 100)) < 0.05).sum(axis=1)
print(f"simulated P(K >= 9) = {np.mean(sims >= 9):.4f}")

# Uncertainty of test-set accuracy
n_test, acc = 200, 0.90
se = np.sqrt(acc * (1 - acc) / n_test)
print(f"accuracy {acc:.2f} +/- {1.96 * se:.3f} (approx 95% CI)")
print(stats.binomtest(k=180, n=200, p=0.85))`,
    output: 'Prints mean 5 and std ≈ 2.179, P(K = 5) ≈ 0.18 and P(K ≥ 9) ≈ 0.063 (confirmed by simulation), an approximate 95% interval of ±0.042 around 90% test accuracy, and an exact binomial test of 180/200 against 85%.',
    pitfalls: [
      'Declaring a winner from small conversion counts.',
      'Reporting test accuracy without its uncertainty on small test sets.',
      'Using the binomial when trials are not independent (sessions from the same user).',
    ],
    related: ['bernoulli-distribution', 'ab-testing', 'confidence-intervals', 'hypothesis-testing', 'accuracy', 'model-comparison'],
    next: ['poisson-distribution'],
    nextText: 'When there is no fixed number of trials — just events per time period — use the Poisson distribution.',
  },

  'poisson-distribution': {
    summary: 'The distribution of the number of events in a fixed interval when events happen independently at a constant average rate λ.',
    simple: 'A support desk receives on average 4 tickets per hour. The number in any given hour varies — 2, 5, 4, 7… — and follows a Poisson(4) distribution. Its mean and variance are both λ = 4. P(0 tickets) = e⁻⁴ ≈ 1.8%, while P(10 or more) ≈ 0.8% — useful for staffing and for flagging unusual spikes.',
    why: 'Counts are everywhere: orders per hour, claims per policy, website errors per minute, footfall per day. Treating them as normal ignores that they are non-negative integers whose variance grows with the mean. The Poisson distribution models them properly, and Poisson regression (or a Poisson loss in gradient boosting) is the right tool for predicting counts.',
    how: [
      'One parameter λ = average count per interval.',
      'P(K = k) = λᵏ e^(−λ) / k!.',
      'Mean = variance = λ — check this on your data; variance ≫ mean means over-dispersion (use negative binomial).',
      'Rates scale with interval length: 4 per hour → 96 per day.',
      'Large λ → approximately normal.',
      'Binomial with large n and small p approximates Poisson(np) — rare events.',
    ],
    whenToUse: [
      'Where you meet it in ML: Poisson regression / `PoissonRegressor` and `loss="poisson"` in HistGradientBoosting/LightGBM/XGBoost for count targets',
      'Demand forecasting of low-volume items (daily units sold)',
      'Anomaly detection on event counts (unusually many failed logins per minute)',
      'Insurance claim frequency modelling',
    ],
    whenToAvoid: [
      'Limitation: assumes a constant rate and independent events — rush hours, seasonality and bursts violate it',
      'Over-dispersed counts (variance much larger than the mean) — use negative binomial',
      'Many structural zeros (most customers never claim) — use zero-inflated models',
    ],
    pros: ['Natural model for counts', 'One interpretable parameter', 'Supported as a loss in major ML libraries'],
    cons: ['Mean = variance is restrictive', 'Constant-rate assumption rarely holds over long periods'],
    math: {
      formulas: [
        { label: 'PMF', tex: String.raw`P(K=k) = \frac{\lambda^{k}e^{-\lambda}}{k!},\quad k = 0,1,2,\dots` },
        { label: 'Mean and variance', tex: String.raw`\mathbb E[K] = \operatorname{Var}(K) = \lambda` },
      ],
      symbols: [
        ['K', 'number of events in the interval'],
        ['k', 'a specific count'],
        [String.raw`\lambda`, 'average rate (events per interval)'],
        ['e', "Euler's number ≈ 2.718"],
        ['k!', 'k factorial = 1·2·…·k'],
      ],
      notes: 'λ = 4: P(0) = e⁻⁴ ≈ 0.018, P(4) ≈ 0.195, P(K ≥ 10) ≈ 0.008.',
    },
    example: 'A kirana-delivery startup forecasts how many units of a niche product sell per store per day (mean 1.3). A normal-loss regression predicts negative values for some stores; switching to `HistGradientBoostingRegressor(loss="poisson")` gives non-negative, better-calibrated count forecasts.',
    code: String.raw`import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import mean_poisson_deviance

d = stats.poisson(4)
print(f"P(0)={d.pmf(0):.4f}  P(4)={d.pmf(4):.4f}  P(K>=10)={d.sf(9):.4f}  mean=var={d.var()}")

# Count target whose rate depends on a feature: rate = exp(-1 + 1.5 x)
rng = np.random.default_rng(42)
X = rng.uniform(0, 2, size=(4000, 1))
y = rng.poisson(np.exp(-1.0 + 1.5 * X[:, 0]))
Xtr, Xte, ytr, yte = X[:3000], X[3000:], y[:3000], y[3000:]
for name, m in [("linear (squared error)", LinearRegression()), ("Poisson regression", PoissonRegressor(alpha=0))]:
    pred = m.fit(Xtr, ytr).predict(Xte)
    dev = mean_poisson_deviance(yte, np.clip(pred, 1e-6, None))
    print(f"{name:22s} min pred={pred.min():.3f}  Poisson deviance={dev:.4f}")`,
    output: 'Prints P(0) ≈ 0.0183, P(4) ≈ 0.1954, P(K ≥ 10) ≈ 0.0081 and mean = variance = 4, then compares a plain linear regression with a Poisson regression on a simulated count target: the linear model predicts negative counts for some rows and has a worse Poisson deviance, while the Poisson model’s predictions stay positive.',
    pitfalls: [
      'Using squared-error regression for small counts (can predict negatives).',
      'Ignoring over-dispersion — check variance vs mean first.',
      'Forgetting to model exposure (e.g. counts per different-length periods).',
    ],
    related: ['probability-distributions', 'binomial-distribution', 'hist-gradient-boosting', 'time-series-forecasting', 'anomaly-detection', 'mle'],
    next: ['uniform-distribution'],
    nextText: 'The simplest continuous distribution — the uniform — powers random sampling and random search.',
  },

  'uniform-distribution': {
    summary: 'Every value in a range is equally likely — the "no preference" distribution behind random sampling, shuffling and random search.',
    simple: 'Pick a random number between 0 and 10 with no value favoured: that is Uniform(0, 10). Its density is flat at 1/10, its mean is 5, and P(2 ≤ X ≤ 5) is just the width 3 divided by 10 = 0.3. The discrete version — like a fair die — gives every outcome the same probability.',
    why: 'Whenever ML needs unbiased randomness — shuffling before a split, bootstrap sampling, random initialisation, random hyperparameter search, random split points in Isolation Forest — uniform random numbers are the starting point. It is also the "uninformative prior" in Bayesian reasoning and the target of probability-integral transforms (the CDF of any continuous variable is uniform).',
    how: [
      'Parameters: lower bound a and upper bound b.',
      'Density f(x) = 1/(b − a) inside [a, b], 0 outside.',
      'Mean (a + b)/2, variance (b − a)²/12.',
      'Probability of a sub-interval = its length / (b − a).',
      'Inverse-CDF trick: if U ~ Uniform(0, 1) then F⁻¹(U) has distribution F — how libraries generate other distributions.',
      'For scale-type hyperparameters (learning rate, regularization), sample uniformly on the log scale (log-uniform).',
    ],
    whenToUse: [
      'Where you meet it in ML: random search (`RandomizedSearchCV` with `uniform` / `loguniform` distributions)',
      'Random train/test splits, shuffling and bootstrap resampling',
      'Isolation Forest picks split values uniformly between a feature’s min and max',
      'QuantileTransformer maps features to a uniform (or normal) output distribution',
      'Uninformative priors in Bayesian models',
    ],
    whenToAvoid: [
      'Limitation: sampling a learning rate uniformly in [0.0001, 1] puts 90% of draws above 0.1 — use log-uniform for scale parameters',
      'Common misreading: "random" in everyday speech often means uniform, but most real-world variables are far from uniform',
    ],
    pros: ['Simplest continuous distribution', 'Unbiased basis for sampling and simulation', 'Easy closed-form probabilities'],
    cons: ['Rarely a realistic model for data itself', 'Wrong scale choice (linear vs log) wastes search budget'],
    math: {
      formulas: [
        { label: 'Density', tex: String.raw`f(x) = \begin{cases}\frac{1}{b-a} & a\le x\le b\\ 0 & \text{otherwise}\end{cases}` },
        { label: 'Mean and variance', tex: String.raw`\mathbb E[X] = \frac{a+b}{2},\qquad \operatorname{Var}(X) = \frac{(b-a)^2}{12}` },
        { label: 'Inverse-CDF sampling', tex: String.raw`U\sim\mathcal U(0,1)\;\Rightarrow\; F^{-1}(U)\sim F` },
      ],
      symbols: [
        ['a, b', 'lower and upper bounds'],
        ['f(x)', 'density'],
        [String.raw`\mathcal U(0,1)`, 'standard uniform distribution'],
        ['F', 'a target cumulative distribution function'],
        [String.raw`F^{-1}`, 'its inverse (quantile function)'],
      ],
      notes: 'Uniform(0, 10): mean 5, variance 100/12 ≈ 8.33, P(2 ≤ X ≤ 5) = 0.3.',
    },
    example: 'Tuning an XGBoost model for an insurance pricing team, an engineer samples `learning_rate` from Uniform(0.001, 0.3): almost all trials land above 0.03. Switching to `loguniform(1e-3, 0.3)` spreads trials evenly across orders of magnitude and finds a better model with the same 50-trial budget.',
    code: String.raw`import numpy as np
from scipy import stats

u = stats.uniform(loc=0, scale=10)                 # Uniform(0, 10)
print("mean, var:", u.mean(), round(u.var(), 3))
print("P(2 <= X <= 5):", round(u.cdf(5) - u.cdf(2), 3))

rng = np.random.default_rng(42)
lin = stats.uniform(0.001, 0.3 - 0.001).rvs(10_000, random_state=42)
log = stats.loguniform(0.001, 0.3).rvs(10_000, random_state=42)
print(f"share of draws < 0.01  uniform: {np.mean(lin < 0.01):.3f}  log-uniform: {np.mean(log < 0.01):.3f}")

# Inverse-CDF trick: uniform -> exponential
U = rng.random(100_000)
expo = stats.expon(scale=2).ppf(U)
print(f"exponential via inverse CDF: mean {expo.mean():.3f} (true 2.0)")`,
    output: 'Prints mean 5 and variance ≈ 8.333, P(2 ≤ X ≤ 5) = 0.3, shows uniform sampling puts only ≈ 3% of learning-rate draws below 0.01 versus ≈ 40% for log-uniform, and generates exponential samples with mean ≈ 2 from uniform numbers.',
    pitfalls: [
      'Searching scale hyperparameters on a linear scale.',
      'Forgetting to fix random seeds when reproducibility matters.',
    ],
    related: ['random-search', 'random-split', 'isolation-forest', 'quantile-transformer', 'probability-distributions'],
    next: ['mle', 'central-limit-theorem'],
    nextText: 'Next: how models estimate distribution parameters from data (MLE), and why averages become normal (CLT).',
  },

  mle: {
    summary: 'Maximum Likelihood Estimation picks the parameters that make the observed data most probable — the principle behind most loss functions.',
    simple: 'You flip a coin 10 times and see 7 heads. Which p (probability of heads) best explains this? Try p = 0.5: probability of this sequence ∝ 0.5⁷·0.5³ ≈ 0.00098. Try p = 0.7: 0.7⁷·0.3³ ≈ 0.00222 — more than twice as likely. MLE finds the p that maximises this "likelihood": here exactly 7/10 = 0.7.',
    why: 'MLE gives a general recipe for fitting any probabilistic model, and it explains where common losses come from: least squares = MLE under normal noise; log-loss = MLE for Bernoulli targets; Poisson deviance = MLE for counts. Knowing this lets you pick the right loss for your target type and understand what your model’s probabilities mean.',
    how: [
      'Choose a probability model for the data with parameters θ (e.g. Bernoulli with p, normal with μ and σ).',
      'Write the likelihood: the product of the probabilities of each observation under θ.',
      'Take logs (turns products into sums and avoids underflow): the log-likelihood.',
      'Maximise it — equivalently minimise the negative log-likelihood (NLL), which is the loss.',
      'Solve analytically (set derivative to 0) when possible; otherwise use gradient-based optimisation.',
      'Results: Bernoulli p̂ = sample proportion; normal μ̂ = sample mean, σ̂² = mean squared deviation (divides by n).',
    ],
    whenToUse: [
      'Where you meet it in ML: logistic regression = MLE of a Bernoulli model (minimises log-loss)',
      'Linear regression with squared error = MLE under Gaussian noise',
      'Gaussian Naive Bayes estimates per-class means/variances by MLE',
      'GMMs fit by maximising likelihood with the EM algorithm',
      'ARIMA and many statistical models (statsmodels) report log-likelihood, AIC and BIC from MLE',
    ],
    whenToAvoid: [
      'Limitation: with little data or many parameters MLE overfits (e.g. a coin with 3/3 heads gives p̂ = 1) — add a prior (MAP) or regularization',
      'Perfectly separable classes make logistic-regression MLE weights grow without bound — regularization fixes it',
      'Common misreading: the likelihood L(θ) is not the probability that θ is true — that would be a posterior',
      'Depends on the assumed model; a wrong distribution gives confidently wrong estimates',
    ],
    pros: ['General recipe for any probabilistic model', 'Explains the origin of common loss functions', 'Good large-sample properties (consistent, efficient)'],
    cons: ['Overfits small samples', 'Can be biased (σ̂² divides by n)', 'Optimisation may be non-convex (GMMs)'],
    math: {
      formulas: [
        { label: 'Likelihood and MLE', tex: String.raw`\mathcal L(\theta) = \prod_{i=1}^{n} p(x_i\mid\theta),\qquad \hat\theta_{\text{MLE}} = \arg\max_{\theta}\sum_{i=1}^{n}\ln p(x_i\mid\theta)` },
        { label: 'Bernoulli result', tex: String.raw`\hat p = \frac{1}{n}\sum_{i=1}^{n}x_i` },
        { label: 'Gaussian noise ⇒ least squares', tex: String.raw`-\ln\mathcal L(\mathbf w) = \frac{1}{2\sigma^2}\sum_{i=1}^{n}(y_i-\mathbf w^\top\mathbf x_i)^2 + \text{const}` },
      ],
      symbols: [
        [String.raw`\theta`, 'model parameters'],
        [String.raw`\mathcal L(\theta)`, 'likelihood of the data under θ'],
        [String.raw`p(x_i\mid\theta)`, 'probability (or density) of observation i'],
        [String.raw`\hat\theta_{\text{MLE}}`, 'maximum-likelihood estimate'],
        ['x_i', 'observation i (0/1 for Bernoulli)'],
        [String.raw`\hat p`, 'estimated success probability'],
        [String.raw`\mathbf w`, 'regression weights'],
        [String.raw`\sigma^2`, 'noise variance'],
        ['n', 'number of observations'],
      ],
      notes: 'Coin: log-likelihood 7 ln p + 3 ln(1 − p); derivative 7/p − 3/(1 − p) = 0 ⇒ p̂ = 0.7.',
    },
    example: 'An OTT platform models whether a user finishes a show (Bernoulli). Logistic regression finds the weights under which the observed finish/no-finish history is most likely — that is MLE, and the log-loss it minimises is the negative log-likelihood divided by n.',
    code: String.raw`import numpy as np
from scipy import optimize, stats

flips = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1])     # 7 heads in 10
nll = lambda p: -np.sum(flips * np.log(p) + (1 - flips) * np.log(1 - p))
res = optimize.minimize_scalar(nll, bounds=(1e-6, 1 - 1e-6), method="bounded")
print(f"likelihood p=0.5: {0.5**10:.5f}  p=0.7: {0.7**7 * 0.3**3:.5f}")
print(f"numerical MLE p = {res.x:.4f}  (closed form {flips.mean()})")

# Normal MLE = sample mean and the ddof=0 variance
rng = np.random.default_rng(42)
x = rng.normal(50, 8, 500)
mu_hat, sigma_hat = stats.norm.fit(x)                # scipy uses MLE
print(f"MLE mu = {mu_hat:.3f} (mean {x.mean():.3f}); MLE sigma = {sigma_hat:.3f} (std ddof=0 {x.std():.3f})")

# Least squares == Gaussian MLE for regression weights
X = np.c_[np.ones(200), rng.normal(size=200)]
y = X @ np.array([1.0, 2.5]) + rng.normal(scale=0.7, size=200)
gauss_nll = lambda w: np.sum((y - X @ w) ** 2) / (2 * 0.7**2)
w_mle = optimize.minimize(gauss_nll, x0=np.zeros(2)).x
print("MLE weights:", np.round(w_mle, 4), " OLS:", np.round(np.linalg.lstsq(X, y, rcond=None)[0], 4))`,
    output: 'Shows the 7-heads sequence is more likely under p = 0.7 (0.00222) than p = 0.5 (0.00098), the numerical MLE ≈ 0.7, scipy’s normal fit returning the sample mean and the ddof=0 standard deviation, and Gaussian-MLE regression weights equal to ordinary least squares.',
    pitfalls: [
      'Reading the likelihood as the probability of the parameters.',
      'Using MLE on tiny samples without regularization or priors.',
      'Multiplying many probabilities instead of summing log-probabilities (numerical underflow).',
    ],
    related: ['logistic-regression', 'log-loss', 'loss-functions', 'gaussian-nb', 'gmm', 'map-estimation', 'multiple-linear-regression', 'arima'],
    next: ['map-estimation'],
    nextText: 'MAP adds a prior to MLE — and turns out to be exactly regularization.',
  },

  'map-estimation': {
    summary: 'Maximum A Posteriori estimation picks the most probable parameters given the data and a prior — MLE plus a penalty, i.e. regularization.',
    simple: 'If a new coin shows 3 heads in 3 flips, MLE says p = 1 — "it always lands heads", which is silly. MAP adds prior belief (most coins are roughly fair). With a Beta(2, 2) prior — like having seen one extra head and one extra tail — the MAP estimate is (3 + 1)/(3 + 2) = 0.8: still leaning heads, but sensible. With lots of data, the prior’s influence fades and MAP ≈ MLE.',
    why: 'Pure MLE overfits when data is scarce or models are large. MAP is the principled fix: a prior that prefers small weights is mathematically identical to L2 (ridge) regularization, a Laplace prior gives L1 (lasso), and Laplace/additive smoothing in Naive Bayes is MAP with a Dirichlet prior. It explains *why* regularization works.',
    how: [
      'Choose a prior p(θ) expressing beliefs before seeing data (e.g. weights near 0).',
      'By Bayes: posterior ∝ likelihood × prior.',
      'MAP = argmax of the posterior = argmax [log-likelihood + log-prior].',
      'Gaussian prior on weights ⇒ log-prior = −λ‖w‖₂² ⇒ ridge / L2.',
      'Laplace prior ⇒ log-prior = −λ‖w‖₁ ⇒ lasso / L1.',
      'Prior strength ↔ regularization strength (λ, alpha, or 1/C in sklearn); more data ⇒ prior matters less.',
    ],
    whenToUse: [
      'Where you meet it in ML: Ridge, Lasso, Elastic Net and regularized logistic regression (`C` parameter) are MAP estimators',
      'Laplace / additive smoothing (`alpha`) in Multinomial and Bernoulli Naive Bayes',
      'Bayesian Ridge learns the prior strength from data',
      'Shrinking estimates for small groups (e.g. target encoding with smoothing towards the global mean)',
    ],
    whenToAvoid: [
      'Limitation: MAP is still a single point estimate — it does not give full uncertainty like a complete Bayesian posterior',
      'A strong but wrong prior biases results; tune its strength with cross-validation',
      'Common misreading: MAP is not "the Bayesian answer" — it ignores how spread out the posterior is',
    ],
    pros: ['Prevents overfitting on small data', 'Gives a probabilistic justification for regularization', 'Cheap: same optimisation as MLE plus a penalty'],
    cons: ['Prior choice/strength must be tuned', 'No uncertainty estimate on its own', 'Result depends on parameterisation'],
    math: {
      formulas: [
        { label: 'MAP estimate', tex: String.raw`\hat\theta_{\text{MAP}} = \arg\max_{\theta}\; \big[\ln p(\mathcal D\mid\theta) + \ln p(\theta)\big]` },
        { label: 'Gaussian prior ⇒ ridge', tex: String.raw`\mathbf w\sim\mathcal N(0,\tau^2 I)\;\Rightarrow\;\hat{\mathbf w}_{\text{MAP}} = \arg\min_{\mathbf w}\sum_{i}(y_i-\mathbf w^\top\mathbf x_i)^2 + \frac{\sigma^2}{\tau^2}\lVert\mathbf w\rVert_2^2` },
        { label: 'Coin with Beta prior', tex: String.raw`\hat p_{\text{MAP}} = \frac{h + \alpha - 1}{n + \alpha + \beta - 2}` },
      ],
      symbols: [
        [String.raw`\theta`, 'parameters'],
        [String.raw`\mathcal D`, 'observed data'],
        [String.raw`p(\mathcal D\mid\theta)`, 'likelihood'],
        [String.raw`p(\theta)`, 'prior'],
        [String.raw`\tau^2`, 'prior variance of each weight (small τ = strong shrinkage)'],
        [String.raw`\sigma^2`, 'noise variance'],
        [String.raw`\sigma^2/\tau^2`, 'acts as the ridge penalty α'],
        ['h, n', 'number of heads and flips'],
        [String.raw`\alpha, \beta`, 'Beta-prior parameters (pseudo-counts + 1)'],
      ],
      notes: '3 heads in 3 flips, Beta(2, 2) prior: (3 + 1)/(3 + 2) = 0.8. With 300 heads in 400 flips: MLE 0.75, MAP 301/402 ≈ 0.749 — almost identical.',
    },
    example: 'A marketplace estimates each seller’s return rate. A new seller with 2 returns out of 2 orders would get 100% by MLE. A MAP estimate with a prior centred on the marketplace average (8%) gives a far more reasonable value that moves towards the seller’s true rate as orders accumulate.',
    code: String.raw`import numpy as np
from sklearn.linear_model import Ridge
from scipy import optimize

h, n, a, b = 3, 3, 2, 2
print("MLE p =", h / n, "| MAP p =", (h + a - 1) / (n + a + b - 2))
print("lots of data: MLE", 300 / 400, "MAP", round((300 + a - 1) / (400 + a + b - 2), 4))

# MAP with a Gaussian prior on weights == Ridge
rng = np.random.default_rng(42)
X = rng.normal(size=(30, 5))
y = X @ np.array([2.0, 0, 0, -1.0, 0]) + rng.normal(scale=1.0, size=30)
sigma2, tau2 = 1.0, 0.25
alpha = sigma2 / tau2
neg_log_post = lambda w: np.sum((y - X @ w) ** 2) / (2 * sigma2) + np.sum(w ** 2) / (2 * tau2)
w_map = optimize.minimize(neg_log_post, np.zeros(5)).x
w_ridge = Ridge(alpha=alpha, fit_intercept=False).fit(X, y).coef_
print("MAP  :", np.round(w_map, 4))
print("Ridge:", np.round(w_ridge, 4), f"(alpha = sigma^2/tau^2 = {alpha})")`,
    output: 'Prints MLE 1.0 vs MAP 0.8 for 3/3 heads, near-identical MLE/MAP (0.75 vs ≈ 0.749) with lots of data, and shows MAP weights under a Gaussian prior exactly matching sklearn Ridge with alpha = σ²/τ² = 4.',
    pitfalls: [
      'Treating the prior strength as fixed rather than tuning it (it is the regularization hyperparameter).',
      'Forgetting to scale features — the same prior on all weights assumes comparable units.',
    ],
    related: ['l2-regularization', 'l1-regularization', 'ridge-regression', 'lasso-regression', 'bayesian-ridge', 'mle', 'bayes-theorem', 'multinomial-nb'],
    next: ['central-limit-theorem'],
    nextText: 'Next, the Central Limit Theorem — the reason confidence intervals and tests work.',
  },

  'central-limit-theorem': {
    summary: 'Averages of many independent samples are approximately normally distributed — whatever the shape of the original data.',
    simple: 'Order values on an e-commerce site are very skewed: most are ₹300–800, a few are ₹20,000. But if you take the average of 100 random orders, and repeat that many times, those averages form a neat bell curve around the true mean, with spread σ/√100. That is the Central Limit Theorem (CLT), and it is why we can put confidence intervals on means and run A/B tests on skewed metrics.',
    why: 'We almost never know the true distribution of business data, yet we need to say how precise an average, conversion rate or model score is. The CLT says the *sampling distribution* of the mean is approximately normal with a known spread (the standard error), so normal-based intervals and tests work — provided the sample is large enough and observations are independent.',
    how: [
      'Take a sample of n independent observations from any distribution with mean μ and finite standard deviation σ.',
      'Compute the sample mean x̄.',
      'Over many repeated samples, x̄ is approximately N(μ, σ²/n).',
      'Standard error SE = σ/√n — quadruple the sample to halve the uncertainty.',
      'The more skewed the data, the larger n must be (n ≈ 30 is a rule of thumb for mild skew; heavy-tailed revenue data may need thousands).',
      'Applies to sums, proportions (means of 0/1 values) and many other statistics.',
    ],
    whenToUse: [
      'Where you meet it in ML: confidence intervals for mean metrics, conversion rates and CV scores',
      'A/B testing of conversion and revenue-per-user metrics',
      'Mini-batch gradients are averages, so their noise is roughly normal and shrinks as 1/√(batch size)',
      'Justifies z-tests and t-tests on large samples even when the raw data is not normal',
    ],
    whenToAvoid: [
      'Common misreading: the CLT does not make the data itself normal — only the distribution of the average',
      'Limitation: fails or converges very slowly for heavy-tailed data (infinite variance) and with dependent observations (time series, repeated users)',
      'Small samples from skewed data — use bootstrap or exact methods instead',
    ],
    pros: ['Works for almost any distribution', 'Gives a simple formula for uncertainty (σ/√n)', 'Basis of most practical inference'],
    cons: ['Needs independence and finite variance', '"Large enough n" depends on skew', 'Only about averages/sums, not individual values'],
    math: {
      formulas: [
        { label: 'CLT', tex: String.raw`\bar X_n = \frac{1}{n}\sum_{i=1}^{n}X_i \;\approx\; \mathcal N\!\left(\mu,\ \frac{\sigma^2}{n}\right)` },
        { label: 'Standardised form', tex: String.raw`\frac{\bar X_n-\mu}{\sigma/\sqrt n}\;\xrightarrow{d}\;\mathcal N(0,1)` },
      ],
      symbols: [
        [String.raw`X_i`, 'independent observations from the same distribution'],
        [String.raw`\bar X_n`, 'sample mean of n observations'],
        [String.raw`\mu`, 'true (population) mean'],
        [String.raw`\sigma`, 'true standard deviation (must be finite)'],
        ['n', 'sample size'],
        [String.raw`\sigma/\sqrt n`, 'standard error of the mean'],
        [String.raw`\xrightarrow{d}`, '"converges in distribution to" as n grows'],
      ],
      notes: 'If order values have σ = ₹2,000, the mean of 400 orders has SE = 2000/20 = ₹100.',
    },
    example: 'A fashion e-commerce site tests free shipping. Revenue per visitor is extremely skewed (most visitors spend ₹0). With 50,000 visitors per arm, the CLT makes the difference in average revenue approximately normal, so a 95% interval of ₹2.1 ± ₹1.4 per visitor is trustworthy — with 200 visitors per arm it would not be.',
    code: String.raw`import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
population = rng.exponential(scale=500, size=1_000_000)       # skewed "order values"
print(f"population skew = {stats.skew(population):.2f}, mean = {population.mean():.1f}, sd = {population.std():.1f}")

for n in [2, 10, 50, 400]:
    means = rng.choice(population, size=(10_000, n)).mean(axis=1)
    print(f"n={n:3d}: sd of means = {means.std():6.1f} (theory {population.std() / np.sqrt(n):6.1f}), "
          f"skew of means = {stats.skew(means):.2f}")

# Fraction of 95% normal-based intervals covering the true mean, n = 50
mu = population.mean(); hits = 0
for _ in range(2000):
    s = rng.choice(population, 50)
    half = 1.96 * s.std(ddof=1) / np.sqrt(50)
    hits += (s.mean() - half <= mu <= s.mean() + half)
print(f"coverage of 95% CI with n=50: {hits / 2000:.3f}")`,
    output: 'Shows the skewed population (skew ≈ 2), then for growing n the spread of sample means tracking σ/√n and their skewness falling towards 0 (≈ 1.4 at n = 2, ≈ 0.1 at n = 400), and normal-based 95% intervals covering the true mean about 93–95% of the time at n = 50.',
    pitfalls: [
      'Thinking the CLT makes individual data points normal.',
      'Applying it to dependent data (multiple sessions per user) without accounting for clustering.',
      'Trusting normal intervals on tiny samples of very skewed metrics.',
    ],
    related: ['normal-distribution', 'confidence-intervals', 'hypothesis-testing', 'ab-testing', 'cv-scores', 'mini-batch-gradient-descent'],
    next: ['s7-inference', 'confidence-intervals'],
    nextText: 'With the CLT you can now quantify uncertainty: confidence intervals, hypothesis tests and p-values.',
  },

  's7-inference': {
    summary: 'Drawing conclusions about a population from a sample — hypothesis tests, p-values and confidence intervals.',
    simple: 'You never see all customers or all future data, only a sample. Inference asks: is the difference I see (new model vs old, variant B vs A) real, or could it be random noise? Confidence intervals give a range of plausible values; hypothesis tests and p-values measure how surprising the data would be if nothing had really changed.',
    next: ['hypothesis-testing'],
  },

  'hypothesis-testing': {
    summary: 'A procedure for deciding whether data provide enough evidence against a default "no effect" assumption (the null hypothesis).',
    simple: 'Start by assuming nothing interesting is happening (H₀: the new checkout page converts the same as the old one). Collect data and ask: if H₀ were true, how surprising would results like these be? If very surprising (p-value below a pre-chosen threshold like 0.05), reject H₀; otherwise you do not have enough evidence — which is not the same as proving no effect.',
    why: 'Business data is noisy, and people see patterns in noise. Hypothesis testing provides a disciplined, pre-agreed rule for when to act on a difference — whether launching a feature after an A/B test, keeping a feature in a model, or claiming one model beats another — while controlling how often you will be fooled by chance.',
    how: [
      'State the null hypothesis H₀ (no difference/effect) and the alternative H₁ (there is a difference; one- or two-sided).',
      'Choose the significance level α (commonly 0.05) — the false-positive rate you accept — and ideally the sample size via a power analysis, BEFORE looking at data.',
      'Pick a test matching the data: t-test (means), z/chi-square test (proportions/counts), ANOVA (several means), Mann–Whitney (non-normal, ranks), paired tests for before/after on the same units.',
      'Compute the test statistic (signal ÷ noise) and its p-value.',
      'If p ≤ α reject H₀; otherwise "fail to reject" H₀.',
      'Report the effect size and a confidence interval, not just "significant / not significant".',
      'Correct for multiple tests (Bonferroni, Benjamini–Hochberg) if you run many.',
    ],
    whenToUse: [
      'Where you meet it in ML: A/B tests of models or product changes in production',
      'Filter feature selection: ANOVA F-test (`f_classif`) and chi-square test (`chi2`) score features by test statistics',
      'Comparing models statistically (paired t-test on CV folds, McNemar’s test on a shared test set)',
      'Drift detection: Kolmogorov–Smirnov or chi-square tests between training and live feature distributions',
      'Checking regression coefficients (statsmodels t-tests) and residual assumptions',
    ],
    whenToAvoid: [
      'Common misreading: "not significant" does not mean "no effect" — the test may be under-powered',
      'Common misreading: "significant" does not mean "important" — with huge samples, trivial differences become significant',
      'Limitation: peeking at results repeatedly and stopping when p < 0.05 inflates false positives',
      'Running dozens of tests and reporting only the significant ones (p-hacking)',
      'Tests assume independence; sessions from the same user or overlapping CV folds violate it',
    ],
    pros: ['Controls the false-positive rate', 'Standard, widely understood decision framework', 'Many ready-made tests in scipy/statsmodels'],
    cons: ['Binary significant/not framing hides effect size', 'Easy to misuse (peeking, multiple testing)', 'Depends on assumptions (independence, distribution)'],
    math: {
      formulas: [
        { label: 'Two-sample t statistic (Welch)', tex: String.raw`t = \frac{\bar x_1-\bar x_2}{\sqrt{\dfrac{s_1^2}{n_1}+\dfrac{s_2^2}{n_2}}}` },
        { label: 'Two-proportion z statistic', tex: String.raw`z = \frac{\hat p_1-\hat p_2}{\sqrt{\hat p(1-\hat p)\left(\frac{1}{n_1}+\frac{1}{n_2}\right)}}` },
        { label: 'Error rates', tex: String.raw`\alpha = P(\text{reject }H_0\mid H_0\text{ true}),\qquad \text{power} = 1-\beta = P(\text{reject }H_0\mid H_1\text{ true})` },
      ],
      symbols: [
        [String.raw`\bar x_1, \bar x_2`, 'sample means of the two groups'],
        ['s_1^2, s_2^2', 'sample variances'],
        ['n_1, n_2', 'group sizes'],
        [String.raw`\hat p_1, \hat p_2`, 'observed conversion rates'],
        [String.raw`\hat p`, 'pooled rate of both groups'],
        [String.raw`\alpha`, 'significance level = Type I error (false positive) rate'],
        [String.raw`\beta`, 'Type II error (false negative) rate'],
        [String.raw`H_0, H_1`, 'null and alternative hypotheses'],
      ],
      notes: 'Worked example: A converts 200/5000 = 4.0%, B 250/5000 = 5.0%. Pooled 4.5%, SE ≈ 0.00415, z ≈ 2.41, two-sided p ≈ 0.016 < 0.05 → reject H₀.',
    },
    example: 'A food-delivery app tests a new recommendation model on 5,000 users per arm. Old model: 4.0% order conversion; new: 5.0%. A two-proportion z-test gives p ≈ 0.016, and the 95% CI for the uplift is about +0.2 to +1.8 percentage points. Because the test size and α were fixed in advance, the team ships the new model.',
    code: String.raw`import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

# A/B test on conversions
count, nobs = np.array([250, 200]), np.array([5000, 5000])
z, p = proportions_ztest(count, nobs)
print(f"two-proportion z = {z:.3f}, p = {p:.4f}")

# Welch t-test on order values (skewed, but n is large)
rng = np.random.default_rng(42)
a = rng.lognormal(6.0, 0.8, 2000)
b = rng.lognormal(6.05, 0.8, 2000)
t, p_t = stats.ttest_ind(b, a, equal_var=False)
print(f"order value: mean A={a.mean():.1f} B={b.mean():.1f}  t={t:.2f} p={p_t:.4f}")

# Under H0, p < 0.05 happens ~5% of the time (false positives)
false_pos = np.mean([stats.ttest_ind(rng.normal(size=100), rng.normal(size=100)).pvalue < 0.05 for _ in range(2000)])
print(f"false-positive rate when H0 is true: {false_pos:.3f}")

# Huge sample: tiny, useless difference becomes 'significant'
x = rng.normal(100.0, 15, 1_000_000); y = rng.normal(100.1, 15, 1_000_000)
print(f"diff of 0.1 with n=1e6: p = {stats.ttest_ind(x, y).pvalue:.2e}")`,
    output: 'Prints z ≈ 2.41 with p ≈ 0.016 for the conversion test, a Welch t-test on simulated order values, a false-positive rate close to 0.05 when there is truly no difference, and an extremely small p-value for a practically meaningless 0.1-point difference with a million samples.',
    pitfalls: [
      'Stopping an A/B test as soon as p dips below 0.05 ("peeking").',
      'Testing many metrics or segments and highlighting the one that is significant.',
      'Reporting "significant" without the effect size and its interval.',
      'Treating per-session rows as independent when users appear many times.',
    ],
    related: ['p-values', 'confidence-intervals', 'ab-testing', 'anova-f-test', 'chi-square-selection', 'statistical-significance', 'model-comparison', 'data-drift'],
    next: ['p-values', 'confidence-intervals'],
    nextText: 'Understand exactly what the p-value does — and does not — tell you, then pair it with a confidence interval.',
  },

  'p-values': {
    summary: 'The probability of seeing results at least as extreme as yours if the null hypothesis were true — NOT the probability that the null is true.',
    simple: 'Suppose the new and old checkout pages truly convert equally (the null hypothesis). The p-value answers: in that world, how often would random noise alone produce a difference as big as the one we observed, or bigger? A p-value of 0.016 means "only about 1.6% of the time". Small p-values mean the data are surprising under the null; they do not tell you the chance that the null is true or how big the effect is.',
    why: 'P-values are everywhere — A/B testing tools, statsmodels regression tables, feature-selection scores — and they are the most misinterpreted number in data science. Reading them correctly prevents launching features on noise, discarding features because of under-powered tests, and over-claiming results to stakeholders.',
    how: [
      'Assume H₀ is true and work out the distribution of the test statistic under it (the "null distribution").',
      'Compute the statistic from your data.',
      'p-value = probability under H₀ of a statistic at least as extreme (both tails for a two-sided test).',
      'Compare with α chosen in advance: p ≤ α ⇒ statistically significant.',
      'Alternative computation: a permutation test shuffles the group labels many times to build the null distribution empirically.',
      'Always report the effect size and confidence interval alongside.',
    ],
    whenToUse: [
      'Where you meet it in ML: A/B test results for models and product features',
      '`f_classif`, `chi2`, `f_regression` in sklearn feature selection return p-values for each feature',
      'statsmodels regression summaries (p-value per coefficient)',
      'Drift tests (KS test) in monitoring; comparing models with paired tests',
    ],
    whenToAvoid: [
      'Common misreading: p = 0.03 does NOT mean a 3% chance the null is true, nor a 97% chance the effect is real',
      'Common misreading: p > 0.05 does NOT show "no effect" — absence of evidence is not evidence of absence',
      'A p-value does not measure the size or business importance of an effect (huge samples make tiny effects significant)',
      'Limitation: with many tests, about α of them will be "significant" by chance — adjust for multiple comparisons',
      '0.049 and 0.051 are practically the same evidence; avoid treating 0.05 as a magic cliff',
    ],
    pros: ['A standard, comparable measure of surprise under H₀', 'Works with any test, including permutation tests', 'Controls false positives when used as pre-planned'],
    cons: ['Very easy to misinterpret', 'Confounds effect size with sample size', 'Encourages binary "significant/not" thinking'],
    math: {
      formulas: [
        { label: 'Two-sided p-value', tex: String.raw`p = P\big(|T| \ge |t_{\text{obs}}| \;\big|\; H_0\big)` },
        { label: 'For a z statistic', tex: String.raw`p = 2\,\big(1-\Phi(|z|)\big)` },
        { label: 'Permutation p-value', tex: String.raw`p \approx \frac{1 + \#\{b: |T^{(b)}| \ge |t_{\text{obs}}|\}}{1 + B}` },
      ],
      symbols: [
        ['T', 'test statistic as a random variable under H₀'],
        [String.raw`t_{\text{obs}}`, 'the statistic computed from your data'],
        [String.raw`H_0`, 'null hypothesis'],
        [String.raw`\Phi`, 'standard normal CDF'],
        ['z', 'observed z statistic'],
        [String.raw`T^{(b)}`, 'statistic after the b-th random shuffle of group labels'],
        ['B', 'number of permutations'],
      ],
      notes: 'z = 2.41 → p = 2(1 − Φ(2.41)) ≈ 0.016. Under H₀, p-values are uniformly distributed between 0 and 1, so 5% of them fall below 0.05 by chance.',
    },
    example: 'A product manager reads "p = 0.03" on a new onboarding flow and announces "we are 97% sure it works". The correct statement: "if the new flow had no effect, a difference this large would show up only about 3% of the time." Combined with the interval (+0.1 to +2.0 percentage points in activation) the team decides the uplift is real but possibly small, and keeps the test running for a precise estimate.',
    code: String.raw`import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
a = rng.normal(50, 10, 200)            # e.g. minutes watched, control
b = rng.normal(52.5, 10, 200)          # treatment
t, p = stats.ttest_ind(b, a)
print(f"t-test: t = {t:.3f}, p = {p:.4f}")

# Permutation test: build the null distribution by shuffling labels
obs = b.mean() - a.mean()
pooled = np.r_[a, b]
B = 5000
perm = np.empty(B)
for i in range(B):
    rng.shuffle(pooled)
    perm[i] = pooled[200:].mean() - pooled[:200].mean()
p_perm = (1 + np.sum(np.abs(perm) >= abs(obs))) / (1 + B)
print(f"observed diff = {obs:.2f}, permutation p = {p_perm:.4f}")

# Under H0, p-values are uniform: ~5% fall below 0.05
pvals = np.array([stats.ttest_ind(rng.normal(size=50), rng.normal(size=50)).pvalue for _ in range(4000)])
print(f"share p<0.05 under H0: {np.mean(pvals < 0.05):.3f}; share p<0.5: {np.mean(pvals < 0.5):.3f}")

# 20 useless features tested -> some look 'significant' by chance
X = rng.normal(size=(100, 20)); y = rng.integers(0, 2, 100)
from sklearn.feature_selection import f_classif
_, fp = f_classif(X, y)
print("noise features with p<0.05:", int(np.sum(fp < 0.05)), "| after Bonferroni:", int(np.sum(fp < 0.05 / 20)))`,
    output: 'Prints a t-test p-value and a permutation-test p-value that closely agree for the same data, shows that under a true null about 5% of p-values fall below 0.05 and about 50% below 0.5 (uniform), and shows that testing 20 pure-noise features can yield chance "significant" ones that Bonferroni correction removes.',
    pitfalls: [
      'Saying "p is the probability the null hypothesis is true".',
      'Treating p > 0.05 as proof of no effect.',
      'Selecting features by p-value from many tests without correction, then reporting those p-values as if pre-planned.',
    ],
    related: ['hypothesis-testing', 'confidence-intervals', 'statistical-significance', 'ab-testing', 'anova-f-test', 'chi-square-selection'],
    next: ['confidence-intervals'],
    nextText: 'Confidence intervals answer the more useful question: how big is the effect, and how sure are we?',
  },

  'confidence-intervals': {
    summary: 'A range computed from data that, by a procedure that works 95% of the time, contains the true value — it shows both the estimate and its uncertainty.',
    simple: 'Your model scores 0.84 AUC on validation. Is the true performance 0.84 exactly? No — another sample would give a slightly different number. A 95% confidence interval, say 0.81–0.87, gives the range of plausible values. The "95%" describes the method: if you repeated the whole sampling and interval-building many times, about 95% of the intervals would contain the true value.',
    why: 'A single number hides its precision. Intervals tell stakeholders how much to trust an estimate, show whether two models really differ (and by how much), and convey effect size and uncertainty together — far more informative than a p-value alone. In ML they are essential for small test sets, A/B tests and reporting CV results.',
    how: [
      'Pick the quantity: a mean, proportion, difference, AUC, RMSE…',
      'Normal/t interval (via CLT): estimate ± critical value × standard error, e.g. x̄ ± t·s/√n.',
      'Proportion: p̂ ± 1.96·√(p̂(1 − p̂)/n) (or the more accurate Wilson interval for small n).',
      'Bootstrap (works for any metric): resample the data with replacement many times, recompute the metric each time, and take the 2.5th and 97.5th percentiles.',
      'Width shrinks with √n: 4× the data halves the width.',
      'If an interval for a difference excludes 0, the corresponding two-sided test at α = 0.05 is significant.',
    ],
    whenToUse: [
      'Where you meet it in ML: reporting test-set metrics (accuracy, AUC, RMSE) with uncertainty, via bootstrap',
      'Summarising cross-validation scores (mean ± spread across folds — remembering folds are not independent)',
      'A/B tests: interval for the uplift in conversion or revenue',
      'Regression coefficient intervals in statsmodels; prediction intervals for forecasts (a different, wider concept)',
    ],
    whenToAvoid: [
      'Common misreading: "there is a 95% probability the true value lies in THIS interval" — in the frequentist view the true value is fixed; the 95% refers to the long-run success rate of the method',
      'Common misreading: a confidence interval for the mean is not a range containing 95% of individual data points (that is a prediction/tolerance interval)',
      'Overlapping intervals for two groups do not by themselves prove "no significant difference" — compute an interval for the difference',
      'Limitation: intervals assume independent, representative samples; biased data gives precisely wrong intervals',
    ],
    pros: ['Shows effect size and uncertainty together', 'Bootstrap version works for any metric', 'More informative than a bare p-value'],
    cons: ['Frequently misinterpreted', 'Normal intervals fail for small/skewed samples', 'Ignores bias from non-representative data'],
    math: {
      formulas: [
        { label: 't-interval for a mean', tex: String.raw`\bar x \pm t_{1-\alpha/2,\,n-1}\cdot\frac{s}{\sqrt n}` },
        { label: 'Interval for a proportion', tex: String.raw`\hat p \pm z_{1-\alpha/2}\sqrt{\frac{\hat p(1-\hat p)}{n}}` },
        { label: 'Percentile bootstrap', tex: String.raw`\big[\hat\theta^{*}_{(\alpha/2)},\ \hat\theta^{*}_{(1-\alpha/2)}\big]` },
      ],
      symbols: [
        [String.raw`\bar x`, 'sample mean'],
        ['s', 'sample standard deviation'],
        ['n', 'sample size'],
        [String.raw`t_{1-\alpha/2,\,n-1}`, 't critical value (≈ 1.96 for large n at 95%)'],
        [String.raw`\hat p`, 'observed proportion'],
        [String.raw`z_{1-\alpha/2}`, 'normal critical value (1.96 for 95%)'],
        [String.raw`\alpha`, '1 − confidence level (0.05 for 95%)'],
        [String.raw`\hat\theta^{*}_{(q)}`, 'q-th percentile of the metric over bootstrap resamples'],
      ],
      notes: 'Accuracy 0.90 on 400 test rows: 0.90 ± 1.96·√(0.09/400) = 0.90 ± 0.029 → [0.871, 0.929].',
    },
    example: 'A healthtech startup compares two triage models on a 600-patient test set: recall 0.82 vs 0.79. Bootstrapping the difference gives a 95% CI of −0.01 to +0.07. Since it includes 0, they cannot claim the new model is better yet, and they budget for labelling 1,500 more cases to narrow the interval.',
    code: String.raw`import numpy as np
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# t-interval for a mean (delivery time in minutes)
rng = np.random.default_rng(42)
times = rng.normal(32, 6, 40)
lo, hi = stats.t.interval(0.95, df=len(times) - 1, loc=times.mean(), scale=stats.sem(times))
print(f"mean delivery {times.mean():.2f} min, 95% CI [{lo:.2f}, {hi:.2f}]")

# Bootstrap CI for test AUC
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
proba = model.predict_proba(Xte)[:, 1]
aucs = []
for _ in range(2000):
    idx = rng.integers(0, len(yte), len(yte))
    if len(np.unique(yte[idx])) == 2:
        aucs.append(roc_auc_score(yte[idx], proba[idx]))
print(f"test AUC {roc_auc_score(yte, proba):.4f}, bootstrap 95% CI [{np.percentile(aucs, 2.5):.4f}, {np.percentile(aucs, 97.5):.4f}]")

# Coverage: ~95% of intervals contain the true mean (the meaning of '95%')
cover = 0
for _ in range(2000):
    s = rng.normal(32, 6, 40)
    l, h = stats.t.interval(0.95, df=39, loc=s.mean(), scale=stats.sem(s))
    cover += l <= 32 <= h
print(f"coverage over 2000 repeated studies: {cover / 2000:.3f}")`,
    output: 'Prints a 95% t-interval for mean delivery time, the test-set AUC of a logistic regression on the breast-cancer data with its bootstrap 95% interval, and a simulation showing about 95% of repeatedly built intervals contain the true mean — which is what "95% confidence" means.',
    pitfalls: [
      'Saying "95% probability the true value is in this interval" for a single computed interval.',
      'Confusing a confidence interval for the mean with the spread of individual values.',
      'Comparing models by checking whether their separate intervals overlap instead of computing an interval for the difference (ideally paired, on the same test set).',
      'Treating CV fold scores as independent when computing intervals.',
    ],
    related: ['p-values', 'hypothesis-testing', 'central-limit-theorem', 'ab-testing', 'cv-scores', 'model-comparison', 'statistical-significance'],
    next: ['s8', 's7-optim'],
    nextText: 'You now have the core math. Continue with optimization & regularization in this stage, or move on to training models in stage 8.',
  },
};
