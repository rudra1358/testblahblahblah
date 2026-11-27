// Stage 12 — MLOps: monitoring, drift, logging & alerts
export default {
  's12-monitoring': {
    summary: 'Watch a live model for data drift, concept drift, prediction drift and performance decay, with logging and alerts that tell you when to act.',
    simple: 'Once a model is live, you need a "health check-up" running all the time. This group covers what can go wrong (inputs change, the input→output relationship changes, predictions shift, accuracy falls), how to measure each one with simple statistics, how to log the data you need, and how to turn measurements into alerts that a human acts on.',
  },

  'model-monitoring': {
    summary: 'Continuously measure a deployed model\'s inputs, outputs, live performance and system health, and compare them against a reference period.',
    simple: 'Model monitoring is like the dashboard of a car. System metrics (latency, errors, throughput) tell you the engine is running; ML metrics tell you whether you are still going in the right direction. You compare live data with a reference — usually the training or validation data — and watch four things: input distributions (data drift), the distribution of predictions (prediction drift), true performance once real outcomes are known, and data-quality issues like nulls or unseen categories. Free/open-source tools include Evidently, NannyML, whylogs and Prometheus + Grafana; cloud providers and vendors such as Arize or Fiddler offer paid managed options.',
    why: 'ML models fail silently: the API still returns HTTP 200 with a confident-looking number even when the number is wrong. Real outcomes (labels) often arrive weeks later, so you also need early-warning signals from inputs and predictions. Monitoring is how you notice decay before the business does.',
    how: [
      'Choose a reference window (training/validation data or the first stable weeks in production).',
      'Log every prediction with its inputs, model version and timestamp (see Logging).',
      'Every day/hour, compute data-quality checks (nulls, schema, out-of-range values, unseen categories).',
      'Compute drift statistics per feature (PSI, KS test, chi-square) and on predictions.',
      'When labels arrive, join them to logged predictions and compute the real metric (accuracy, AUC, MAE) on a rolling window — accounting for label delay.',
      'Track business KPIs (approval rate, revenue, fraud loss) alongside ML metrics.',
      'Set thresholds and alerts, and send drift or performance alerts into the feedback-loop decision.',
    ],
    whenToUse: [
      'Every production model — the only question is how sophisticated',
      'Models whose inputs come from people, markets or other systems that change',
      'Long label delays where early-warning drift signals matter',
    ],
    whenToAvoid: [
      'Do not alert on every tiny statistical change of every feature — monitor the important features and tune thresholds to avoid alert fatigue',
      'Do not rely on drift metrics alone when labels are available quickly — measure true performance instead',
    ],
    pros: [
      'Catches silent failures early',
      'Gives evidence for when (and why) to retrain',
      'Builds stakeholder trust in the model',
    ],
    cons: [
      'Requires prediction logging and label pipelines',
      'Thresholds need tuning; false alarms are common at first',
      'Drift does not always mean worse performance',
    ],
    math: {
      formulas: [
        { label: 'Data drift', tex: String.raw`P_{\text{live}}(X) \neq P_{\text{ref}}(X)` },
        { label: 'Concept drift', tex: String.raw`P_{\text{live}}(y \mid X) \neq P_{\text{ref}}(y \mid X)` },
        { label: 'Prediction drift', tex: String.raw`P_{\text{live}}(\hat y) \neq P_{\text{ref}}(\hat y)` },
      ],
      symbols: [['X', 'model inputs (features)'], ['y', 'true outcome'], [String.raw`\hat y`, 'model prediction'], [String.raw`P_{\text{ref}}`, 'distribution in the reference window']],
      notes: 'The three kinds of change you monitor. Data and prediction drift can be measured immediately; concept drift needs labels.',
    },
    example: 'An Indore microfinance lender monitors its loan-approval model. Each morning a job compares yesterday\'s applicants with the training data (PSI on income, age, loan amount), tracks the approval rate, and — because repayment labels take 90 days — computes rolling accuracy on loans that have matured. A Grafana dashboard shows all three to the risk team.',
    code: String.raw`import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

rng = np.random.default_rng(42)
ref = pd.DataFrame({"income": rng.normal(40000, 10000, 5000), "age": rng.normal(35, 8, 5000)})
live = pd.DataFrame({"income": rng.normal(46000, 11000, 1500), "age": rng.normal(35, 8, 1500)})
live.loc[rng.choice(1500, 30, replace=False), "age"] = np.nan   # data-quality issue

report = []
for col in ref.columns:
    stat, p = ks_2samp(ref[col].dropna(), live[col].dropna())
    report.append({"feature": col,
                   "null_pct_live": round(live[col].isna().mean() * 100, 2),
                   "ref_mean": round(ref[col].mean(), 1),
                   "live_mean": round(live[col].mean(), 1),
                   "ks_stat": round(stat, 3),
                   "drift": p < 0.01})
print(pd.DataFrame(report).to_string(index=False))`,
    output: 'A small daily monitoring report: `income` shows a higher live mean (~46,000 vs ~40,000), a KS statistic around 0.2 and drift=True; `age` shows 2% nulls in live data but drift=False.',
    pitfalls: [
      'Monitoring only latency and HTTP errors — the model can be "up" and wrong.',
      'Forgetting label delay and declaring "accuracy is fine" using only the labels that arrived early (often a biased subset).',
      'Using p-values on huge samples: with millions of rows, KS flags tiny, harmless differences — also look at effect size (KS statistic, PSI).',
    ],
    related: ['data-drift', 'concept-drift', 'prediction-drift', 'performance-degradation', 'ml-logging', 'alerts', 'deployed-model'],
    next: ['data-drift', 'ml-logging', 'dec-feedback-loop'],
    nextText: 'Learn the concrete drift tests, make sure predictions are logged, and route alerts into the feedback-loop decision.',
  },

  'data-drift': {
    summary: 'Data (covariate) drift: the distribution of model inputs P(X) changes compared with training data — detect it with PSI, the KS test and chi-square.',
    simple: 'Data drift means the inputs your model sees today look different from the inputs it was trained on. Maybe a marketing campaign brought in younger customers, inflation raised average incomes, or a new city launched. The model\'s learned rules might still be right, but it is now operating in regions it saw rarely during training. You detect it by comparing each feature\'s distribution in a recent window against a reference window: Population Stability Index (PSI) and the Kolmogorov-Smirnov (KS) test for numerical features, and the chi-square test for categorical ones.',
    why: 'Labels often arrive late, but inputs are available instantly. Data drift is therefore your earliest warning sign that performance might soon drop. It also catches upstream bugs — a unit change from rupees to thousands of rupees shows up as dramatic drift.',
    how: [
      'Pick a reference sample (training data) and a current window (e.g. last 7 days of production inputs).',
      String.raw`Numerical features — PSI: bin the reference into ~10 quantile bins, compute the share of reference vs current rows per bin, and sum $(a_i - e_i)\ln(a_i / e_i)$.`,
      'Numerical features — KS test: `scipy.stats.ks_2samp(ref, cur)` gives the maximum gap between the two cumulative distributions (statistic D) and a p-value.',
      'Categorical features — chi-square: build a contingency table of category counts (reference vs current) and run `scipy.stats.chi2_contingency`; also check for brand-new categories.',
      'Interpret with conventional rules of thumb for PSI: below 0.1 little change, 0.1–0.25 moderate change worth investigating, above 0.25 significant shift. These are industry conventions (from credit scoring), not laws — tune them per feature.',
      'Weight by importance: drift in a top-5 feature matters far more than in a feature the model barely uses.',
      'If drift is confirmed, check whether performance actually dropped and follow the feedback-loop decision (often back to EDA in stage 2).',
    ],
    whenToUse: [
      'Labels arrive with a delay (loans, insurance claims, churn) and you need early warning',
      'Inputs depend on user behaviour, seasons, markets or upstream systems',
      'Deciding whether a retraining trigger should fire',
    ],
    whenToAvoid: [
      'Do not treat a statistically significant KS p-value on millions of rows as a business problem by itself — check effect size and performance',
      'Expected seasonal shifts (Diwali sales spikes) should be compared against the same season last year, not against a flat reference, or you will alert every festival',
    ],
    pros: [
      'Available immediately — no labels needed',
      'Simple, cheap, explainable statistics',
      'Also catches upstream data bugs and unit changes',
    ],
    cons: [
      'Drift does not necessarily mean worse predictions',
      'Many features × many windows → many false alarms (multiple testing)',
      'Univariate tests miss changes in feature combinations (correlations)',
    ],
    math: {
      formulas: [
        { label: 'Population Stability Index', tex: String.raw`\mathrm{PSI} = \sum_{i=1}^{B} (a_i - e_i)\,\ln\!\frac{a_i}{e_i}` },
        { label: 'Kolmogorov-Smirnov statistic', tex: String.raw`D = \sup_x \left| F_{\text{ref}}(x) - F_{\text{cur}}(x) \right|` },
        { label: 'Chi-square statistic', tex: String.raw`\chi^2 = \sum_{k} \frac{(O_k - E_k)^2}{E_k}` },
      ],
      symbols: [
        ['B', 'number of bins (often 10)'],
        ['e_i', 'share of reference (expected) rows in bin i'],
        ['a_i', 'share of current (actual) rows in bin i'],
        [String.raw`F(x)`, 'empirical cumulative distribution function'],
        ['O_k, E_k', 'observed and expected counts in cell k of the contingency table'],
      ],
      notes: 'Add a tiny epsilon to empty bins before taking the log, otherwise PSI becomes infinite. PSI conventions: < 0.1 stable, 0.1–0.25 moderate, > 0.25 significant.',
    },
    example: 'A Gurugram car-insurance pricing model was trained when most policies were for petrol hatchbacks. A year later, EV policies jump from 2% to 15% of new business. Chi-square on `fuel_type` gives p ≈ 0 and PSI on `vehicle_value` reaches 0.31, so the team re-runs EDA on the new mix (stage 2) and retrains with recent data before premiums for EVs become badly mispriced.',
    code: String.raw`import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency

def psi(reference, current, bins=10, eps=1e-6):
    """Population Stability Index with quantile bins from the reference."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(reference, edges)[0] / len(reference)
    a = np.histogram(current, edges)[0] / len(current)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))

def psi_label(v):
    return "stable" if v < 0.1 else ("moderate" if v < 0.25 else "significant")

rng = np.random.default_rng(42)
ref = pd.DataFrame({
    "income": rng.lognormal(10.5, 0.5, 10000),
    "age": rng.normal(35, 9, 10000),
    "city": rng.choice(["Mumbai", "Delhi", "Pune", "Jaipur"], 10000, p=[0.4, 0.3, 0.2, 0.1]),
})
cur = pd.DataFrame({
    "income": rng.lognormal(10.8, 0.55, 3000),           # incomes rose
    "age": rng.normal(35, 9, 3000),                      # unchanged
    "city": rng.choice(["Mumbai", "Delhi", "Pune", "Jaipur"], 3000, p=[0.25, 0.25, 0.2, 0.3]),
})

for col in ["income", "age"]:
    value = psi(ref[col], cur[col])
    d, p = ks_2samp(ref[col], cur[col])
    print(f"{col:6s} PSI={value:.3f} ({psi_label(value)})  KS D={d:.3f} p={p:.2e}")

table = pd.crosstab(pd.concat([ref["city"], cur["city"]]),
                    ["ref"] * len(ref) + ["cur"] * len(cur))
chi2, p, dof, _ = chi2_contingency(table)
print(f"city   chi2={chi2:.1f} dof={dof} p={p:.2e}")
new_categories = set(cur["city"]) - set(ref["city"])
print("Unseen categories:", new_categories or "none")`,
    output: 'income: PSI around 0.35 (significant) with KS D ≈ 0.25 and a tiny p-value; age: PSI below 0.01 (stable) and a large p-value; city: a large chi-square with p ≈ 0, flagging the shift towards Jaipur; "Unseen categories: none".',
    pitfalls: [
      'Computing bins on the current data instead of fixing them from the reference — results then are not comparable over time.',
      'Empty bins causing division by zero / infinite PSI — clip with a small epsilon.',
      'Running dozens of tests and acting on every p < 0.05 (multiple testing) — use effect sizes, stricter thresholds, or require drift for several consecutive windows.',
      'Comparing a festival week with a non-festival reference and calling normal seasonality "drift".',
    ],
    related: ['concept-drift', 'prediction-drift', 'model-monitoring', 'hypothesis-testing', 'p-values', 'distribution-analysis', 'alerts'],
    next: ['concept-drift', 'performance-degradation', 'dec-feedback-loop'],
    nextText: 'Check whether the input shift also broke the X→y relationship (concept drift) and whether real performance dropped, then use the feedback-loop decision.',
  },

  'concept-drift': {
    summary: 'Concept drift: the relationship between inputs and target, P(y|X), changes — the same inputs now lead to different outcomes, so the model\'s learned rules are stale.',
    simple: 'With concept drift the world\'s rules change, not just its inputs. The same customer profile that used to be safe now defaults, or the same email words that used to mean spam are now normal. Inputs may look exactly like the training data, so input-drift checks stay quiet — the only reliable way to see concept drift is to compare predictions with real outcomes (labels) once they arrive. It can be sudden (a new regulation, COVID lockdown), gradual (slowly changing tastes), or recurring (seasonal patterns).',
    why: 'Concept drift is the most dangerous kind of change because it directly makes the model wrong, and it can hide behind stable input distributions. Detecting it tells you that retraining on recent labelled data — and often rethinking features — is required, not just recalibration.',
    how: [
      'Keep logging predictions; join true labels when they arrive (respecting label delay).',
      'Compute the performance metric on rolling windows (e.g. weekly accuracy, AUC, MAE) and compare with the validation baseline.',
      'Check data drift at the same time: performance drop + no data drift strongly suggests concept drift.',
      'Slice performance by segment (region, product, channel) — concept drift often starts in one segment.',
      'Inspect how the relationship changed: compare feature–target plots or SHAP values between old and new periods.',
      'Respond by revisiting features (stage 4) and retraining on recent data; consider weighting recent data more or using online learning for fast-changing domains.',
    ],
    whenToUse: [
      'Domains where behaviour, rules or adversaries change: fraud, credit, pricing, recommendations, spam',
      'After known external shocks (new regulation, pandemic, competitor launch)',
      'When performance drops but input distributions look stable',
    ],
    whenToAvoid: [
      'Do not diagnose concept drift from a handful of labels — wait for enough labelled samples for a stable estimate',
      'Do not confuse a pipeline bug (wrong feature values) with concept drift — check data quality first',
    ],
    pros: [
      'Identifies the cases where retraining is truly necessary',
      'Performance-based detection is directly tied to business impact',
      'Segment analysis reveals where the world changed',
    ],
    cons: [
      'Needs labels, which may arrive weeks or months later',
      'Hard to separate from noise in small samples',
      'Fixing it may require new features, not just new data',
    ],
    math: {
      formulas: [
        { label: 'Concept drift', tex: String.raw`P_t(y \mid X) \neq P_{t+\Delta}(y \mid X)` },
        { label: 'Rolling accuracy', tex: String.raw`\mathrm{Acc}_w = \frac{1}{|W|}\sum_{i \in W} \mathbb{1}[\hat y_i = y_i]` },
      ],
      symbols: [['W', 'the set of labelled predictions in the rolling window'], [String.raw`\mathbb{1}[\cdot]`, '1 if the condition is true, else 0'], [String.raw`\Delta`, 'time elapsed since training']],
      notes: 'Note that $P(X)$ may be unchanged — that is why input-drift tests cannot detect pure concept drift.',
    },
    example: 'A UPI fraud model at a Bengaluru payments company learned that late-night, high-value transfers to new payees were risky. Fraudsters adapt and start using small daytime transfers through mule accounts. Inputs look normal (no data drift), but weekly recall on confirmed fraud falls from 0.82 to 0.55. The team adds new graph features (payee account age, fan-in) in stage 4 and retrains on the last 3 months.',
    code: String.raw`import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(42)

def make_period(n, flip=False):
    X = rng.normal(0, 1, size=(n, 2))
    logits = 2 * X[:, 0] - 1 * X[:, 1]
    if flip:                      # the relationship changes, inputs do not
        logits = -1 * X[:, 0] - 1 * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y

X_train, y_train = make_period(5000)
model = LogisticRegression().fit(X_train, y_train)

for week in range(1, 7):
    X_w, y_w = make_period(1000, flip=week >= 4)       # concept drift from week 4
    ks_p = ks_2samp(X_train[:, 0], X_w[:, 0]).pvalue
    acc = (model.predict(X_w) == y_w).mean()
    print(f"week {week}: KS p-value (feature 0) = {ks_p:.2f}   accuracy = {acc:.3f}")`,
    output: 'Weeks 1–3 show accuracy around 0.78–0.80; from week 4 accuracy falls to roughly 0.5 or below, while the KS p-values stay mostly large (an occasional small value is random noise) — inputs did not drift, the concept did.',
    pitfalls: [
      'Relying only on input-drift tests and missing concept drift entirely.',
      'Measuring performance only on labels that arrived early (e.g. quick defaults), which are a biased subset.',
      'Retraining on all history, so old, now-wrong patterns outvote the new ones.',
    ],
    related: ['data-drift', 'performance-degradation', 'retraining', 'online-learning', 'error-analysis', 'feature-engineering-overview'],
    next: ['dec-feedback-loop', 'retraining'],
    nextText: 'Concept drift usually sends you back to feature engineering (stage 4) and then retraining on recent data — the feedback-loop decision explains how to confirm that.',
  },

  'prediction-drift': {
    summary: 'Prediction (output) drift: the distribution of the model\'s outputs P(ŷ) changes — e.g. approval rate or average score shifts — a fast, label-free warning signal.',
    simple: 'Prediction drift means the model is suddenly saying different things on average: approving 40% of loans instead of 25%, predicting higher delivery times, or flagging twice as many transactions as fraud. You can measure it instantly because you have the predictions — no labels needed. It does not tell you why, but it is a cheap, sensitive alarm that something upstream (inputs, a pipeline bug, the world) has changed.',
    why: 'Business teams feel prediction drift directly — more rejections, more alerts for investigators, different prices. It is often the first thing to move after a pipeline bug and is easy to monitor with one metric, so it complements per-feature data-drift checks.',
    how: [
      'Store the reference distribution of predicted scores (or classes) from validation or the first stable weeks.',
      'For scores/regression outputs, compute PSI and the KS statistic between reference and recent windows.',
      'For classes, track the predicted-positive rate (or class shares) and test with chi-square.',
      'Plot it daily with a tolerance band; set alerts on sudden jumps.',
      'When it fires, look at data drift per feature and data-quality checks to find the cause.',
      'Remember: some prediction drift is expected when the real world changes (e.g. more fraud really happening).',
    ],
    whenToUse: [
      'As an always-on, label-free health signal for every model',
      'Models whose decisions have operational capacity limits (investigators, call-centre agents)',
      'Catching pipeline bugs quickly after deployments of upstream systems',
    ],
    whenToAvoid: [
      'Do not treat prediction drift alone as proof the model is wrong — confirm with labels or input checks',
      'Do not compare against a reference from a different season without accounting for seasonality',
    ],
    pros: [
      'Needs no labels; available in real time',
      'One signal summarises changes across all inputs',
      'Directly linked to business impact (approval rates, workloads)',
    ],
    cons: [
      'Says something changed, not what or why',
      'Can stay flat even when accuracy drops (concept drift)',
      'Sensitive to legitimate real-world changes',
    ],
    math: {
      formulas: [
        { label: 'Score PSI', tex: String.raw`\mathrm{PSI}_{\hat y} = \sum_{i=1}^{B} (a_i - e_i)\ln\frac{a_i}{e_i}` },
        { label: 'Positive rate', tex: String.raw`\hat p = \frac{1}{n}\sum_{i=1}^{n} \mathbb{1}[\hat y_i = 1]` },
      ],
      symbols: [['e_i, a_i', 'reference and current share of predicted scores in bin i'], [String.raw`\hat p`, 'share of predictions that are positive']],
      notes: 'The same PSI conventions (0.1 / 0.25) are commonly reused for score distributions.',
    },
    example: 'A Hyderabad credit-card issuer\'s fraud model normally flags 1.2% of transactions. After a payment-gateway update, the flag rate jumps to 4% overnight and the investigation team is swamped. Prediction-drift alerts fire within an hour; feature checks reveal that the gateway now sends `amount` in paise instead of rupees — a pipeline issue, so the team goes back to preprocessing (stage 3) and adds input validation.',
    code: String.raw`import numpy as np
from scipy.stats import ks_2samp, chi2_contingency
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

def psi(ref, cur, bins=10, eps=1e-6):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    a = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))

X, y = make_classification(n_samples=6000, n_features=5, random_state=42)
model = LogisticRegression(max_iter=1000).fit(X[:3000], y[:3000])

ref_scores = model.predict_proba(X[3000:4500])[:, 1]
X_bug = X[4500:].copy()
X_bug[:, 0] = X_bug[:, 0] * 100          # upstream unit bug on one feature
cur_scores = model.predict_proba(X_bug)[:, 1]

print(f"Score PSI = {psi(ref_scores, cur_scores):.3f}")
print(f"KS D      = {ks_2samp(ref_scores, cur_scores).statistic:.3f}")
ref_pos, cur_pos = (ref_scores > 0.5).sum(), (cur_scores > 0.5).sum()
print(f"Positive rate: ref={ref_pos / len(ref_scores):.2%}  cur={cur_pos / len(cur_scores):.2%}")
chi2, p, _, _ = chi2_contingency([[ref_pos, len(ref_scores) - ref_pos], [cur_pos, len(cur_scores) - cur_pos]])
print(f"Chi-square p-value = {p:.2e}")`,
    output: 'A large score PSI (well above 0.25) and KS D because the scaled feature pushes scores towards 0 or 1; yet the positive rate barely moves (about 51% vs 53%) and its chi-square test is not significant. Lesson: monitor the full score distribution, not just the thresholded rate — and all of this works without labels.',
    pitfalls: [
      'Only tracking the mean score — a distribution can change shape while the mean stays the same.',
      'Ignoring prediction drift because "accuracy will tell us" — labels may be months away.',
      'Changing the decision threshold to "fix" prediction drift without finding the cause.',
    ],
    related: ['data-drift', 'concept-drift', 'model-monitoring', 'alerts', 'threshold-tuning', 'input-validation'],
    next: ['performance-degradation', 'dec-feedback-loop'],
    nextText: 'Confirm with real performance once labels arrive, then use the feedback-loop decision to find the cause.',
  },

  'performance-degradation': {
    summary: 'Track the model\'s real metric (accuracy, AUC, MAE…) over time once true labels arrive, handling label delay, and detect when it falls below an agreed baseline.',
    simple: 'Performance degradation is the actual drop in how well the model does its job, measured with ground truth. The catch is label delay: you learn whether a loan defaulted after months, whether a customer churned after a billing cycle, whether a delivery was late after it arrives. So you log predictions now, join labels later, and compute metrics on rolling windows of "matured" predictions — comparing them with the validation baseline and a minimum acceptable level agreed with the business.',
    why: 'Drift metrics are proxies; performance is the truth. A model can drift without getting worse, or get worse without obvious drift. Measuring real performance — and knowing how fresh that measurement is — is the only way to decide confidently that retraining or redesign is needed.',
    how: [
      'Log prediction ID, timestamp, model version and score at prediction time.',
      'Build a label pipeline that joins outcomes to predictions when they become known; record the label date.',
      'Define the maturity period (label delay), e.g. "a loan\'s 90-day default label is final after 90 days".',
      'Compute the metric on rolling windows of matured predictions only (e.g. 4-week rolling AUC) and on key segments.',
      'Compare with the validation baseline and an agreed floor (e.g. "alert if rolling accuracy is more than 5 points below baseline for 2 consecutive weeks").',
      'While waiting for labels, rely on drift and prediction-drift signals, and consider proxy labels (e.g. early payment missed).',
      'When degradation is confirmed, diagnose its type with the feedback-loop decision.',
    ],
    whenToUse: [
      'Every model where ground truth eventually becomes available',
      'Deciding whether to trigger retraining or roll back',
      'Comparing champion and challenger in production',
    ],
    whenToAvoid: [
      'Do not compute metrics on immature windows — recent loans look "non-defaulted" simply because time has not passed',
      'Do not use performance measured only on cases where the model\'s decision allowed a label (e.g. only approved loans) without acknowledging the selection bias',
    ],
    pros: [
      'Measures what actually matters — real accuracy',
      'Clear, explainable trigger for retraining',
      'Enables segment-level diagnosis',
    ],
    cons: [
      'Labels can be delayed, partial or expensive',
      'Selection bias: you only see outcomes for cases the model let through',
      'Noisy for small windows or rare classes',
    ],
    math: {
      formulas: [
        { label: 'Rolling metric on matured labels', tex: String.raw`M_t = \mathrm{metric}\big(\{(y_i,\hat y_i) : t - w - d \le t_i < t - d\}\big)` },
        { label: 'Degradation alert', tex: String.raw`M_{\text{baseline}} - M_t > \delta` },
      ],
      symbols: [['t_i', 'prediction time of row i'], ['d', 'label delay (maturity period)'], ['w', 'window length'], [String.raw`\delta`, 'tolerated drop agreed with the business']],
      notes: 'Only predictions older than the label delay $d$ are used, so the metric always lags reality by at least $d$.',
    },
    example: 'A Chennai telecom predicts which prepaid users will not recharge within 30 days. Predictions made in week 1 can only be scored in week 5. The monitoring job computes 4-week rolling recall on matured predictions; when it falls from 0.71 to 0.62 for two consecutive weeks — mostly in rural Tamil Nadu after a competitor\'s cheap data pack — a retraining alert is raised.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
days = pd.date_range("2024-01-01", periods=120, freq="D")
rows = []
for i, day in enumerate(days):
    true_acc = 0.85 if i < 70 else 0.85 - (i - 70) * 0.004    # decay starts on day 70
    for _ in range(200):
        rows.append({"pred_date": day, "correct": rng.random() < true_acc})
log = pd.DataFrame(rows)

LABEL_DELAY = pd.Timedelta(days=30)        # outcomes known 30 days after prediction
today = days[-1]
matured = log[log["pred_date"] <= today - LABEL_DELAY]
print(f"Predictions logged: {len(log)}, with matured labels: {len(matured)}")

daily = matured.groupby("pred_date")["correct"].mean()
rolling = daily.rolling(14).mean()
baseline, tolerance = 0.85, 0.05
alerts = rolling[rolling < baseline - tolerance]
print(rolling.iloc[::14].round(3).to_string())
print("First alert date (by prediction date):", alerts.index.min().date() if len(alerts) else "none")`,
    output: 'Shows that only predictions older than 30 days have labels, prints the 14-day rolling accuracy every two weeks (about 0.85, then falling after day 70), and reports the first prediction date whose rolling accuracy fell more than 5 points below baseline — roughly 3 weeks after the decay began, plus the 30-day label delay before anyone could know.',
    pitfalls: [
      'Including immature predictions, making performance look better (or worse) than it is.',
      'Reporting a single overall number that hides a collapse in one segment.',
      'Not versioning which model made each prediction, so champion and challenger metrics get mixed.',
    ],
    related: ['concept-drift', 'data-drift', 'model-monitoring', 'retraining', 'business-metric-alignment', 'error-analysis'],
    next: ['dec-feedback-loop', 'retraining', 'alerts'],
    nextText: 'Confirmed degradation should raise an alert and go through the feedback-loop decision to choose between retraining and revisiting an earlier stage.',
  },

  'ml-logging': {
    summary: 'Record structured logs of every prediction (inputs, output, model version, latency, request ID) so you can monitor, debug, join labels and audit decisions.',
    simple: 'Logging is writing down what happened each time the model was called. For ML that means more than error messages: you store the input features, the prediction and score, the model version, a timestamp, a unique request ID, and how long it took. Use structured logs (JSON lines) so machines can query them. These logs feed monitoring, let you join real outcomes later, and let you answer "why did the model reject this customer on 3 March?".',
    why: 'Every other monitoring technique depends on data you logged. Without prediction logs you cannot compute drift, measure performance when labels arrive, reproduce a complaint, or provide the audit trail regulators expect.',
    how: [
      'Generate a unique request ID per prediction and return it to the caller (so outcomes can be joined later).',
      'Log in structured form (JSON): timestamp, request ID, model name and version, input features, prediction, score, latency.',
      'Separate concerns: application logs (errors), prediction logs (for ML monitoring) and audit logs (who changed what).',
      'Mask or hash personal data (names, phone numbers, Aadhaar/PAN) before logging; log only what you need.',
      'Ship logs to durable storage (object storage, a database or a log platform) — not just the container\'s disk.',
      'Set retention periods that satisfy both monitoring needs and privacy law.',
    ],
    whenToUse: [
      'Every production model, batch or real-time',
      'Any system where predictions may be questioned or audited',
      'Whenever you plan to monitor drift or performance',
    ],
    whenToAvoid: [
      'Do not log raw personal or sensitive data unless necessary and legally justified',
      'Do not write logs synchronously to slow storage in a low-latency API — use async or buffered logging',
    ],
    pros: [
      'Foundation for monitoring, debugging and auditing',
      'Enables label joins and future retraining data',
      'Cheap to add early, expensive to add later',
    ],
    cons: [
      'Storage cost and privacy risk',
      'Logging overhead can add latency if done naively',
      'Unstructured logs are hard to analyse',
    ],
    example: 'A Mumbai health-insurance claims model logs each prediction as a JSON line with claim ID, hashed policyholder ID, model version, top features and fraud score. When a hospital disputes a rejected claim two months later, the team retrieves the exact inputs and model version used and explains the decision with SHAP values.',
    code: String.raw`import hashlib, json, logging, time, uuid
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps(record.msg)

logger = logging.getLogger("predictions")
handler = logging.StreamHandler()            # in production: file / log shipper
handler.setFormatter(JsonFormatter())
logger.addHandler(handler)
logger.setLevel(logging.INFO)

X, y = make_classification(n_samples=500, n_features=4, random_state=42)
model = LogisticRegression().fit(X, y)
MODEL_VERSION = "loan-default:7"

def predict(features, customer_phone):
    start = time.perf_counter()
    score = float(model.predict_proba(np.array([features]))[0, 1])
    request_id = str(uuid.uuid4())
    logger.info({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "customer": hashlib.sha256(customer_phone.encode()).hexdigest()[:16],  # pseudonymised
        "features": [round(f, 3) for f in features],
        "score": round(score, 4),
        "decision": "reject" if score > 0.5 else "approve",
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    })
    return request_id, score

predict(list(X[0]), "+91-9800000001")
predict(list(X[1]), "+91-9800000002")`,
    output: 'Prints two JSON log lines, each with a timestamp, a UUID request ID, the model version, a hashed customer ID (no raw phone number), the rounded features, score, decision and latency in milliseconds.',
    pitfalls: [
      'Logging raw personal data (phone numbers, Aadhaar, health details) — a privacy and security liability.',
      'Not logging the model version, so you cannot tell which model made a bad decision.',
      'Logging only predictions you served and not those that failed validation, hiding pipeline problems.',
    ],
    related: ['model-monitoring', 'alerts', 'model-governance', 'performance-degradation', 'rest-api', 'input-validation'],
    next: ['alerts', 'model-monitoring'],
    nextText: 'Turn logged metrics into alerts with clear thresholds and owners.',
  },

  alerts: {
    summary: 'Automatic notifications when monitored metrics cross agreed thresholds — designed to be actionable, routed to an owner, and resistant to false alarms.',
    simple: 'An alert is a rule like "if PSI on income is above 0.25 for 3 days in a row, message the ML on-call channel". Good alerts are rare, meaningful and come with a runbook (a short "what to do" checklist). Bad alerts fire constantly until everyone ignores them — called alert fatigue. Tools: Prometheus Alertmanager and Grafana (free/open-source), cloud monitoring services, or PagerDuty/Opsgenie (paid) for on-call routing; even a scheduled script that posts to Slack or email works.',
    why: 'Dashboards are only useful if someone looks at them. Alerts make sure a problem reaches a person in time, and severity levels make sure a broken data pipeline wakes someone up while a mild drift waits until Monday.',
    how: [
      'List what to alert on: data-quality failures, data drift on top features, prediction drift, performance drop, latency/error rate, missing data (pipeline did not run).',
      'Set thresholds from baselines (e.g. PSI > 0.25, rolling accuracy more than 5 points below baseline, null rate > 2%).',
      'Reduce noise: require the condition for several consecutive windows, use minimum sample sizes, and group related alerts.',
      'Assign severity: critical (page someone now), warning (ticket / Slack), info (dashboard only).',
      'Attach a runbook link and an owner to every alert.',
      'Review alerts monthly: delete ones nobody acts on, tune thresholds, and feed confirmed issues into the feedback-loop decision.',
    ],
    whenToUse: [
      'Any production model with a business owner',
      'Pipelines that must run on schedule (alert on "did not run" as well as "failed")',
      'Regulated models where incidents must be detected and recorded',
    ],
    whenToAvoid: [
      'Do not alert on every metric of every feature — focus on the most important ones',
      'Do not page humans at night for issues that can wait until working hours',
    ],
    pros: [
      'Problems reach people quickly',
      'Clear ownership and response steps',
      'Creates a record of incidents for audits and post-mortems',
    ],
    cons: [
      'Poorly tuned alerts cause fatigue and get ignored',
      'Thresholds need ongoing maintenance',
      'Silence does not prove health (the alerting job itself can fail)',
    ],
    example: 'A Bhubaneswar electricity distributor forecasts daily demand. Alerts: critical if the forecast job did not finish by 05:00 or MAPE on yesterday exceeds 15%; warning if temperature-feature PSI is above 0.25 for 3 days. During an unexpected heatwave the warning fires, the runbook says "check weather feed, compare with last year\'s summer", and the analyst confirms real drift rather than a data bug.',
    code: String.raw`import pandas as pd

metrics = pd.DataFrame({
    "date": pd.date_range("2024-06-01", periods=8, freq="D"),
    "psi_income": [0.04, 0.06, 0.12, 0.27, 0.29, 0.31, 0.30, 0.08],
    "null_rate": [0.002, 0.003, 0.002, 0.002, 0.041, 0.003, 0.002, 0.002],
    "rolling_acc": [0.86, 0.86, 0.85, 0.85, 0.84, 0.82, 0.79, 0.80],
})

RULES = [
    # name, column, condition, consecutive windows required, severity
    ("Income drift", "psi_income", lambda v: v > 0.25, 3, "warning"),
    ("Null spike", "null_rate", lambda v: v > 0.02, 1, "critical"),
    ("Accuracy drop", "rolling_acc", lambda v: v < 0.86 - 0.05, 2, "critical"),
]

for name, col, cond, needed, severity in RULES:
    streak = 0
    for date, value in zip(metrics["date"], metrics[col]):
        streak = streak + 1 if cond(value) else 0
        if streak == needed:
            print(f"[{severity.upper()}] {name}: {col}={value} on {date.date()} "
                  f"({needed} consecutive) -> see runbook, notify owner")`,
    output: 'Prints three alerts: a WARNING for income drift on 2024-06-06 (third day above 0.25), a CRITICAL null spike on 2024-06-05, and a CRITICAL accuracy drop on 2024-06-08 after two consecutive days below 0.81. The single-day PSI of 0.27 did not alert on its own.',
    pitfalls: [
      'Alert fatigue: too many low-value alerts, so real ones are ignored.',
      'No "heartbeat" alert, so a monitoring job that silently stops looks like "all healthy".',
      'Alerts without an owner or runbook — everyone sees them, nobody acts.',
    ],
    related: ['model-monitoring', 'data-drift', 'performance-degradation', 'ml-logging', 'rollback-strategies', 'retraining'],
    next: ['dec-feedback-loop', 'rollback-strategies'],
    nextText: 'When an alert fires, use the feedback-loop decision to find the cause; for severe incidents, roll back first and investigate after.',
  },
};
