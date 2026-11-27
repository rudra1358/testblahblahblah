// Stage 6 — Survival analysis & probability estimation (partition: algos-ts-paradigms)
export default {
  's6-surv': {
    summary: 'Models for time-until-an-event (churn, failure, default) that correctly handle subjects whose event has not happened yet (censoring).',
    simple: 'Use Kaplan-Meier to describe "what fraction survive past time t" for a whole group or to compare a few groups. Use Cox Proportional Hazards when you want to know how features (plan type, age) speed up or slow down the event and you need interpretable effects. Use a Random Survival Forest when relationships are non-linear and you care more about accuracy than simple coefficients.',
  },

  'survival-analysis': {
    summary: 'Statistical and ML methods that model the time until an event happens, using both completed and still-ongoing (censored) observations.',
    simple: 'Survival analysis answers "how long until something happens?" — a customer cancels, a machine breaks, a loan defaults. The tricky part is that for many subjects the event has not happened yet when you collect the data: a customer who joined 3 months ago and is still active might churn next week or never. These "censored" rows carry real information (they survived at least 3 months), and survival methods use it instead of throwing it away.',
    why: 'If you treat time-to-churn as plain regression, you must either drop active customers (biasing towards short lifetimes) or pretend their current tenure is their final tenure (biasing everything downward). Classification ("churn within 90 days?") wastes timing information. Survival analysis handles censoring properly and gives the whole survival curve: the probability of still being active at 1, 3, 6, 12 months.',
    how: [
      'For each subject record a duration T (time from start to event or to the end of observation) and an event flag E (1 = event observed, 0 = censored).',
      'Describe the data with a Kaplan-Meier curve S(t) = P(T > t), overall and per segment; compare segments with the log-rank test.',
      'Model the effect of features on the hazard (instant risk of the event) with Cox Proportional Hazards — coefficients become hazard ratios.',
      'For non-linear effects/interactions, use Random Survival Forests or gradient-boosted survival models.',
      'Evaluate with the concordance index (C-index): the fraction of comparable pairs where the model ranks the subject who failed earlier as higher risk (0.5 = random, 1 = perfect). Also time-dependent AUC and the integrated Brier score.',
      'Use predicted survival curves for decisions: e.g. target customers whose 90-day survival probability is below 60%.',
    ],
    whenToUse: [
      'The target is a duration and some subjects have not experienced the event yet (right-censoring)',
      'You need probabilities over a range of horizons, not a single yes/no',
      'Customer churn timing, equipment failure (predictive maintenance), loan default timing, employee attrition, clinical outcomes',
    ],
    whenToAvoid: [
      'Every subject\'s event time is fully observed and you only need the mean — ordinary regression is fine',
      'The business only needs a single fixed-horizon decision and you have plenty of fully observed labels — a classifier may be simpler',
      'Events repeat many times per subject (use recurrent-event or count models)',
    ],
    pros: ['Uses censored data correctly', 'Gives full survival curves and hazard ratios', 'Well-established statistical theory and tests'],
    cons: ['Unfamiliar to many stakeholders', 'Classic models have strong assumptions (proportional hazards)', 'Requires careful definition of start time, event and censoring', 'Smaller tooling ecosystem than standard classification (lifelines, scikit-survival)'],
    math: {
      formulas: [
        { label: 'Survival function', tex: String.raw`S(t) = P(T > t)` },
        { label: 'Hazard function', tex: String.raw`h(t) = \lim_{\Delta t\to 0}\frac{P(t \le T < t+\Delta t \mid T \ge t)}{\Delta t}` },
        { label: 'Link between them', tex: String.raw`S(t) = \exp\Big(-\int_0^t h(u)\,du\Big)` },
      ],
      symbols: [['T', 'random time until the event'], ['h(t)', 'instantaneous event rate among those still at risk at time t'], ['S(t)', 'probability of surviving beyond t']],
      notes: 'Censoring must be "non-informative": the reason a subject is censored should not be related to their risk.',
    },
    example: 'A broadband ISP in Kolkata studies 50,000 subscribers; 38% have cancelled, the rest are still active (censored). Kaplan-Meier shows 12-month retention of 71% for monthly plans versus 88% for annual plans. A Cox model finds that each extra outage per month raises the cancellation hazard by 22% (hazard ratio 1.22), so the company prioritises network fixes in the worst-affected localities.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000
true_time = rng.exponential(scale=18, size=n)          # months until churn
followup = rng.uniform(1, 24, size=n)                  # months we have observed each customer
df = pd.DataFrame({"duration": np.minimum(true_time, followup).round(1),
                   "event": (true_time <= followup).astype(int)})
print("Share censored:", round(1 - df.event.mean(), 2))
print("Naive mean of observed durations:", round(df.duration.mean(), 1), "months")
print("Mean among churners only:", round(df.loc[df.event == 1, "duration"].mean(), 1), "months")
print("True mean lifetime:", 18, "months  -> both naive numbers are biased downward")`,
    output: 'Shows that roughly half the customers are censored and that simply averaging observed durations (or only churners\' durations) badly underestimates the true 18-month mean lifetime — the motivation for survival methods.',
    pitfalls: [
      'Dropping censored rows or treating them as events.',
      'Defining the start time inconsistently (signup date for some, first payment for others).',
      'Leakage: using features measured after the start time (e.g. number of complaints over the whole lifetime).',
      'Interpreting Cox coefficients as effects on time instead of on the hazard.',
    ],
    related: ['kaplan-meier', 'cox-ph', 'random-survival-forest', 'target-variable-definition', 'probability-estimation'],
    next: ['kaplan-meier', 'cox-ph'],
    nextText: 'Start by plotting Kaplan-Meier curves, then model feature effects with Cox Proportional Hazards.',
  },

  'kaplan-meier': {
    summary: 'Non-parametric estimate of the survival curve S(t) from durations with censoring, computed as a running product of conditional survival probabilities.',
    simple: 'Kaplan-Meier walks through time and, at every moment an event happens, asks "of the people still at risk right now, what fraction did NOT have the event?". Multiplying those fractions together gives the probability of surviving past each time. Censored people count as "at risk" until they leave the study, so their information is used without assuming anything about their future.',
    why: 'It is the standard first look at any time-to-event data: no model, no assumptions about the shape of the curve, correct handling of censoring. It is used to report retention ("72% of subscribers still active after 6 months") and to compare groups visually and with the log-rank test.',
    how: [
      'Sort subjects by duration.',
      'At each distinct event time tᵢ, count nᵢ = number still at risk (duration ≥ tᵢ) and dᵢ = number of events at tᵢ.',
      'The conditional survival probability at tᵢ is 1 − dᵢ/nᵢ.',
      'S(t) is the product of these factors for all event times ≤ t. Censored subjects reduce nᵢ for later times but never create a drop.',
      'Compute confidence bands with Greenwood\'s formula.',
      'Compare groups with the log-rank test (null: identical survival curves).',
      'Read off quantities like median survival time (where S(t) crosses 0.5) and survival at business horizons (30/90/365 days).',
    ],
    whenToUse: [
      'Describing retention/survival of a population or a few segments',
      'Checking data before modelling, and as a baseline survival curve',
      'Comparing a treatment vs control group (e.g. a retention offer A/B test)',
    ],
    whenToAvoid: [
      'You need to adjust for many features simultaneously (use Cox or survival forests)',
      'Continuous covariates — KM only works by splitting into groups',
      'Informative censoring (people leave the study because they are about to fail)',
    ],
    pros: ['No distributional assumptions', 'Handles right-censoring exactly', 'Simple to compute and explain', 'Standard confidence intervals and log-rank test'],
    cons: ['No covariates (only stratification)', 'Step function — unstable at long durations with few subjects at risk', 'Cannot extrapolate beyond the last observed time'],
    math: {
      formulas: [
        { label: 'Kaplan-Meier product-limit estimator', tex: String.raw`\hat S(t) = \prod_{i:\,t_i \le t}\Big(1 - \frac{d_i}{n_i}\Big)` },
        { label: 'Greenwood variance', tex: String.raw`\widehat{\mathrm{Var}}\big[\hat S(t)\big] = \hat S(t)^2 \sum_{i:\,t_i\le t}\frac{d_i}{n_i(n_i-d_i)}` },
      ],
      symbols: [['t_i', 'distinct times at which at least one event occurred'], ['d_i', 'number of events at time tᵢ'], ['n_i', 'number at risk just before tᵢ (not yet failed or censored)']],
      notes: 'With no censoring, KM reduces to the simple empirical fraction of subjects with duration > t.',
    },
    example: 'A SaaS company in Gurugram tracks 2,400 SMB customers. KM shows S(90 days) = 0.84 for customers onboarded with a live demo and 0.71 without; the log-rank p-value is < 0.001. Median lifetime is 14 months vs 8 months, so sales makes live demos mandatory for new accounts.',
    code: String.raw`import numpy as np
import pandas as pd

def kaplan_meier(durations, events):
    df = pd.DataFrame({"t": durations, "e": events})
    table = df.groupby("t").agg(d=("e", "sum"), c=("e", "size")).sort_index()
    table["n_at_risk"] = table["c"][::-1].cumsum()[::-1]     # still at risk just before t
    table = table[table["d"] > 0]
    table["S"] = (1 - table["d"] / table["n_at_risk"]).cumprod()
    return table[["n_at_risk", "d", "S"]]

rng = np.random.default_rng(42)
n = 600
demo = rng.integers(0, 2, n)                                   # 1 = onboarded with live demo
true_t = rng.exponential(np.where(demo == 1, 20, 10))         # months until churn
followup = rng.uniform(3, 24, n)
dur = np.ceil(np.minimum(true_t, followup))
evt = (true_t <= followup).astype(int)

for g, name in [(1, "live demo"), (0, "no demo")]:
    km = kaplan_meier(dur[demo == g], evt[demo == g])
    s6 = km.loc[km.index <= 6, "S"].iloc[-1]
    median = km.index[km["S"] <= 0.5].min()
    print(f"{name:<10} S(6 months)={s6:.2f}   median lifetime={median} months")`,
    output: 'Prints 6-month survival and median lifetime for each group: the live-demo group retains clearly better (S(6) ≈ 0.77 vs ≈ 0.53, median ≈ 17 vs ≈ 7 months).',
    pitfalls: [
      'Reading the right tail of the curve as precise — few subjects remain at risk there; always show the at-risk counts.',
      'Treating censored subjects as survivors to the end of the study.',
      'Comparing curves by eye without a log-rank test or confidence bands.',
    ],
    related: ['survival-analysis', 'cox-ph', 'random-survival-forest', 'hypothesis-testing', 'confidence-intervals'],
    next: ['cox-ph'],
    nextText: 'To quantify how several features change risk simultaneously, move on to Cox Proportional Hazards.',
    mathConcepts: ['conditional-probability', 'mle', 'confidence-intervals', 'hypothesis-testing'],
    algo: {
      tasks: ['survival'],
      family: 'probabilistic',
      principle: 'Multiply the conditional survival probabilities (1 − deaths/at-risk) at each event time.',
      dataTypes: 'Durations + event/censoring flag; optional grouping variable',
      dataRequirements: 'Works from a few dozen subjects; needs enough at risk at the times of interest',
      scaling: 'not-needed',
      scalingNote: 'No features are used, only durations.',
      assumptions: ['Non-informative censoring', 'Survival prospects same for subjects recruited early and late', 'Event times recorded accurately'],
      hyperparams: [['alpha', 'Confidence level for the bands (e.g. 0.05)'], ['grouping', 'Which segments to estimate separately']],
      complexity: 'O(n log n) for sorting; prediction is a lookup',
      overfitting: 'None in the usual sense; estimates are noisy where few subjects are at risk.',
      evaluation: 'Confidence bands, log-rank test between groups; as a baseline, integrated Brier score',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'lifelines.KaplanMeierFitter; sksurv.nonparametric.kaplan_meier_estimator',
    },
  },

  'cox-ph': {
    summary: 'Semi-parametric survival regression where features multiply a shared baseline hazard: h(t|x) = h₀(t)·exp(βᵀx); exp(β) are interpretable hazard ratios.',
    simple: 'Cox regression says: everyone has the same underlying risk curve over time, but each feature scales it up or down by a constant factor. A coefficient with exp(β) = 1.5 means "this feature makes the event 50% more likely at any given moment". You do not need to specify the shape of the baseline curve — the model only learns how features shift risk.',
    why: 'Kaplan-Meier cannot adjust for several features at once. Cox PH does, while staying interpretable (hazard ratios are the "odds ratios" of survival analysis) and handling censoring. It is the default model in medicine, insurance and churn analytics.',
    how: [
      'Assume h(t|x) = h₀(t)·exp(βᵀx): a baseline hazard h₀(t) shared by everyone, scaled by exp(βᵀx).',
      'At each observed event time, consider the "risk set" of everyone still at risk. The probability that the subject who actually failed is the one who failed is exp(βᵀxᵢ) / Σ over risk set of exp(βᵀxⱼ).',
      'Multiply these probabilities over all events — the partial likelihood — and maximise it over β (Newton-Raphson). h₀(t) cancels out, so it never needs to be specified.',
      'Interpret exp(βₖ) as the hazard ratio for a one-unit increase in feature k, holding others fixed.',
      'Estimate the baseline survival afterwards (Breslow estimator) to produce individual survival curves S(t|x) = S₀(t)^exp(βᵀx).',
      'Check the proportional hazards assumption (Schoenfeld residual tests, or KM curves per group that should not cross).',
      'Evaluate ranking quality with the concordance index on a hold-out set.',
    ],
    whenToUse: [
      'You need interpretable effects of features on event risk',
      'Tabular data with censoring and moderate numbers of features',
      'Regulated or medical settings where hazard ratios are the expected output',
    ],
    whenToAvoid: [
      'Effects that change over time (e.g. a feature that matters only in the first month) — PH assumption fails; use stratification, time-varying coefficients or survival forests',
      'Strongly non-linear relationships and interactions you do not want to engineer by hand',
      'Very high-dimensional data without regularisation (use a penalised Cox model)',
    ],
    pros: ['Interpretable hazard ratios', 'No need to specify the baseline hazard shape', 'Handles censoring, supports L1/L2 penalties', 'Fast to fit'],
    cons: ['Proportional hazards assumption', 'Linear in features (in the log-hazard)', 'Ties in event times need approximations (Breslow/Efron)', 'Absolute survival predictions depend on a separately estimated baseline'],
    math: {
      formulas: [
        { label: 'Hazard model', tex: String.raw`h(t \mid x) = h_0(t)\,\exp(\beta^\top x)` },
        { label: 'Partial likelihood', tex: String.raw`L(\beta) = \prod_{i:\,E_i=1}\frac{\exp(\beta^\top x_i)}{\sum_{j:\,T_j \ge T_i}\exp(\beta^\top x_j)}` },
        { label: 'Concordance index', tex: String.raw`C = \frac{\#\{(i,j): T_i<T_j,\ E_i=1,\ r_i>r_j\}}{\#\{(i,j): T_i<T_j,\ E_i=1\}}` },
      ],
      symbols: [
        [String.raw`h_0(t)`, 'baseline hazard (unspecified)'],
        [String.raw`\exp(\beta_k)`, 'hazard ratio for a one-unit increase in feature k'],
        ['E_i', 'event indicator (1 = observed event, 0 = censored)'],
        ['r_i', 'predicted risk score βᵀxᵢ'],
      ],
      notes: 'The ratio of hazards for two subjects, exp(βᵀ(x₁ − x₂)), does not depend on t — that is the "proportional hazards" assumption.',
    },
    example: 'An NBFC in Mumbai models time-to-default on 30,000 two-wheeler loans (82% censored, i.e. not defaulted yet). Cox PH gives hazard ratios of 1.9 for "previous missed EMI", 1.35 per ₹10,000 drop in monthly income, and 0.7 for salaried borrowers. C-index on a hold-out quarter is 0.74, and the risk score drives collection prioritisation.',
    code: String.raw`import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(42)
n = 800
X = np.column_stack([rng.integers(0, 2, n),            # missed_emi (0/1)
                     rng.normal(0, 1, n)])              # standardised income
beta_true = np.array([0.7, -0.4])
T_true = rng.exponential(1 / (0.05 * np.exp(X @ beta_true)))   # months to default
C = rng.uniform(6, 36, n)                                       # end of observation
T, E = np.minimum(T_true, C), (T_true <= C).astype(int)

order = np.argsort(-T)                    # descending time -> cumulative sums give risk sets
Xs, Es = X[order], E[order]

def neg_partial_loglik(beta):
    eta = Xs @ beta
    log_risk = np.logaddexp.accumulate(eta)   # log sum exp over {j: T_j >= T_i}
    return -np.sum(Es * (eta - log_risk))

beta_hat = minimize(neg_partial_loglik, np.zeros(2), method="BFGS").x
print("Estimated beta:", beta_hat.round(2), " true:", beta_true)
print("Hazard ratios exp(beta):", np.exp(beta_hat).round(2))

def c_index(T, E, risk):
    num = den = 0
    for i in np.where(E == 1)[0]:
        comparable = T > T[i]
        den += comparable.sum()
        num += (risk[i] > risk[comparable]).sum() + 0.5 * (risk[i] == risk[comparable]).sum()
    return num / den
print("Concordance index:", round(c_index(T, E, X @ beta_hat), 3))`,
    output: 'Recovers coefficients close to the true [0.7, −0.4] (estimated ≈ [0.83, −0.38]; hazard ratios ≈ 2.3 for a missed EMI and ≈ 0.69 per unit of income) and a concordance index of about 0.65, by maximising the Cox partial likelihood directly with scipy.',
    pitfalls: [
      'Ignoring violations of proportional hazards — check with Schoenfeld residuals or log-log KM plots.',
      'Reading exp(β) as a change in survival time; it is a multiplicative change in instantaneous risk.',
      'Including features measured after the start date (look-ahead leakage).',
      'Unscaled features with a penalised Cox model — the penalty then treats features unequally.',
    ],
    related: ['kaplan-meier', 'survival-analysis', 'random-survival-forest', 'logistic-regression', 'coefficients-interpretation'],
    next: ['random-survival-forest', 'model-comparison'],
    nextText: 'If the PH assumption fails or effects are non-linear, compare against a Random Survival Forest using the C-index.',
    advanced: 'With tied event times, Efron\'s approximation is more accurate than Breslow\'s. Time-varying covariates are handled by splitting each subject into (start, stop] intervals. Penalised Cox (CoxNet) adds L1/L2 penalties for high-dimensional data, and gradient-boosted Cox models (e.g. XGBoost objective "survival:cox") give non-linear risk scores with the same partial likelihood.',
    mathConcepts: ['mle', 'conditional-probability', 'gradient-based-optimization', 'loss-functions'],
    algo: {
      tasks: ['survival'],
      family: 'linear',
      principle: 'Features multiply a shared, unspecified baseline hazard; β is fitted by maximising the partial likelihood over risk sets.',
      dataTypes: 'Numerical features; categorical after one-hot encoding; durations + event flag',
      dataRequirements: 'Rule of thumb ≥ 10 events per feature; hundreds to millions of subjects',
      scaling: 'recommended',
      scalingNote: 'Not needed for the unpenalised model, but required for penalised (L1/L2) Cox and helps convergence.',
      assumptions: ['Proportional hazards (constant hazard ratios over time)', 'Log-hazard linear in features', 'Non-informative censoring', 'Independent subjects'],
      hyperparams: [['penalizer / alpha', 'Strength of L2 (or L1) regularisation'], ['l1_ratio', 'Mix of L1 and L2 in penalised Cox'], ['ties', 'Breslow or Efron handling of tied event times']],
      complexity: 'Training O(n·p²) per Newton step (after an O(n log n) sort); prediction O(p)',
      overfitting: 'Low–moderate; increases with many features relative to events — use penalisation.',
      evaluation: 'Concordance index (C-index), time-dependent AUC, integrated Brier score on a hold-out or time-based split; Schoenfeld tests for PH',
      trainSpeed: 4, predictSpeed: 5, interpretability: 5,
      library: 'lifelines.CoxPHFitter; sksurv.linear_model.CoxPHSurvivalAnalysis',
    },
  },

  'random-survival-forest': {
    summary: 'An ensemble of survival trees, each split to maximise the difference in survival between child nodes (log-rank), averaging cumulative hazard estimates across trees.',
    simple: 'A Random Survival Forest is a random forest adapted to time-to-event data. Each tree splits customers into groups whose survival curves differ as much as possible, and each leaf stores a survival curve of its members. To predict, a new customer drops down every tree and the forest averages the leaf curves. It captures non-linear effects and interactions without the proportional-hazards assumption.',
    why: 'Cox PH assumes linear effects and constant hazard ratios. Real churn or failure data often has thresholds ("risk explodes after 3 outages") and interactions ("price hikes only matter for monthly plans"). RSF finds these automatically while still handling censoring.',
    how: [
      'Draw a bootstrap sample of subjects for each tree.',
      'At each node, try a random subset of features (max_features) and candidate split points.',
      'Choose the split that maximises the log-rank statistic — i.e. makes the two child groups\' survival curves most different.',
      'Grow until nodes contain at least min_samples_leaf subjects (or a minimum number of events).',
      'In each leaf, compute the Nelson-Aalen cumulative hazard (or Kaplan-Meier curve) of its subjects.',
      'Predict by averaging the leaf cumulative hazards across all trees; derive survival curves and a risk score (sum of cumulative hazard).',
      'Use out-of-bag samples for a free estimate of the C-index; use permutation importance to rank features.',
    ],
    whenToUse: [
      'Survival data with non-linear effects or interactions',
      'Proportional hazards assumption is clearly violated',
      'Accuracy (C-index) matters more than coefficient-level interpretability',
    ],
    whenToAvoid: [
      'You need simple hazard ratios for reports or regulators (use Cox)',
      'Very large datasets with tight latency — RSF stores full curves per leaf and is memory-heavy',
      'Very few events (trees become unstable)',
    ],
    pros: ['No PH or linearity assumption', 'Captures interactions automatically', 'Robust to outliers, little preprocessing', 'Out-of-bag error and permutation importance'],
    cons: ['Less interpretable than Cox', 'Memory-heavy (survival curves in leaves)', 'Slower than Cox; limited library support (scikit-survival)', 'Cannot extrapolate beyond observed times'],
    math: {
      formulas: [
        { label: 'Nelson-Aalen cumulative hazard in a leaf', tex: String.raw`\hat H(t) = \sum_{t_i \le t}\frac{d_i}{n_i}` },
        { label: 'Forest ensemble', tex: String.raw`\hat H(t\mid x) = \frac{1}{B}\sum_{b=1}^{B}\hat H_b(t\mid x),\qquad \hat S(t\mid x)=\exp\big(-\hat H(t\mid x)\big)` },
      ],
      symbols: [['B', 'number of trees'], [String.raw`\hat H_b(t\mid x)`, 'cumulative hazard of the leaf of tree b that x falls into'], ['d_i, n_i', 'events and at-risk counts at time tᵢ within the leaf']],
      notes: 'Splits maximise the log-rank statistic between the two child nodes instead of reducing Gini impurity or MSE.',
    },
    example: 'A wind-farm operator in Tamil Nadu predicts time-to-failure of 1,200 turbine gearboxes from vibration, temperature, load and age. Failure risk jumps only when high vibration coincides with high temperature — an interaction Cox misses (C-index 0.68). An RSF with 500 trees reaches C-index 0.79 and is used to schedule inspections, saving an estimated ₹2.4 crore per year in unplanned downtime.',
    code: String.raw`import numpy as np
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 1000
X = rng.normal(size=(n, 4))                          # vibration, temperature, load, age
risk = 0.8 * (X[:, 0] > 1) * (X[:, 1] > 0.5) + 0.3 * X[:, 3]   # interaction effect
T_true = rng.exponential(24 / np.exp(risk))
C = rng.uniform(6, 48, n)
y = Surv.from_arrays(event=T_true <= C, time=np.minimum(T_true, C))

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
rsf = RandomSurvivalForest(n_estimators=300, min_samples_leaf=15, max_features="sqrt",
                           n_jobs=-1, random_state=42)
rsf.fit(X_tr, y_tr)
print("Test C-index:", round(rsf.score(X_te, y_te), 3))
surv = rsf.predict_survival_function(X_te[:2])
for fn in surv:
    print("P(survive 12 months) =", round(float(fn(12)), 2))`,
    output: 'Prints the test concordance index of the forest and the predicted 12-month survival probability for two turbines (requires scikit-survival; syntax-checked only on this site).',
    pitfalls: [
      'Leaves with very few events produce jagged, unreliable curves — raise min_samples_leaf.',
      'Comparing C-index across datasets with different censoring patterns.',
      'Using impurity-based importance; prefer permutation importance on held-out data.',
    ],
    related: ['random-forest', 'cox-ph', 'kaplan-meier', 'survival-analysis', 'permutation-importance'],
    next: ['model-comparison', 'hyperparameter-tuning'],
    nextText: 'Compare the forest with Cox PH on the same split using the C-index, then tune leaf size and number of trees.',
    mathConcepts: ['conditional-probability', 'hypothesis-testing', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['survival'],
      family: 'ensemble',
      principle: 'Bagged trees split by the log-rank statistic; leaf cumulative hazards averaged across trees.',
      dataTypes: 'Numerical features; categorical after encoding; durations + event flag',
      dataRequirements: 'Hundreds+ subjects with a reasonable number of events',
      scaling: 'not-needed',
      scalingNote: 'Tree splits are invariant to monotonic transforms of features.',
      assumptions: ['Non-informative censoring', 'Independent subjects'],
      hyperparams: [
        ['n_estimators', 'Number of trees (more = more stable, slower)'],
        ['min_samples_leaf', 'Minimum subjects per leaf; controls curve smoothness and overfitting'],
        ['max_features', 'Features tried per split (decorrelates trees)'],
        ['max_depth', 'Maximum tree depth'],
      ],
      complexity: 'Training O(B·p′·n log n) with log-rank evaluation per split; prediction O(B·depth) plus curve averaging',
      overfitting: 'Low–moderate; small leaves overfit noisy survival curves.',
      evaluation: 'C-index (out-of-bag or hold-out), integrated Brier score, time-dependent AUC',
      trainSpeed: 2, predictSpeed: 3, interpretability: 2,
      library: 'sksurv.ensemble.RandomSurvivalForest',
    },
  },

  's6-prob': {
    summary: 'Methods whose output is a probability or a probability density rather than a single label or number.',
    simple: 'If you need trustworthy probabilities of a class (risk scores, pricing, expected value calculations), use a classifier and check/fix its calibration. If you need the whole distribution of a numeric variable — "how likely is a transaction of ₹X?" — use density estimation such as Kernel Density Estimation or Gaussian Mixture Models.',
  },

  'probability-estimation': {
    summary: 'Estimating reliable probabilities — calibrated class probabilities P(y|x) or full densities p(x) — so they can drive expected-value decisions.',
    simple: 'Many business decisions need "how likely?", not just "yes or no". A model that says 0.8 should be right about 80% of the time; that property is called calibration. Probability estimation covers producing such well-calibrated class probabilities and estimating the full distribution (density) of data, which is also used for anomaly detection and simulation.',
    why: 'Expected-value decisions multiply probabilities by money: expected loss = P(default) × loan amount. If the probabilities are systematically too high or too low, pricing, reserves and thresholds are wrong even if the ranking (AUC) is excellent. Densities let you spot unusual data points and generate realistic synthetic scenarios.',
    how: [
      'Decide which you need: conditional class probabilities P(y|x) (risk scores) or a density p(x) of the data itself.',
      'For class probabilities, start with a model that produces naturally well-calibrated outputs (logistic regression) or any strong classifier.',
      'Check calibration with a reliability diagram (predicted vs observed frequency in bins), the Brier score and log loss on held-out data.',
      'If miscalibrated (common for SVMs, Naive Bayes, boosted trees, random forests, or after resampling for imbalance), calibrate with Platt scaling (sigmoid) or isotonic regression using `CalibratedClassifierCV` on data not used for training.',
      'For densities, use parametric fits (Normal, Poisson — MLE), Gaussian Mixture Models, or non-parametric Kernel Density Estimation.',
      'Use the probabilities in decision rules: choose actions that maximise expected profit or minimise expected cost.',
    ],
    whenToUse: [
      'Decisions with asymmetric costs or monetary expected values (credit, insurance, fraud, marketing ROI)',
      'Communicating risk to humans ("23% chance of churn")',
      'Anomaly detection via low density; simulation / synthetic data',
    ],
    whenToAvoid: [
      'Only a ranking matters (top-k leads) — calibration does not change the order, so AUC-optimised models are enough',
      'Very high-dimensional density estimation with little data — KDE suffers from the curse of dimensionality',
    ],
    pros: ['Enables expected-value decision-making', 'Probabilities are comparable across models and over time', 'Calibration is cheap to add post hoc'],
    cons: ['Calibration needs extra held-out data', 'Density estimation degrades in high dimensions', 'Calibrated probabilities can drift when the population changes'],
    math: {
      formulas: [
        { label: 'Perfect calibration', tex: String.raw`P\big(Y=1 \mid \hat p(X)=p\big) = p\quad \forall p` },
        { label: 'Brier score', tex: String.raw`\text{BS} = \frac{1}{n}\sum_{i=1}^{n}(\hat p_i - y_i)^2` },
        { label: 'Platt scaling', tex: String.raw`p_{\text{cal}} = \frac{1}{1+\exp(A\,s(x)+B)}` },
      ],
      symbols: [[String.raw`\hat p_i`, 'predicted probability for sample i'], ['s(x)', 'raw model score'], ['A, B', 'parameters fitted on held-out data']],
      notes: 'Isotonic regression replaces the sigmoid with any monotonic step function — more flexible but needs more data (roughly 1,000+ samples).',
    },
    example: 'An insurer in Bengaluru prices two-wheeler policies using P(claim in next year). A gradient-boosting model has excellent AUC (0.81) but predicts 12% average claim probability while the true rate is 8%, so premiums would be overpriced and customers lost. Isotonic calibration on a hold-out year brings the average to 8.1% and improves the Brier score from 0.081 to 0.069.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

X, y = make_classification(n_samples=6000, n_features=20, n_informative=6,
                           n_redundant=8, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

raw = GaussianNB().fit(X_tr, y_tr)
cal = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(X_tr, y_tr)
for name, m in [("raw NB", raw), ("calibrated", cal)]:
    p = m.predict_proba(X_te)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_te, p, n_bins=5)
    print(f"{name:<11} Brier={brier_score_loss(y_te, p):.3f}  AUC={roc_auc_score(y_te, p):.3f}")
    print("   predicted:", mean_pred.round(2), "\n   observed: ", frac_pos.round(2))`,
    output: 'Shows that raw Gaussian Naive Bayes is over-confident (predicted bins far from observed frequencies) and that isotonic calibration lowers the Brier score while leaving AUC almost unchanged.',
    pitfalls: [
      'Calibrating on the same data the model was trained on — use cross-validation or a separate split.',
      'Judging probabilities by AUC alone; AUC ignores calibration.',
      'Forgetting to recalibrate after oversampling (SMOTE) or class weighting, which distort probabilities.',
    ],
    related: ['model-calibration', 'brier-score', 'log-loss', 'kernel-density-estimation', 'gmm', 'logistic-regression'],
    next: ['model-calibration', 'kernel-density-estimation'],
    nextText: 'Calibrate classifier outputs, or estimate full data densities with KDE.',
  },

  'kernel-density-estimation': {
    summary: 'Non-parametric estimate of a probability density obtained by placing a smooth kernel (e.g. Gaussian bump) on every data point and averaging them.',
    simple: 'KDE is a smooth histogram. Instead of counting points into bins, it puts a small bell-shaped bump on each data point and adds them up. Where many points are close together, the bumps pile up into a high density. The bump width (bandwidth) controls smoothness: too narrow gives a spiky curve, too wide blurs real patterns.',
    why: 'Real data rarely follows a textbook distribution — transaction amounts can be multi-modal (small UPI payments, monthly rent, salary). KDE estimates any shape without assuming one, which is useful for visualisation, anomaly detection (low-density points are suspicious), sampling synthetic data and as a building block of naive Bayes and mean-shift clustering.',
    how: [
      'Choose a kernel K (Gaussian is the default; Epanechnikov is slightly more efficient).',
      'Choose a bandwidth h — the width of each bump. Rules of thumb (Scott, Silverman) give a starting value; cross-validated log-likelihood picks the best one.',
      'Density at any point x is the average of the kernels centred on all n training points, scaled by 1/h.',
      'Standardise features first in the multivariate case, since one bandwidth is shared by all dimensions.',
      'Use `score_samples` to get log-density; flag points below a low percentile as anomalies, or `sample` to generate new data.',
    ],
    whenToUse: [
      'Smooth visualisation of distributions (seaborn kdeplot)',
      'Low-dimensional (1–5 features) density estimation with unknown shape',
      'Density-based anomaly scores or synthetic sampling',
    ],
    whenToAvoid: [
      'High dimensions (> ~10 features) — data becomes too sparse (curse of dimensionality)',
      'Very large n with frequent queries — every prediction touches all points (use tree-based KDE or GMM)',
      'Bounded data (e.g. non-negative amounts) without correction — kernels leak mass below 0',
    ],
    pros: ['No assumption about distribution shape', 'Only one main hyperparameter', 'Smooth, differentiable density', 'Can sample new points'],
    cons: ['Bandwidth choice drives everything', 'Slow prediction for large n (O(n) per query without trees)', 'Fails in high dimensions', 'Boundary bias'],
    math: {
      formulas: [
        { label: 'KDE (1-D)', tex: String.raw`\hat f_h(x) = \frac{1}{n h}\sum_{i=1}^{n} K\Big(\frac{x - x_i}{h}\Big)` },
        { label: 'Gaussian kernel', tex: String.raw`K(u) = \frac{1}{\sqrt{2\pi}}\,e^{-u^2/2}` },
        { label: "Silverman's rule of thumb", tex: String.raw`h \approx 0.9\,\min\big(\hat\sigma,\ \mathrm{IQR}/1.34\big)\, n^{-1/5}` },
      ],
      symbols: [['h', 'bandwidth (smoothing width)'], ['K', 'kernel function integrating to 1'], ['n', 'number of data points']],
      notes: 'In d dimensions the factor 1/h becomes 1/hᵈ and K is a multivariate kernel.',
    },
    example: 'A payments company in Noida models the distribution of a merchant\'s transaction amounts (log scale). The KDE shows peaks at ₹150 (snacks) and ₹1,200 (meals). A ₹48,000 transaction falls in a region with log-density in the bottom 0.1%, so it is routed for manual review.',
    code: String.raw`import numpy as np
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GridSearchCV

rng = np.random.default_rng(42)
amounts = np.concatenate([rng.lognormal(np.log(150), 0.3, 700),
                          rng.lognormal(np.log(1200), 0.25, 300)])
X = np.log(amounts).reshape(-1, 1)                 # model log-amounts

grid = GridSearchCV(KernelDensity(kernel="gaussian"),
                    {"bandwidth": np.linspace(0.02, 0.6, 30)}, cv=5)
grid.fit(X)
kde = grid.best_estimator_
print("Best bandwidth (log-rupees):", round(grid.best_params_["bandwidth"], 3))

threshold = np.percentile(kde.score_samples(X), 1)
for amt in [150, 600, 1200, 48000]:
    logd = kde.score_samples(np.log([[amt]]))[0]
    flag = "ANOMALY" if logd < threshold else "normal"
    print(f"Rs {amt:>6}: log-density={logd:7.2f}  -> {flag}")`,
    output: 'Prints the cross-validated bandwidth and the log-density of four amounts: ₹150 and ₹1,200 (the two peaks) are normal; ₹600 sits in the low-density valley between the peaks and is also flagged at the 1st-percentile threshold; ₹48,000 has an extremely low log-density (about −424) and is clearly anomalous.',
    pitfalls: [
      'Using the default bandwidth blindly — tune it with cross-validated log-likelihood.',
      'Forgetting to scale features in multivariate KDE.',
      'Modelling skewed, positive amounts on the raw scale; use a log transform.',
    ],
    related: ['probability-estimation', 'gmm', 'anomaly-detection', 'histograms', 'mean-shift', 'naive-bayes'],
    next: ['anomaly-detection', 'gmm'],
    nextText: 'Use density scores for anomaly detection, or try a Gaussian Mixture Model for a compact parametric density.',
    mathConcepts: ['probability-distributions', 'normal-distribution', 'mle', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['density-estimation', 'anomaly-detection'],
      family: 'instance',
      principle: 'Average a smooth kernel centred on every training point to estimate the density anywhere.',
      dataTypes: 'Continuous numerical features (low-dimensional)',
      dataRequirements: 'Hundreds+ points in 1–3 dimensions; needed sample size grows exponentially with dimensions',
      scaling: 'required',
      scalingNote: 'A single bandwidth is shared across all dimensions, so features must be on comparable scales.',
      assumptions: ['Underlying density is smooth', 'Samples are i.i.d.', 'Low dimensionality'],
      hyperparams: [['bandwidth', 'Width of each kernel — the key smoothness control'], ['kernel', 'gaussian, epanechnikov, tophat, …'], ['algorithm / leaf_size', 'KD-tree / ball-tree acceleration settings']],
      complexity: 'Training O(n log n) to build the tree; prediction O(n) naive, much less with trees for compact kernels',
      overfitting: 'Small bandwidth overfits (spiky density); large bandwidth underfits — choose by cross-validated log-likelihood.',
      evaluation: 'Held-out log-likelihood (GridSearchCV score); visual check against histogram',
      trainSpeed: 5, predictSpeed: 2, interpretability: 4,
      library: 'sklearn.neighbors.KernelDensity; scipy.stats.gaussian_kde',
    },
  },
};
