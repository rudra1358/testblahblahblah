// Stage 1 — success & feasibility, and the ML-or-not / problem-type decisions.
export default {
  's1-success': {
    summary: "Define how success is measured, check the project is feasible and worth it, and decide how predictions will be delivered.",
    simple: "These topics answer 'how will we know it worked, can it work, is it worth it, and how will it run?'. Success metrics and business KPIs define the scoreboard; the feasibility assessment and cost-benefit analysis decide go / no-go; batch vs real-time prediction shapes the whole architecture. Do metrics and KPIs first, then feasibility and costs, then the delivery mode.",
  },

  'success-metrics': {
    summary: "Agree in advance on the business KPI, the ML metric that proxies it, the baseline, and the target value that counts as success.",
    simple: "Success metrics are the agreed scoreboard. They usually come in layers: a business KPI (e.g. fraud loss in ₹), an ML metric the team can compute offline (e.g. recall at a 0.5% alert rate), guard-rail metrics that must not get worse (e.g. false declines), and operational metrics (latency, uptime). Each needs a baseline — the value today or from a simple rule — and a target. Deciding these before modelling stops anyone from 'moving the goalposts' later.",
    why: "If success is defined after seeing results, it is easy to pick whatever metric looks best, and the business cannot trust the outcome. Choosing the wrong ML metric (accuracy on imbalanced data, RMSE when large errors are cheap) leads to optimising the wrong behaviour. A baseline is essential: '85% accuracy' sounds great until you learn that always predicting 'no fraud' scores 99.8%.",
    how: [
      "Start from the business objective and write down its KPI and current value.",
      "Choose an offline ML metric whose improvement should move that KPI (consider error costs and class imbalance).",
      "Compute a baseline: current process, a simple rule, or a naive model (majority class, last value).",
      "Set target and minimum acceptable values for the ML metric and the KPI.",
      "Add guard-rail metrics (fairness, false positives, customer complaints) and operational metrics (latency).",
      "Plan how the KPI will be measured after launch — ideally an A/B test against the current process.",
    ],
    whenToUse: [
      "Before training the first model in any project.",
      "When comparing models or deciding whether to deploy.",
      "When reporting progress to stakeholders.",
    ],
    whenToAvoid: [
      "Do not fixate on a single metric; one number rarely captures all costs.",
      "Avoid metrics that stakeholders cannot understand when you report to them — translate to money or counts.",
    ],
    pros: [
      "Makes evaluation objective and agreed in advance.",
      "Links model work to business value through a baseline.",
      "Guides metric choice in Stage 9 and monitoring in Stage 12.",
    ],
    cons: [
      "Offline metrics may not translate exactly to online KPI gains.",
      "Requires effort to compute fair baselines.",
    ],
    math: {
      formulas: [{ label: 'Relative lift over baseline', tex: String.raw`\text{lift} = \frac{m_{\text{model}} - m_{\text{baseline}}}{m_{\text{baseline}}}` }],
      symbols: [[String.raw`m_{\text{model}}`, 'metric value of the candidate model'], [String.raw`m_{\text{baseline}}`, 'metric value of the baseline (current rule or naive model)']],
      notes: "Reporting lift over a baseline is far more meaningful than a raw score.",
    },
    example: "A payments company sets: business KPI = monthly fraud loss (baseline ₹1.8 crore); ML metric = share of fraud value caught when alerting on 0.5% of transactions (baseline rule engine: 38%, target: 55%); guard-rails = false-decline rate below 0.3% and median scoring latency below 40 ms; launch measured by a 4-week A/B test on 10% of traffic.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=10000, weights=[0.98], random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)

for name, model in [("baseline (majority)", DummyClassifier(strategy="most_frequent")),
                    ("random forest", RandomForestClassifier(random_state=42))]:
    pred = model.fit(X_tr, y_tr).predict(X_te)
    print(f"{name:>20}: accuracy={accuracy_score(y_te, pred):.3f}  recall={recall_score(y_te, pred):.3f}")`,
    output: "The majority-class baseline already gets about 0.98 accuracy with recall 0.000 — it never catches a positive. The random forest's accuracy is only slightly higher, but its recall is much higher. This shows why accuracy alone is a misleading success metric on imbalanced data and why a baseline matters.",
    pitfalls: [
      "Choosing the metric after seeing results.",
      "Reporting accuracy on heavily imbalanced data.",
      "Skipping the baseline, so nobody knows whether the model adds value.",
    ],
    related: ['business-kpis', 'technical-objectives', 'baseline-model', 'dec-clf-metric', 'dec-reg-metric', 'business-metric-alignment'],
    next: ['business-kpis'],
    nextText: "Look more closely at the business KPIs that the ML metric must ultimately move.",
  },

  'business-kpis': {
    summary: "Key Performance Indicators: the business numbers leadership tracks (revenue, churn, fraud loss, cost per order) that the model should improve.",
    simple: "A KPI (Key Performance Indicator) is a number the business already uses to judge performance — monthly churn rate, average order value, fraud loss, on-time delivery rate, cost per claim. ML models influence KPIs indirectly: a better churn model helps the retention team save more customers, which lowers the churn KPI. Knowing the KPI, how it is calculated and who owns it lets you translate model improvements into language executives care about.",
    why: "Executives fund projects based on KPI impact, not on AUC. KPIs also reveal the true costs of errors: if a missed fraud costs ₹40,000 and a false alert costs ₹150 of analyst time, the model should be tuned very differently than if both cost the same. Defining the KPI precisely (numerator, denominator, period) avoids arguments when results come in.",
    how: [
      "Find the KPI definitions the business already uses (finance reports, dashboards) and their owners.",
      "Write the exact formula: numerator, denominator, time period, filters.",
      "Compute the current value and its normal variation month to month.",
      "Map model outcomes to KPI effects: what a true positive, false positive and false negative each cost or earn.",
      "Choose leading indicators that react quickly (e.g. offers accepted) as well as the lagging KPI (churn).",
      "Plan measurement: KPI in a test group vs a control group after launch.",
    ],
    whenToUse: [
      "Whenever the model supports a business decision with measurable value.",
      "When deciding a classification threshold based on error costs.",
      "When presenting results to management.",
    ],
    whenToAvoid: [
      "Do not use a KPI the model cannot influence within the measurement period.",
      "Avoid vanity KPIs (page views) when the real goal is revenue or cost.",
    ],
    pros: [
      "Speaks the language of decision-makers.",
      "Reveals error costs that drive threshold and metric choice.",
      "Enables measuring real-world impact after deployment.",
    ],
    cons: [
      "KPIs are affected by many external factors (seasonality, marketing), so attribution needs controlled experiments.",
      "Lagging KPIs may take months to show change.",
    ],
    math: {
      formulas: [{ label: 'Monthly churn rate', tex: String.raw`\text{churn rate} = \frac{\text{customers lost during month}}{\text{customers at start of month}}` }],
      symbols: [[String.raw`\text{customers lost}`, 'customers who cancelled during the month (by the agreed definition)'], [String.raw`\text{customers at start}`, 'active customers on day 1 of the month']],
      notes: "Agree the exact numerator and denominator up front — e.g. whether new customers joining mid-month are included.",
    },
    example: "An online pharmacy tracks 'orders delivered within promised time' (on-time rate, currently 87%). A demand-forecasting model for warehouse staffing targets this KPI. Mapping shows each understaffed shift causes roughly 400 late orders and each overstaffed shift costs ₹18,000 in wages, giving the forecast an asymmetric cost the model and staffing rule must respect.",
    code: String.raw`import pandas as pd

kpi = pd.DataFrame({
    "month": pd.period_range("2024-01", periods=6, freq="M"),
    "customers_start": [120000, 121500, 122300, 123100, 122800, 124000],
    "customers_lost":  [2160, 2310, 2450, 2700, 2950, 2980],
})
kpi["churn_rate_%"] = (100 * kpi["customers_lost"] / kpi["customers_start"]).round(2)
print(kpi.to_string(index=False))
print("Mean churn %:", kpi["churn_rate_%"].mean().round(2),
      "| month-to-month std:", kpi["churn_rate_%"].std().round(2))`,
    output: "Prints the monthly churn rate, rising from 1.8% to about 2.4%, then the mean and standard deviation. The standard deviation tells you how big a change must be before it is distinguishable from normal monthly noise.",
    pitfalls: [
      "Using a KPI definition that differs from the finance team's, causing disputes.",
      "Ignoring natural variation and claiming success from a normal fluctuation.",
      "Not measuring a control group, so seasonality is mistaken for model impact.",
    ],
    related: ['success-metrics', 'business-objectives', 'cost-benefit-analysis', 'ab-testing', 'business-metric-alignment'],
    next: ['ml-feasibility-assessment'],
    nextText: "Now check whether ML can realistically move these KPIs given your data and constraints.",
  },

  'ml-feasibility-assessment': {
    summary: "Judge whether ML can realistically solve this problem with the available data, signal, skills, time and infrastructure.",
    simple: "Feasibility assessment is a reality check before investing. Ask: Is there a learnable pattern (signal) in the data? Is there enough labelled data? Will the inputs exist in production? Is the required accuracy achievable? Do we have the skills and infrastructure? Often the fastest way to answer is a time-boxed proof of concept — a quick baseline model on a sample — which shows whether there is any signal at all.",
    why: "Some problems are fundamentally unpredictable from the available inputs (e.g. predicting individual stock moves from past prices), and some require accuracy no model can reach. Discovering this after six months is costly. A short feasibility check either builds confidence or kills the idea cheaply.",
    how: [
      "Check data: enough rows and positives, inputs available at prediction time, labels trustworthy (see data availability).",
      "Check signal: can a domain expert predict the outcome from the same inputs better than chance?",
      "Run a quick baseline: a simple model with cross-validation compared against a dummy model.",
      "Compare achievable performance with the minimum needed to create value.",
      "Check skills, infrastructure, latency and regulatory requirements.",
      "Decide: go, go with conditions (more data, narrower scope), or no-go.",
    ],
    whenToUse: [
      "Before committing a team and budget to an ML project.",
      "When the problem is new to the organisation.",
      "When stakeholders' expectations of accuracy seem very high.",
    ],
    whenToAvoid: [
      "Well-proven problems with existing models (e.g. retraining a demand forecast) need only a light check.",
      "Avoid letting a proof of concept grow into an un-planned production system.",
    ],
    pros: [
      "Kills infeasible projects early and cheaply.",
      "Provides a realistic performance estimate for the cost-benefit analysis.",
      "Reveals the biggest risks (data, latency, skills).",
    ],
    cons: [
      "A quick baseline may underestimate what careful feature engineering can achieve.",
      "Takes time before 'real' work starts, which can frustrate sponsors.",
    ],
    example: "A cement manufacturer asks whether kiln failures can be predicted 48 hours ahead. A two-week feasibility check finds sensor data at 1-minute frequency for 3 years but only 14 recorded failures, and maintenance logs that are free text. A quick model cannot beat chance. Decision: start with anomaly detection on sensor readings and fix failure logging, rather than a supervised failure classifier.",
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Quick signal check: does a simple model beat a dummy model?
X, y = make_classification(n_samples=3000, n_features=15, n_informative=3,
                           weights=[0.9], flip_y=0.05, random_state=42)

dummy = cross_val_score(DummyClassifier(strategy="prior"), X, y, cv=5, scoring="roc_auc")
simple = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5, scoring="roc_auc")
print(f"Dummy ROC-AUC:    {dummy.mean():.3f}")
print(f"Logistic ROC-AUC: {simple.mean():.3f} (+/- {simple.std():.3f})")
print("Signal present:", simple.mean() - dummy.mean() > 0.05)`,
    output: "The dummy model scores ROC-AUC 0.500 (pure chance); the logistic regression scores noticeably higher with a small spread across folds, so 'Signal present: True'. If the simple model were near 0.5 too, that would be a warning sign for feasibility.",
    pitfalls: [
      "Skipping the dummy baseline, so a weak model looks good.",
      "Treating feasibility as purely technical and ignoring adoption, legal or infrastructure blockers.",
      "Letting optimism override a clear no-signal result.",
    ],
    related: ['data-availability-assessment', 'cost-benefit-analysis', 'dec-ml-required', 'baseline-model', 'learning-curves'],
    next: ['cost-benefit-analysis'],
    nextText: "If it is feasible, check that the expected value outweighs the costs.",
  },

  'cost-benefit-analysis': {
    summary: "Compare the expected value an ML system creates with the full cost of building, running and maintaining it.",
    simple: "Cost-benefit analysis asks: 'Is this worth doing?'. Benefits are the expected business gains — fraud prevented, staff hours saved, extra revenue. Costs include people, data work, infrastructure, licences, ongoing monitoring and retraining, and the cost of the model's mistakes. A simple spreadsheet-level estimate with conservative assumptions is usually enough to decide go / no-go and to compare projects.",
    why: "ML systems have significant ongoing costs that are easy to forget — monitoring, retraining, on-call support, data pipelines. A model that saves ₹10 lakh a year but costs ₹25 lakh a year to run destroys value. Making error costs explicit also tells you how to tune the model: what a false positive and a false negative each cost.",
    how: [
      "Estimate benefits per correct decision (e.g. average value of a saved customer).",
      "Estimate the cost of each error type: false positives (wasted action, annoyed customer) and false negatives (missed loss).",
      "Use the feasibility baseline to estimate how many of each the model will produce.",
      "Add one-off costs (development, data engineering) and recurring costs (cloud, monitoring, retraining, staff).",
      "Compute net annual value, payback period and a pessimistic scenario.",
      "Compare with the non-ML alternative — a simple rule may capture most of the value at a fraction of the cost.",
    ],
    whenToUse: [
      "Before approving a project or moving from proof of concept to production.",
      "When choosing a decision threshold based on error costs.",
      "When prioritising between several ML opportunities.",
    ],
    whenToAvoid: [
      "Do not spend weeks on precise financial models for small internal tools.",
      "Avoid presenting a single optimistic number; always show a range.",
    ],
    pros: [
      "Gives a clear go / no-go basis in money terms.",
      "Makes error costs explicit, guiding thresholds and metrics.",
      "Reveals hidden recurring costs early.",
    ],
    cons: [
      "Estimates are uncertain, especially for new initiatives.",
      "Intangible benefits (customer trust) are hard to quantify.",
    ],
    math: {
      formulas: [
        { label: 'Expected value of a classifier per period', tex: String.raw`V = TP\cdot b_{TP} - FP\cdot c_{FP} - FN\cdot c_{FN}` },
        { label: 'Net value', tex: String.raw`\text{Net} = V - C_{\text{run}} - \frac{C_{\text{build}}}{T}` },
      ],
      symbols: [['TP, FP, FN', 'counts of true positives, false positives and false negatives'], [String.raw`b_{TP}`, 'benefit of a correctly caught case'], [String.raw`c_{FP},\ c_{FN}`, 'cost of a false alarm and of a missed case'], [String.raw`C_{\text{run}}`, 'recurring running cost per period'], [String.raw`C_{\text{build}}`, 'one-off build cost'], ['T', 'number of periods over which build cost is amortised']],
      notes: "Compare V with the value of the current process, not with zero; the model only gets credit for the improvement.",
    },
    example: "A telecom retention model: each saved customer is worth ₹6,000 of margin; a retention call plus offer costs ₹250; expected weekly results from the pilot are 180 saves from 2,000 calls. Benefit = 180 × 6,000 = ₹10.8 lakh/week; call cost = ₹5 lakh/week; running cost ₹50,000/week; net ≈ ₹5.3 lakh/week, versus ₹3.1 lakh/week for the current call list (135 saves). The uplift of ₹2.2 lakh/week pays back a ₹40 lakh build in about 18 weeks.",
    code: String.raw`# Weekly value of a retention model vs current process
saved_value, call_cost, calls = 6000, 250, 2000
build_cost, run_cost_week = 40_00_000, 50_000

def weekly_net(saves):
    return saves * saved_value - calls * call_cost

model_net = weekly_net(saves=180) - run_cost_week
current_net = weekly_net(saves=135)            # today's call list
uplift = model_net - current_net
print(f"Model weekly net:   ₹{model_net:,.0f}")
print(f"Current weekly net: ₹{current_net:,.0f}")
print(f"Weekly uplift:      ₹{uplift:,.0f}")
print(f"Payback period:     {build_cost / uplift:.1f} weeks")
for saves in (150, 165):                      # pessimistic scenarios
    print(f"  if only {saves} saves -> uplift ₹{weekly_net(saves) - run_cost_week - current_net:,.0f}/week")`,
    output: "Prints the model's weekly net value (₹5.3 lakh after running cost), the current process (₹3.1 lakh), an uplift of about ₹2.2 lakh per week and a payback of roughly 18 weeks. The pessimistic lines show the uplift shrinking to ₹40,000 at 150 saves — a sign of how sensitive the business case is to model quality.",
    pitfalls: [
      "Comparing against doing nothing instead of the current process.",
      "Forgetting recurring costs of monitoring, retraining and support.",
      "Assuming every prediction is acted upon; real follow-through is often 50–80%.",
    ],
    related: ['ml-feasibility-assessment', 'business-kpis', 'non-ml-alternatives', 'threshold-tuning', 'dec-ml-required'],
    next: ['batch-vs-realtime-prediction', 'dec-ml-required'],
    nextText: "Decide how predictions will be delivered, which affects costs, then make the final call on whether ML is needed.",
  },

  'batch-vs-realtime-prediction': {
    summary: "Decide whether predictions are computed in scheduled batches or on demand per request — a choice that shapes data, features and infrastructure.",
    simple: "Batch prediction scores many records on a schedule (e.g. every night) and stores the results in a table for later use. Real-time (online) prediction computes a score instantly when a request arrives, such as when a card is swiped. Batch is simpler and cheaper; real-time is necessary when the decision must be made within seconds and depends on fresh information. The choice is a business question: when is the decision made, and how fresh must the inputs be?",
    why: "This decision affects nearly everything downstream: which features are possible (real-time features need low-latency data stores), how complex the model can be (latency budgets), deployment architecture (API vs scheduled job), cost and monitoring. Choosing real-time when batch would do adds months of engineering; choosing batch when the decision is instant makes the model useless.",
    how: [
      "Ask when the decision is made: on a schedule (weekly call list) or at an event (payment, page view)?",
      "Ask how fresh inputs must be: does the last 5 minutes of behaviour matter?",
      "Determine the latency budget: seconds, milliseconds, or hours.",
      "Estimate volume: records per batch or requests per second at peak.",
      "Check whether the features can be computed at the required latency in production.",
      "Pick batch, real-time, or a hybrid (heavy features pre-computed in batch, light ones at request time).",
    ],
    whenToUse: [
      "Batch: churn scoring, demand forecasts, credit-limit reviews, marketing lists, monthly risk reports.",
      "Real-time: card fraud, search ranking, dynamic pricing, product recommendations on page load, ETA prediction.",
      "Hybrid: personalised recommendations from nightly candidates re-ranked at request time.",
    ],
    whenToAvoid: [
      "Avoid real-time when nobody acts on the result within minutes — batch is cheaper and more robust.",
      "Avoid batch when inputs change quickly and stale scores lead to wrong decisions (e.g. fraud).",
    ],
    pros: [
      "Batch: simple, cheap, easy to monitor and rerun; allows heavy models.",
      "Real-time: uses the freshest information; supports instant decisions.",
      "Hybrid: balances freshness and cost.",
    ],
    cons: [
      "Batch: scores can be stale; cannot score brand-new entities until the next run.",
      "Real-time: needs APIs, low-latency feature stores, autoscaling and on-call support.",
      "Real-time: risk of training–serving skew if features are computed differently online.",
    ],
    example: "A bank has two models: (1) a credit-card upgrade propensity model scored every Sunday night for 8 million customers and fed into the CRM — batch; (2) a UPI-transaction fraud model that must decide within 100 ms before the payment is approved — real-time. Using a nightly batch for fraud would let fraudsters drain accounts during the day.",
    code: String.raw`import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_samples=5000, n_features=20, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)

batch = np.random.default_rng(42).normal(size=(100000, 20))
t0 = time.perf_counter(); model.predict_proba(batch); batch_s = time.perf_counter() - t0

one = batch[:1]
t0 = time.perf_counter()
for _ in range(50):
    model.predict_proba(one)
single_ms = (time.perf_counter() - t0) / 50 * 1000
print(f"Batch of 100,000 rows: {batch_s:.2f} s ({batch_s / 1e5 * 1e6:.1f} µs per row)")
print(f"Single request: {single_ms:.1f} ms per call")`,
    output: "Prints the time to score 100,000 rows in one batch (well under a second per thousand rows) and the time per single-row request (several milliseconds). Per-row cost is far lower in batch because overhead is shared; real-time calls pay the overhead each time, which matters for tight latency budgets.",
    pitfalls: [
      "Choosing real-time because it sounds modern, not because the decision needs it.",
      "Computing features differently in training (batch SQL) and serving (online code) — training–serving skew.",
      "Forgetting that batch cannot score entities created after the last run.",
    ],
    related: ['dec-inference-mode', 'batch-inference', 'realtime-inference', 'input-output-identification', 'constraints-assumptions'],
    next: ['dec-ml-required'],
    nextText: "With success, value and delivery understood, take the key decision: is ML actually required?",
  },

  'dec-ml-required': {
    summary: "Decide whether the problem really needs machine learning, or whether rules, SQL or a dashboard would solve it more simply.",
    simple: "Machine learning is the right tool when the pattern is too complex or changes too often to write down as rules, there is enough historical data with outcomes, and occasional mistakes are acceptable. If an expert can write the logic as a few clear rules, or the need is really reporting ('show me sales by region'), a non-ML solution is cheaper, more transparent and easier to maintain. Choosing 'no ML' is a valid, often wise, outcome.",
    why: "ML adds cost: data pipelines, training, monitoring, retraining, explainability work and new failure modes such as drift. It is worth it only when it clearly beats a simpler approach. Many requests labelled 'AI' are solved better by a SQL query or a threshold rule, and starting there also gives the baseline any future model must beat.",
    how: [
      "Can a domain expert write the decision as a handful of explicit rules that work well? If yes → rules.",
      "Is the need really to describe the past (reports, dashboards) rather than predict or automate? If yes → SQL/BI.",
      "Are there many interacting factors, or patterns that shift over time, that rules cannot capture? Leaning towards ML.",
      "Is there enough historical data, ideally with known outcomes, to learn from? If not → collect data first or use rules.",
      "Are prediction errors tolerable, and can a human or fallback catch the costly ones? If zero errors are required → deterministic logic.",
      "Does the expected value (cost-benefit) beat the simple alternative by enough to justify ML's running costs?",
    ],
    example: "A logistics firm asks for 'AI to flag delayed shipments'. Analysis shows a shipment is delayed if it has not been scanned at the hub within 12 hours of pickup — a simple rule that already catches 92% of delays. Decision: implement the SQL rule now (No — rules solve it). A second request, 'predict which shipments will be delayed at booking time, before any scans', depends on lane, weather, carrier load and season interacting — that one goes to ML (Yes).",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# Does a learned model beat a simple one-feature rule enough to justify ML?
X, y = make_classification(n_samples=5000, n_features=10, n_informative=6, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)

best_f = int(np.argmax([abs(np.corrcoef(X_tr[:, j], y_tr)[0, 1]) for j in range(10)]))
sign = np.sign(np.corrcoef(X_tr[:, best_f], y_tr)[0, 1])
rule_pred = (sign * X_te[:, best_f] > 0).astype(int)           # "if feature > 0 then flag"
ml_pred = GradientBoostingClassifier(random_state=42).fit(X_tr, y_tr).predict(X_te)

print(f"Rule on feature {best_f}: F1 = {f1_score(y_te, rule_pred):.3f}")
print(f"Gradient boosting:  F1 = {f1_score(y_te, ml_pred):.3f}")`,
    output: "Prints the F1 score of a one-line rule using the single most correlated feature and of a gradient-boosting model. On this synthetic data, where several features interact, ML clearly wins; in real projects run the same comparison — if the gap is small, prefer the rule.",
    pitfalls: [
      "Using ML because it is fashionable when a rule works.",
      "Never building the rule-based baseline, so ML's added value is unknown.",
      "Ignoring that regulators or users may require fully transparent logic.",
    ],
    related: ['non-ml-alternatives', 'ml-feasibility-assessment', 'cost-benefit-analysis', 'dec-learning-paradigm', 'baseline-model'],
    next: ['non-ml-alternatives', 'dec-learning-paradigm'],
  },

  'non-ml-alternatives': {
    summary: "Rules, SQL queries, heuristics and BI dashboards — simpler solutions that often beat ML when the logic is known or the need is reporting.",
    simple: "Not every data problem needs a model. Business rules ('flag any transaction above ₹2 lakh from a new device'), SQL queries ('customers with no purchase in 90 days'), simple statistics (moving averages) and dashboards can solve many problems transparently and cheaply. They are easy to explain, audit and change. Even when ML is used later, these approaches make excellent baselines and fallbacks.",
    why: "ML systems need data pipelines, training, monitoring and retraining, and they make errors that are harder to explain. When the decision logic is already known, stable and simple, a rule gives the same result with none of that overhead. Regulators and users also trust rules they can read.",
    how: [
      "Interview experts and write down the rules they already use, with thresholds.",
      "Implement them in SQL or simple code and measure performance on historical data.",
      "For reporting needs, build a dashboard with the right filters and aggregations.",
      "Set an owner and a review schedule for rule thresholds.",
      "Keep the rule set as the baseline any future ML model must beat.",
    ],
    whenToUse: [
      "The logic is known, stable and can be stated as a few conditions.",
      "The need is to describe or monitor (what happened), not to predict.",
      "Full transparency or zero-ambiguity is required (eligibility checks, legal limits).",
      "There is little or no historical outcome data yet.",
    ],
    whenToAvoid: [
      "Patterns involve many interacting variables that experts cannot articulate.",
      "Rules multiply into hundreds of exceptions that are hard to maintain.",
      "Behaviour shifts quickly (e.g. adaptive fraudsters) and rules lag behind.",
    ],
    pros: [
      "Transparent, auditable and easy to explain.",
      "Cheap to build and run; no training data needed.",
      "Fast to change when the business changes.",
    ],
    cons: [
      "Cannot capture complex interactions or subtle patterns.",
      "Rule sets grow brittle and contradictory over time.",
      "Thresholds are set by intuition and can be suboptimal.",
    ],
    example: "A subscription video service wanted a churn model to find 'at-risk' users. A SQL query for 'paid users who have not streamed in 21 days' identified a segment with 38% churn versus a 4% average. The retention team started emailing this segment within a week. A full ML model was built six months later — and had to beat this rule, which it did only modestly.",
    code: String.raw`import sqlite3
import pandas as pd

con = sqlite3.connect(":memory:")
pd.DataFrame({
    "user_id": range(1, 9),
    "plan": ["paid"] * 6 + ["free"] * 2,
    "days_since_last_stream": [2, 25, 40, 5, 30, 1, 60, 3],
    "churned_next_month": [0, 1, 1, 0, 0, 0, 1, 0],
}).to_sql("users", con, index=False)

rule = """
SELECT CASE WHEN plan = 'paid' AND days_since_last_stream >= 21
            THEN 'at_risk' ELSE 'other' END AS segment,
       COUNT(*) AS users,
       AVG(churned_next_month) AS churn_rate
FROM users GROUP BY segment
"""
print(pd.read_sql(rule, con))`,
    output: "Prints two segments from a single SQL rule: 'at_risk' (3 users, churn rate ≈ 0.67) and 'other' (5 users, churn rate 0.2). A transparent rule already separates high-risk users — the baseline any ML model must beat.",
    pitfalls: [
      "Letting rules grow into an unmaintainable tangle of exceptions.",
      "Never measuring rule performance, so their value is unknown.",
      "Dismissing rules as 'not AI' when they solve the problem.",
    ],
    related: ['dec-ml-required', 'baseline-model', 'cost-benefit-analysis', 'sql-databases', 'business-kpis'],
    next: ['s2'],
    nextText: "Even a rule-based solution needs good data; Stage 2 covers collecting and understanding it. Revisit ML later if the rules hit their limits.",
  },

  'dec-learning-paradigm': {
    summary: "Choose the learning paradigm: supervised (known answers), unsupervised (find structure), semi-supervised (few labels) or reinforcement (learn by reward).",
    simple: "The paradigm depends on what kind of feedback your data contains. Supervised learning needs examples with known answers (labels), such as past loans marked 'defaulted' or 'repaid'. Unsupervised learning has no answers and looks for structure — groups, unusual records, compressed representations. Semi-supervised and active learning help when only a few examples are labelled. Reinforcement learning is for an agent that takes actions in sequence and learns from rewards.",
    why: "Each paradigm requires different data, algorithms and evaluation. Trying supervised learning without reliable labels fails; using clustering when you actually have labels wastes information. Picking correctly at the start determines the rest of the workflow.",
    how: [
      "Do you have historical examples where the correct answer (target) is recorded? → Supervised.",
      "Is there no target, and the goal is to discover groups, anomalies, patterns or simplify the data? → Unsupervised.",
      "Are only a small fraction of examples labelled, while labelling more is expensive but unlabelled data is plentiful? → Semi-supervised / active learning.",
      "Does a system take a sequence of actions, receive delayed rewards, and can you safely experiment (or simulate)? → Reinforcement learning.",
      "If several apply, start with the simplest that answers the business question (usually supervised).",
    ],
    example: "An e-commerce firm has three ideas. (1) Predict whether an order will be returned — 2 years of orders with return flags exist → supervised. (2) Discover customer segments for marketing — no predefined segments → unsupervised (clustering). (3) Classify 2 million support tickets into 15 topics, but only 3,000 are tagged → few labels + lots of unlabelled data (semi-supervised / active learning). A fourth idea, a dynamic discount policy that adapts from customer responses over time, is a reinforcement-learning (bandit) problem.",
    pitfalls: [
      "Treating weak or inconsistent labels as reliable supervised targets.",
      "Choosing reinforcement learning when there is no safe way to explore or simulate.",
      "Using unsupervised clustering when the business question actually has a defined target.",
    ],
    related: ['dec-target-available', 'dec-unsupervised-goal', 's6-paradigms', 'reinforcement-learning', 'semi-supervised-learning', 'active-learning'],
    next: ['dec-target-available', 'dec-unsupervised-goal', 's6-paradigms', 'reinforcement-learning'],
  },

  'dec-target-available': {
    summary: "Check whether a trustworthy target variable exists in the historical data before committing to supervised learning.",
    simple: "Supervised learning learns from examples with correct answers. This decision asks whether those answers really exist in your data, in enough quantity and with enough reliability. A target is reliable if it is recorded consistently, means what you think it means, and is not mostly missing or delayed. If labels are missing or untrustworthy, you must first create them — by annotation, expert review or proxy rules — or reframe the problem.",
    why: "A model trained on wrong or inconsistent labels learns the errors. For example, if 'fraud' is only recorded when a customer complains, many frauds are labelled 'legit' and the model learns to ignore them. Discovering this before modelling saves months.",
    how: [
      "Is there a column (or computable rule) that matches the target definition? If not → labels are missing.",
      "What fraction of rows have the label, and how long after the event is it known (label delay)?",
      "How was it recorded — by a system, by people, by customer complaint? Could it be biased or incomplete?",
      "Sample 50–100 rows and have a domain expert check the labels; estimate the error rate.",
      "Are there enough examples of each class (especially the rare one)?",
      "If labels are reliable and sufficient → yes, proceed to problem type. Otherwise → labelling strategy.",
    ],
    example: "A hospital wants to predict sepsis. The obvious target is the sepsis diagnosis code, but an audit of 100 records shows codes were often added days after onset and sometimes for billing reasons. Labels are unreliable → the team builds a labelling strategy using a clinical definition (infection + organ dysfunction scores) computed from lab results and validated by two physicians.",
    code: String.raw`import pandas as pd
import numpy as np

rng = np.random.default_rng(42)
df = pd.DataFrame({"label": rng.choice([0, 1, np.nan], size=10000, p=[0.80, 0.05, 0.15])})
# expert re-checked a random sample of 200 labelled rows
audit = pd.DataFrame({"recorded": rng.choice([0, 1], 200, p=[0.9, 0.1])})
audit["expert"] = np.where(rng.random(200) < 0.07, 1 - audit["recorded"], audit["recorded"])

print(f"Label coverage: {df['label'].notna().mean():.1%}")
print("Positive examples:", int((df["label"] == 1).sum()))
print(f"Disagreement with expert: {(audit['recorded'] != audit['expert']).mean():.1%}")`,
    output: "Prints label coverage (~85%), the number of positive examples (~480) and the disagreement rate with an expert audit (~10%). High coverage, enough positives and low disagreement suggest a usable target; low coverage or high disagreement points to a labelling strategy.",
    pitfalls: [
      "Assuming a label is correct because it is in the database.",
      "Ignoring label delay, so recent rows look like negatives.",
      "Not checking how labels were generated (selection bias, e.g. only investigated cases are labelled).",
    ],
    related: ['target-variable-definition', 'labeling-strategy', 'data-annotation-labeling', 'dec-problem-type', 'data-availability-assessment'],
    next: ['dec-problem-type', 'labeling-strategy'],
  },

  'dec-problem-type': {
    summary: "Identify the supervised problem type — regression, classification, forecasting, ranking, recommendation, survival or probability estimation.",
    simple: "The form of the target decides the problem type. A number (price, demand) → regression. A category (fraud yes/no, product type) → classification. Future values of a time-ordered series → time-series forecasting. An ordering of items → learning to rank. User–item preferences → recommendation. Time until an event where some events have not yet happened → survival analysis. When the probability itself is the product (e.g. a risk score used for pricing) → probability estimation with calibration.",
    why: "Each problem type has its own algorithms, validation scheme and metrics. Treating a forecasting problem as plain regression with a random split leaks future information; treating a time-to-event problem as classification throws away censored customers; treating ranking as classification optimises the wrong objective.",
    how: [
      "Is the target a continuous quantity where 'how far off' matters? → Regression.",
      "Is the target one of a fixed set of labels? → Classification (binary or multi-class).",
      "Is the goal predicting future values of a series where time order and seasonality matter? → Time-series forecasting.",
      "Is the output an ordering of items for a query or user (search results)? → Learning to rank.",
      "Is the goal suggesting items to users based on past interactions? → Recommendation system.",
      "Is the target the time until an event, with some subjects not yet having had it (censoring)? → Survival analysis.",
      "Will the predicted probability be used directly as a number (pricing, expected loss)? → Probability estimation with calibration.",
    ],
    example: "A two-wheeler finance company frames several questions: 'How much will this customer borrow?' → regression. 'Will this customer default?' → classification. 'How many loan applications next week per branch?' → forecasting. 'In what order should we show offers in the app?' → ranking. 'Which insurance add-on should we suggest?' → recommendation. 'How many months until a customer prepays, given many loans are still running?' → survival. 'What is the exact probability of default for risk-based pricing?' → calibrated probability estimation.",
    pitfalls: [
      "Using classification on a time-to-event problem and discarding still-active (censored) customers.",
      "Treating forecasting as regression with random train/test splits.",
      "Turning a numeric target into classes (e.g. 'high/low sales') without a business reason, losing information.",
    ],
    related: ['dec-task-family', 's6-reg', 's6-clf', 's6-ts', 's6-surv', 'target-variable-definition'],
    next: ['s6-reg', 's6-clf', 's6-ts'],
  },

  'labeling-strategy': {
    summary: "Plan how to obtain reliable labels when the target is missing or untrustworthy — annotation, expert review, weak labels, or reframing.",
    simple: "If your data lacks trustworthy answers, you need a plan to create them. Options include manual annotation by trained people, expert review of a sample, weak labelling (heuristic rules that label many rows approximately), using a delayed outcome as a label, or active learning (the model picks which rows are most useful to label next). Sometimes the best option is to reframe the problem as unsupervised, such as anomaly detection.",
    why: "Labels are often the most expensive and most important ingredient of supervised ML. A clear strategy controls cost, quality and bias. Without one, teams label inconsistently, waste budget on easy examples, or end up with labels that encode annotators' guesses rather than reality.",
    how: [
      "Write a precise labelling guideline with definitions and examples, including edge cases.",
      "Pick the source: internal experts, trained annotators, crowd-sourcing, or heuristic (weak) rules.",
      "Estimate how many labels you need (start with a few hundred to a few thousand; check learning curves).",
      "Label a pilot batch with two annotators each and measure agreement (e.g. Cohen's kappa).",
      "Refine guidelines on disagreements, then scale up; prioritise informative rows with active learning.",
      "Keep a gold-standard set reviewed by experts for quality control and final evaluation.",
    ],
    whenToUse: [
      "The target exists only in unstructured form (free-text notes, images).",
      "Outcomes are recorded inconsistently or only for a biased subset.",
      "You are starting a new product with no history.",
    ],
    whenToAvoid: [
      "Reliable labels already exist in operational systems.",
      "Labelling cost exceeds the project value; consider unsupervised approaches instead.",
    ],
    pros: [
      "Enables supervised learning where it was impossible before.",
      "Agreement measurement makes label quality visible.",
      "Active learning can cut labelling cost substantially.",
    ],
    cons: [
      "Can be expensive and slow, especially with experts (doctors, lawyers).",
      "Annotator bias and fatigue introduce errors.",
      "Weak labels are noisy and need careful validation.",
    ],
    math: {
      formulas: [{ label: "Cohen's kappa (inter-annotator agreement)", tex: String.raw`\kappa = \frac{p_o - p_e}{1 - p_e}` }],
      symbols: [['p_o', 'observed proportion of items where two annotators agree'], ['p_e', 'agreement expected by chance, from each annotator’s label frequencies']],
      notes: "κ = 1 is perfect agreement, 0 is chance level. Values below about 0.6 usually mean the guideline needs work.",
    },
    example: "An insurance company wants to classify 500,000 claim notes into 12 damage types. Two adjusters label a pilot of 400 notes; kappa is 0.52, mainly confusion between 'water' and 'plumbing'. After clarifying the guideline, kappa rises to 0.81. They then label 6,000 notes chosen by active learning at ₹25 per note (₹1.5 lakh), instead of 50,000 random ones.",
    code: String.raw`from sklearn.metrics import cohen_kappa_score
import numpy as np

rng = np.random.default_rng(42)
classes = ["water", "fire", "theft", "plumbing"]
annotator_a = rng.choice(classes, 400, p=[0.35, 0.15, 0.2, 0.3])
# annotator B mostly agrees but often swaps water <-> plumbing
annotator_b = annotator_a.copy()
swap = rng.random(400) < 0.25
annotator_b[swap & (annotator_a == "water")] = "plumbing"
annotator_b[swap & (annotator_a == "plumbing")] = "water"

print("Raw agreement:", round((annotator_a == annotator_b).mean(), 3))
print("Cohen's kappa:", round(cohen_kappa_score(annotator_a, annotator_b), 3))`,
    output: "Prints the raw agreement (about 0.83) and Cohen's kappa (lower, about 0.77), because kappa discounts agreement expected by chance. Inspecting which pairs disagree (here water vs plumbing) shows where the guideline needs clarification.",
    pitfalls: [
      "Starting large-scale labelling without a pilot and agreement check.",
      "Letting the same people label and evaluate without a gold-standard set.",
      "Labelling only easy or convenient examples, creating a biased dataset.",
    ],
    related: ['data-annotation-labeling', 'active-learning', 'semi-supervised-learning', 'cohens-kappa', 'dec-target-available'],
    next: ['data-annotation-labeling', 'dec-problem-type'],
    nextText: "Execute the plan with annotation (Stage 2), then return to choosing the problem type.",
  },

  'dec-unsupervised-goal': {
    summary: "For unlabelled data, decide what you want to discover: groups (clustering), oddities (anomalies), compression (dimensionality reduction) or co-occurrence (association rules).",
    simple: "Unsupervised learning has no answer column, so you must say what kind of structure you are looking for. Clustering finds natural groups of similar records, such as customer segments. Anomaly detection finds records that do not fit, such as suspicious transactions. Dimensionality reduction compresses many features into a few for visualisation or faster models. Association rule mining finds items that occur together, such as products bought in the same basket.",
    why: "Unsupervised methods always return something — a clustering algorithm will produce clusters even in random data. Without a clear goal it is impossible to judge whether the output is useful. The goal determines the algorithm family and how results are evaluated (often by business usefulness rather than a single metric).",
    how: [
      "Do you want to divide records into groups that will be treated differently (segments, personas)? → Clustering.",
      "Do you want to flag rare, unusual records for review (fraud, faults, data errors)? → Anomaly detection.",
      "Do you have too many features to visualise or model efficiently, or want to remove redundancy? → Dimensionality reduction.",
      "Do you have transactions/baskets and want 'if X then often Y' patterns? → Association rule mining.",
      "Ask how the result will be used and validated by the business before choosing.",
    ],
    example: "A supermarket chain has loyalty-card data but no labels. Marketing wants campaigns for distinct shopper types → clustering into segments. The finance team wants to catch unusual refund patterns at tills → anomaly detection. Analysts want to plot 60 behaviour features in 2-D to explore → dimensionality reduction. Category managers want 'customers who buy paneer often buy which spices?' → association rules for cross-selling.",
    pitfalls: [
      "Running clustering 'to see what comes out' with no plan to use the groups.",
      "Evaluating anomaly detection without any confirmed anomalies to check against.",
      "Interpreting t-SNE or UMAP plots as proof of real clusters.",
    ],
    related: ['dec-learning-paradigm', 's6-clu', 's6-anomaly', 's6-dr', 's6-assoc', 'dec-clu-algo'],
    next: ['s6-clu', 's6-anomaly', 's6-dr', 's6-assoc'],
  },
};
