// Stage 1 — start node, stage overview, problem framing, data & target definition.
export default {
  'start': {
    summary: "A new machine-learning request has landed on your desk — begin by understanding the business problem, not by opening a notebook.",
    simple: "Every ML project starts with someone in the business asking for help: 'Can we predict which customers will leave?', 'Can we flag fraudulent transactions?'. This map walks you from that first conversation all the way to a model running and being monitored in production. The very first move is not choosing an algorithm — it is understanding what the business actually needs. Follow the stages in order the first time; later you can jump straight to the part you need.",
    why: "Most failed ML projects fail before any code is written: the team solved the wrong problem, measured success the wrong way, or discovered months later that the data needed did not exist. Starting with a structured workflow (often called CRISP-DM — Cross-Industry Standard Process for Data Mining) forces those questions to be asked early, when changing direction is cheap.",
    how: [
      "Meet the person who raised the request and write down, in their words, what decision they want to improve.",
      "Move to Stage 1 to turn that request into a precise problem statement with measurable success criteria.",
      "Check whether ML is genuinely needed, and which kind of learning (supervised, unsupervised, reinforcement) fits.",
      "Then collect and understand the data (Stage 2), clean it (Stage 3), engineer features (Stage 4) and split it safely (Stage 5).",
      "Only then pick and train algorithms (Stages 6–8), evaluate and explain them (Stages 9–10), deploy (Stage 11) and monitor (Stage 12).",
    ],
    example: "A telecom operator in Pune emails: 'Our postpaid churn went up from 1.8% to 2.4% a month — can AI help?' Instead of training a model that afternoon, you schedule a 45-minute call with the retention head to learn what action they would take on a prediction, how many customers they can call per week, and what a saved customer is worth.",
    pitfalls: [
      "Jumping straight to model building because the dataset is already available.",
      "Treating the request as a technical task and not involving the people who will use the output.",
    ],
    related: ['s1', 'business-problem-identification', 'dec-ml-required'],
    next: ['s1'],
    nextText: "Stage 1 turns the vague request into a well-defined, measurable problem.",
  },

  's1': {
    summary: "Turn a vague business request into a precise, measurable ML problem — and decide whether ML is even the right tool.",
    simple: "Business Understanding is where you figure out what problem you are really solving, for whom, and how you will know it worked. You define the target (what the model predicts), the inputs (what it can know at prediction time), the success metrics and the constraints such as budget, latency and privacy. You also decide if ML is needed at all and which type of ML problem this is. The output of this stage is a short written problem definition that everyone agrees on.",
    why: "A highly accurate model that answers the wrong question is worthless. Industry surveys repeatedly find that a large share of ML projects never reach production, and unclear objectives and missing data are among the top reasons. Spending a few days here prevents spending months building something nobody uses.",
    how: [
      "Identify the business problem and the decision it affects (problem framing).",
      "Write a one-paragraph problem statement and split it into business objectives and technical objectives.",
      "Gather stakeholder requirements, constraints and assumptions.",
      "Understand what data exists, whether it is accessible, and define the target variable and the input features.",
      "Define success metrics: business KPIs plus the ML metric that proxies them.",
      "Assess feasibility and run a rough cost-benefit analysis; decide batch vs real-time prediction.",
      "Decide whether ML is required, then which learning paradigm and problem type applies.",
    ],
    example: "A private bank wants to 'use AI for loans'. After Stage 1 the agreed definition reads: 'Predict the probability that a new personal-loan applicant will be 90+ days past due within 12 months, using only information available at application time, to support (not replace) credit officers. Success = reduce the default rate on approved loans from 4.1% to below 3.5% without cutting approvals by more than 5%. Scores needed within 2 seconds in the loan app.'",
    pitfalls: [
      "Leaving the stage without a written, signed-off problem statement.",
      "Defining success only as an ML metric (e.g. 'AUC 0.9') with no link to money, time or risk.",
      "Ignoring how the prediction will be consumed — by a person, a dashboard or another system.",
    ],
    related: ['s1-framing', 's1-data-target', 's1-success', 'dec-ml-required'],
    next: ['s1-framing', 'dec-ml-required', 's2'],
    nextText: "Work through problem framing, data/target definition and success criteria, take the ML-or-not decision, then move to Stage 2 to collect the data.",
  },

  's1-framing': {
    summary: "Identify the real business problem and translate it into objectives, requirements, constraints and assumptions.",
    simple: "Problem framing is the conversation part of an ML project. These topics take you from 'the business has a pain' to a written problem statement with clear business and technical objectives, the needs of each stakeholder, and the limits you must work within. Go through them roughly in order: identify the problem, write the statement, split objectives, then collect requirements and constraints.",
  },

  'business-problem-identification': {
    summary: "Find the underlying business pain and the decision that a prediction would improve, before thinking about models.",
    simple: "Business problem identification means asking 'what is actually going wrong, and what decision would we make differently if we knew more?'. People often arrive with a solution in mind ('we need a recommendation engine') rather than a problem ('basket sizes are falling'). Your job is to dig back to the underlying pain, how big it is, and who feels it. A good problem is tied to a specific decision, a specific owner and a measurable cost.",
    why: "Requests to an ML team are usually symptoms or pre-chosen solutions. If you build exactly what was asked you may optimise the wrong thing — for example predicting churn perfectly when the real issue is a billing bug. Identifying the true problem also tells you whether the value is large enough to justify a project at all.",
    how: [
      "Ask the requester to describe the pain in business terms: what is happening, since when, and how much it costs.",
      "Use the 'five whys' technique — keep asking why until you reach a root cause you could act on.",
      "Identify the decision that would change: who decides, how often, and with what options (call, discount, block, reorder…).",
      "Quantify the problem with existing numbers: volumes, rates, money lost per event.",
      "Check whether the root cause is something a prediction can help with, or a process/product issue.",
      "Write the problem down in one or two sentences and confirm it with the requester.",
    ],
    whenToUse: [
      "At the very start of every ML project.",
      "When a request arrives phrased as a technology ('we want AI / a chatbot / deep learning').",
      "When an existing model is being rebuilt and nobody remembers why it exists.",
      "When stakeholders disagree about what the project should achieve.",
    ],
    whenToAvoid: [
      "Do not skip it — but keep it short for well-understood repeat problems (e.g. retraining last year's demand model with a known owner and KPI).",
      "Avoid turning it into weeks of workshops; a few focused conversations plus data checks usually suffice.",
    ],
    pros: [
      "Prevents building a technically good model for the wrong problem.",
      "Surfaces the decision and its owner, which is essential for adoption.",
      "Gives you numbers to estimate value and prioritise projects.",
    ],
    cons: [
      "Takes time from people who may want results immediately.",
      "Requires domain knowledge and soft skills, not just coding.",
      "Root causes are sometimes political or uncomfortable to discuss.",
    ],
    example: "An e-commerce company asks for 'a model to predict returns'. Five whys reveal that 60% of returns are apparel with the reason 'size did not fit', costing about ₹180 per return in reverse logistics on 40,000 returns a month (≈ ₹72 lakh). The real decision is 'which size to recommend on the product page', so the project becomes a size-recommendation problem rather than a generic return predictor.",
    code: String.raw`import pandas as pd

# Quick sizing of the problem from a returns extract
returns = pd.DataFrame({
    "category": ["apparel", "apparel", "electronics", "apparel", "home", "apparel", "electronics", "home"],
    "reason":   ["size", "size", "defect", "colour", "damaged", "size", "changed_mind", "size"],
    "cost_inr": [180, 175, 420, 160, 300, 190, 410, 210],
})

by_reason = (returns.groupby(["category", "reason"])["cost_inr"]
             .agg(count="count", total_cost="sum")
             .sort_values("total_cost", ascending=False))
by_reason["share_of_cost"] = (by_reason["total_cost"] / by_reason["total_cost"].sum()).round(2)
print(by_reason)
print("Top driver:", by_reason.index[0])`,
    output: "A table of return count, total cost and share of cost per category/reason, sorted by cost, followed by the top driver. In this toy extract apparel/size has the largest count, and the cost-share column shows how concentrated the problem is — exactly the kind of evidence that points to the root cause.",
    pitfalls: [
      "Accepting the requested solution ('build a chatbot') as the problem.",
      "Not quantifying the problem, so nobody can judge whether it is worth solving.",
      "Talking only to managers and never to the people who make the day-to-day decision.",
    ],
    related: ['problem-statement', 'business-objectives', 'stakeholder-requirements', 'dec-ml-required', 'cost-benefit-analysis'],
    next: ['problem-statement'],
    nextText: "Once the real problem is known, write it down precisely as a problem statement.",
  },

  'problem-statement': {
    summary: "A short, precise written definition of what will be predicted, for whom, when, and how success is judged.",
    simple: "A problem statement is a few sentences that pin the project down: who has the problem, what will be predicted, at what moment, what action follows, and what counts as success. It turns 'reduce churn' into something like 'each Monday, score every active postpaid customer with the probability of cancelling in the next 30 days so the retention team can call the top 2,000'. Everyone — business, data and engineering — signs off on the same text.",
    why: "Vague goals lead to endless scope changes and models that cannot be evaluated. A precise statement fixes the prediction target, the time horizon and the moment of prediction, which in turn determines what data is legal to use (preventing leakage — using information that would not exist at prediction time). It is also the reference you return to when someone asks 'are we done?'.",
    how: [
      "State the user and decision: 'The retention team decides weekly whom to call…'.",
      "State the prediction: the entity (customer, transaction, store-day), the target and the time horizon.",
      "State the prediction moment: when the score is produced and what information exists at that moment.",
      "State the action taken on the output and its capacity limits (e.g. 2,000 calls per week).",
      "State the success criteria: one business KPI and one ML metric, with target values and a baseline.",
      "List what is out of scope, then circulate the statement and get explicit agreement.",
    ],
    whenToUse: [
      "After problem identification, before touching the data in depth.",
      "Whenever scope is drifting or stakeholders describe the project differently.",
      "As the opening section of a project proposal or model documentation (model card).",
    ],
    whenToAvoid: [
      "Do not over-engineer it for quick exploratory analyses where the question itself is still being discovered — write a lighter 'hypothesis' version instead.",
      "Avoid locking in numeric targets before you have seen any baseline data; mark them provisional.",
    ],
    pros: [
      "Creates shared understanding and a contract between teams.",
      "Defines the target and prediction time, preventing data leakage later.",
      "Makes success testable and scope changes visible.",
    ],
    cons: [
      "Requires negotiation and may expose disagreements early.",
      "Can become outdated if the business changes; must be revisited.",
    ],
    example: "Logistics company: 'For every parcel booked on our Delhi–Mumbai lanes, predict at booking time whether it will be delivered later than the promised date, so that customer support can proactively message the top 5% riskiest parcels. Baseline late rate is 11%. Success: catch at least 40% of late parcels within the top 5% (recall@5%) and reduce 'where is my order' calls by 15% within three months.'",
    code: String.raw`# A problem statement captured as structured data, so it can be versioned and checked
statement = {
    "user_decision": "Retention team chooses whom to call each Monday",
    "entity": "active postpaid customer",
    "target": "cancels contract within next 30 days (1/0)",
    "prediction_time": "Monday 06:00, using data up to Sunday 23:59",
    "action": "call top-ranked customers with a retention offer",
    "capacity": 2000,
    "business_kpi": "monthly churn rate (baseline 2.4%, goal 2.0%)",
    "ml_metric": "precision in top 2,000 (baseline 9%, goal 25%)",
    "out_of_scope": ["prepaid customers", "enterprise accounts"],
}

missing = [k for k, v in statement.items() if v in (None, "", [])]
print("Fields filled:", len(statement) - len(missing), "of", len(statement))
print("Missing:", missing or "none")
for key in ("target", "prediction_time", "ml_metric"):
    print(f"{key:>16}: {statement[key]}")`,
    output: "Prints how many fields of the statement are filled (9 of 9), lists any missing ones (none) and echoes the three fields that matter most for modelling: the target, the prediction time and the ML metric.",
    pitfalls: [
      "Forgetting the prediction moment, which later lets future information leak into features.",
      "Using an ML metric only, with no business KPI or baseline.",
      "Writing a statement so broad ('improve customer experience') that it cannot be tested.",
    ],
    related: ['business-problem-identification', 'target-variable-definition', 'success-metrics', 'business-objectives', 'data-leakage'],
    next: ['business-objectives', 'technical-objectives'],
    nextText: "Split the statement into the business outcome you want and the technical deliverable that supports it.",
  },

  'business-objectives': {
    summary: "The measurable business outcome the project should change — revenue, cost, risk, time or customer experience.",
    simple: "A business objective describes the result the organisation cares about, in its own language: 'reduce fraud losses by 20%', 'cut stock-outs in half', 'shorten claim processing from 5 days to 2'. It says nothing about algorithms. A good objective is SMART — Specific, Measurable, Achievable, Relevant and Time-bound. The ML model is only one means of reaching it.",
    why: "Without a business objective you cannot tell whether a better model actually helped. Teams that optimise only accuracy often ship models that do not move revenue or cost at all. A clear objective also helps prioritise between competing projects and decide when a model is 'good enough'.",
    how: [
      "Ask what metric leadership already tracks for this area (churn rate, fraud loss, inventory days…).",
      "Measure the current baseline value from historical data.",
      "Agree a target value and a deadline (e.g. 'from 2.4% to 2.0% monthly churn by Q3').",
      "Check the objective is something the model's output can actually influence.",
      "Write down guard-rail metrics that must not get worse (e.g. approval rate, customer complaints).",
    ],
    whenToUse: [
      "In every project that is meant to create business value.",
      "When deciding between several candidate ML projects (compare objectives and their value).",
      "When reporting results to non-technical leadership.",
    ],
    whenToAvoid: [
      "Pure research or proof-of-concept work may only need a learning objective — but say so explicitly.",
      "Avoid objectives that the model cannot influence (e.g. 'increase market share' for a back-office OCR model).",
    ],
    pros: [
      "Connects model work to money, risk or time.",
      "Gives a clear stop criterion and a way to show impact.",
      "Helps choose the right technical metric later.",
    ],
    cons: [
      "Business outcomes are affected by many factors, so attribution needs experiments (A/B tests).",
      "Targets can be set unrealistically by optimistic stakeholders.",
    ],
    example: "A grocery chain with 120 stores loses about ₹3.2 crore a year to expired fresh produce. Business objective: 'Reduce fresh-produce wastage from 7.5% to 5.5% of purchased value within two quarters, without raising stock-out rate above 3%.' The forecasting model is one lever; ordering rules and store training are others.",
    code: String.raw`# Translate a business objective into the size of the prize
annual_purchases_inr = 42_00_00_000      # ₹42 crore of fresh produce per year
baseline_waste_rate = 0.075
target_waste_rate = 0.055

baseline_loss = annual_purchases_inr * baseline_waste_rate
target_loss = annual_purchases_inr * target_waste_rate
saving = baseline_loss - target_loss

print(f"Baseline wastage: ₹{baseline_loss/1e7:.2f} crore")
print(f"Target wastage:   ₹{target_loss/1e7:.2f} crore")
print(f"Annual saving if objective is met: ₹{saving/1e7:.2f} crore")`,
    output: "Prints baseline wastage (₹3.15 crore), target wastage (₹2.31 crore) and the annual saving (₹0.84 crore). This number is what the business is 'buying' and caps how much the project should cost.",
    pitfalls: [
      "Stating objectives without a baseline, so improvement cannot be proven.",
      "Forgetting guard-rail metrics, so the model 'wins' by hurting something else.",
      "Confusing an output ('deploy a model') with an outcome ('reduce losses').",
    ],
    related: ['technical-objectives', 'business-kpis', 'success-metrics', 'cost-benefit-analysis', 'business-metric-alignment'],
    next: ['technical-objectives'],
    nextText: "Translate the business outcome into concrete technical objectives the ML team can build and measure.",
  },

  'technical-objectives': {
    summary: "The concrete ML deliverable and its measurable quality targets — task type, metric, latency, and output format.",
    simple: "Technical objectives describe what the ML system must do to support the business objective: 'a binary classifier that outputs a churn probability per customer every Monday, with precision of at least 25% among the top 2,000, scoring 3 million customers in under an hour'. They name the task type, the evaluation metric and threshold, and operational requirements like speed and interpretability. They are written so an engineer can test them.",
    why: "Business objectives are too far from the model to guide daily technical choices. Technical objectives bridge the gap: they tell you which metric to optimise, which algorithms are acceptable (for example, whether explanations are required), and when the model is ready. Without them the team may chase a metric that does not track the business outcome.",
    how: [
      "Choose the ML task type (classification, regression, ranking, clustering…) that matches the decision.",
      "Pick the ML metric that best proxies the business KPI (e.g. recall at a fixed review capacity).",
      "Set a minimum acceptable value, ideally relative to a simple baseline.",
      "Specify operational targets: prediction latency, throughput, refresh frequency.",
      "Specify output format (probability, class, ranked list) and any explanation requirements.",
      "Document the link: 'if metric X improves by Y, we expect KPI Z to improve by roughly W'.",
    ],
    whenToUse: [
      "Right after business objectives are agreed.",
      "When choosing evaluation metrics and the validation strategy.",
      "When writing acceptance criteria for deployment.",
    ],
    whenToAvoid: [
      "Do not set hard metric targets before seeing a baseline — treat early numbers as hypotheses.",
      "Avoid objectives like 'maximise accuracy' on imbalanced problems, where accuracy is misleading.",
    ],
    pros: [
      "Gives the ML team a testable definition of done.",
      "Guides metric, algorithm and infrastructure choices.",
      "Makes trade-offs (accuracy vs speed vs explainability) explicit.",
    ],
    cons: [
      "A proxy metric can drift away from the real business goal.",
      "Over-specifying early can block simpler good-enough solutions.",
    ],
    example: "For a card-fraud project whose business goal is cutting fraud loss by 25%, the technical objectives are: binary classifier scoring each transaction in under 50 ms; at the operating threshold the alert rate must stay below 0.5% of transactions (analyst capacity) while recall of fraudulent value is at least 60%; top-3 reason codes must be produced for each alert.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Check a candidate model against a technical objective:
# "precision >= 0.25 among the top 2% highest-scored customers"
X, y = make_classification(n_samples=20000, weights=[0.97], random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
scores = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

capacity = int(0.02 * len(y_te))
top = np.argsort(scores)[::-1][:capacity]
precision_at_k = y_te[top].mean()
print("Base rate:", round(y_te.mean(), 3))
print(f"Precision in top {capacity}: {precision_at_k:.2f}")
print("Objective met:", precision_at_k >= 0.25)`,
    output: "Prints the base rate (about 0.03), the precision among the top 2% of scored customers and whether the 0.25 target is met. Comparing precision@k with the base rate shows how much better than random targeting the model is.",
    pitfalls: [
      "Choosing accuracy as the objective on a 97/3 imbalanced problem.",
      "Ignoring latency or throughput until deployment, then discovering the model is too slow.",
      "Not writing down how the technical metric relates to the business KPI.",
    ],
    related: ['business-objectives', 'success-metrics', 'dec-clf-metric', 'batch-vs-realtime-prediction', 'business-metric-alignment'],
    next: ['stakeholder-requirements'],
    nextText: "Check the objectives against what each stakeholder needs from the system.",
  },

  'stakeholder-requirements': {
    summary: "Collect what every affected group — users, managers, IT, legal, customers — needs from the ML system.",
    simple: "Stakeholders are everyone affected by the model: the people who use its outputs, the managers who own the KPI, the IT team who must run it, compliance/legal, and sometimes the end customers. Each group has requirements — for example, call-centre agents need a short reason with each score, IT needs it to run on existing servers, and legal needs proof it does not discriminate. Gathering these early avoids nasty surprises at launch.",
    why: "Many technically sound models are never used because they did not fit the user's workflow, could not be explained to a regulator, or could not be deployed on the company's infrastructure. Requirements gathering turns these hidden expectations into written, checkable items before design choices are locked in.",
    how: [
      "List stakeholders with a simple map: who uses the output, who owns the KPI, who operates the system, who approves (legal, risk, security), who is affected.",
      "Interview each group briefly: what do they need, what worries them, what would make them reject the system?",
      "Classify requirements as functional (what it must do) and non-functional (speed, explainability, privacy, availability).",
      "Prioritise with MoSCoW: Must have, Should have, Could have, Won't have (this time).",
      "Turn each 'must' into a testable acceptance criterion.",
      "Share the list back and agree on it, and identify a single decision-maker for conflicts.",
    ],
    whenToUse: [
      "Any model whose output will be used by people other than the ML team.",
      "Regulated domains — banking, insurance, healthcare, hiring — where explainability and fairness are mandatory.",
      "When the model must integrate with existing systems (CRM, ERP, mobile app).",
    ],
    whenToAvoid: [
      "A personal or purely exploratory analysis with no downstream users needs only a light version.",
      "Avoid collecting a wish-list with no prioritisation; it will block delivery.",
    ],
    pros: [
      "Raises adoption because users shaped the solution.",
      "Surfaces compliance, privacy and infrastructure blockers early.",
      "Provides acceptance criteria for testing and sign-off.",
    ],
    cons: [
      "Takes time and coordination across teams.",
      "Requirements can conflict (more accuracy vs full explainability).",
      "Stakeholders may change their minds after seeing a prototype.",
    ],
    example: "A hospital wants to predict 30-day readmission. Doctors require that each risk score shows the top contributing factors; nursing managers want a daily list by ward before 8 a.m.; IT requires on-premise deployment because patient data cannot leave the hospital; the ethics board requires performance to be reported separately for age groups and gender. These requirements rule out an opaque cloud-only service before modelling even starts.",
    pitfalls: [
      "Talking only to the project sponsor and ignoring the frontline users.",
      "Discovering privacy or regulatory constraints after the model is built.",
      "Writing requirements that cannot be tested ('must be user-friendly').",
    ],
    related: ['constraints-assumptions', 'business-objectives', 'model-transparency', 'fairness-evaluation', 'model-governance'],
    next: ['constraints-assumptions'],
    nextText: "Requirements naturally reveal limits; record them as explicit constraints and assumptions next.",
  },

  'constraints-assumptions': {
    summary: "Write down the limits you must respect (budget, time, latency, privacy, regulation) and the beliefs your plan relies on.",
    simple: "Constraints are hard limits: 'predictions within 100 ms', 'no personal data leaves India', 'two engineers for three months', 'the model must be explainable to the regulator'. Assumptions are things you believe are true but have not proven: 'past fraud patterns resemble future ones', 'the CRM history is complete since 2021'. Writing both down lets you design within the limits and test the assumptions early instead of discovering they were false at the end.",
    why: "Constraints narrow the solution space — a 10 ms latency budget or an on-device requirement rules out large ensembles, and a data-residency rule rules out some cloud services. Unchecked assumptions are a classic source of failure: if the 'complete' history turns out to have a six-month gap, the whole plan changes. Making them explicit turns hidden risks into checklist items.",
    how: [
      "List constraints by category: data (access, privacy, retention), technical (latency, hardware, integration), legal/regulatory, budget and timeline, people/skills.",
      "List assumptions about data quality, stability of patterns, user behaviour and business process.",
      "For each assumption, note how you will test it and by when (e.g. 'check monthly row counts for gaps in week 1').",
      "Rate each assumption by impact and uncertainty; test high-impact, high-uncertainty ones first.",
      "Revisit the list at each project milestone and update it.",
    ],
    whenToUse: [
      "Every project, recorded alongside the problem statement.",
      "Especially when working with personal data (India's DPDP Act 2023, GDPR) or regulated decisions.",
      "When the model must run on limited hardware or under strict latency.",
    ],
    whenToAvoid: [
      "Do not let the list grow into a bureaucratic document nobody reads — keep it to one page.",
      "Do not treat an untested assumption as a constraint; it may simply be wrong.",
    ],
    pros: [
      "Prevents designing solutions that cannot be deployed or are not allowed.",
      "Turns hidden risks into testable checks.",
      "Makes trade-offs transparent to stakeholders.",
    ],
    cons: [
      "Some constraints are only discovered later despite best efforts.",
      "Overly strict self-imposed constraints can block good solutions.",
    ],
    example: "A micro-lending fintech plans a credit model. Constraints: decision in under 3 seconds in the app; only data the applicant consents to; model must give adverse-action reasons; budget ₹25 lakh. Assumptions: repayment behaviour after 2023 is representative (to test: compare default rates by quarter), and bureau scores are available for 80% of applicants (to test: query last month's applications). The test shows only 55% have bureau scores, so the design adds a thin-file sub-model.",
    code: String.raw`import pandas as pd

# Test the assumption "transaction history has no monthly gaps since Jan 2023"
rng = pd.date_range("2023-01-01", "2024-12-31", freq="D")
tx = pd.DataFrame({"date": rng.repeat(50)})
tx = tx[~tx["date"].between("2024-03-01", "2024-04-15")]   # simulate a hidden outage

monthly = tx.groupby(tx["date"].dt.to_period("M")).size()
expected = monthly.median()
suspicious = monthly[monthly < 0.8 * expected]
print("Months checked:", len(monthly))
print("Median rows per month:", int(expected))
print("Months below 80% of median:")
print(suspicious)`,
    output: "Prints 23 months checked — 2024-03 has no rows at all, so it does not even appear (count the months you expect, too!) — a median of about 1,550 rows per month, and flags 2024-04 with only 750 rows. The 'complete history' assumption is therefore false and must be handled.",
    pitfalls: [
      "Leaving assumptions untested until model evaluation looks strange.",
      "Ignoring data-protection rules until the security review blocks deployment.",
      "Not revisiting constraints when the project scope changes.",
    ],
    related: ['stakeholder-requirements', 'ml-feasibility-assessment', 'data-availability-assessment', 'batch-vs-realtime-prediction', 'model-governance'],
    next: ['available-data-understanding'],
    nextText: "With the problem framed, look at what data actually exists to support it.",
  },

  's1-data-target': {
    summary: "Check what data exists and is usable, then define exactly what the model predicts (target) and from what (inputs).",
    simple: "This group connects the business problem to data. First understand what data the organisation has and whether you can actually get it; then define the target variable precisely and decide which inputs (features) the model may use at prediction time. Work through them in order — a target you cannot measure, or inputs you will not have when predicting, sink the project.",
  },

  'available-data-understanding': {
    summary: "Inventory the data sources that relate to the problem — what each contains, at what grain, how far back, and who owns it.",
    simple: "Before defining features, you need a map of the data landscape: which systems record the events you care about (orders, calls, payments, sensor readings), what one row represents (its grain — e.g. one row per transaction), how many years of history exist, how often it updates and who owns it. This is a high-level inventory, not detailed analysis. It tells you which questions the data can and cannot answer.",
    why: "Teams often assume data exists in a usable form, only to find it is aggregated monthly when daily is needed, overwritten instead of historised, or held by another department with a three-month access process. Knowing the landscape early shapes a realistic problem statement and timeline.",
    how: [
      "Ask domain experts and data engineers which systems record the relevant events.",
      "For each source note: owner, grain (what one row means), keys (customer_id, order_id), history length, refresh frequency, format.",
      "Check whether history is kept (snapshots) or overwritten — you need values as they were at prediction time.",
      "Pull a small sample and its row count to confirm the description matches reality.",
      "Map sources to each other via keys to see what can be joined.",
      "Record the inventory in a simple table that later becomes the data dictionary.",
    ],
    whenToUse: [
      "Early in Stage 1, before committing to a target or timeline.",
      "When joining an unfamiliar organisation or domain.",
      "When multiple teams claim to own 'the customer data'.",
    ],
    whenToAvoid: [
      "Avoid going deep into cleaning or EDA here — that is Stage 2.",
      "Do not request full extracts of sensitive data before you know you need them.",
    ],
    pros: [
      "Reveals gaps and access blockers early.",
      "Helps define a target and features that are actually measurable.",
      "Builds relationships with data owners.",
    ],
    cons: [
      "Documentation in companies is often missing or outdated.",
      "Can be slow when data is spread across many teams.",
    ],
    example: "For a store-level demand forecast at a retail chain, the inventory finds: POS sales (one row per bill line, 4 years, daily batch, owned by IT), promotions calendar (Excel kept by marketing, only 18 months), store master (one row per store, overwritten on change), and weather (none — would need an external API). The promotion history length becomes the binding limit on training data.",
    code: String.raw`import pandas as pd

# A lightweight data inventory you can keep next to the problem statement
inventory = pd.DataFrame([
    ["pos_sales",   "IT",        "bill line",  "2021-01", "daily",   "yes"],
    ["promotions",  "Marketing", "promo-SKU",  "2023-07", "ad hoc",  "no"],
    ["store_master","Ops",       "store",      "n/a",     "on change","no"],
    ["weather",     "external",  "city-day",   None,      None,      None],
], columns=["source", "owner", "grain", "history_from", "refresh", "historised"])

inventory["available"] = inventory["history_from"].notna()
print(inventory.to_string(index=False))
print("\nSources not yet available:", inventory.loc[~inventory["available"], "source"].tolist())
print("Not historised (risk of using current values for the past):",
      inventory.loc[inventory["historised"] == "no", "source"].tolist())`,
    output: "Prints the inventory table, then lists unavailable sources (weather) and sources that are not historised (promotions, store_master). The latter warn you that past values may have been overwritten, a common hidden cause of leakage.",
    pitfalls: [
      "Assuming a table holds history when it actually stores only the latest value.",
      "Ignoring the grain, then joining tables and silently duplicating rows.",
      "Relying on documentation without pulling a real sample.",
    ],
    related: ['data-availability-assessment', 'data-dictionary', 'dec-data-source', 'target-variable-definition', 'data-leakage'],
    next: ['data-availability-assessment'],
    nextText: "Knowing what exists, assess whether enough of it is accessible, clean and relevant.",
  },

  'data-availability-assessment': {
    summary: "Judge whether enough relevant, accessible, legally usable and labelled data exists to train and run the model.",
    simple: "Data availability assessment answers: 'Do we have enough of the right data, and can we use it?'. You check volume (rows and positive examples), history length, coverage of the population, label availability, data quality at a glance, legal permission and whether the same data will be available in production. The result is a go / no-go / go-with-conditions judgement for the data side of the project.",
    why: "Models learn from examples, so too few examples — especially of the rare outcome — or data you cannot use in production make ML impossible regardless of the algorithm. Checking early prevents a team from building a model on a one-off extract that will never be refreshed, or on personal data without consent.",
    how: [
      "Count rows and, for classification, the number of positive cases (e.g. frauds); rare events often have only hundreds.",
      "Check the time span covers seasonality and different business conditions (at least one full seasonal cycle for seasonal problems).",
      "Check coverage: do all segments, regions and products appear, or only some?",
      "Check that labels exist and are trustworthy, and how long you wait for them (label delay).",
      "Check legal basis and consent for each source, and whether it will be available at prediction time in production.",
      "Summarise gaps and decide: proceed, collect more data, buy/obtain external data, or reframe the problem.",
    ],
    whenToUse: [
      "Before committing to a timeline or model approach.",
      "When the target event is rare (fraud, failures, defaults).",
      "When data comes from several departments or external partners.",
    ],
    whenToAvoid: [
      "Do not use it as a reason to wait for 'perfect data' — most projects start with imperfect data and improve it.",
      "Avoid detailed quality cleaning at this point; a quick health check is enough.",
    ],
    pros: [
      "Prevents projects that cannot succeed for lack of data.",
      "Identifies data collection work that can start in parallel.",
      "Flags legal and production-availability issues early.",
    ],
    cons: [
      "Rules of thumb about 'enough data' are rough; the real answer comes from learning curves later.",
      "Requires access permissions that may themselves take time.",
    ],
    math: {
      formulas: [{ label: 'Expected positive examples', tex: String.raw`n_{+} = N \times p` }],
      symbols: [['N', 'number of labelled rows available'], ['p', 'base rate of the positive class (e.g. 0.002 for fraud)'], [String.raw`n_{+}`, 'expected count of positive examples the model can learn from']],
      notes: "A dataset with a million rows but a 0.05% fraud rate has only about 500 fraud cases — often the real limit on what can be learned.",
    },
    example: "An insurer wants to predict fraudulent motor claims. It has 380,000 claims over 5 years but only 1,140 confirmed frauds (0.3%), concentrated in two states, and investigation results take 4–6 months to arrive. Assessment: enough for a first model, but recent months lack labels (label delay), and coverage of other states is thin, so the model is scoped to those two states first.",
    code: String.raw`import pandas as pd
import numpy as np

rng = np.random.default_rng(42)
claims = pd.DataFrame({
    "claim_date": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1826, 50000), unit="D"),
    "state": rng.choice(["MH", "KA", "TN", "DL"], 50000, p=[0.45, 0.35, 0.15, 0.05]),
    "is_fraud": (rng.random(50000) < 0.003).astype(float),
})
# Investigation outcomes arrive late: last 5 months are unlabelled
claims.loc[claims["claim_date"] > "2024-08-01", "is_fraud"] = np.nan

labelled = claims.dropna(subset=["is_fraud"])
print("Rows:", len(claims), "| labelled:", len(labelled))
print("Positive examples:", int(labelled["is_fraud"].sum()))
print("Years covered:", claims["claim_date"].dt.year.min(), "-", claims["claim_date"].dt.year.max())
print(labelled.groupby("state")["is_fraud"].agg(rows="size", frauds="sum"))`,
    output: "Prints total vs labelled rows, the number of fraud examples (about 125), the years covered and a per-state table. The small positive count and the thin coverage of DL show the limits before any model is trained.",
    pitfalls: [
      "Looking only at total rows and ignoring how few positive cases there are.",
      "Training on data that will not be available in production (e.g. a one-off survey).",
      "Ignoring label delay, so the most recent months appear to have no positives.",
    ],
    related: ['available-data-understanding', 'ml-feasibility-assessment', 'class-distribution', 'labeling-strategy', 'dec-target-available'],
    next: ['target-variable-definition'],
    nextText: "With data confirmed, define the target variable precisely.",
  },

  'target-variable-definition': {
    summary: "Define precisely what the model predicts — the label — including how it is measured, its time window and edge cases.",
    simple: "The target variable (also called the label or dependent variable, written $y$) is the answer the model learns to predict. 'Churn' sounds simple, but you must decide: cancelled the contract? stopped using the service for 60 days? within which window after the prediction date? What about customers who moved abroad? A precise target definition turns a business idea into a column of 0s and 1s (or numbers) that can be computed consistently from data.",
    why: "The model can only be as good as its target. A loose definition produces noisy labels, so the model learns the noise. A definition that uses information from after the prediction moment, or that mixes outcomes the business treats differently, makes offline results look great and production results poor. Every later stage — splitting, metrics, monitoring — depends on this definition.",
    how: [
      "Start from the business decision: what outcome would change the action?",
      "Choose the type: binary (yes/no), multi-class, continuous number, count, time-to-event, or ranking.",
      "Fix the observation window: what happens between the prediction time and a horizon (e.g. next 30 days).",
      "Write exact rules for edge cases (partial refunds, accounts closed by the company, customers who die or move).",
      "Compute the label from raw data with code, and inspect examples of each class with a domain expert.",
      "Check the target's distribution and its stability over time.",
    ],
    whenToUse: [
      "Every supervised learning project.",
      "When several plausible definitions exist (e.g. default = 60 or 90 days past due).",
      "When reframing a problem after poor results — a better target often beats a better model.",
    ],
    whenToAvoid: [
      "Unsupervised problems (segmentation, anomaly detection) have no target; define the goal differently.",
      "Avoid proxy targets that are easy to compute but weakly related to the business outcome (e.g. 'clicked' when the goal is 'bought').",
    ],
    pros: [
      "Removes ambiguity and makes the label reproducible.",
      "Prevents leakage by tying the label to a time window after prediction.",
      "Aligns the model with the business decision.",
    ],
    cons: [
      "Requires domain decisions that can be contentious.",
      "Longer horizons give more meaningful labels but more label delay and less recent data.",
    ],
    math: {
      formulas: [{ label: 'Binary churn label', tex: String.raw`y_i = \mathbb{1}\left[\, t_i^{\text{cancel}} \in (t_0,\ t_0 + H] \,\right]` }],
      symbols: [['y_i', 'label of customer i (1 = churned, 0 = not)'], [String.raw`\mathbb{1}[\cdot]`, 'indicator: 1 if the condition is true, otherwise 0'], [String.raw`t_i^{\text{cancel}}`, 'date customer i cancelled (if ever)'], ['t_0', 'prediction (snapshot) date'], ['H', 'horizon, e.g. 30 days']],
      notes: "Features may only use data up to $t_0$; the label only looks at the window after $t_0$.",
    },
    example: "A broadband provider defines churn as 'customer submits a disconnection request, or has no paid bill for 60 days, within 30 days after the snapshot date; relocations to another serviceable address are not churn; disconnections by the company for non-payment are a separate class'. The first naive definition (status = inactive today) had mixed voluntary churners with defaulters, who need a completely different action.",
    code: String.raw`import pandas as pd

customers = pd.DataFrame({
    "customer_id": [1, 2, 3, 4, 5],
    "cancel_date": pd.to_datetime([None, "2024-06-12", "2024-07-20", "2024-06-03", None]),
    "cancel_reason": [None, "voluntary", "voluntary", "relocation", None],
})
snapshot = pd.Timestamp("2024-06-01")
horizon = pd.Timedelta(days=30)

in_window = customers["cancel_date"].gt(snapshot) & customers["cancel_date"].le(snapshot + horizon)
voluntary = customers["cancel_reason"].eq("voluntary")
customers["churn_30d"] = (in_window & voluntary).astype(int)
print(customers)
print("Churn rate:", customers["churn_30d"].mean())`,
    output: "Shows each customer with the computed `churn_30d` label: only customer 2 is 1 — customer 3 cancelled after the 30-day window and customer 4 relocated, which the definition excludes. The churn rate is 0.2.",
    pitfalls: [
      "Defining the label using a status field as of today rather than within a window after the snapshot.",
      "Mixing outcomes that require different actions into one class.",
      "Never showing labelled examples to a domain expert to sanity-check them.",
    ],
    related: ['independent-dependent-variables', 'input-output-identification', 'dec-target-available', 'labeling-strategy', 'target-distribution', 'data-leakage'],
    next: ['independent-dependent-variables', 'dec-target-available'],
    nextText: "With the target fixed, distinguish it clearly from the input variables, then confirm that a reliable target really exists.",
  },

  'independent-dependent-variables': {
    summary: "The dependent variable is what you predict (target y); independent variables are the inputs (features X) used to predict it.",
    simple: "In a dataset, the dependent variable is the outcome — its value 'depends on' other things — such as house price or whether a customer churns. Independent variables (also called features, predictors or explanatory variables) are the inputs, like area, location and age of the house. In code these are usually `X` (a table of features) and `y` (a column of targets). The word 'independent' is historical: features are frequently correlated with each other, which is fine for prediction but matters for interpretation.",
    why: "Separating inputs from the output is the first concrete step in setting up any supervised model. Getting it wrong — for example, leaving a column derived from the target inside X — creates leakage, and the model looks perfect in testing but fails in production. Clear naming also makes the modelling code and documentation readable.",
    how: [
      "Identify the target column defined in the previous step; this becomes `y`.",
      "Remove identifiers (IDs, names) that carry no general predictive meaning from the features.",
      "Remove columns computed from the target or recorded after the prediction time.",
      "The remaining candidate columns form `X`; note each one's type (numeric, categorical, date, text).",
      "Split `X` and `y` together so rows stay aligned.",
    ],
    whenToUse: [
      "Setting up any supervised learning problem (regression or classification).",
      "Explaining a model to non-technical colleagues ('these inputs drive that output').",
      "Statistical analysis such as regression, where the terminology originates.",
    ],
    whenToAvoid: [
      "Unsupervised learning has no dependent variable — all columns are inputs.",
      "Do not interpret 'independent' as meaning features are uncorrelated; check multicollinearity if you need to interpret coefficients.",
    ],
    pros: [
      "Gives a clear, standard structure (`X`, `y`) used by every scikit-learn estimator.",
      "Forces a check of which columns are legitimate inputs.",
      "Shared vocabulary between statistics and ML.",
    ],
    cons: [
      "The term 'independent' is misleading — features usually depend on each other.",
      "Does not by itself tell you whether a feature is available at prediction time.",
    ],
    math: {
      formulas: [{ label: 'Supervised learning setup', tex: String.raw`y = f(x_1, x_2, \dots, x_p) + \varepsilon` }],
      symbols: [['y', 'dependent variable (target)'], [String.raw`x_1 \dots x_p`, 'independent variables (features)'], ['f', 'unknown relationship the model tries to learn'], [String.raw`\varepsilon`, 'noise: the part of y not explained by the features']],
      notes: "Even a perfect model cannot predict the noise term, which sets a ceiling on achievable accuracy.",
    },
    example: "A used-car marketplace predicts resale price (dependent variable, in ₹) from make, model, year, kilometres driven, fuel type and city (independent variables). The column `final_negotiated_price` was in the export too — it is recorded after the sale and almost equals the target, so it must be excluded from X.",
    code: String.raw`import pandas as pd

cars = pd.DataFrame({
    "listing_id": [101, 102, 103, 104],
    "year": [2017, 2020, 2015, 2019],
    "km_driven": [62000, 18000, 95000, 40000],
    "fuel": ["petrol", "diesel", "petrol", "cng"],
    "final_negotiated_price": [410000, 780000, 255000, 520000],
    "price": [425000, 800000, 260000, 535000],
})

target = "price"
drop_cols = ["listing_id",                 # identifier, not a feature
             "final_negotiated_price"]     # known only after the sale -> leakage
X = cars.drop(columns=[target] + drop_cols)
y = cars[target]
print("Features (X):", list(X.columns))
print("Target (y):", y.name, "| shape X:", X.shape, "| shape y:", y.shape)`,
    output: "Prints the feature list ['year', 'km_driven', 'fuel'], the target name 'price' and the shapes (4, 3) and (4,). The identifier and the post-sale column have been removed from X.",
    pitfalls: [
      "Leaving a target-derived or post-outcome column in X (leakage).",
      "Keeping row IDs as features, letting the model memorise rows.",
      "Assuming 'independent' variables are uncorrelated when interpreting coefficients.",
    ],
    related: ['target-variable-definition', 'input-output-identification', 'data-leakage', 'multicollinearity', 'dec-feature-types'],
    next: ['input-output-identification'],
    nextText: "Next, check each input against the prediction moment and define the exact output format.",
  },

  'input-output-identification': {
    summary: "Decide exactly which inputs are available at prediction time and what the model must output for the downstream system.",
    simple: "Input/output identification is the practical contract of the model: 'given these fields, available at this moment, return this result in this format'. Inputs must be things you will really have when the prediction is made — not things you only learn later. The output might be a probability, a class label, a number with a unit, a ranked list or several values; it must match what the consuming application or person needs.",
    why: "A feature that is in the historical table but not available in production — or available only hours later — makes offline performance meaningless. Likewise, if the business process needs a ranked top-100 list and you deliver a 0/1 label, the model cannot be used as intended. This step catches both problems before modelling.",
    how: [
      "List every candidate input and, for each, write when it becomes known relative to the prediction time.",
      "Drop or delay inputs that arrive after the prediction moment, or replace them with earlier proxies.",
      "Confirm each input is reachable from the production system that will call the model.",
      "Specify the output: type (probability, class, value, rank), unit, range and any thresholds.",
      "Agree how the output is delivered (API response, table, file) and how often.",
      "Document the contract as a schema that later drives input validation in deployment.",
    ],
    whenToUse: [
      "Before feature engineering, to avoid building features you cannot serve.",
      "When designing APIs or batch jobs that consume predictions.",
      "When moving a model from a notebook to production.",
    ],
    whenToAvoid: [
      "In exploratory analysis aimed at understanding drivers (not prediction), post-event variables may be acceptable — but label the analysis accordingly.",
      "Avoid locking the schema too early in rapid prototyping; keep it as a living document until design freeze.",
    ],
    pros: [
      "Prevents leakage from inputs that are not yet available.",
      "Makes the model deployable from day one.",
      "Provides a schema for validation and monitoring.",
    ],
    cons: [
      "Excluding late-arriving inputs can reduce offline accuracy (but gives honest estimates).",
      "Requires coordination with engineering teams.",
    ],
    example: "A food-delivery app predicts delivery time when the customer taps 'Place order'. Valid inputs: restaurant ID, distance, current restaurant queue, time of day, rain flag from the weather feed. Invalid: rider assignment time and actual pickup time, which occur after the order. Output: estimated minutes as an integer plus an 80% interval, returned by an API within 150 ms.",
    code: String.raw`import pandas as pd

# Each candidate input with the minutes after order placement when it becomes known
inputs = pd.DataFrame({
    "feature": ["distance_km", "restaurant_queue", "hour_of_day", "rain_flag",
                "rider_assigned_at", "pickup_time"],
    "known_after_min": [0, 0, 0, 0, 3, 18],
})
prediction_time = 0  # we predict at the moment the order is placed
inputs["usable"] = inputs["known_after_min"] <= prediction_time
print(inputs.to_string(index=False))

output_contract = {"name": "eta_minutes", "type": "int", "range": (5, 120),
                   "also_return": "80% interval", "latency_ms": 150}
print("\nUsable inputs:", inputs.loc[inputs["usable"], "feature"].tolist())
print("Output contract:", output_contract)`,
    output: "Prints each feature with when it becomes known and a usable flag; `rider_assigned_at` and `pickup_time` are marked False. Then lists the four usable inputs and the agreed output contract.",
    pitfalls: [
      "Using fields that are filled in after the event (leakage).",
      "Forgetting that some inputs arrive with delay in production (e.g. nightly batch).",
      "Delivering an output format that the business process cannot use.",
    ],
    related: ['independent-dependent-variables', 'target-variable-definition', 'batch-vs-realtime-prediction', 'data-leakage', 'input-validation'],
    next: ['success-metrics'],
    nextText: "With inputs and outputs defined, decide how success will be measured.",
  },
};
