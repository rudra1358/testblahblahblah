// Stage 12 — MLOps: safe releases, governance, retraining, feedback loop
export default {
  's12-release': {
    summary: 'Release new model versions without risking every user at once: shadow, canary, blue-green, A/B tests and fast rollback.',
    simple: 'A model that looked great offline can still fail in production. Safe-release patterns let you test a new model on real traffic gradually — silently in the background (shadow), on a small slice of users (canary), on a randomised split with statistics (A/B test), or with an instant switch between two full environments (blue-green) — and always keep a quick way back (rollback).',
  },

  'ab-testing': {
    summary: 'Randomly split live traffic between the current model (A) and a new model (B), then use a statistical test to decide whether B truly improves the business metric.',
    simple: 'An A/B test is a controlled experiment in production. Users are randomly assigned to the old model (control, A) or the new one (treatment, B). After enough users, you compare a business metric — click-through rate, conversion, repayment — and use a statistical test (for rates, the two-proportion z-test) to check whether the difference is real or just luck. You decide the sample size before starting, so you do not stop the test the moment the numbers look good.',
    why: 'Offline metrics (AUC, RMSE) are not the business goal. A model with better AUC can still earn less money because of how users react. A/B testing measures the causal effect of the new model on the KPI that matters, with a controlled risk of being fooled by randomness.',
    how: [
      'Write the hypothesis and primary metric first (e.g. "B increases 7-day conversion"); pick guardrail metrics that must not get worse (latency, complaints).',
      'Choose significance level α (commonly 0.05), power (commonly 0.8) and the minimum detectable effect worth acting on; compute the sample size per group.',
      'Randomise at the right unit (user, not request) with a stable hash so each user always sees the same model.',
      'Run until the planned sample size is reached (cover full weekly cycles); do not peek and stop early.',
      'Analyse with a two-proportion z-test (rates) or t-test (averages); report the effect size with a confidence interval, not just the p-value.',
      'Check guardrails and key segments, then promote B, keep A, or iterate.',
    ],
    whenToUse: [
      'The decision is about business impact (revenue, conversion, retention), not just offline accuracy',
      'Enough traffic to reach the required sample size in reasonable time',
      'Recommendation, ranking, pricing and marketing models where user reaction matters',
    ],
    whenToAvoid: [
      'Very low traffic — the test would take months; use shadow/canary and offline evaluation instead',
      'Outcomes take a very long time (e.g. 12-month loan default) — use proxies or champion/challenger on historical data',
      'Ethically or legally sensitive decisions where randomly giving some users a worse model is unacceptable',
    ],
    pros: [
      'Measures true causal impact on business metrics',
      'Statistically controlled false-positive rate',
      'Catches surprises that offline evaluation misses',
    ],
    cons: [
      'Needs lots of traffic and time',
      'Some users get the worse model during the test',
      'Easy to misuse (peeking, too many metrics, wrong randomisation unit)',
    ],
    math: {
      formulas: [
        { label: 'Two-proportion z-test', tex: String.raw`z = \frac{\hat p_B - \hat p_A}{\sqrt{\bar p(1-\bar p)\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}` },
        { label: 'Sample size per group (approx.)', tex: String.raw`n \approx \frac{(z_{1-\alpha/2} + z_{1-\beta})^2\,[p_A(1-p_A) + p_B(1-p_B)]}{(p_B - p_A)^2}` },
      ],
      symbols: [
        [String.raw`\hat p_A, \hat p_B`, 'observed conversion rates in A and B'],
        [String.raw`\bar p`, 'pooled conversion rate of both groups'],
        [String.raw`\alpha`, 'significance level (false-positive rate), e.g. 0.05'],
        [String.raw`1-\beta`, 'power — chance of detecting a real effect, e.g. 0.8'],
      ],
      notes: 'Sample size grows with the inverse square of the effect: detecting a lift half as big needs about four times the users.',
    },
    example: 'A Bengaluru grocery app tests a new "frequently bought together" recommender. Baseline add-to-cart rate is 10%; the team only cares about a lift to at least 11%. The power calculation says about 15,000 users per group. After two full weeks, B shows 11.3% vs 10.1% with p < 0.01, while app latency (a guardrail) is unchanged, so B is promoted.',
    code: String.raw`import numpy as np
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize, confint_proportions_2indep
from statsmodels.stats.power import NormalIndPower

# 1) Plan: how many users per group to detect 10% -> 11%?
effect = proportion_effectsize(0.11, 0.10)
n_per_group = NormalIndPower().solve_power(effect_size=effect, alpha=0.05, power=0.8, alternative="two-sided")
print(f"Users needed per group: {int(np.ceil(n_per_group)):,}")

# 2) Simulate the experiment
rng = np.random.default_rng(42)
n = 15000
conv_A = rng.binomial(n, 0.101)       # control model
conv_B = rng.binomial(n, 0.115)       # new model
print(f"Conversion A = {conv_A / n:.2%}, B = {conv_B / n:.2%}")

# 3) Analyse with a two-proportion z-test
z, p = proportions_ztest([conv_B, conv_A], [n, n])
low, high = confint_proportions_2indep(conv_B, n, conv_A, n)
print(f"z = {z:.2f}, p-value = {p:.4f}")
print(f"Lift (B - A) 95% CI: [{low:.2%}, {high:.2%}]")
print("Decision:", "promote B" if p < 0.05 and low > 0 else "keep A / collect more data")`,
    output: 'Prints a required sample size of roughly 15,000 users per group, simulated conversion rates of about 10.2% (A) and 11.0% (B), z ≈ 2.4 with p ≈ 0.016, a 95% confidence interval for the lift that lies above zero, and "Decision: promote B".',
    pitfalls: [
      'Peeking at results daily and stopping as soon as p < 0.05 — inflates false positives dramatically.',
      'Randomising per request instead of per user, so the same user sees both models.',
      'Testing many metrics and segments and reporting only the "significant" one.',
      'Ending the test mid-week, missing weekday/weekend differences.',
    ],
    related: ['statistical-significance', 'hypothesis-testing', 'p-values', 'confidence-intervals', 'canary-deployment', 'shadow-deployment', 'business-kpis'],
    next: ['canary-deployment', 'rollback-strategies', 'dec-feedback-loop'],
    nextText: 'Roll out the winner gradually (canary) with a rollback plan, and keep monitoring it via the feedback loop.',
  },

  'shadow-deployment': {
    summary: 'Run the new model alongside the current one on the same live requests, log its predictions, but never show them to users — a zero-risk production test.',
    simple: 'In shadow mode (also called dark launch), every request goes to the live model, which answers the user as usual, and a copy goes to the new model, whose answer is only logged. Later you compare the two: how often do they agree, how different are the scores, is the new one fast enough, does it crash on real-world inputs? Users are never affected, so it is the safest first step for a new model.',
    why: 'Offline test sets never capture all the messiness of production — odd inputs, missing fields, traffic spikes. Shadowing reveals integration bugs, latency problems and unexpected behaviour on real traffic before any user is exposed.',
    how: [
      'Deploy the challenger next to the champion with the same input pipeline.',
      'Duplicate each request (asynchronously, so it adds no user latency) to the challenger.',
      'Log both predictions with the same request ID and model versions.',
      'Compare: agreement rate, score differences, distribution of outputs, latency and error rates.',
      'When labels arrive, compute both models\' real performance on identical traffic.',
      'If the challenger is healthy and better, move on to a canary or A/B test.',
    ],
    whenToUse: [
      'First production exposure of any significantly changed model',
      'High-risk domains (lending, fraud, medical triage) where a bad prediction is costly',
      'Validating a rewritten pipeline or a new serving stack',
    ],
    whenToAvoid: [
      'When you need to measure user reaction (clicks, conversions) — shadow predictions are never shown, so use an A/B test',
      'When duplicating traffic would double expensive compute and the budget does not allow it',
    ],
    pros: [
      'Zero user risk',
      'Tests on real production inputs and load',
      'Champion vs challenger compared on identical requests',
    ],
    cons: [
      'Cannot measure effects of the new model\'s decisions on user behaviour',
      'Extra infrastructure and compute cost',
      'Labels may reflect the champion\'s decisions (e.g. only approved loans get outcomes)',
    ],
    example: 'A Mumbai bank builds a new credit-limit model. For three weeks it runs in shadow mode on every card application; the old model still decides. The team finds the new model times out on 0.5% of requests with missing bureau data and fixes that before a 5% canary rollout.',
    code: String.raw`import numpy as np
import time
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=4000, n_features=10, random_state=42)
champion = LogisticRegression(max_iter=1000).fit(X[:2000], y[:2000])
challenger = GradientBoostingClassifier(random_state=42).fit(X[:2000], y[:2000])

live_X, live_y = X[2000:], y[2000:]
shadow_log = []
for i, x in enumerate(live_X):
    served = champion.predict([x])[0]                 # user sees only this
    t0 = time.perf_counter()
    shadow = challenger.predict([x])[0]               # logged, never served
    shadow_log.append((i, served, shadow, (time.perf_counter() - t0) * 1000))

log = np.array(shadow_log)
print(f"Agreement rate: {(log[:, 1] == log[:, 2]).mean():.1%}")
print(f"Challenger p95 latency: {np.percentile(log[:, 3], 95):.2f} ms")
# once labels are available:
print(f"Champion accuracy:   {(log[:, 1] == live_y).mean():.3f}")
print(f"Challenger accuracy: {(log[:, 2] == live_y).mean():.3f}")`,
    output: 'Reports how often the two models agree (about 98% here), the challenger\'s 95th-percentile latency in milliseconds, and — once labels are joined — the accuracy of both models on the same live requests.',
    pitfalls: [
      'Calling the shadow model synchronously and slowing down user responses.',
      'Shadow model reading from a different feature pipeline than the champion, making comparison meaningless.',
      'Shadow model accidentally triggering side effects (sending emails, writing decisions).',
    ],
    related: ['canary-deployment', 'ab-testing', 'blue-green-deployment', 'model-serving', 'retraining', 'ml-logging'],
    next: ['canary-deployment', 'ab-testing'],
    nextText: 'After a clean shadow period, expose the model to a small share of real users with a canary or A/B test.',
  },

  'canary-deployment': {
    summary: 'Roll a new model out to a small share of traffic first (e.g. 1% → 5% → 25% → 100%), watching health metrics at each step and rolling back automatically if they worsen.',
    simple: 'The name comes from coal miners who carried canaries to detect gas early. In a canary release, a small slice of users gets the new model while everyone else stays on the old one. If errors, latency or key metrics look bad on that slice, you roll back having affected only a few users; if all is well, you increase the share step by step until it reaches 100%. Unlike an A/B test, the goal is safety, not a precise statistical comparison.',
    why: 'Even after shadow testing, a model can behave unexpectedly once its decisions affect users and downstream systems. Canary releases limit the "blast radius" of a bad model and turn a risky big-bang launch into a series of small, reversible steps.',
    how: [
      'Deploy the new version alongside the old one behind a router or load balancer.',
      'Route a small percentage of traffic (e.g. 5%) using a stable hash of the user ID.',
      'Define success criteria in advance: error rate, latency, prediction drift, business guardrails.',
      'Watch metrics for a fixed bake time at each step (hours to days).',
      'Promote to the next percentage if healthy; roll back instantly if any criterion fails.',
      'Finish at 100%, then retire the old version (keeping it available for rollback for a while).',
    ],
    whenToUse: [
      'Most production model updates after offline evaluation and shadow testing',
      'Large user bases where a full-scale failure would be costly',
      'Infrastructure that supports traffic splitting (Kubernetes, service mesh, API gateway, cloud endpoints)',
    ],
    whenToAvoid: [
      'Very low traffic — a 5% slice may see too few requests to judge anything',
      'Changes that cannot run side by side (e.g. incompatible database schema migrations)',
    ],
    pros: [
      'Limits the impact of a bad release',
      'Real-world validation with real decisions',
      'Can be automated with rollback rules',
    ],
    cons: [
      'Needs traffic-splitting infrastructure',
      'Small slices give noisy metrics',
      'Two versions to operate during the rollout',
    ],
    example: 'A Delhi ride-hailing company releases a new surge-pricing model to 2% of riders in one city. After 24 hours, cancellation rate and complaint rate are unchanged, so it goes to 10% and then 50% across cities. At 50%, latency doubles at peak hour; the automated rule rolls traffic back to 0% and the team optimises the model before trying again.',
    code: String.raw`import hashlib
import numpy as np

def route(user_id: str, canary_pct: float) -> str:
    """Stable assignment: the same user always lands in the same bucket."""
    bucket = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
    return "canary" if bucket < canary_pct else "stable"

rng = np.random.default_rng(42)
users = [f"user-{i}" for i in range(20000)]
ERROR_BUDGET = 0.02            # max acceptable error rate
STEPS = [1, 5, 25, 50, 100]

for pct in STEPS:
    groups = np.array([route(u, pct) for u in users])
    n_canary = (groups == "canary").sum()
    # simulate: the new model is healthy until 50% load, then overloads
    canary_err = rng.binomial(n_canary, 0.01 if pct < 50 else 0.05) / max(n_canary, 1)
    print(f"{pct:3d}% traffic -> {n_canary:5d} users, canary error rate {canary_err:.2%}")
    if canary_err > ERROR_BUDGET:
        print("   Error budget exceeded -> ROLLBACK to stable, investigate")
        break
else:
    print("Canary promoted to 100%")`,
    output: 'Shows the canary receiving about 1%, 5% and 25% of 20,000 users with ~1% error rate, then at 50% the error rate jumps to ~5%, triggering "Error budget exceeded -> ROLLBACK to stable, investigate".',
    pitfalls: [
      'Random per-request routing — users flip between models and see inconsistent behaviour.',
      'Promoting after minutes instead of a full bake period that covers peak hours.',
      'No pre-agreed rollback criteria, so the decision becomes a debate during an incident.',
    ],
    related: ['shadow-deployment', 'ab-testing', 'blue-green-deployment', 'rollback-strategies', 'alerts', 'cicd'],
    next: ['rollback-strategies', 'model-monitoring'],
    nextText: 'Make sure rollback is one command away, then keep the fully rolled-out model under monitoring.',
  },

  'blue-green-deployment': {
    summary: 'Keep two identical production environments — blue (live) and green (new) — and switch all traffic to green at once, with instant switch-back if needed.',
    simple: 'In blue-green deployment you have two copies of your serving setup. Blue serves all users today. You deploy the new model to green, test it thoroughly with production-like checks, and then flip the router so all traffic goes to green. Blue stays running untouched, so if anything goes wrong you flip back in seconds. It is all-or-nothing switching, unlike a canary\'s gradual percentages.',
    why: 'Deployments that update servers in place cause downtime and make rollback slow (you must redeploy the old version). Blue-green gives zero-downtime releases and near-instant rollback because the old environment is still warm and ready.',
    how: [
      'Run blue (current model) serving 100% of traffic.',
      'Deploy the new model and code to green — an identical environment (same Docker image base, config, resources).',
      'Run smoke tests and health checks on green (sample requests, latency, expected output ranges).',
      'Switch the router / load balancer / DNS to green.',
      'Monitor closely; if problems appear, switch back to blue immediately.',
      'Once confident, blue becomes the standby for the next release.',
    ],
    whenToUse: [
      'You need zero-downtime releases and instant rollback',
      'Model and serving code change together (new dependencies, new API version)',
      'Infrastructure can afford two full environments for a while',
    ],
    whenToAvoid: [
      'Budget cannot support duplicate infrastructure, even temporarily',
      'You want gradual exposure to measure risk — use canary instead',
      'Shared stateful components (databases) cannot easily be duplicated or kept compatible',
    ],
    pros: [
      'Zero-downtime switch',
      'Rollback in seconds by flipping back',
      'New environment fully tested before receiving traffic',
    ],
    cons: [
      'Double infrastructure cost during releases',
      'All users switch at once — no gradual risk control',
      'Database/schema changes must stay compatible with both versions',
    ],
    example: 'A Pune logistics company serves its delivery-ETA model from a Docker container behind an Nginx load balancer. For a release with a new feature pipeline, they start a "green" container group, replay 1,000 recent requests as smoke tests, switch Nginx to green at 2 AM, and keep blue running for 48 hours as a fallback.',
    code: String.raw`class Router:
    """Toy load balancer illustrating a blue-green switch."""
    def __init__(self, environments, live):
        self.environments = environments
        self.live = live

    def predict(self, x):
        return self.environments[self.live](x)

    def switch(self, target):
        print(f"Switching traffic: {self.live} -> {target}")
        self.live = target

def blue_model(x):  return round(30 + 0.5 * x, 1)      # current ETA model (minutes)
def green_model(x): return round(28 + 0.45 * x, 1)     # new ETA model

def smoke_test(model):
    outputs = [model(d) for d in [0, 5, 20, 50]]
    return all(0 < o < 120 for o in outputs)

router = Router({"blue": blue_model, "green": green_model}, live="blue")
print("Blue ETA for 10 km:", router.predict(10))

if smoke_test(green_model):
    router.switch("green")
print("Live ETA for 10 km:", router.predict(10))

# Incident detected -> instant rollback, blue is still warm
router.switch("blue")
print("After rollback, ETA for 10 km:", router.predict(10))`,
    output: 'Prints the blue ETA for 10 km (35.0), the switch to green after the smoke test passes, the green ETA (32.5), then a switch back to blue showing 35.0 again — demonstrating an instant rollback.',
    pitfalls: [
      'Green not truly identical to blue (different config or library versions), so tests on green prove little.',
      'Shutting down blue immediately after the switch, removing the fast rollback path.',
      'Forgetting that in-flight requests and caches need draining during the switch.',
    ],
    related: ['canary-deployment', 'rollback-strategies', 'docker', 'cicd', 'production-infrastructure', 'shadow-deployment'],
    next: ['rollback-strategies', 'model-monitoring'],
    nextText: 'Formalise how and when you roll back, then monitor the newly live model.',
  },

  'rollback-strategies': {
    summary: 'Plans and mechanisms to quickly return to a known-good model version (or a safe fallback) when a release or a drifted model causes harm.',
    simple: 'A rollback means "undo the release": put the previous model back in charge. The key is making it fast, boring and pre-agreed — ideally one command or one alias change in the model registry, with clear rules about when to do it. Sometimes the previous model is also broken (for example, the data pipeline changed), so you also keep a simple fallback such as a rules-based policy or a conservative default.',
    why: 'Investigating a production problem can take days, but the damage (wrong loan decisions, bad prices) happens every minute. Rolling back first and debugging later limits harm. Without a rehearsed rollback path, teams panic-patch in production and often make things worse.',
    how: [
      'Keep previous model versions and their exact environments (registry + Docker images) available.',
      'Serve models by alias (e.g. "champion") so rollback is just pointing the alias to the previous version.',
      'Define rollback triggers in advance: error rate, latency, prediction-drift spikes, guardrail KPI drops.',
      'Automate where safe (canary rollback rules); keep a manual one-command path for everything else.',
      'Have a fallback for when no model is trustworthy: rules, a simpler model, or a safe default decision (e.g. route to manual review).',
      'Rehearse rollbacks periodically and record each one (who, when, why) for the audit trail and post-mortem.',
    ],
    whenToUse: [
      'Every production release — plan the rollback before deploying',
      'Incidents where the cause is unknown but impact is ongoing',
      'Canary or A/B tests that fail their guardrails',
    ],
    whenToAvoid: [
      'Do not roll back to an old model if the input schema has changed and it cannot read the new data — use the fallback instead',
      'Do not roll back silently; stakeholders and the audit log must know which model is live',
    ],
    pros: [
      'Limits damage within minutes',
      'Decouples "stop the harm" from "find the root cause"',
      'Builds confidence to release more often',
    ],
    cons: [
      'Requires keeping old artefacts and environments',
      'Old model may itself be stale or incompatible',
      'Automated rollback rules can trigger on false alarms',
    ],
    example: 'A Jaipur jewellery e-commerce site deploys a new dynamic-discount model before Akshaya Tritiya. Within an hour, average discount jumps from 8% to 22% because a feature broke. The on-call engineer moves the registry alias back to the previous version (one command), discounts return to normal, and the team investigates the feature bug the next morning.',
    code: String.raw`from datetime import datetime

class ModelRegistry:
    """Minimal registry with alias-based serving and an audit trail."""
    def __init__(self):
        self.versions, self.aliases, self.audit = {}, {}, []

    def register(self, version, metrics):
        self.versions[version] = metrics

    def set_alias(self, alias, version, who, reason):
        previous = self.aliases.get(alias)
        self.aliases[alias] = version
        self.audit.append((datetime(2024, 5, 10, 11, len(self.audit)).isoformat(), who, alias, previous, version, reason))

    def rollback(self, alias, who, reason):
        history = [a for a in self.audit if a[2] == alias]
        previous = history[-1][3]
        if previous is None:
            raise RuntimeError("No previous version -> use rule-based fallback")
        self.set_alias(alias, previous, who, "ROLLBACK: " + reason)

reg = ModelRegistry()
reg.register(11, {"val_auc": 0.81})
reg.register(12, {"val_auc": 0.83})
reg.set_alias("champion", 11, "ci-pipeline", "initial release")
reg.set_alias("champion", 12, "ml-lead", "challenger won A/B test")
print("Serving version:", reg.aliases["champion"])

reg.rollback("champion", "on-call", "avg discount jumped from 8% to 22%")
print("Serving version after rollback:", reg.aliases["champion"])
for row in reg.audit:
    print(row)`,
    output: 'Shows version 12 being served, then version 11 after the rollback, followed by three audit-trail rows recording timestamp, who, alias, previous and new version, and the reason for each change.',
    pitfalls: [
      'Deleting old model files or images during cleanup, so there is nothing to roll back to.',
      'Rolling back the model but not the feature pipeline it depends on (or vice versa).',
      'No fallback when every model version is affected by the same upstream data problem.',
    ],
    related: ['model-registry', 'canary-deployment', 'blue-green-deployment', 'alerts', 'model-versioning', 'model-governance'],
    next: ['dec-feedback-loop', 'model-governance'],
    nextText: 'After stopping the harm, use the feedback-loop decision to find the root cause; record the incident as part of governance.',
  },

  's12-governance': {
    summary: 'Rules, documentation and processes that keep models accountable, fair, compliant and up to date — including when and how to retrain.',
    simple: 'Governance answers "who is responsible for this model, what is it allowed to do, and how do we prove it behaves well?". This group covers model governance (model cards, approvals, audit trails, fairness and privacy) and retraining strategies (scheduled vs triggered, champion vs challenger).',
  },

  'model-governance': {
    summary: 'The documentation, approvals, audit trails, fairness checks and privacy controls that make an ML model accountable and compliant across its lifecycle.',
    simple: 'Model governance is the paperwork and process that makes ML trustworthy — like a vehicle\'s registration, fitness certificate and service history. Each model gets a model card (what it does, data used, metrics, limitations, intended and forbidden uses), an owner, sign-offs before release, a log of every change, regular fairness checks across groups such as gender or region, and privacy controls on personal data. Laws matter here at a high level: the EU\'s GDPR and India\'s Digital Personal Data Protection (DPDP) Act 2023 both require lawful purpose, consent or legitimate grounds, data minimisation and honouring people\'s rights over their personal data.',
    why: 'Models make decisions about people — loans, insurance, jobs, medical priority. When something goes wrong, organisations must explain who approved the model, what data it used, whether it treated groups fairly and whether personal data was handled lawfully. Governance prevents harm, builds trust and avoids regulatory penalties.',
    how: [
      'Assign a model owner and keep an inventory of all production models and their risk level.',
      'Write a model card: purpose, intended users, training data and dates, metrics overall and per segment, limitations, out-of-scope uses.',
      'Check fairness before release and periodically: compare approval rates, error rates (false positives/negatives) across protected or sensitive groups.',
      'Apply privacy controls: collect only needed data, document the lawful purpose/consent, pseudonymise in logs, honour deletion requests (GDPR, DPDP Act 2023).',
      'Require approvals (technical review, business owner, risk/compliance for high-impact models) recorded in the registry.',
      'Keep an audit trail: every training run, data version, promotion, rollback and incident, with who and why.',
      'Schedule periodic reviews: is the model still needed, fair, accurate and compliant?',
    ],
    whenToUse: [
      'Models affecting people\'s access to money, jobs, health, housing or legal outcomes',
      'Any model processing personal data',
      'Organisations with many models and teams',
    ],
    whenToAvoid: [
      'Do not apply heavy bank-grade review to a low-risk internal model (e.g. warehouse box-size prediction) — scale the process to the risk',
      'Do not treat governance as a one-time document; an outdated model card is misleading',
    ],
    pros: [
      'Accountability and traceability for every decision',
      'Detects unfair outcomes before they harm people',
      'Reduces legal and reputational risk',
      'Makes hand-over and audits far easier',
    ],
    cons: [
      'Slows releases if the process is heavier than the risk requires',
      'Requires cross-team effort (legal, compliance, business)',
      'Fairness metrics can conflict; choosing one is a value judgement',
    ],
    math: {
      formulas: [
        { label: 'Disparate impact ratio', tex: String.raw`\mathrm{DI} = \frac{P(\hat y = 1 \mid G = \text{unprivileged})}{P(\hat y = 1 \mid G = \text{privileged})}` },
      ],
      symbols: [['G', 'sensitive group attribute (e.g. gender, region)'], [String.raw`\hat y = 1`, 'favourable model decision (e.g. approved)']],
      notes: 'A common convention (the US "four-fifths rule") flags DI below 0.8 for review. It is a screening heuristic, not proof of fairness or unfairness.',
    },
    example: 'A Chennai health-insurance company prepares a claims-triage model for release. The model card states it must not be used to deny claims automatically, only to prioritise review. A fairness check shows a lower fast-track rate for claims from rural pin codes (DI = 0.72), traced to missing hospital-network features; that is fixed before the compliance team signs off. Policyholder identifiers are pseudonymised in logs to meet DPDP Act obligations.',
    code: String.raw`import json
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "region": rng.choice(["urban", "rural"], 2000, p=[0.7, 0.3]),
    "label": rng.integers(0, 2, 2000),
})
# simulated model decisions: approvals are less frequent for rural applicants
p_approve = np.where(df["region"] == "urban", 0.55, 0.40)
df["approved"] = (rng.random(2000) < p_approve).astype(int)

rates = df.groupby("region")["approved"].mean()
di = rates["rural"] / rates["urban"]
tpr = df[df["label"] == 1].groupby("region")["approved"].mean()

model_card = {
    "model": "loan-approval", "version": 7, "owner": "credit-risk-ml",
    "intended_use": "Pre-screen personal-loan applications; final decision by credit officer",
    "out_of_scope": ["Automated rejection without human review"],
    "training_data": "Applications Jan-Dec 2023, data version 2024-01-15",
    "fairness": {"approval_rate": rates.round(3).to_dict(), "disparate_impact": round(di, 3),
                 "true_positive_rate": tpr.round(3).to_dict()},
    "privacy": "PII pseudonymised; purpose and consent recorded (DPDP Act 2023 / GDPR)",
    "approvals": [],
}
status = "NEEDS REVIEW" if di < 0.8 else "OK"
print(json.dumps(model_card, indent=2))
print(f"Disparate impact = {di:.2f} -> {status}")`,
    output: 'Prints a JSON model card with owner, intended and out-of-scope use, data version, privacy note and fairness section (approval rates around 0.55 urban vs 0.40 rural, true-positive rates per region), followed by "Disparate impact = 0.7x -> NEEDS REVIEW".',
    pitfalls: [
      'Dropping the sensitive attribute and assuming the model is therefore fair — proxies like pin code can carry the same information.',
      'Writing a model card once at launch and never updating it after retraining.',
      'Keeping personal data in logs and data snapshots indefinitely, against data-minimisation principles.',
    ],
    related: ['fairness-evaluation', 'fairness-bias-analysis', 'model-registry', 'ml-logging', 'model-transparency', 'data-versioning'],
    next: ['retraining', 'dec-feedback-loop'],
    nextText: 'Governance also decides how models are retrained and re-approved — see retraining strategies.',
  },

  retraining: {
    summary: 'Refresh a model with newer data on a schedule or when triggered by drift/performance alerts, and promote the new challenger only if it beats the current champion.',
    simple: 'Retraining means fitting the model again on more recent data so it keeps up with the world. There are two main styles: scheduled (every week or month, regardless) and trigger-based (only when monitoring says drift or performance has crossed a threshold). Either way, the newly trained model is a challenger; it must beat the current production champion on a recent, fair evaluation set — and pass fairness and sanity checks — before it replaces it.',
    why: 'Most models decay as data and behaviour change. Retraining is the standard fix for gradual decay with unchanged features. Champion/challenger comparison prevents an automatic pipeline from replacing a good model with a worse one because of a bad data batch.',
    how: [
      'Choose the style: scheduled (simple, predictable) or trigger-based (efficient, responds to change); many teams combine a regular schedule with an emergency trigger.',
      'Choose the training window: all history, a sliding window of recent data, or all history with higher weights for recent rows.',
      'Re-run the same versioned pipeline (preprocessing + model) — do not hand-edit steps.',
      'Evaluate challenger and champion on the same most-recent hold-out period (time-based split).',
      'Promote only if the challenger wins by a meaningful margin and passes guardrails (fairness, calibration, latency).',
      'Release safely (shadow/canary), register the new version, update the model card, and keep the old one for rollback.',
    ],
    whenToUse: [
      'Gradual performance decay where the same features still make sense',
      'Domains with regular change (demand forecasting, recommendations, fraud)',
      'After a confirmed data-drift alert once the new data has been checked',
    ],
    whenToAvoid: [
      'The pipeline is broken (schema change, nulls) — fix preprocessing first or you retrain on garbage',
      'The business goal changed — retraining the same target will not help; revisit problem definition',
      'Concept drift that needs new features — plain retraining may only partly recover performance',
    ],
    pros: [
      'Restores performance after gradual drift',
      'Can be fully automated with quality gates',
      'Champion/challenger keeps the best model live',
    ],
    cons: [
      'Compute cost and pipeline complexity',
      'Risk of learning from bad or biased recent data',
      'Labels may lag, so retraining data is always somewhat old',
    ],
    example: 'A Lucknow dairy cooperative forecasts daily milk demand per outlet. A monthly Prefect flow retrains on a rolling 18-month window. In addition, if 14-day MAPE exceeds 12% (e.g. during a heatwave) an early retrain is triggered. The challenger is compared with the champion on the last 4 weeks; it is promoted only if MAPE improves by at least 0.5 percentage points.',
    code: String.raw`import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(42)

def month_data(n, month):
    X = rng.normal(0, 1, size=(n, 3))
    w = np.array([1.5 - 0.15 * month, 0.5 + 0.15 * month, -1.0])   # relationship slowly shifts
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ w)))).astype(int)
    return X, y

months = [month_data(1500, m) for m in range(12)]
champion = LogisticRegression().fit(*months[0])     # trained in month 0, never updated

MARGIN = 0.005
for m in range(1, 12):
    X_eval, y_eval = months[m]                      # this month's labelled data = evaluation set
    champ_auc = roc_auc_score(y_eval, champion.predict_proba(X_eval)[:, 1])
    if m % 3 == 0:                                  # scheduled quarterly retrain
        X_tr = np.vstack([months[k][0] for k in range(m - 3, m)])
        y_tr = np.concatenate([months[k][1] for k in range(m - 3, m)])
        challenger = LogisticRegression().fit(X_tr, y_tr)
        chall_auc = roc_auc_score(y_eval, challenger.predict_proba(X_eval)[:, 1])
        decision = "PROMOTE" if chall_auc > champ_auc + MARGIN else "keep champion"
        print(f"month {m:2d}: champion AUC {champ_auc:.3f} | challenger AUC {chall_auc:.3f} -> {decision}")
        if decision == "PROMOTE":
            champion = challenger
    else:
        print(f"month {m:2d}: champion AUC {champ_auc:.3f}")`,
    output: 'Shows the champion\'s AUC slowly declining month by month as the relationship shifts; at months 3, 6 and 9 a challenger trained on the last 3 months is compared on the current month and promoted when it beats the champion by more than 0.005 AUC, after which performance recovers.',
    pitfalls: [
      'Evaluating the challenger on data it was trained on, or on an older period than the champion is judged on.',
      'Auto-promoting without guardrails, so one corrupted batch replaces a good model.',
      'Retraining to hide a pipeline bug or a changed business goal instead of fixing the root cause.',
    ],
    related: ['performance-degradation', 'data-drift', 'concept-drift', 'pipeline-orchestration', 'model-registry', 'time-based-split', 'online-learning'],
    next: ['shadow-deployment', 'canary-deployment', 'dec-feedback-loop'],
    nextText: 'Release the promoted challenger safely (shadow, then canary), and keep feeding monitoring results back through the feedback-loop decision.',
  },

  'dec-feedback-loop': {
    summary: 'When monitoring raises an alert, diagnose the root cause — data drift, broken pipeline, concept drift, gradual decay or a changed business goal — and return to the right stage.',
    simple: 'An alert tells you something is wrong, not what. This decision is a triage checklist: rule out the cheapest and most common cause first (a broken data pipeline), then check whether inputs changed (data drift), whether the input-output relationship changed (concept drift), whether it is just slow ageing (retrain), or whether the business itself now wants something different. Each answer sends you back to a different stage of the workflow — that loop is what makes ML a lifecycle rather than a one-off project.',
    why: 'Retraining is not a universal fix. Retraining on broken data bakes the bug into the model; retraining the same features after concept drift may barely help; and no model fixes a question the business no longer asks. A correct diagnosis saves weeks of wasted work and prevents making the problem worse.',
    how: [
      'Stabilise first: if the impact is severe, roll back or switch to a fallback, then diagnose.',
      'Pipeline broken? Check schema, data types, null rates, out-of-range values and unseen categories, and look for sudden step-changes on a specific date (often a deployment of an upstream system). If yes → stage 3: fix preprocessing and add input validation.',
      'Business goal or KPI changed? Ask stakeholders: has the target definition, cost of errors, policy or success metric changed (e.g. from "maximise approvals" to "minimise defaults")? If yes → stage 1: re-define the problem and metric.',
      'Data drift? Inputs are valid but distributions shifted (PSI > 0.25 or large KS statistic on important features, chi-square on categoricals, new customer segments). If yes → stage 2: re-inspect the new data and re-run EDA, then retrain.',
      'Concept drift? Inputs look similar (low PSI) but performance on matured labels dropped, especially in specific segments, or feature–target relationships/SHAP patterns changed. If yes → stage 4: revisit features, then retrain on recent data.',
      'Slow, gradual decay with the same features and no single cause? Performance declines steadily over months with mild drift. → Retraining (scheduled or triggered) with champion/challenger.',
      'Nothing confirmed after checking labels, drift and data quality? Record the alert as a false alarm, tune the threshold if needed → continue continuous monitoring.',
    ],
    pros: [
      'Fixes the root cause instead of the symptom',
      'Avoids retraining on broken data',
      'Creates a documented incident trail for governance',
    ],
    cons: [
      'Diagnosis needs labels, which may lag',
      'Causes often overlap (e.g. data drift and concept drift together)',
    ],
    example: 'A Bengaluru food-delivery ETA model alerts: MAE rose from 4.1 to 6.8 minutes. Step 1: data quality — no nulls or schema changes. Step 2: business goal — unchanged. Step 3: data drift — PSI on `distance_km` is 0.05, on `order_hour` 0.04, so inputs look stable. Step 4: concept drift — errors concentrate in three neighbourhoods where a flyover closed for construction; for the same distance and hour, deliveries now take longer. Diagnosis: concept drift → stage 4 (add a live traffic/road-closure feature), then retrain on the last 6 weeks.',
    code: String.raw`def diagnose(signals: dict) -> str:
    """Triage order: cheapest/most common cause first."""
    if (signals["schema_errors"] or signals["null_rate"] > 0.02 or signals["unseen_categories"]
            or signals["out_of_range_rate"] > 0.01):
        return "Pipeline broke -> stage 3: fix preprocessing, add input validation"
    if signals["kpi_definition_changed"]:
        return "Business goal changed -> stage 1: re-define problem and success metric"
    if signals["max_psi_top_features"] > 0.25:
        return "Data drift -> stage 2: re-inspect new data, re-run EDA, then retrain"
    if signals["perf_drop"] > 0.05:
        return "Concept drift (inputs stable, performance down) -> stage 4: revisit features, retrain on recent data"
    if signals["perf_drop"] > 0.02:
        return "Slow gradual decay -> retraining (scheduled or triggered)"
    return "All healthy -> continuous monitoring (log as false alarm, tune threshold)"

cases = {
    "gateway sends paise": dict(schema_errors=False, out_of_range_rate=0.95, null_rate=0.001, unseen_categories=False,
                                kpi_definition_changed=False, max_psi_top_features=0.90, perf_drop=0.20),
    "new upstream nulls": dict(schema_errors=False, out_of_range_rate=0.0, null_rate=0.08, unseen_categories=False,
                               kpi_definition_changed=False, max_psi_top_features=0.30, perf_drop=0.10),
    "flyover closed":      dict(schema_errors=False, out_of_range_rate=0.0, null_rate=0.001, unseen_categories=False,
                                kpi_definition_changed=False, max_psi_top_features=0.05, perf_drop=0.12),
    "six months later":    dict(schema_errors=False, out_of_range_rate=0.0, null_rate=0.001, unseen_categories=False,
                                kpi_definition_changed=False, max_psi_top_features=0.12, perf_drop=0.03),
    "quiet week":          dict(schema_errors=False, out_of_range_rate=0.0, null_rate=0.001, unseen_categories=False,
                                kpi_definition_changed=False, max_psi_top_features=0.04, perf_drop=0.00),
}
for name, s in cases.items():
    print(f"{name:20s} -> {diagnose(s)}")`,
    output: 'Prints one diagnosis per scenario: "gateway sends paise" → stage 3 (its huge PSI is caught first by the out-of-range check — unit bugs look like drift, so data quality is checked before drift), "new upstream nulls" → stage 3, "flyover closed" → stage 4 (concept drift), "six months later" → retraining, and "quiet week" → continuous monitoring.',
    pitfalls: [
      'Jumping straight to retraining without checking data quality first.',
      'Mistaking a unit or encoding bug (which looks like huge drift) for genuine data drift — check value ranges and dates of upstream changes.',
      'Diagnosing concept drift from immature or tiny label samples.',
      'Never talking to stakeholders, so a changed business goal is misread as model decay.',
    ],
    related: ['data-drift', 'concept-drift', 'performance-degradation', 'retraining', 'alerts', 'input-validation', 'rollback-strategies'],
    next: ['retraining', 's2', 'continuous-monitoring'],
  },

  'continuous-monitoring': {
    summary: 'The steady state of a healthy ML system: monitoring, alerting, periodic reviews and scheduled retraining keep running so the model stays useful for its whole life.',
    simple: 'Reaching this node means the alerts were checked and the model is healthy — for now. Continuous monitoring is not an end point but a loop: logs keep flowing, drift and performance are recomputed every day, alerts stay armed, and the model gets periodic reviews and retraining. The project is "done" only when the model is retired, and even retirement should be a deliberate, documented decision.',
    why: 'Healthy today does not mean healthy next month: data, customers and business goals keep changing. Treating monitoring as a permanent part of the system (with owners, dashboards and review dates) is what separates a successful ML product from a model that silently rots.',
    how: [
      'Keep the daily/weekly monitoring jobs running (data quality, data drift, prediction drift, performance on matured labels).',
      'Review dashboards in a regular meeting (e.g. monthly model review) with the business owner.',
      'Tune thresholds based on false alarms and missed incidents.',
      'Keep scheduled retraining and champion/challenger evaluation running.',
      'Update the model card, fairness checks and approvals after each new version.',
      'Re-ask periodically whether the model is still needed and still the right solution.',
    ],
    whenToUse: [
      'Always, for every model in production',
      'After any alert is investigated and closed',
      'After a new version is fully rolled out',
    ],
    whenToAvoid: [
      'Do not keep monitoring (and paying for) a model that is no longer used — retire it and archive its artefacts',
      'Do not let "all healthy" make you remove alerts or label pipelines',
    ],
    pros: [
      'Problems are caught early and handled through a known loop',
      'Builds long-term trust with stakeholders',
      'Creates a historical record useful for audits and future projects',
    ],
    cons: [
      'Ongoing cost in compute, storage and people time',
      'Dashboards nobody reads give false comfort',
      'Requires sustained ownership after the original team moves on',
    ],
    example: 'Two years after launch, a Surat textile exporter\'s demand-forecasting model is still reviewed every month: the dashboard shows MAPE, PSI on key features and forecast bias by product line. Most months are "all healthy"; twice a year a festival-driven alert leads to a quick retrain. When a new product category is launched, the review flags it early as a new segment the model has never seen.',
    codeLang: 'yaml',
    code: String.raw`# monitoring.yaml — example config read by a scheduled monitoring job
model: demand-forecast
owner: forecasting-team
reference_window: "2024-01-01/2024-06-30"
schedule: "0 6 * * *"          # daily at 06:00
label_delay_days: 7
checks:
  data_quality:
    max_null_rate: 0.02
    fail_on_schema_change: true
    fail_on_unseen_categories: [product_line, region]
  data_drift:
    features: [price, promo_flag, temperature, product_line]
    psi_warning: 0.10           # conventions, tune per feature
    psi_alert: 0.25
    consecutive_windows: 3
  prediction_drift:
    psi_alert: 0.25
  performance:
    metric: mape
    baseline: 0.09
    max_degradation: 0.03
    rolling_window_days: 28
alerts:
  critical: pagerduty-ml-oncall
  warning: slack-ml-alerts
review:
  cadence: monthly
  next_review: "2024-08-05"`,
    output: 'A declarative monitoring configuration: the scheduled job reads it each morning, runs the listed checks against the reference window (respecting the 7-day label delay), and routes critical and warning alerts to the named channels.',
    pitfalls: [
      'Assuming that because nothing alerted, nothing is wrong — verify the monitoring job itself is running (heartbeat).',
      'Letting the reference window go stale after many retrains — update it when a new champion is promoted.',
      'No named owner after the original developer leaves.',
    ],
    related: ['model-monitoring', 'alerts', 'retraining', 'model-governance', 'dec-feedback-loop', 'deployed-model'],
    next: ['model-monitoring', 'dec-feedback-loop', 'retraining'],
    nextText: 'The loop continues: keep monitoring, and when the next alert fires, return to the feedback-loop decision.',
  },
};
