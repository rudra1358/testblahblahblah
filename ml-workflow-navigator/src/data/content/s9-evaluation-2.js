// Stage 9 — Model Evaluation: classification metrics.
// Running example: 1,000 card transactions, 20 are fraud. The model flags 25:
// 15 real fraud (TP), 10 genuine (FP); it misses 5 fraud (FN); 970 genuine are passed (TN).
const FRAUD = String.raw`import numpy as np
# 1,000 transactions, 20 fraud. Model flags 25: 15 fraud (TP) + 10 genuine (FP)
y_true = np.array([1] * 20 + [0] * 980)
y_pred = np.array([1] * 15 + [0] * 5 + [1] * 10 + [0] * 970)
`;

export default {
  's9-clf': {
    summary: 'Metrics for models that predict categories or class probabilities: confusion matrix, accuracy, precision, recall, F1, ROC/PR-AUC, log loss, MCC and more.',
    simple: 'Classification metrics count the right and wrong labels in different ways. Almost all of them are built from the confusion matrix — true positives, false positives, false negatives and true negatives. Some judge hard yes/no decisions at one threshold (precision, recall, F1), some judge how well the model ranks cases across all thresholds (ROC-AUC, PR-AUC), and some judge the predicted probabilities themselves (log loss, Brier score).',
    why: 'Classes are often imbalanced and errors have different costs. A single "accuracy" number hides both facts, so you need the metric that reflects which mistakes matter.',
    related: ['dec-clf-metric', 'confusion-matrix', 'threshold-tuning', 'class-distribution'],
    next: ['confusion-matrix', 'dec-clf-metric'],
  },

  'dec-clf-metric': {
    summary: 'Choose the classification metric from class balance, the cost of false positives vs false negatives, and whether you judge decisions, rankings or probabilities.',
    simple: 'Start from two questions: how imbalanced are the classes, and which mistake is more expensive — raising a false alarm or missing a real case? Then decide whether you are judging final yes/no decisions (accuracy, precision, recall, F1, MCC), how well the model sorts cases from most to least likely (ROC-AUC, PR-AUC), or how trustworthy its probabilities are (log loss).',
    why: 'The same model can look excellent or useless depending on the metric. On 2% fraud, a model that flags nothing has 98% accuracy and 0% recall. Deciding the metric up front ties model selection to real business costs.',
    how: [
      'Balanced classes, equal error costs → Accuracy: simple fraction correct; fine when classes are roughly even and every mistake costs the same.',
      'False positives are costly (spam filter, blocking a genuine customer) → Precision: of everything you flagged, how much was really positive.',
      'False negatives are costly (cancer screening, fraud) → Recall: of all real positives, how many you caught. Pair it with a minimum precision so "flag everything" does not win.',
      'Need one number balancing P & R → F1-score: harmonic mean of precision and recall; use F-beta if one matters more.',
      'Rank quality on balanced data → ROC-AUC: threshold-free; probability a random positive is scored above a random negative.',
      'Rank quality with a rare positive class → PR-AUC (average precision): focuses on the positive class; its random baseline equals the positive rate, so it exposes weak models that ROC-AUC flatters.',
      'Quality of predicted probabilities → Log loss: when the probabilities themselves are used (pricing, expected-loss calculations, risk scores).',
      'Imbalanced, want a single robust score → MCC: uses all four confusion-matrix cells and only scores high if the model does well on both classes.',
      'Whatever you choose, also look at the confusion matrix at your operating threshold.',
    ],
    example: 'An NBFC in Chennai builds a loan-default model; 6% of loans default. A missed defaulter costs about ₹2 lakh, a wrongly rejected good customer about ₹15,000 of lost interest. Accuracy is ruled out (94% by approving everyone). The team uses PR-AUC to compare models, then picks a threshold that maximises expected profit and reports recall, precision and MCC at that threshold.',
    pitfalls: ['Picking the metric after seeing which one makes your model look best.', 'Comparing ROC-AUC across datasets with different class balance.', 'Optimising F1 when the real costs of FP and FN are very different.'],
    related: ['confusion-matrix', 'threshold-tuning', 'class-distribution', 'business-metric-alignment', 'dec-imbalance'],
    next: ['confusion-matrix', 'pr-auc', 'f1-score'],
  },

  'confusion-matrix': {
    summary: 'A table counting true positives, false positives, false negatives and true negatives — the raw material for nearly every classification metric.',
    simple: 'A confusion matrix puts actual classes in rows and predicted classes in columns, so every prediction lands in one cell. For a yes/no problem there are four cells: true positives (caught fraud), false positives (false alarms), false negatives (missed fraud) and true negatives (correctly passed). Looking at these four numbers tells you exactly what kind of mistakes the model makes.',
    why: 'Summary scores compress information. The confusion matrix shows the actual counts that business people can price: "10 customers wrongly blocked, 5 frauds missed". Every metric below — accuracy, precision, recall, F1, MCC — is a formula on these cells.',
    how: [
      'Choose a decision threshold (default 0.5 for `predict`) to turn probabilities into labels.',
      'Count each (actual, predicted) pair into the table; in scikit-learn rows = actual, columns = predicted, sorted by label.',
      'For binary problems read `tn, fp, fn, tp = cm.ravel()`.',
      'Normalise by rows (`normalize="true"`) to see per-class recall, or by columns to see per-class precision.',
      'For multiclass, look at the largest off-diagonal cells: they show which classes get confused with each other.',
    ],
    whenToUse: ['Every classification project, at the chosen threshold', 'Explaining errors to stakeholders', 'Multiclass problems to see which classes are confused', 'Computing cost-weighted business metrics'],
    whenToAvoid: ['Comparing many models quickly (use a single metric first)', 'Judging ranking quality across all thresholds (use ROC/PR curves)'],
    pros: ['Shows all error types explicitly', 'Easy to turn into money (cost per FP / FN)', 'Works for any number of classes', 'Basis for all threshold metrics'],
    cons: ['Depends on the chosen threshold', 'Not a single number, so not directly usable for model selection', 'Hard to read with many classes'],
    math: {
      formulas: [{ label: 'Binary confusion matrix (rows = actual, columns = predicted)', tex: String.raw`\begin{array}{c|cc} & \hat y=0 & \hat y=1\\\hline y=0 & TN & FP\\ y=1 & FN & TP\end{array}` }],
      symbols: [['TP', 'true positives: actual 1, predicted 1'], ['FP', 'false positives: actual 0, predicted 1 (type I error)'], ['FN', 'false negatives: actual 1, predicted 0 (type II error)'], ['TN', 'true negatives: actual 0, predicted 0']],
      notes: 'TP + FN = actual positives; FP + TN = actual negatives; TP + FP = predicted positives.',
    },
    metric: { range: 'Counts from 0 to n in each cell', better: 'higher', misleading: '"Higher" applies to the diagonal (TP, TN); a matrix at one threshold says nothing about other thresholds, and raw counts on imbalanced data can make the minority-class errors look negligible.' },
    example: 'Out of 1,000 card transactions, 20 are fraud. The model flags 25, of which 15 are real fraud. So TP = 15, FP = 10, FN = 20 − 15 = 5, TN = 980 − 10 = 970. If a missed fraud costs ₹40,000 and a false alarm costs ₹300 in call-centre time, this threshold costs 5 × 40,000 + 10 × 300 = ₹2,03,000.',
    code: FRAUD + String.raw`from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_true, y_pred)
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print("Cost (Rs):", fn * 40_000 + fp * 300)
print(confusion_matrix(y_true, y_pred, normalize="true").round(3))`,
    output: '[[970  10]\n [  5  15]]\nTP=15 FP=10 FN=5 TN=970\nCost (Rs): 203000\nRow-normalised matrix: [[0.99 0.01] [0.25 0.75]] (0.75 = recall of fraud).',
    pitfalls: ['Mixing up the orientation — scikit-learn puts actual in rows, some textbooks put it in columns.', 'Forgetting the matrix depends on the threshold; tune it with `predict_proba` rather than accepting 0.5.', 'Label order: pass `labels=[...]` explicitly when classes are strings.'],
    related: ['accuracy', 'precision', 'recall', 'specificity', 'threshold-tuning', 'error-analysis'],
    next: ['precision', 'recall', 'dec-clf-metric'],
    nextText: 'Turn the four cells into precision and recall to see the trade-off you are making.',
  },

  accuracy: {
    summary: 'The fraction of all predictions that are correct; meaningful only when classes are balanced and all errors cost the same.',
    simple: 'Accuracy is the simplest score: correct predictions divided by total predictions. If the model gets 90 of 100 emails right, accuracy is 90%. The catch is that it treats every mistake equally and ignores class imbalance: when only 2% of cases are positive, a model that always says "negative" is 98% accurate and completely useless.',
    why: 'It is the most intuitive metric and works well for balanced problems such as classifying product photos into equally common categories.',
    how: [
      'Count correct predictions: TP + TN (or the diagonal of the confusion matrix).',
      'Divide by the total number of predictions.',
      'Compare with the majority-class baseline: accuracy must beat "always predict the most common class".',
      'Higher is better; 1.0 is perfect.',
    ],
    whenToUse: ['Classes roughly balanced', 'All errors have similar cost', 'Quick sanity check alongside other metrics', 'Multiclass problems with balanced classes'],
    whenToAvoid: ['Imbalanced data (fraud, churn, disease)', 'False positives and negatives have very different costs', 'You need to know which class is failing'],
    pros: ['Very easy to explain', 'Works for any number of classes', 'Default `score` for sklearn classifiers'],
    cons: ['Misleading on imbalanced data', 'Ignores error types', 'Depends on the threshold'],
    math: {
      formulas: [{ label: 'Accuracy', tex: String.raw`\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}` }],
      symbols: [['TP, TN', 'correct positive / negative predictions'], ['FP, FN', 'wrong positive / negative predictions']],
      notes: 'Majority-class baseline accuracy = share of the most frequent class.',
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'On imbalanced data a trivial "always majority" model scores very high (98% on 2% fraud) while catching zero positives.' },
    example: 'Fraud data: (15 + 970) / 1,000 = 0.985. Sounds great — but a model that flags nothing scores (0 + 980)/1,000 = 0.98, almost the same, while catching zero fraud. Accuracy barely distinguishes a useful model from a useless one here.',
    code: FRAUD + String.raw`from sklearn.metrics import accuracy_score

print("Model accuracy        :", accuracy_score(y_true, y_pred))
print("Flag-nothing accuracy :", accuracy_score(y_true, np.zeros_like(y_true)))`,
    output: 'Model accuracy        : 0.985\nFlag-nothing accuracy : 0.98',
    pitfalls: ['Celebrating high accuracy without checking the majority baseline.', 'Using accuracy to tune a model on imbalanced data — it pushes towards predicting the majority class.'],
    related: ['balanced-accuracy', 'confusion-matrix', 'class-distribution', 'mcc', 'baseline-model'],
    next: ['balanced-accuracy', 'precision'],
    nextText: 'On imbalanced data move to balanced accuracy, precision/recall or MCC.',
  },

  precision: {
    summary: 'Of all cases the model flagged positive, the fraction that truly are positive — "how trustworthy is an alarm?".',
    simple: 'Precision looks only at the predictions the model called positive and asks how many were right. A spam filter with 95% precision means 95 of every 100 emails sent to spam really are spam, and 5 were good emails wrongly hidden. High precision means few false alarms.',
    why: 'When acting on a positive prediction is expensive or annoying — blocking a card, sending an engineer, rejecting a loan — you want the alarms to be reliable.',
    how: [
      'Take all rows predicted positive (TP + FP).',
      'Count how many are truly positive (TP).',
      'Precision = TP / (TP + FP).',
      'Raising the threshold usually increases precision and lowers recall; inspect the trade-off with a PR curve.',
      'If the model predicts no positives, precision is undefined (sklearn returns 0 with a warning; set `zero_division`).',
    ],
    whenToUse: ['False positives are costly (spam filter, blocking genuine payments)', 'Limited capacity to act on alerts (e.g. investigators can check 50 cases a day)', 'Recommendations where bad suggestions annoy users'],
    whenToAvoid: ['Missing positives is the main risk (use recall)', 'As the only metric — predicting just one very obvious positive gives 100%'],
    pros: ['Directly measures alarm quality', 'Easy to explain', 'Useful for capacity-limited operations'],
    cons: ['Ignores false negatives completely', 'Can be gamed by flagging very few cases', 'Depends on the threshold and on the positive rate'],
    math: {
      formulas: [{ label: 'Precision (positive predictive value)', tex: String.raw`\mathrm{Precision}=\frac{TP}{TP+FP}` }],
      symbols: [['TP', 'true positives'], ['FP', 'false positives (false alarms)']],
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'A model that flags only a handful of the most obvious cases can have near-perfect precision while missing almost all positives.' },
    example: 'Fraud data: the model flagged 25 transactions and 15 were fraud, so precision = 15 / 25 = 0.60. Four out of ten alerts the fraud team investigates are genuine customers.',
    code: FRAUD + String.raw`from sklearn.metrics import precision_score

print("Precision:", precision_score(y_true, y_pred))
# a timid model that flags only 2 obvious frauds
timid = np.array([1, 1] + [0] * 998)
print("Timid model precision:", precision_score(y_true, timid))`,
    output: 'Precision: 0.6\nTimid model precision: 1.0 — perfect precision while catching only 2 of 20 frauds.',
    pitfalls: ['Reporting precision without recall.', 'Forgetting precision depends on prevalence: the same model has lower precision where positives are rarer.'],
    related: ['recall', 'f1-score', 'pr-curve', 'threshold-tuning', 'confusion-matrix'],
    next: ['recall', 'pr-curve'],
    nextText: 'Look at recall to see what the alarms miss, and the PR curve to see the whole trade-off.',
  },

  recall: {
    summary: 'Of all truly positive cases, the fraction the model catches — also called sensitivity or true positive rate.',
    simple: 'Recall asks: of all the real fraud cases, how many did we catch? A cancer-screening model with 90% recall finds 90 out of every 100 patients who really have cancer and misses 10. High recall means few missed positives, but you can trivially get 100% recall by flagging everyone — so pair it with precision.',
    why: 'When missing a positive is very costly or dangerous — undetected fraud, missed disease, a failing machine part — you need to know how many real cases slip through.',
    how: [
      'Take all rows that are truly positive (TP + FN).',
      'Count how many the model predicted positive (TP).',
      'Recall = TP / (TP + FN).',
      'Lowering the threshold increases recall at the cost of precision.',
      'Set a business floor (e.g. recall ≥ 0.9) and then maximise precision subject to it.',
    ],
    whenToUse: ['False negatives are costly (fraud, cancer, safety defects)', 'Screening stages followed by human review', 'Measuring coverage of a minority class'],
    whenToAvoid: ['As the only metric — flagging everything gives recall = 1', 'False positives are the main cost'],
    pros: ['Directly measures missed cases', 'Independent of class prevalence', 'Easy to explain as "catch rate"'],
    cons: ['Ignores false positives', 'Gamed by lowering the threshold', 'Threshold-dependent'],
    math: {
      formulas: [{ label: 'Recall (sensitivity, TPR)', tex: String.raw`\mathrm{Recall}=\frac{TP}{TP+FN}` }],
      symbols: [['TP', 'true positives (caught)'], ['FN', 'false negatives (missed)']],
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'Predicting every case as positive gives perfect recall, so recall alone rewards models that drown the team in false alarms.' },
    example: 'Fraud data: 20 real frauds, 15 caught, so recall = 15 / 20 = 0.75. One in four frauds still gets through — about 5 × ₹40,000 = ₹2 lakh of losses per 1,000 transactions.',
    code: FRAUD + String.raw`from sklearn.metrics import recall_score

print("Recall:", recall_score(y_true, y_pred))
print("Flag-everything recall:", recall_score(y_true, np.ones_like(y_true)))`,
    output: 'Recall: 0.75\nFlag-everything recall: 1.0',
    pitfalls: ['Optimising recall without a precision constraint.', 'Calling recall "accuracy on positives" and confusing stakeholders — use "catch rate".'],
    related: ['precision', 'specificity', 'f1-score', 'roc-curve', 'threshold-tuning'],
    next: ['f1-score', 'specificity'],
    nextText: 'Balance recall with precision (F1) or with specificity (ROC curve).',
  },

  specificity: {
    summary: 'Of all truly negative cases, the fraction the model correctly leaves alone — the true negative rate.',
    simple: 'Specificity is recall for the negative class: of all genuine transactions, how many did we correctly pass? In medicine, a test with high specificity rarely tells a healthy person they are sick. One minus specificity is the false positive rate, the x-axis of the ROC curve.',
    why: 'Recall tells you about positives only. Specificity shows how much the model bothers the negatives — healthy patients sent for biopsies, genuine customers blocked.',
    how: [
      'Take all rows that are truly negative (TN + FP).',
      'Count how many the model predicted negative (TN).',
      'Specificity = TN / (TN + FP); false positive rate = 1 − specificity.',
      'scikit-learn has no direct function: use the confusion matrix or `recall_score(..., pos_label=0)`.',
    ],
    whenToUse: ['Medical and screening tests (reported with sensitivity)', 'Building ROC curves (FPR = 1 − specificity)', 'When the negative class experience matters'],
    whenToAvoid: ['Heavily imbalanced data where negatives are huge — specificity looks near-perfect even with many false alarms', 'As a standalone metric'],
    pros: ['Shows impact on negatives', 'Independent of prevalence', 'Standard in medical reporting'],
    cons: ['Very high by default when negatives dominate', 'No direct sklearn scorer', 'Threshold-dependent'],
    math: {
      formulas: [{ label: 'Specificity (TNR)', tex: String.raw`\mathrm{Specificity}=\frac{TN}{TN+FP}` }, { label: 'False positive rate', tex: String.raw`\mathrm{FPR}=1-\mathrm{Specificity}=\frac{FP}{FP+TN}` }],
      symbols: [['TN', 'true negatives'], ['FP', 'false positives']],
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'With a huge negative class, specificity stays near 1 even when false alarms outnumber true detections (10 FP among 980 negatives is still 99%).' },
    example: 'Fraud data: 980 genuine transactions, 970 passed correctly, so specificity = 970 / 980 = 0.9898. Looks superb, yet those 10 false alarms are 40% of everything flagged (precision 0.60).',
    code: FRAUD + String.raw`from sklearn.metrics import confusion_matrix, recall_score

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
print("Specificity:", round(tn / (tn + fp), 4))
print("Via recall_score(pos_label=0):", round(recall_score(y_true, y_pred, pos_label=0), 4))
print("False positive rate:", round(fp / (fp + tn), 4))`,
    output: 'Specificity: 0.9898\nVia recall_score(pos_label=0): 0.9898\nFalse positive rate: 0.0102',
    pitfalls: ['Reading 99% specificity as "almost no false alarms" on imbalanced data.', 'Confusing specificity with precision.'],
    related: ['recall', 'roc-curve', 'balanced-accuracy', 'confusion-matrix'],
    next: ['roc-curve', 'balanced-accuracy'],
    nextText: 'Plot sensitivity against 1 − specificity across thresholds to get the ROC curve.',
  },

  'f1-score': {
    summary: 'The harmonic mean of precision and recall — high only when both are high; F-beta lets you weight recall more or less.',
    simple: 'F1 combines precision and recall into one number using the harmonic mean, which is pulled down by whichever is smaller. A model with precision 1.0 and recall 0.1 gets F1 ≈ 0.18, not 0.55. So F1 is high only when the model both catches positives and keeps false alarms low. It ignores true negatives, which makes it popular for imbalanced problems.',
    why: 'You often need a single number to compare models or tune hyperparameters, and both precision and recall matter. F1 gives that without being fooled by the huge number of true negatives.',
    how: [
      'Compute precision and recall at the chosen threshold.',
      'F1 = 2 · P · R / (P + R), equivalently 2TP / (2TP + FP + FN).',
      'If recall matters more, use F-beta with β > 1 (F2 weights recall 2× as much); β < 1 favours precision.',
      'For multiclass choose an averaging method (macro, micro, weighted).',
      'Tune the threshold — the default 0.5 rarely maximises F1 on imbalanced data.',
    ],
    whenToUse: ['Imbalanced binary problems where both FP and FN matter', 'You need one number for model selection', 'Information retrieval / NLP tasks', 'True negatives are uninformative or huge'],
    whenToAvoid: ['FP and FN have very different, known costs (optimise expected cost instead)', 'True negatives matter (use MCC)', 'You need threshold-free ranking quality (use PR-AUC)'],
    pros: ['Balances precision and recall', 'Robust to large numbers of true negatives', 'Widely understood'],
    cons: ['Ignores TN entirely', 'Assumes P and R are equally important (unless F-beta)', 'Threshold-dependent', 'Not symmetric: swapping which class is positive changes the score'],
    math: {
      formulas: [
        { label: 'F1-score', tex: String.raw`F_1=2\cdot\frac{\mathrm{P}\cdot\mathrm{R}}{\mathrm{P}+\mathrm{R}}=\frac{2\,TP}{2\,TP+FP+FN}` },
        { label: 'F-beta', tex: String.raw`F_\beta=(1+\beta^2)\,\frac{\mathrm{P}\cdot\mathrm{R}}{\beta^2\,\mathrm{P}+\mathrm{R}}` },
      ],
      symbols: [['P', 'precision'], ['R', 'recall'], [String.raw`\beta`, 'how many times more important recall is than precision']],
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'Ignores true negatives, so it cannot tell a model that also wrecks the negative class from one that does not, and changes if you swap which class is called positive.' },
    example: 'Fraud data: P = 0.60, R = 0.75, so F1 = 2 × 0.60 × 0.75 / 1.35 = 0.90 / 1.35 = 0.667. Check: 2 × 15 / (30 + 10 + 5) = 30 / 45 = 0.667. F2 (recall-heavy) = 5 × 0.45 / (4 × 0.60 + 0.75) = 2.25 / 3.15 = 0.714.',
    code: FRAUD + String.raw`from sklearn.metrics import f1_score, fbeta_score

print("F1:", round(f1_score(y_true, y_pred), 4))
print("F2:", round(fbeta_score(y_true, y_pred, beta=2), 4))
print("F0.5:", round(fbeta_score(y_true, y_pred, beta=0.5), 4))`,
    output: 'F1: 0.6667\nF2: 0.7143\nF0.5: 0.625',
    pitfalls: ['Comparing F1 of models at their default 0.5 threshold instead of tuned thresholds.', 'Averaging F1 over folds vs computing on pooled predictions gives different numbers.', 'Using F1 when real costs are known and very unequal.'],
    related: ['precision', 'recall', 'metric-averaging', 'pr-auc', 'mcc', 'threshold-tuning'],
    next: ['metric-averaging', 'pr-auc'],
    nextText: 'For multiclass, decide how to average F1; for threshold-free comparison move to PR-AUC.',
  },

  'metric-averaging': {
    summary: 'How per-class precision/recall/F1 are combined in multiclass problems: macro (classes equal), weighted (by support) or micro (pool all decisions).',
    simple: 'With three or more classes you get a precision, recall and F1 for every class. To report one number you must average them. Macro averaging gives every class an equal vote, so a tiny class that the model ignores drags the score down. Weighted averaging weights each class by how many rows it has, so big classes dominate. Micro averaging pools all individual decisions before computing the metric; for ordinary single-label multiclass, micro precision = micro recall = micro F1 = accuracy.',
    why: 'The choice can swing the reported score enormously on imbalanced multiclass data, and picking the wrong one can hide a class the model completely fails on.',
    how: [
      'Compute TP, FP, FN for each class (one-vs-rest).',
      'Macro: compute the metric per class, then take the plain average.',
      'Weighted: compute per class, then average weighted by support (number of true rows of that class).',
      'Micro: add up TP, FP, FN over all classes, then compute the metric once.',
      'Use `classification_report` to see all three side by side and the per-class rows.',
    ],
    whenToUse: ['Macro: every class matters equally, including rare ones', 'Weighted: you want overall performance reflecting class frequency', 'Micro: multi-label problems or when each decision counts equally', 'Always alongside per-class scores'],
    whenToAvoid: ['Weighted or micro when minority classes are the point (they hide failures)', 'Macro when some classes are so tiny their scores are pure noise'],
    pros: ['Macro exposes neglected classes', 'Weighted reflects real traffic mix', 'Micro is stable and handles multi-label'],
    cons: ['Different tools use different defaults', 'Weighted F1 can sit outside the range of precision and recall', 'One number still hides per-class detail'],
    math: {
      formulas: [
        { label: 'Macro', tex: String.raw`M_{macro}=\frac{1}{K}\sum_{k=1}^{K}M_k` },
        { label: 'Weighted', tex: String.raw`M_{weighted}=\sum_{k=1}^{K}\frac{n_k}{n}\,M_k` },
        { label: 'Micro precision', tex: String.raw`P_{micro}=\frac{\sum_k TP_k}{\sum_k (TP_k+FP_k)}` },
      ],
      symbols: [['K', 'number of classes'], ['M_k', 'metric (precision, recall or F1) for class k'], ['n_k', 'number of true rows in class k (support)'], ['n', 'total number of rows'], ['TP_k, FP_k', 'true/false positives for class k (one-vs-rest)']],
      notes: 'Weighted recall always equals accuracy, and macro recall equals balanced accuracy.',
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'Weighted and micro averages are dominated by the big classes and can look excellent while a small class has recall near 0.' },
    example: 'A support-ticket router in Noida has 100 test tickets: Billing 80, Technical 15, Legal 5. Per-class recall: Billing 76/80 = 0.95, Technical 9/15 = 0.60, Legal 1/5 = 0.20. Macro recall = (0.95 + 0.60 + 0.20)/3 = 0.583. Weighted recall = 0.8 × 0.95 + 0.15 × 0.60 + 0.05 × 0.20 = 0.86 = accuracy (86 correct). The weighted number hides that Legal tickets are almost always misrouted.',
    code: String.raw`import numpy as np
from sklearn.metrics import recall_score, f1_score, classification_report

# Billing=0 (80), Technical=1 (15), Legal=2 (5)
y_true = np.array([0] * 80 + [1] * 15 + [2] * 5)
y_pred = np.array([0] * 76 + [1] * 3 + [2] * 1      # billing: 76 correct
                  + [1] * 9 + [0] * 5 + [2] * 1     # technical: 9 correct
                  + [2] * 1 + [0] * 4)              # legal: 1 correct
for avg in ["macro", "weighted", "micro"]:
    print(f"{avg:8s} recall={recall_score(y_true, y_pred, average=avg):.3f}  F1={f1_score(y_true, y_pred, average=avg):.3f}")
print(classification_report(y_true, y_pred, target_names=["Billing", "Technical", "Legal"]))`,
    output: 'macro    recall=0.583  F1=0.613\nweighted recall=0.860  F1=0.849\nmicro    recall=0.860  F1=0.860\n…followed by the per-class report showing Legal recall 0.20.',
    pitfalls: ['Reporting weighted F1 as "the F1" and hiding a failing class.', 'Forgetting `average=` raises an error for multiclass in sklearn — choose deliberately.', 'Comparing a macro score from one paper with a weighted score from another.'],
    related: ['f1-score', 'precision', 'recall', 'balanced-accuracy', 'class-distribution'],
    next: ['balanced-accuracy', 'error-analysis'],
    nextText: 'Inspect the weakest classes in error analysis.',
  },

  'roc-curve': {
    summary: 'A plot of true positive rate against false positive rate for every threshold, showing the full sensitivity–specificity trade-off.',
    simple: 'A classifier gives each case a score; you choose a threshold to decide "positive". Each threshold produces a (false positive rate, true positive rate) pair. The ROC curve plots all of them. A perfect model hugs the top-left corner (catches everything with no false alarms); a random model lies on the diagonal. It helps you see which threshold gives an acceptable balance.',
    why: 'Metrics like recall depend on one threshold. The ROC curve shows all thresholds at once, so you can compare models independently of the threshold and pick an operating point that matches business limits (e.g. FPR ≤ 1%).',
    how: [
      'Get scores or probabilities with `predict_proba(X)[:, 1]` or `decision_function`.',
      'Sort cases by score; sweep the threshold from high to low.',
      'At each threshold compute TPR = TP/(TP+FN) and FPR = FP/(FP+TN).',
      'Plot TPR (y) against FPR (x); add the diagonal as the random baseline.',
      'Pick an operating point, e.g. the highest TPR with FPR below a business limit.',
    ],
    whenToUse: ['Comparing classifiers across all thresholds', 'Choosing a threshold under an FPR budget', 'Roughly balanced classes, or when both classes matter'],
    whenToAvoid: ['Heavily imbalanced data where you care about the positive class (use the PR curve)', 'You only have hard labels, not scores'],
    pros: ['Threshold-independent view', 'Invariant to class prevalence', 'Random baseline is always the diagonal'],
    cons: ['Looks optimistic when negatives vastly outnumber positives', 'Does not show precision', 'Needs scores, not just labels'],
    math: {
      formulas: [{ label: 'Curve coordinates at threshold t', tex: String.raw`\mathrm{TPR}(t)=\frac{TP(t)}{TP(t)+FN(t)},\qquad \mathrm{FPR}(t)=\frac{FP(t)}{FP(t)+TN(t)}` }],
      symbols: [['t', 'decision threshold on the score'], ['TPR', 'true positive rate = recall'], ['FPR', 'false positive rate = 1 − specificity']],
    },
    metric: { range: 'Curve within the unit square [0,1]×[0,1]', better: 'higher', misleading: 'On heavily imbalanced data, a small FPR can still mean many more false alarms than true hits, so the curve can look excellent while precision is poor.' },
    example: 'A telecom churn model in Kolkata: the retention team can afford to call at most 5% of loyal customers by mistake. On the ROC curve they read off the threshold where FPR = 0.05 and see TPR = 0.62 — they will reach 62% of would-be churners.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
import numpy as np

X, y = make_classification(n_samples=2000, weights=[0.8], random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
proba = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

fpr, tpr, thr = roc_curve(y_te, proba)
i = np.where(fpr <= 0.05)[0][-1]          # best TPR with FPR <= 5%
print(f"{len(thr)} thresholds on the curve")
print(f"Threshold {thr[i]:.3f}: TPR={tpr[i]:.3f}, FPR={fpr[i]:.3f}")
# import matplotlib.pyplot as plt; plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--")`,
    output: '58 thresholds on the curve\nThreshold 0.511: TPR=0.842, FPR=0.038 — the best catch rate available within a 5% false-alarm budget.',
    pitfalls: ['Feeding hard 0/1 predictions instead of probabilities — the curve collapses to one point.', 'Choosing a threshold on the test set; choose it on validation data.'],
    related: ['roc-auc', 'pr-curve', 'recall', 'specificity', 'threshold-tuning'],
    next: ['roc-auc', 'pr-curve'],
    nextText: 'Summarise the curve with ROC-AUC, and on imbalanced data check the PR curve too.',
  },

  'roc-auc': {
    summary: 'Area under the ROC curve: the probability that a random positive is scored higher than a random negative; 0.5 = random, 1 = perfect.',
    simple: 'ROC-AUC squeezes the whole ROC curve into one number. Its nicest interpretation: pick one random positive and one random negative case — ROC-AUC is the chance the model gives the positive a higher score. 0.5 is coin-flipping, 1.0 is perfect ranking. It does not depend on any threshold, but on very imbalanced data it can look great while the model is still poor at finding positives.',
    why: 'You often want to compare models before choosing a threshold. ROC-AUC measures ranking quality across all thresholds in one number and is insensitive to class prevalence.',
    how: [
      'Get predicted scores/probabilities for the evaluation set.',
      'Compute the area under the TPR-vs-FPR curve (trapezoid rule), or equivalently count, over all positive–negative pairs, the fraction where the positive scores higher (ties count ½).',
      'Interpret: 0.5 random, 0.7–0.8 acceptable, 0.8–0.9 good, > 0.9 excellent (domain-dependent).',
      'Below 0.5 means the scores are inverted.',
      'On rare-positive data also report PR-AUC.',
    ],
    whenToUse: ['Comparing models independent of threshold', 'Classes reasonably balanced', 'Both classes matter (e.g. credit scoring Gini = 2·AUC − 1)', 'Ranking quality matters more than calibration'],
    whenToAvoid: ['Positive class is rare and you care about it (use PR-AUC)', 'You need probability quality (use log loss / Brier)', 'Only a narrow threshold region is relevant'],
    pros: ['Threshold-free', 'Clear probabilistic interpretation', 'Prevalence-invariant, comparable across samples', 'Standard in credit risk and medicine'],
    cons: ['Optimistic on heavy imbalance', 'Ignores calibration', 'Summarises regions of the curve you may never operate in'],
    math: {
      formulas: [
        { label: 'Area under ROC', tex: String.raw`\mathrm{AUC}=\int_0^1 \mathrm{TPR}\;d(\mathrm{FPR})` },
        { label: 'Pairwise (Mann–Whitney) form', tex: String.raw`\mathrm{AUC}=\frac{1}{n_+ n_-}\sum_{i\in +}\sum_{j\in -}\left[\mathbb{1}(s_i>s_j)+\tfrac12\mathbb{1}(s_i=s_j)\right]` },
      ],
      symbols: [['n_+, n_-', 'number of positives and negatives'], ['s_i', 'model score of case i'], [String.raw`\mathbb{1}(\cdot)`, '1 if the condition holds, else 0']],
      notes: 'Gini coefficient used in credit scoring = 2·AUC − 1.',
    },
    metric: { range: '0 to 1 (0.5 = random)', better: 'higher', misleading: 'With very rare positives (e.g. 1%), many negatives sit far below all positives and inflate the AUC, so a model can score 0.95 while most of its alerts are false alarms.' },
    example: 'Seven test transactions: frauds scored 0.9, 0.8, 0.4; genuine scored 0.7, 0.3, 0.2, 0.1. Of the 3 × 4 = 12 fraud–genuine pairs, the fraud wins in 4 + 4 + 3 = 11, so AUC = 11/12 = 0.917.',
    code: String.raw`import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

y = np.array([1, 1, 1, 0, 0, 0, 0])
s = np.array([0.9, 0.8, 0.4, 0.7, 0.3, 0.2, 0.1])
print("Toy ROC-AUC:", round(roc_auc_score(y, s), 3))

# heavy imbalance: 1% positives
X, y = make_classification(n_samples=20000, n_features=10, n_informative=3, weights=[0.99],
                           class_sep=0.5, flip_y=0, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print(f"Imbalanced: ROC-AUC={roc_auc_score(y_te, p):.3f}  PR-AUC={average_precision_score(y_te, p):.3f}  positive rate={y_te.mean():.3f}")`,
    output: 'Toy ROC-AUC: 0.917\nImbalanced: ROC-AUC=0.937  PR-AUC=0.401  positive rate=0.010 — ROC-AUC looks excellent while PR-AUC shows that ranking the rare positives is still mediocre.',
    pitfalls: ['Passing `predict` labels instead of probabilities.', 'Celebrating 0.95 AUC on 0.5% positives without checking precision.', 'For multiclass, forgetting `multi_class="ovr"` or `"ovo"`.'],
    related: ['roc-curve', 'pr-auc', 'log-loss', 'model-calibration', 'class-distribution'],
    next: ['pr-auc', 'log-loss'],
    nextText: 'Check PR-AUC on imbalanced data and log loss if probabilities matter.',
  },

  'pr-curve': {
    summary: 'A plot of precision against recall across all thresholds; the honest view of performance on a rare positive class.',
    simple: 'The precision–recall curve shows, for every threshold, how many positives you catch (recall, x-axis) and how reliable your alarms are (precision, y-axis). As you lower the threshold you catch more positives but precision usually drops. Unlike ROC, it ignores true negatives, so a flood of easy negatives cannot make the model look good.',
    why: 'In fraud, disease or defect detection the positive class is rare and the business question is "if I want to catch 80% of fraud, what fraction of my alerts will be real?". The PR curve answers exactly that.',
    how: [
      'Get predicted probabilities for the evaluation set.',
      'Sweep the threshold; at each one compute precision = TP/(TP+FP) and recall = TP/(TP+FN).',
      'Plot precision (y) against recall (x).',
      'Draw the baseline: a horizontal line at the positive rate (a random model’s precision).',
      'Read off the operating point, e.g. the highest-precision threshold that achieves recall ≥ 0.8.',
    ],
    whenToUse: ['Imbalanced data with a rare positive class', 'Choosing a threshold under a recall target or alert budget', 'Information retrieval / search'],
    whenToAvoid: ['Negatives matter as much as positives', 'Balanced data where ROC is easier to read', 'Comparing datasets with different positive rates (baselines differ)'],
    pros: ['Focuses on the positive class', 'Not inflated by many true negatives', 'Directly answers alert-quality questions'],
    cons: ['Baseline depends on prevalence, so not comparable across datasets', 'Curve is jagged, interpolation is non-linear', 'Ignores TN performance'],
    math: {
      formulas: [{ label: 'Curve coordinates at threshold t', tex: String.raw`\mathrm{P}(t)=\frac{TP(t)}{TP(t)+FP(t)},\qquad \mathrm{R}(t)=\frac{TP(t)}{TP(t)+FN(t)}` }],
      symbols: [['t', 'decision threshold'], ['P(t)', 'precision at threshold t'], ['R(t)', 'recall at threshold t']],
      notes: 'A random classifier gives precision ≈ positive rate at every recall.',
    },
    metric: { range: 'Curve within [0,1]×[0,1]', better: 'higher', misleading: 'Its baseline equals the positive rate, so curves from datasets with different prevalence cannot be compared directly.' },
    example: 'An e-commerce returns-fraud model in Jaipur: 2% of returns are fraudulent. The PR curve shows that at recall 0.80 precision is 0.35, so the investigation team must review about 3 returns per real fraud. Management decides recall 0.70 at precision 0.50 fits their staff.',
    code: String.raw`from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
import numpy as np

X, y = make_classification(n_samples=5000, weights=[0.95], random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
proba = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

prec, rec, thr = precision_recall_curve(y_te, proba)
ok = np.where(rec[:-1] >= 0.8)[0]
best = ok[np.argmax(prec[ok])]
print(f"Baseline precision (positive rate): {y_te.mean():.3f}")
print(f"Threshold {thr[best]:.3f}: precision={prec[best]:.3f}, recall={rec[best]:.3f}")`,
    output: 'Baseline precision (positive rate): 0.055\nThreshold 0.038: precision=0.185, recall=0.812 — to catch 81% of positives, fewer than 1 in 5 alerts is real (still 3× better than random).',
    pitfalls: ['Comparing PR curves from test sets with different positive rates.', 'Forgetting the last precision/recall pair has no threshold (arrays differ in length by one).'],
    related: ['pr-auc', 'roc-curve', 'precision', 'recall', 'threshold-tuning'],
    next: ['pr-auc', 'threshold-tuning'],
    nextText: 'Summarise with PR-AUC, then fix the operating threshold.',
  },

  'pr-auc': {
    summary: 'Area under the precision–recall curve, usually computed as Average Precision; its random baseline equals the positive rate.',
    simple: 'PR-AUC summarises the precision–recall curve in one number. scikit-learn’s `average_precision_score` computes it as a weighted average of precision at each recall step. Crucially, a random model scores about the positive rate — 0.02 on 2% fraud — not 0.5. So a PR-AUC of 0.40 on 2% fraud is 20× better than random, even though it sounds low.',
    why: 'On rare-positive problems ROC-AUC can look excellent for weak models. PR-AUC is far more sensitive to how well the model ranks the few positives at the very top, which is what fraud or medical teams act on.',
    how: [
      'Get predicted probabilities.',
      'Sort by score; at each position where a positive appears, record precision so far.',
      'AP = Σ (recall increase) × precision at that point.',
      'Compare with the baseline = positive rate in the evaluation set.',
      'Use it for model selection on imbalanced data; then choose a threshold from the PR curve.',
    ],
    whenToUse: ['Rare positive class (fraud, churn, defects, disease)', 'Top-ranked predictions are what get acted on', 'Model selection on imbalanced data'],
    whenToAvoid: ['Comparing across datasets with different positive rates', 'Balanced problems where ROC-AUC is simpler', 'You need probability calibration'],
    pros: ['Honest on imbalanced data', 'Threshold-free', 'Focuses on the positive class'],
    cons: ['Baseline varies with prevalence', 'Trapezoidal area and AP differ slightly; tools disagree', 'Less intuitive than ROC-AUC'],
    math: {
      formulas: [{ label: 'Average precision', tex: String.raw`\mathrm{AP}=\sum_{k}(R_k-R_{k-1})\,P_k` }],
      symbols: [['k', 'index of thresholds sorted from high to low score'], ['P_k', 'precision at the k-th threshold'], ['R_k', 'recall at the k-th threshold'], ['R_0', '0']],
      notes: 'Random baseline AP ≈ positive rate = n₊ / n.',
    },
    metric: { range: '0 to 1 (random ≈ positive rate)', better: 'higher', misleading: 'Its value depends on prevalence: 0.3 may be excellent at 1% positives and poor at 30%, so never compare across datasets or read it on a 0.5-is-random scale.' },
    example: 'Same seven transactions as the ROC-AUC example, ranked: 0.9 (fraud), 0.8 (fraud), 0.7 (genuine), 0.4 (fraud)… Recall steps of 1/3 occur at precision 1/1, 2/2 and 3/4. AP = ⅓(1) + ⅓(1) + ⅓(0.75) = 0.917. A random ranking would score about 3/7 = 0.43.',
    code: String.raw`import numpy as np
from sklearn.metrics import average_precision_score

y = np.array([1, 1, 1, 0, 0, 0, 0])
s = np.array([0.9, 0.8, 0.4, 0.7, 0.3, 0.2, 0.1])
print("AP:", round(average_precision_score(y, s), 3))
print("Random baseline (positive rate):", round(y.mean(), 3))

rng = np.random.default_rng(42)
y_big = (rng.random(100_000) < 0.02).astype(int)          # 2% positives
print("AP of random scores:", round(average_precision_score(y_big, rng.random(100_000)), 3))`,
    output: 'AP: 0.917\nRandom baseline (positive rate): 0.429\nAP of random scores: ≈0.02 — equal to the positive rate, not 0.5.',
    pitfalls: ['Reading PR-AUC like ROC-AUC (0.5 is not random).', 'Mixing `auc(recall, precision)` (trapezoid) and `average_precision_score` in one comparison.'],
    related: ['pr-curve', 'roc-auc', 'precision', 'recall', 'class-distribution', 'dec-imbalance'],
    next: ['threshold-tuning', 'mcc'],
    nextText: 'Pick an operating threshold and report MCC/F1 at that point.',
  },

  'log-loss': {
    summary: 'Cross-entropy of predicted probabilities: heavily penalises confident wrong predictions; measures probability quality, not just ranking.',
    simple: 'Log loss looks at the probability the model assigned to the true class and takes −log of it. Saying 0.9 for something that happened costs little (0.105); saying 0.01 for something that happened costs a lot (4.6). A model that is confidently wrong is punished severely. Lower is better; a model that always predicts the base rate sets the baseline to beat.',
    why: 'When probabilities feed into decisions — expected loss = probability × amount, insurance pricing, ranking ads by expected clicks — you need them to be accurate, not just correctly ordered. Log loss is also the training loss of logistic regression and gradient boosting classifiers.',
    how: [
      'Get predicted probabilities for every class.',
      'Clip probabilities to [ε, 1 − ε] (e.g. ε = 1e-15) so that log(0) never occurs.',
      'For each row take −log of the probability assigned to the true class.',
      'Average over rows.',
      'Compare with the base-rate model: always predicting the positive rate p gives −[p log p + (1−p) log(1−p)].',
    ],
    whenToUse: ['Probabilities are used directly (risk scores, pricing, expected value)', 'Comparing calibrated models', 'Kaggle-style probability competitions', 'Monitoring probability quality over time'],
    whenToAvoid: ['Only rankings or hard decisions matter', 'Labels are noisy — a few confident "wrong" labels dominate', 'Explaining to non-technical audiences'],
    pros: ['Rewards honest, calibrated probabilities', 'Smooth and differentiable', 'Works for multiclass', 'Strict proper scoring rule'],
    cons: ['Unbounded — one confident mistake can dominate', 'Hard to interpret in absolute terms', 'Sensitive to label noise'],
    math: {
      formulas: [
        { label: 'Binary log loss', tex: String.raw`\mathcal{L}=-\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]` },
        { label: 'Clipping', tex: String.raw`p_i\leftarrow\min(\max(p_i,\varepsilon),\,1-\varepsilon)` },
      ],
      symbols: [['n', 'number of rows'], ['y_i', 'true label (0 or 1)'], ['p_i', 'predicted probability of class 1'], [String.raw`\varepsilon`, 'tiny constant such as 1e-15 to avoid ln(0)']],
      notes: String.raw`Multiclass: $-\frac1n\sum_i\sum_k y_{ik}\ln p_{ik}$. A 50/50 guess on balanced data costs $\ln 2\approx0.693$.`,
    },
    metric: { range: '0 to ∞ (0 = perfect)', better: 'lower', misleading: 'A single confidently wrong prediction (or mislabelled row) can dominate the average, and the absolute value depends on class balance, so it has no universal "good" threshold.' },
    example: 'Three insurance claims: claim 1 is fraud, model says 0.9 → −ln 0.9 = 0.105; claim 2 is genuine, model says 0.2 → −ln 0.8 = 0.223; claim 3 is fraud, model says 0.3 → −ln 0.3 = 1.204. Log loss = (0.105 + 0.223 + 1.204)/3 = 0.511. If claim 3 had been given 0.0 probability, clipping at 1e-15 would make its term 34.5.',
    code: String.raw`import numpy as np
from sklearn.metrics import log_loss

y = np.array([1, 0, 1])
p = np.array([0.9, 0.2, 0.3])
eps = 1e-15
pc = np.clip(p, eps, 1 - eps)
manual = -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
print("Manual log loss :", round(manual, 4))
print("sklearn log loss:", round(log_loss(y, p), 4))

p_bad = np.clip(np.array([0.9, 0.2, 0.0]), eps, 1 - eps)   # confident and wrong
print("With p=0 for a positive:", round(log_loss(y, p_bad), 2))`,
    output: 'Manual log loss : 0.5108\nsklearn log loss: 0.5108\nWith p=0 for a positive: 11.62',
    pitfalls: ['Passing hard labels instead of probabilities.', 'Not clipping when computing by hand — log(0) gives infinity.', 'Comparing log loss across datasets with different class balance.'],
    related: ['brier-score', 'model-calibration', 'roc-auc', 'loss-functions', 'logistic-regression'],
    next: ['brier-score', 'model-calibration'],
    nextText: 'Check calibration with the Brier score and a reliability curve.',
  },

  'brier-score': {
    summary: 'Mean squared difference between predicted probability and the actual 0/1 outcome; a bounded measure of probability accuracy.',
    simple: 'The Brier score is MSE for probabilities. If you predicted 0.7 and the event happened (1), the error is (1 − 0.7)² = 0.09. Average over all predictions. 0 is perfect, and unlike log loss it can never blow up — the worst single prediction costs 1.',
    why: 'You often want to check whether "70% risk" really means 70%. Brier combines calibration (are probabilities honest?) and refinement (do they separate classes?) into one bounded, easy-to-explain number.',
    how: [
      'Get predicted probabilities of the positive class.',
      'Subtract each from the true 0/1 label and square.',
      'Average the squares.',
      'Compare with the base-rate reference p(1 − p); the Brier skill score = 1 − Brier / reference.',
    ],
    whenToUse: ['Evaluating calibration of probabilities', 'Comparing probability forecasts (weather, credit risk)', 'When log loss is too sensitive to rare confident mistakes'],
    whenToAvoid: ['Very rare events — the score is tiny for everyone and differences are hard to read', 'Only rankings matter'],
    pros: ['Bounded 0–1', 'Easy to explain (squared probability error)', 'Strictly proper scoring rule', 'Robust to one confident mistake'],
    cons: ['Small values on rare events make comparisons tricky', 'Less sensitive to confident errors than log loss', 'Binary form only in sklearn'],
    math: {
      formulas: [{ label: 'Brier score', tex: String.raw`\mathrm{BS}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2` }],
      symbols: [['n', 'number of rows'], ['p_i', 'predicted probability of class 1'], ['y_i', 'true outcome (0 or 1)']],
      notes: 'Always predicting the base rate p gives BS = p(1 − p).',
    },
    metric: { range: '0 to 1', better: 'lower', misleading: 'On rare events every model gets a tiny score (predicting 0 for everything gives ≈ base rate), so absolute values look good even for useless models.' },
    example: 'Same three claims: (0.9 − 1)² = 0.01, (0.2 − 0)² = 0.04, (0.3 − 1)² = 0.49. Brier = 0.54 / 3 = 0.18. With base rate 2/3, the reference is (2/3)(1/3) = 0.222, so Brier skill = 1 − 0.18/0.222 = 0.19.',
    code: String.raw`import numpy as np
from sklearn.metrics import brier_score_loss

y = np.array([1, 0, 1])
p = np.array([0.9, 0.2, 0.3])
print("Manual Brier :", round(np.mean((p - y) ** 2), 4))
print("sklearn Brier:", round(brier_score_loss(y, p), 4))
ref = y.mean() * (1 - y.mean())
print("Brier skill score:", round(1 - brier_score_loss(y, p) / ref, 3))`,
    output: 'Manual Brier : 0.18\nsklearn Brier: 0.18\nBrier skill score: 0.19',
    pitfalls: ['Reading a small Brier score on rare events as "excellent".', 'Passing labels instead of probabilities.'],
    related: ['log-loss', 'model-calibration', 'mse', 'roc-auc'],
    next: ['model-calibration'],
    nextText: 'If the Brier score reveals poor calibration, calibrate the model.',
  },

  mcc: {
    summary: 'Matthews Correlation Coefficient: correlation between predicted and actual labels using all four confusion-matrix cells; robust on imbalanced data.',
    simple: 'MCC is a correlation between what the model predicted and what actually happened, ranging from −1 (always wrong) through 0 (no better than random) to +1 (perfect). Because it uses TP, TN, FP and FN together, it only scores high when the model does well on both the positive and the negative class. A model that predicts all negatives on 2% fraud gets MCC = 0, not 98%.',
    why: 'Accuracy is fooled by imbalance and F1 ignores true negatives. MCC is a single, symmetric score that stays honest regardless of class balance, which makes it a strong default for imbalanced binary problems.',
    how: [
      'Get TP, TN, FP, FN at the chosen threshold.',
      'Numerator: TP·TN − FP·FN (good diagonal minus bad off-diagonal).',
      'Denominator: square root of the product of the four marginal totals.',
      'Interpret like a correlation: > 0.5 strong, around 0 random, negative = worse than random.',
      'If any marginal total is 0 the formula is 0/0; sklearn returns 0.',
    ],
    whenToUse: ['Imbalanced binary classification', 'You want one symmetric score covering both classes', 'Comparing models at their chosen thresholds', 'Bioinformatics and medical studies'],
    whenToAvoid: ['Costs of FP and FN are known and very unequal (optimise expected cost)', 'Threshold-free comparison is needed (use PR-AUC)', 'Audiences unfamiliar with correlations'],
    pros: ['Uses all four cells', 'Symmetric: swapping class labels gives the same value', 'Honest on imbalanced data', 'Works for multiclass too'],
    cons: ['Less intuitive than precision/recall', 'Threshold-dependent', 'Undefined when a row or column of the matrix is empty'],
    math: {
      formulas: [{ label: 'MCC', tex: String.raw`\mathrm{MCC}=\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}` }],
      symbols: [['TP, TN', 'true positives / negatives'], ['FP, FN', 'false positives / negatives'], ['TP+FP', 'predicted positives'], ['TP+FN', 'actual positives']],
      notes: 'For binary labels MCC equals the Pearson correlation between the 0/1 prediction and 0/1 truth vectors.',
    },
    metric: { range: '−1 to 1 (0 = random)', better: 'higher', misleading: 'Still threshold-dependent and treats FP and FN symmetrically, so it can prefer a model that is worse for the business when one error type is much costlier.' },
    example: 'Fraud data: numerator = 15 × 970 − 10 × 5 = 14,500. Denominator = √(25 × 20 × 980 × 975) = √477,750,000 ≈ 21,857.5. MCC = 14,500 / 21,857.5 = 0.663. The flag-nothing model has MCC = 0 despite 98% accuracy.',
    code: FRAUD + String.raw`from sklearn.metrics import matthews_corrcoef, confusion_matrix

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
manual = (tp * tn - fp * fn) / np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
print("Manual MCC :", round(manual, 4))
print("sklearn MCC:", round(matthews_corrcoef(y_true, y_pred), 4))
print("Flag-nothing MCC:", matthews_corrcoef(y_true, np.zeros_like(y_true)))`,
    output: 'Manual MCC : 0.6634\nsklearn MCC: 0.6634\nFlag-nothing MCC: 0.0',
    pitfalls: ['Integer overflow when computing the denominator by hand with big counts — cast to float.', 'Comparing MCC of models at different thresholds without tuning each.'],
    related: ['f1-score', 'accuracy', 'balanced-accuracy', 'cohens-kappa', 'confusion-matrix', 'correlation'],
    next: ['balanced-accuracy', 'error-analysis'],
    nextText: 'Cross-check with balanced accuracy and look at the mistakes in error analysis.',
  },

  'cohens-kappa': {
    summary: 'Agreement between predictions and truth corrected for the agreement expected by chance; common for annotator agreement and ordinal labels.',
    simple: 'Cohen’s kappa asks how much better the model agrees with the true labels than two people randomly guessing with the same label frequencies would. κ = 1 is perfect agreement, κ = 0 is chance-level, negative is worse than chance. It is widely used to measure how consistently two human annotators label data, and the weighted version suits ordered classes like 1–5 star ratings.',
    why: 'Raw agreement (accuracy) looks high when one class dominates, simply by chance. Kappa subtracts that chance agreement so the score reflects genuine skill.',
    how: [
      'Compute observed agreement $p_o$ (= accuracy).',
      'Compute chance agreement $p_e$: for each class multiply the fraction of true labels and the fraction of predictions in that class, then sum.',
      'κ = (p_o − p_e) / (1 − p_e).',
      'For ordinal labels use `weights="linear"` or `"quadratic"` so near-misses are penalised less.',
      'Rough guide: 0.41–0.60 moderate, 0.61–0.80 substantial, > 0.80 almost perfect (Landis & Koch).',
    ],
    whenToUse: ['Measuring inter-annotator agreement when labelling data', 'Ordinal targets (weighted kappa)', 'Imbalanced multiclass problems as an accuracy alternative'],
    whenToAvoid: ['When you need a probability or ranking metric', 'Extremely skewed data — kappa can be low even with high agreement (kappa paradox)'],
    pros: ['Corrects for chance agreement', 'Weighted version handles ordinal classes', 'Standard for label-quality studies'],
    cons: ['Depends on class prevalence (kappa paradox)', 'Interpretation bands are arbitrary', 'Threshold-dependent'],
    math: {
      formulas: [
        { label: "Cohen's kappa", tex: String.raw`\kappa=\frac{p_o-p_e}{1-p_e}` },
        { label: 'Chance agreement', tex: String.raw`p_e=\sum_{k}\frac{n_{k}^{\text{true}}}{n}\cdot\frac{n_{k}^{\text{pred}}}{n}` },
      ],
      symbols: [['p_o', 'observed agreement (accuracy)'], ['p_e', 'agreement expected by chance'], [String.raw`n_k^{\text{true}}`, 'number of rows truly in class k'], [String.raw`n_k^{\text{pred}}`, 'number of rows predicted as class k'], ['n', 'total rows']],
    },
    metric: { range: '−1 to 1 (0 = chance)', better: 'higher', misleading: 'Depends strongly on class prevalence: with very skewed classes kappa can be low even when observed agreement is very high, and its "moderate/substantial" bands are arbitrary conventions.' },
    example: 'Fraud data: p_o = 0.985. Truth is 2% fraud, predictions 2.5% fraud, so p_e = 0.02 × 0.025 + 0.98 × 0.975 = 0.0005 + 0.9555 = 0.956. κ = (0.985 − 0.956)/(1 − 0.956) = 0.029/0.044 = 0.659 — "substantial", far less rosy than 98.5% accuracy.',
    code: FRAUD + String.raw`from sklearn.metrics import cohen_kappa_score

print("Kappa:", round(cohen_kappa_score(y_true, y_pred), 4))

# ordinal: two annotators rating reviews 1-5
a = [5, 4, 3, 5, 2, 1, 4, 3]
b = [4, 4, 3, 5, 1, 1, 5, 2]
print("Unweighted kappa:", round(cohen_kappa_score(a, b), 3))
print("Quadratic-weighted kappa:", round(cohen_kappa_score(a, b, weights="quadratic"), 3))`,
    output: 'Kappa: 0.6591\nUnweighted kappa: 0.373\nQuadratic-weighted kappa: 0.88 — near-miss ratings are penalised less.',
    pitfalls: ['Treating the Landis–Koch bands as universal truth.', 'Using unweighted kappa for ordinal ratings.'],
    related: ['accuracy', 'mcc', 'data-annotation-labeling', 'labeling-strategy', 'balanced-accuracy'],
    next: ['mcc', 'error-analysis'],
    nextText: 'Compare with MCC, and use kappa to check label quality if annotators disagree.',
  },

  'balanced-accuracy': {
    summary: 'The average of recall over all classes (binary: mean of sensitivity and specificity); a trivial majority-class model scores 0.5 in binary problems.',
    simple: 'Balanced accuracy computes the catch rate (recall) for each class separately and averages them, so every class counts equally regardless of size. In a binary problem it is (sensitivity + specificity)/2. A model that always predicts the majority class gets 0.5 in binary (1/K with K classes), which makes the score easy to read on imbalanced data.',
    why: 'It keeps the simplicity of accuracy but removes its biggest flaw — being dominated by the majority class.',
    how: [
      'Compute recall for each class (for binary: sensitivity for positives, specificity for negatives).',
      'Take the unweighted mean.',
      'Compare against 1/K (random or majority baseline with K classes).',
      'Optionally `adjusted=True` rescales so random = 0 and perfect = 1.',
    ],
    whenToUse: ['Imbalanced classification with a need for a simple score', 'All classes are equally important', 'Quick replacement for accuracy in reports'],
    whenToAvoid: ['Precision matters (it ignores false-alarm rate among alerts)', 'Class importance is unequal', 'You need threshold-free evaluation'],
    pros: ['Immune to majority-class domination', 'Simple to explain', 'Works for multiclass (= macro recall)'],
    cons: ['Ignores precision', 'Threshold-dependent', 'Treats all classes as equally important'],
    math: {
      formulas: [
        { label: 'Balanced accuracy (K classes)', tex: String.raw`\mathrm{BA}=\frac{1}{K}\sum_{k=1}^{K}\frac{TP_k}{TP_k+FN_k}` },
        { label: 'Binary case', tex: String.raw`\mathrm{BA}=\frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right)` },
      ],
      symbols: [['K', 'number of classes'], [String.raw`\frac{TP_k}{TP_k+FN_k}`, 'recall of class k']],
    },
    metric: { range: '0 to 1 (1/K = majority baseline)', better: 'higher', misleading: 'It ignores precision, so a model with many false alarms on a huge negative class can still score high.' },
    example: 'Fraud data: recall = 0.75, specificity = 0.9898, so BA = (0.75 + 0.9898)/2 = 0.870. The flag-nothing model gets (0 + 1)/2 = 0.5, clearly revealing it as useless.',
    code: FRAUD + String.raw`from sklearn.metrics import balanced_accuracy_score

print("Balanced accuracy:", round(balanced_accuracy_score(y_true, y_pred), 4))
print("Flag-nothing     :", balanced_accuracy_score(y_true, np.zeros_like(y_true)))`,
    output: 'Balanced accuracy: 0.8699\nFlag-nothing     : 0.5',
    pitfalls: ['Assuming high balanced accuracy means alerts are reliable — check precision.', 'Confusing it with weighted accuracy.'],
    related: ['accuracy', 'recall', 'specificity', 'metric-averaging', 'mcc'],
    next: ['mcc', 'error-analysis'],
    nextText: 'Use MCC to bring precision into the picture, then analyse errors.',
  },
};
