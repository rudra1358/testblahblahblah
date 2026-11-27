// Stage 3 — numerical feature scaling and distribution transformations.
export default {
  's3-num-scaling': {
    summary: 'Put numeric features on comparable scales (standardise, min-max, robust, max-abs, row-normalise, power/quantile) — but only for models that need it.',
    simple: "Scaling changes the units of each feature so that no feature dominates just because its numbers are bigger — salary in rupees (lakhs) versus years of experience (single digits). First decide **whether** your model needs scaling at all: distance-, gradient- and penalty-based models do; tree-based models do not. Then pick a scaler: StandardScaler as the default, MinMaxScaler for a fixed 0–1 range, RobustScaler with outliers, MaxAbsScaler for sparse data, Normalizer for per-row lengths, and Power/Quantile transformers when you also want to reshape skewed distributions. Every scaler learns its numbers on training data inside a Pipeline.",
    related: ['dec-need-scaling', 'sklearn-pipeline', 'column-transformer', 'gradient-descent', 'knn'],
    next: ['dec-need-scaling'],
  },

  'dec-need-scaling': {
    summary: 'Scale for distance-, gradient- and penalty-based models (KNN, SVM, logistic/ridge, PCA, K-Means); skip it for tree-based models.',
    simple: "Whether you need scaling depends entirely on how your model uses numbers. If it measures distances (KNN, K-Means, SVM with RBF kernel), adds penalties to coefficients (Ridge, Lasso, regularised logistic regression), finds directions of maximum variance (PCA), or trains with gradient descent (neural networks, SGD), then a feature measured in big units will dominate — scale it. Decision trees and their ensembles only ask “is x above this threshold?”, and any monotonic rescaling keeps the same order, so the splits and predictions are unchanged — scaling is unnecessary.",
    why: "Skipping scaling for a distance-based model can make it effectively ignore all features except the one with the largest numbers; adding scaling to a tree model costs time and complexity for nothing (and makes thresholds harder to read). Knowing which models care saves both kinds of mistakes.",
    how: [
      "Does the model compute distances or similarities between rows (KNN, K-Means, DBSCAN, SVM with RBF kernel)? → Scale.",
      "Does it penalise coefficient size (Ridge, Lasso, Elastic Net, logistic regression with the default L2 penalty)? → Scale, otherwise the penalty is unfair across features.",
      "Does it rely on variance or gradient descent (PCA, neural networks, SGDClassifier)? → Scale, for meaningful components and faster, stable convergence.",
      "Is it a tree or tree ensemble (Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, HistGradientBoosting)? → No scaling needed; continue to Stage 4.",
      "Plain unregularised OLS and Naive Bayes do not need scaling for predictions, but scaling can still help interpret coefficients and numerical stability.",
      "If you will compare several model families, put the scaler inside each model's pipeline (it does no harm to trees, it is just unnecessary).",
    ],
    example: "A telecom team compares KNN and Random Forest for churn using `monthly_charges` (₹200–₹2,500), `tenure_months` (1–72) and `complaints` (0–5). Unscaled, KNN's distances are almost purely `monthly_charges`, giving 0.64 AUC; with StandardScaler in the pipeline it reaches 0.78. The Random Forest scores 0.83 with or without scaling, so its pipeline skips the scaler.",
    code: String.raw`from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
print("Feature ranges (max):", X.max(axis=0).round(1)[:6], "...")   # proline is in the 1000s

for name, model in [("KNN", KNeighborsClassifier(n_neighbors=5)),
                    ("Decision tree", DecisionTreeClassifier(random_state=42))]:
    raw = cross_val_score(model, X, y, cv=5).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=5).mean()
    print(f"{name:13s} accuracy  unscaled = {raw:.3f}   scaled = {scaled:.3f}")`,
    output: "KNN jumps from about 0.69 accuracy unscaled (distances dominated by the large `proline` feature) to about 0.95 when StandardScaler is in the pipeline. The decision tree's accuracy (about 0.87) is identical with or without scaling, because rescaling does not change the order of values and therefore not the splits.",
    pitfalls: [
      "Forgetting to scale before KNN, SVM, K-Means or PCA — results silently depend on units.",
      "Scaling outside the pipeline and leaking test statistics into training.",
      "Believing trees need scaling and over-complicating the pipeline.",
    ],
    related: ['knn', 'svm', 'logistic-regression', 'pca', 'kmeans', 'decision-tree', 'random-forest'],
    next: ['dec-which-scaler', 's4'],
  },

  'dec-which-scaler': {
    summary: 'Choose a scaler by data shape: Standard (default), MinMax (bounded range), Robust (outliers), MaxAbs (sparse), Normalizer (per-row), Power/Quantile (skew).',
    simple: "All scalers make features comparable, but they make different promises. StandardScaler gives mean 0 and standard deviation 1. MinMaxScaler squeezes values into 0–1. RobustScaler centres on the median and divides by the IQR, so outliers do not distort it. MaxAbsScaler divides by the largest absolute value and keeps zeros as zeros (vital for sparse data). Normalizer works on rows, not columns, making each row length 1. PowerTransformer and QuantileTransformer also change the shape of the distribution, which helps with strongly skewed features.",
    why: "The wrong scaler can quietly undo its purpose: one outlier makes MinMaxScaler squash every other value near 0; StandardScaler destroys sparsity by subtracting the mean from millions of zeros; Normalizer applied by mistake mixes information across features. Matching scaler to data avoids these traps.",
    how: [
      "Roughly bell-shaped features and no special constraints? → StandardScaler (the default for most linear models, SVMs, PCA).",
      "Need values in a fixed range such as [0, 1] (neural-network inputs, image pixels, some distance metrics) and few outliers? → MinMaxScaler.",
      "Many outliers you want to keep? → RobustScaler (median and IQR).",
      "Sparse matrices (one-hot, TF-IDF, counts) where zeros must stay zero? → MaxAbsScaler.",
      "Each **row** should have unit length because only proportions/direction matter (text vectors, cosine similarity)? → Normalizer.",
      "Strongly skewed features and you want them Gaussian-like? → PowerTransformer (Yeo-Johnson / Box-Cox).",
      "Arbitrary or multi-modal shapes, or heavy outliers, and you are happy to keep only the rank order? → QuantileTransformer (uniform or normal output).",
      "Unsure? Try two or three candidates in the Pipeline and compare with cross-validation.",
    ],
    example: "An NBFC builds a logistic-regression scorecard. `age` is roughly normal → StandardScaler. `loan_amount` is right-skewed with a few ₹1 crore loans → PowerTransformer. `num_bounced_cheques` has extreme values for a few customers → RobustScaler. One-hot city columns are left as 0/1. A ColumnTransformer applies each scaler to its own columns, and CV shows a 2-point Gini gain over StandardScaler-everywhere.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.preprocessing import (MaxAbsScaler, MinMaxScaler, PowerTransformer,
                                   QuantileTransformer, RobustScaler, StandardScaler)

rng = np.random.default_rng(42)
x = np.append(rng.lognormal(10, 0.6, 999), 5_000_000).reshape(-1, 1)   # incomes + one outlier

scalers = {
    "Standard": StandardScaler(), "MinMax": MinMaxScaler(), "Robust": RobustScaler(),
    "MaxAbs": MaxAbsScaler(), "Power (YJ)": PowerTransformer(),
    "Quantile->normal": QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42),
}
rows = []
for name, sc in scalers.items():
    z = sc.fit_transform(x).ravel()
    rows.append([name, np.percentile(z, 5), np.median(z), np.percentile(z, 95), z.max()])
print(pd.DataFrame(rows, columns=["scaler", "p5", "median", "p95", "max"]).round(3).to_string(index=False))`,
    output: "A table of where the typical values (5th–95th percentile) and the single outlier end up. MinMax and MaxAbs squash 90% of incomes into a tiny sliver near 0 because the outlier sets the range; Standard also compresses them; Robust spreads typical values sensibly but leaves the outlier huge; Power and Quantile produce a well-spread, roughly normal shape with the outlier tamed.",
    pitfalls: [
      "Using MinMaxScaler on data with outliers.",
      "Using StandardScaler (with centring) on sparse matrices — it densifies or errors.",
      "Confusing Normalizer (row-wise) with a column scaler.",
    ],
    related: ['standard-scaler', 'minmax-scaler', 'robust-scaler', 'maxabs-scaler', 'normalizer', 'power-transformer', 'quantile-transformer'],
    next: ['standard-scaler', 'robust-scaler', 'minmax-scaler'],
  },

  'standard-scaler': {
    summary: 'Standardise each feature to mean 0 and standard deviation 1 using training statistics: z = (x − μ)/σ.',
    simple: "StandardScaler subtracts each feature's training mean and divides by its training standard deviation. Afterwards a value of 0 means “average” and 1 means “one standard deviation above average”, whatever the original units. This puts rupees, kilograms and counts on a common footing, which is what distance-, penalty- and gradient-based models need. It is the default scaler for most scikit-learn work.",
    why: "Without standardisation, features with large numeric ranges dominate distances (KNN, K-Means, SVM), receive unfairly small penalties in Ridge/Lasso/logistic regression, distort PCA components, and slow down gradient-descent training. Standardising removes the arbitrary effect of units.",
    how: [
      "`fit` on training data computes each column's mean μ and standard deviation σ (population formula, ddof = 0) and stores them in `mean_` and `scale_`.",
      "`transform` computes z = (x − μ)/σ using those stored values — for train, validation, test and production alike.",
      "NaNs are ignored when fitting and kept as NaN, so the scaler may sit before or after an imputer.",
      "Columns with σ = 0 (constant) are left unscaled to avoid division by zero.",
      "Place it inside a Pipeline (or the numeric branch of a ColumnTransformer) before the model.",
      "On sparse input use `with_mean=False` to avoid destroying sparsity.",
    ],
    whenToUse: [
      "KNN, SVM, logistic regression, Ridge/Lasso/Elastic Net, PCA, LDA, K-Means, neural networks, SGD models.",
      "Roughly symmetric features without extreme outliers.",
      "When you want coefficients that are comparable in size (“effect of one standard deviation”).",
    ],
    whenToAvoid: [
      "Tree-based models — unnecessary.",
      "Features with heavy outliers (use RobustScaler, or transform first).",
      "Sparse matrices with centring (use `with_mean=False` or MaxAbsScaler).",
      "When a bounded range like [0, 1] is required.",
    ],
    pros: [
      "Simple, fast, widely expected default.",
      "Makes coefficients and penalties comparable across features.",
      "Improves convergence of gradient-based solvers.",
    ],
    cons: [
      "Mean and σ are sensitive to outliers.",
      "Does not change the distribution's shape (skew stays).",
      "Output is unbounded.",
    ],
    math: {
      formulas: [
        { label: 'Standardisation', tex: String.raw`z=\frac{x-\mu}{\sigma}` },
        { label: 'Training statistics', tex: String.raw`\mu=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad \sigma=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2}` },
      ],
      symbols: [['x', 'original feature value'], [String.raw`\mu`, 'training mean of the feature'], [String.raw`\sigma`, 'training standard deviation (ddof = 0)'], ['n', 'number of training rows']],
      notes: 'On the test set the transformed mean and std are close to, but not exactly, 0 and 1 — that is expected and correct.',
    },
    example: "A hospital uses KNN to find patients similar to a new admission based on age (20–90), systolic BP (90–200 mmHg) and creatinine (0.5–5 mg/dL). Unscaled, BP differences of 30 mmHg swamp creatinine differences that matter clinically. After StandardScaler (fitted on the training cohort), each feature contributes in units of its own variability and the retrieved “similar patients” make sense to doctors.",
    code: String.raw`import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
pipe.fit(X_train, y_train)                                  # mu and sigma from TRAIN only
scaler = pipe[0]
print("Learned means (first 3):", scaler.mean_[:3].round(2))
print("Learned stds  (first 3):", scaler.scale_[:3].round(2))

Z_test = scaler.transform(X_test)
print("Test means after scaling (first 3):", Z_test.mean(axis=0)[:3].round(2), "- close to 0, not exactly")
print(f"Test accuracy with scaling   : {pipe.score(X_test, y_test):.3f}")
raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print(f"Test accuracy without scaling: {raw.score(X_test, y_test):.3f}")
print(f"5-fold CV accuracy (pipeline): {cross_val_score(pipe, X, y, cv=5).mean():.3f}")`,
    output: "Prints the training means and standard deviations stored by the scaler, shows that the test set's scaled means are near (not exactly) 0, and compares KNN test accuracy with scaling (about 0.93) against without (about 0.78). The CV score re-fits the scaler inside each fold.",
    pitfalls: [
      "`StandardScaler().fit_transform(X)` on the full data before splitting (leakage).",
      "Calling `fit_transform` on the test set instead of `transform`.",
      "Assuming standardisation makes data normal — it only shifts and rescales; skew remains.",
    ],
    related: ['dec-which-scaler', 'robust-scaler', 'minmax-scaler', 'z-score-method', 'variance-std', 'knn', 'pca'],
    next: ['power-transformer', 's4'],
    nextText: "If features are also strongly skewed, consider a PowerTransformer; otherwise scaling is done and Stage 4 (feature engineering) follows.",
  },

  'minmax-scaler': {
    summary: 'Rescale each feature linearly to a fixed range, usually [0, 1]: x′ = (x − min)/(max − min) using training min and max.',
    simple: "MinMaxScaler maps the smallest training value of a feature to 0 and the largest to 1, with everything else placed proportionally in between. It is useful when an algorithm or a downstream system expects bounded inputs, such as neural networks, image pixels or a 0–100 score. Its weakness is outliers: a single extreme value defines the maximum, squeezing all normal values into a tiny part of the range. Test values outside the training range map outside [0, 1] unless you set `clip=True`.",
    why: "Some models and systems want inputs in a known, bounded range, and min-max scaling preserves the exact shape and zeros-at-the-minimum of the original distribution. It is also intuitive to explain (“0 = lowest seen, 1 = highest seen”).",
    how: [
      "`fit` on training data stores each column's minimum and maximum (`data_min_`, `data_max_`).",
      "`transform` applies x′ = (x − min)/(max − min), then stretches to `feature_range` (default (0, 1)).",
      "New data beyond the training range produces values below 0 or above 1; `clip=True` forces them to the bounds.",
      "Cap or winsorize outliers first if they exist, or use RobustScaler instead.",
      "Use it inside the Pipeline before the model.",
    ],
    whenToUse: [
      "Neural networks and other models that like bounded inputs.",
      "Features with natural bounds (percentages, pixel intensities 0–255, ratings).",
      "When you need a fixed output range for a score or a visualisation.",
      "KNN with features that have known min/max and no outliers.",
    ],
    whenToAvoid: [
      "Data with outliers — use RobustScaler or cap first.",
      "Production data that drifts beyond the training range (consider `clip=True` and monitoring).",
      "Tree-based models — unnecessary.",
    ],
    pros: [
      "Bounded, intuitive output range.",
      "Preserves the shape of the distribution and relative distances.",
      "Keeps zeros at zero if the minimum is 0 (useful for some sparse-ish data).",
    ],
    cons: [
      "Very sensitive to outliers.",
      "Unseen extremes map outside the range.",
      "Does not centre the data (mean is not 0).",
    ],
    math: {
      formulas: [
        { label: 'Min-max scaling to [0, 1]', tex: String.raw`x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}}` },
        { label: 'General range [a, b]', tex: String.raw`x''=a+x'\,(b-a)` },
      ],
      symbols: [[String.raw`x_{\min}, x_{\max}`, 'training minimum and maximum of the feature'], ['a, b', 'target range (feature_range), default 0 and 1']],
    },
    example: "A logistics company feeds `parcel_weight_kg` (0.1–30) and `distance_km` (1–2,000) into a small neural network that predicts delivery delay. MinMaxScaler maps both to [0, 1] using training min/max. When a 45 kg industrial parcel arrives in production, it maps to 1.5 — so the team sets `clip=True` and adds a drift alert for weights above the training maximum.",
    code: String.raw`import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

rng = np.random.default_rng(42)
weight = rng.uniform(0.1, 30, 500).reshape(-1, 1)          # parcel weight, kg
train, test = train_test_split(weight, test_size=0.2, random_state=42)

scaler = MinMaxScaler().fit(train)
print(f"Training min/max: {scaler.data_min_[0]:.2f} / {scaler.data_max_[0]:.2f}")
new = np.array([[0.1], [15.0], [30.0], [45.0]])            # 45 kg was never seen in training
print("Scaled new parcels           :", scaler.transform(new).ravel().round(3))
print("With clip=True               :", MinMaxScaler(clip=True).fit(train).transform(new).ravel().round(3))

# The outlier problem
with_outlier = np.vstack([train, [[400.0]]])               # one mis-keyed 400 kg parcel
squeezed = MinMaxScaler().fit_transform(with_outlier)
print(f"95% of parcels now lie below {np.percentile(squeezed, 95):.3f} after one outlier")`,
    output: "The training range is about 0.3–30 kg; a 15 kg parcel maps to about 0.5, and the unseen 45 kg parcel maps to about 1.5 (outside [0, 1]) unless `clip=True`, which caps it at 1.0. Adding one 400 kg typo squeezes 95% of parcels below about 0.07 — the classic outlier weakness.",
    pitfalls: [
      "Fitting on all data so the test maximum leaks into training.",
      "Using it when outliers exist — everything else gets compressed.",
      "Assuming outputs are always within [0, 1] in production.",
    ],
    related: ['dec-which-scaler', 'standard-scaler', 'robust-scaler', 'capping', 'maxabs-scaler'],
    next: ['standard-scaler', 's4'],
    nextText: "Compare with StandardScaler if bounds are not essential; then move on to feature engineering.",
  },

  'robust-scaler': {
    summary: 'Centre on the median and divide by the IQR — scaling that ignores outliers: x′ = (x − median)/(Q3 − Q1).',
    simple: "RobustScaler works like StandardScaler but uses statistics that outliers cannot move: it subtracts the training median and divides by the interquartile range (the spread of the middle 50%). Typical values therefore end up in a sensible range around 0 even if a few extreme values exist. Important: it does **not** remove or shrink the outliers themselves — they stay far away, just on a new scale.",
    why: "With outliers, the mean and standard deviation are pulled toward the extremes, so StandardScaler squashes the bulk of the data; MinMaxScaler is even worse. Robust statistics keep the bulk of the data well spread, which is what distance- and penalty-based models need when you have decided to keep outliers.",
    how: [
      "`fit` on training data computes each column's median (`center_`) and IQR = Q3 − Q1 (`scale_`); `quantile_range` defaults to (25.0, 75.0).",
      "`transform` applies x′ = (x − median)/IQR.",
      "Outliers remain large in absolute terms; combine with capping or a model with a robust loss if they still hurt.",
      "Use `with_centering=False` for sparse data.",
      "Put it in the Pipeline in place of StandardScaler for outlier-heavy columns.",
    ],
    whenToUse: [
      "Features with many real outliers you want to keep (transaction amounts, claim sizes, sensor spikes).",
      "Linear models, SVM, KNN when StandardScaler is visibly distorted by extremes.",
      "As part of a broader robust approach (with Huber loss, median imputation).",
    ],
    whenToAvoid: [
      "When you need a bounded range (outliers still produce large values).",
      "Clean, roughly normal data — StandardScaler is equivalent and more familiar.",
      "Columns where IQR = 0 (most values identical).",
    ],
    pros: [
      "Not distorted by outliers.",
      "Keeps typical values well spread.",
      "Drop-in replacement for StandardScaler.",
    ],
    cons: [
      "Does not deal with the outliers themselves.",
      "Output not unit-variance in a strict sense.",
      "Less effective when the middle 50% is very narrow.",
    ],
    math: {
      formulas: [{ label: 'Robust scaling', tex: String.raw`x'=\frac{x-\tilde{x}}{Q_3-Q_1}` }],
      symbols: [[String.raw`\tilde{x}`, 'training median'], [String.raw`Q_1, Q_3`, '25th and 75th training percentiles']],
    },
    example: "A UPI payments company scores merchant risk with logistic regression. Daily transaction value is ₹5,000–₹50,000 for most merchants but ₹5 crore for a few large billers. With StandardScaler, 98% of merchants end up within ±0.05 of each other; with RobustScaler, typical merchants spread over roughly −1 to +2, and the coefficient on transaction value becomes meaningful.",
    code: String.raw`import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

rng = np.random.default_rng(42)
daily_value = rng.lognormal(10, 0.5, 1000)                 # ₹ per merchant per day
daily_value[:20] = rng.uniform(2e7, 5e7, 20)               # a few huge billers (real)
X_train, X_test = train_test_split(daily_value.reshape(-1, 1), test_size=0.2, random_state=42)

for sc in [StandardScaler(), RobustScaler()]:
    z = sc.fit(X_train).transform(X_test).ravel()
    typical = np.percentile(z, [5, 50, 95])
    print(f"{type(sc).__name__:15s} test 5/50/95th pct = {typical.round(3)}   max = {z.max():.1f}")

rs = RobustScaler().fit(X_train)
print(f"Robust centre (median) = ₹{rs.center_[0]:,.0f}, scale (IQR) = ₹{rs.scale_[0]:,.0f}")`,
    output: "With StandardScaler the 5th–95th percentile of typical merchants lies in a tiny band (around −0.15 to −0.14) because the huge billers inflate σ. RobustScaler spreads them over roughly −0.9 to +1.9 around 0. In both cases the billers remain extreme (large max) — RobustScaler does not remove outliers. The learned median and IQR (in ₹) are printed.",
    pitfalls: [
      "Expecting RobustScaler to cap outliers.",
      "Fitting it on all data instead of training data.",
      "Using it on near-constant columns where the IQR is 0.",
    ],
    related: ['robust-methods', 'standard-scaler', 'iqr-method', 'capping', 'dec-which-scaler'],
    next: ['power-transformer', 's4'],
    nextText: "If the column is skewed as well as outlier-prone, a PowerTransformer may do both jobs; otherwise move on to Stage 4.",
  },

  'maxabs-scaler': {
    summary: 'Divide each feature by its maximum absolute training value, mapping to [−1, 1] while keeping zeros as zeros — ideal for sparse data.',
    simple: "MaxAbsScaler divides every value in a column by the largest absolute value seen in training. Positive data lands in [0, 1], mixed-sign data in [−1, 1]. Because it never subtracts anything, zeros stay exactly zero, so a sparse matrix (mostly zeros, as from TF-IDF or one-hot encoding) stays sparse and memory-efficient.",
    why: "StandardScaler would subtract the mean from every zero, turning a sparse matrix with 0.1% non-zeros into a dense one that may not fit in memory (scikit-learn refuses to centre sparse input for this reason). MaxAbsScaler scales without centring, so it is the safe choice for sparse features feeding linear models.",
    how: [
      "`fit` stores each column's maximum absolute training value (`max_abs_`).",
      "`transform` computes x′ = x / max|x|; zeros remain zeros.",
      "Works directly on SciPy sparse matrices.",
      "Like MinMaxScaler, it is sensitive to outliers (one huge value sets the divisor).",
      "Use inside a Pipeline after a vectoriser or encoder and before a linear model.",
    ],
    whenToUse: [
      "Sparse matrices: bag-of-words counts, TF-IDF, one-hot features mixed with counts.",
      "Data already centred at zero where you only need to fix the scale.",
      "Linear models (logistic regression, linear SVM, SGD) on high-dimensional sparse input.",
    ],
    whenToAvoid: [
      "Dense data with outliers (use RobustScaler).",
      "When centring matters (e.g. PCA on dense data).",
      "Tree-based models.",
    ],
    pros: [
      "Preserves sparsity and zeros.",
      "Simple and fast; bounded output.",
      "No centring, so safe for huge sparse matrices.",
    ],
    cons: [
      "Sensitive to outliers.",
      "Does not centre the data.",
      "Unseen larger values exceed ±1.",
    ],
    math: {
      formulas: [{ label: 'Max-abs scaling', tex: String.raw`x'=\frac{x}{\max_i|x_i|}` }],
      symbols: [[String.raw`\max_i|x_i|`, 'largest absolute value of the feature in the training data']],
    },
    example: "A customer-support team classifies 2 lakh tickets with word counts (50,000 vocabulary columns, 99.8% zeros) plus two numeric features (ticket length, number of attachments). MaxAbsScaler brings the numeric columns to [0, 1] alongside the counts without densifying the 20 GB-if-dense matrix, and a linear SVM trains in under a minute.",
    code: String.raw`import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

tickets = ["refund not received", "app crashes on login", "refund for cancelled order",
           "login otp not received", "order delayed again", "app crashes after update"]
labels = [1, 0, 1, 0, 1, 0]                                # 1 = payments team, 0 = tech team

X = CountVectorizer().fit_transform(tickets)               # SciPy sparse matrix
print(f"Shape {X.shape}, non-zeros {X.nnz} ({X.nnz / np.prod(X.shape):.0%} dense)")

X_scaled = MaxAbsScaler().fit_transform(X)
print("Still sparse after MaxAbsScaler:", type(X_scaled).__name__, "| non-zeros:", X_scaled.nnz)

try:
    StandardScaler().fit(X)                                # centring would densify
except ValueError as e:
    print("StandardScaler on sparse input:", str(e)[:60], "...")

pipe = make_pipeline(CountVectorizer(), MaxAbsScaler(), LogisticRegression()).fit(tickets, labels)
print("Prediction for 'refund still not received':", pipe.predict(["refund still not received"]))`,
    output: "The count matrix is sparse; after MaxAbsScaler it is still a sparse matrix with the same number of non-zeros. StandardScaler refuses sparse input with a message suggesting `with_mean=False`. The final pipeline routes the new refund ticket to the payments team (1).",
    pitfalls: [
      "Using StandardScaler with centring on sparse matrices.",
      "Assuming MaxAbsScaler handles outliers — one extreme count sets the scale.",
      "Fitting the vectoriser and scaler outside the pipeline on all documents.",
    ],
    related: ['dec-which-scaler', 'minmax-scaler', 'tf-idf', 'bag-of-words', 'one-hot-encoding'],
    next: ['s4'],
    nextText: "Scaled sparse features are ready for feature engineering and selection in Stage 4.",
  },

  'normalizer': {
    summary: 'Rescale each ROW (not column) to unit length, so only the proportions within a row matter — the basis of cosine similarity.',
    simple: "Normalizer is different from every other scaler: it works across a row instead of down a column. Each sample's vector of feature values is divided by its own length (L2 norm by default), so every row ends up with length 1. Two customers who split their spending 50% groceries / 30% fashion / 20% electronics look identical after normalisation, whether they spent ₹10,000 or ₹1,00,000. It has nothing to learn from training data — each row is processed on its own.",
    why: "In some problems the overall magnitude of a row is a nuisance: a long document has more words than a short one, a big customer spends more in every category. If you care about the **pattern** rather than the size, normalising rows removes magnitude, and the dot product of two normalised rows becomes their cosine similarity.",
    how: [
      "For each row x, compute its norm: L2 = √(Σ x_j²) by default (`norm='l1'` or `'max'` are alternatives).",
      "Divide every value in the row by that norm, so the row's norm becomes 1.",
      "`fit` learns nothing (it is stateless); `transform` handles each row independently, so it cannot leak.",
      "It still belongs in the Pipeline so the same transformation runs at prediction time.",
      "Usually combined with KNN, clustering or linear models on text-like or composition data.",
    ],
    whenToUse: [
      "Text vectors (counts, TF-IDF) and embeddings compared with cosine similarity.",
      "Composition/profile data where shares matter more than totals (spend mix, time allocation).",
      "KNN or K-Means where direction, not magnitude, defines similarity.",
    ],
    whenToAvoid: [
      "Ordinary tabular features measured in different units (age, income, BP) — mixing them in one row norm is meaningless; use a column scaler.",
      "When row magnitude is informative (total spend predicts churn) — keep it as a separate feature.",
      "Tree-based models.",
    ],
    pros: [
      "Removes per-row magnitude; enables cosine similarity via dot products.",
      "Stateless — no leakage risk.",
      "Works on sparse data.",
    ],
    cons: [
      "Discards the row's overall size (unless kept separately).",
      "Mixes features across units if misused on ordinary tables.",
      "Rows of all zeros stay zero (undefined direction).",
    ],
    math: {
      formulas: [
        { label: 'L2 row normalisation', tex: String.raw`\mathbf{x}'=\frac{\mathbf{x}}{\lVert\mathbf{x}\rVert_2},\qquad \lVert\mathbf{x}\rVert_2=\sqrt{\sum_{j=1}^{p}x_j^2}` },
        { label: 'Cosine similarity', tex: String.raw`\cos(\mathbf{a},\mathbf{b})=\mathbf{a}'\cdot\mathbf{b}'` },
      ],
      symbols: [[String.raw`\mathbf{x}`, 'one row (sample) with p features'], [String.raw`\lVert\mathbf{x}\rVert_2`, 'its Euclidean length'], [String.raw`\mathbf{a}',\mathbf{b}'`, 'two normalised rows']],
    },
    example: "A fashion e-commerce site segments 3 lakh customers by spend share across 12 categories. Without row normalisation, K-Means simply separates big spenders from small spenders. After Normalizer, clusters reflect taste — “ethnic-wear lovers”, “sportswear regulars”, “beauty-first shoppers” — and total spend is kept as a separate column for the marketing team.",
    code: String.raw`import numpy as np
from sklearn.preprocessing import Normalizer

# Spend (₹) on groceries, fashion, electronics
customers = np.array([
    [5000, 3000, 2000],        # A: small spender, 50/30/20 mix
    [50000, 30000, 20000],     # B: big spender, same 50/30/20 mix
    [1000, 1000, 48000],       # C: electronics-heavy
], dtype=float)

norm = Normalizer(norm="l2")
X = norm.fit_transform(customers)      # fit learns nothing: each row is handled alone
print("Normalised rows:\n", X.round(3))
print("Row lengths:", np.linalg.norm(X, axis=1).round(3))

cos = X @ X.T                          # dot products of unit rows = cosine similarity
print("Cosine similarity A-B:", cos[0, 1].round(3), "| A-C:", cos[0, 2].round(3))
print("Raw Euclidean distance A-B:", np.linalg.norm(customers[0] - customers[1]).round(0))`,
    output: "Customers A and B become identical rows (similarity 1.0) because they have the same spending mix, while C is very different (similarity about 0.35). Every row has length 1. The raw Euclidean distance between A and B is large (about ₹55,000), showing how unnormalised distances would separate them purely by size.",
    pitfalls: [
      "Using Normalizer when you meant StandardScaler (column-wise) — a very common mix-up.",
      "Applying it to ordinary mixed-unit tabular features.",
      "Throwing away total magnitude when it is predictive.",
    ],
    related: ['dec-which-scaler', 'tf-idf', 'norms', 'dot-product', 'kmeans', 'knn'],
    next: ['s4'],
    nextText: "With rows normalised, continue to feature engineering and selection.",
  },

  'quantile-transformer': {
    summary: 'Map each feature through its training CDF to a uniform or normal distribution — rank-based, so it tames any shape and any outlier.',
    simple: "QuantileTransformer replaces each value by its percentile rank in the training data (that gives a uniform 0–1 distribution) and, optionally, converts that rank into the matching value of a standard normal distribution. Whatever the original shape — skewed, bimodal, full of outliers — the output has the target shape. The price is that only the order of values is kept; how far apart two values were is lost.",
    why: "Some features are so oddly shaped (long tails, spikes, several humps) that log or power transforms cannot fix them, and some models (linear models, Gaussian assumptions, neural networks) work better with well-behaved inputs. A rank-based transform also neutralises outliers completely, because the most extreme value simply becomes the top percentile.",
    how: [
      "`fit` computes `n_quantiles` (default 1,000, must not exceed the number of training rows) quantiles of each training column — an estimate of its CDF F̂.",
      "`transform` maps each value x to F̂(x) by linear interpolation between stored quantiles → uniform [0, 1].",
      "With `output_distribution='normal'`, it then applies the inverse standard-normal CDF Φ⁻¹ to get a Gaussian shape.",
      "Values outside the training range are clipped to the extreme quantiles.",
      "Use it inside the Pipeline; set `random_state` because large datasets are subsampled (`subsample`) to estimate quantiles.",
    ],
    whenToUse: [
      "Features with odd, multi-modal or extremely heavy-tailed distributions.",
      "Many outliers that you want neutralised without removing rows.",
      "Models that benefit from Gaussian-like inputs when Box-Cox/Yeo-Johnson are not enough.",
    ],
    whenToAvoid: [
      "When distances between values carry meaning (a ₹1 crore vs ₹10 crore gap becomes one percentile step).",
      "Small datasets — the CDF estimate is noisy and overfits.",
      "Tree-based models (they already only use ranks).",
    ],
    pros: [
      "Handles any distribution shape.",
      "Completely robust to outliers.",
      "Output distribution is controlled exactly.",
    ],
    cons: [
      "Non-linear and distorts distances and correlations.",
      "Can overfit the training distribution on small data.",
      "Less interpretable; unseen extremes are clipped.",
    ],
    math: {
      formulas: [
        { label: 'Uniform output', tex: String.raw`u=\hat{F}(x)\in[0,1]` },
        { label: 'Normal output', tex: String.raw`z=\Phi^{-1}\!\big(\hat{F}(x)\big)` },
      ],
      symbols: [[String.raw`\hat{F}`, 'empirical CDF of the feature estimated from training quantiles'], [String.raw`\Phi^{-1}`, 'inverse CDF (quantile function) of the standard normal distribution']],
    },
    example: "A gaming company predicts in-app purchase propensity. `sessions_last_30d` is a spike at 0–2 plus a long tail up to 900 for bots and power users, and `coins_balance` is bimodal. A log transform still leaves both badly shaped; QuantileTransformer with normal output gives both a clean bell shape, and the logistic-regression model's AUC improves by 2 points over standardised raw features.",
    code: String.raw`import numpy as np
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

rng = np.random.default_rng(42)
minutes = np.concatenate([rng.lognormal(2, 0.5, 1500), rng.lognormal(5, 1, 500)]).reshape(-1, 1)  # two humps + long tail
X_train, X_test = train_test_split(minutes, test_size=0.25, random_state=42)

qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)
qt.fit(X_train)                                            # CDF learned on TRAIN only
Z = qt.transform(X_test)
print(f"Skewness before: {skew(X_test.ravel()):.2f}   after: {skew(Z.ravel()):.2f}")
new = np.array([[1.0], [8.0], [150.0], [100000.0]])        # 100000 is far beyond training
print("New values mapped to:", qt.transform(new).ravel().round(2))
print("Uniform output for same values:",
      QuantileTransformer(n_quantiles=500, random_state=42).fit(X_train).transform(new).ravel().round(3))`,
    output: "Test-set skewness of weekly minutes played falls from about 8 to about −0.3. A value of 1 minute (below anything seen in training) is clipped to the bottom (−5.2), a typical 8 minutes maps near the middle, 150 minutes to a high score, and the never-seen 100,000 minutes is clipped to the same maximum (about 5.2 in normal output, 1.0 in uniform output) as the largest training value — ranks, not distances, are preserved.",
    pitfalls: [
      "Setting `n_quantiles` larger than the number of training rows (scikit-learn warns and reduces it).",
      "Expecting it to spread heavily tied values (e.g. 40% zeros): all ties map to the same output, leaving a spike.",
      "Fitting on the full dataset before CV.",
      "Expecting extreme new values to stay extreme — they are clipped.",
    ],
    related: ['power-transformer', 'dec-which-scaler', 'normal-distribution', 'probability-distributions', 'distribution-analysis'],
    next: ['s3-num-transform', 's4'],
    nextText: "For simpler, more interpretable shape fixes, see the distribution transformations; otherwise continue to Stage 4.",
  },

  'power-transformer': {
    summary: 'Learn a Box-Cox or Yeo-Johnson power λ per feature by maximum likelihood to make it Gaussian-like, then standardise.',
    simple: "PowerTransformer finds, for each feature, the power transformation that makes it look most like a normal (bell-shaped) distribution, and applies it. A λ (lambda) near 0 behaves like a log, 0.5 like a square root, 1 like “no change”. Yeo-Johnson (the default) works with zero and negative values; Box-Cox requires strictly positive values. By default it also standardises the result to mean 0, standard deviation 1, so it doubles as a scaler.",
    why: "Linear models, LDA, Gaussian Naive Bayes and many statistical tests work best with roughly symmetric, normal-ish features, and heavy skew lets a few large values dominate. Picking the right transform by hand (log? square root?) for dozens of columns is tedious; PowerTransformer estimates the best λ for each column automatically from training data.",
    how: [
      "Choose `method='yeo-johnson'` (default; any real values) or `'box-cox'` (strictly positive only).",
      "`fit` estimates one λ per column by maximum likelihood on training data (`lambdas_`).",
      "`transform` applies the power formula with that λ.",
      "With `standardize=True` (default), it then rescales to zero mean and unit variance using training statistics.",
      "`inverse_transform` recovers original units (useful for a transformed target).",
      "Put it inside the Pipeline / numeric ColumnTransformer branch; no separate StandardScaler needed.",
    ],
    whenToUse: [
      "Skewed numeric features for linear models, SVMs, KNN, neural networks.",
      "Many columns with different degrees of skew — automatic λ per column.",
      "Features with zeros or negatives (Yeo-Johnson).",
    ],
    whenToAvoid: [
      "Tree-based models (monotonic transforms do not change their splits).",
      "When you need a simple, explainable transform for stakeholders (a plain log may be clearer).",
      "Multi-modal distributions — no power can make them normal (use QuantileTransformer).",
    ],
    pros: [
      "Data-driven, per-column choice of transform.",
      "Handles zeros and negatives with Yeo-Johnson.",
      "Built-in standardisation and inverse transform.",
    ],
    cons: [
      "λ estimates can be unstable on small samples or with outliers.",
      "Transformed values are harder to interpret.",
      "Cannot fix multi-modal shapes.",
    ],
    math: {
      formulas: [
        { label: 'Box-Cox (x > 0)', tex: String.raw`x^{(\lambda)}=\begin{cases}\dfrac{x^{\lambda}-1}{\lambda} & \lambda\neq0\\[6pt]\ln x & \lambda=0\end{cases}` },
        { label: 'λ chosen by maximum likelihood', tex: String.raw`\hat\lambda=\arg\max_{\lambda}\ \log L\big(\lambda\mid x^{(\lambda)}\sim\mathcal{N}(\mu,\sigma^2)\big)` },
      ],
      symbols: [[String.raw`\lambda`, 'power parameter learned per feature on training data'], [String.raw`\mathcal{N}(\mu,\sigma^2)`, 'normal distribution the transformed data should resemble']],
      notes: 'Yeo-Johnson extends the same idea to zero and negative values (see its own topic for the formula).',
    },
    example: "A SaaS company predicts account expansion revenue from 25 usage features — API calls, seats, storage GB, support tickets — each skewed differently. PowerTransformer learns λ ≈ 0.05 for API calls (log-like), 0.4 for seats and 0.9 for tenure (almost unchanged), all on training data inside the pipeline. Ridge regression's CV RMSE drops 11% compared with StandardScaler alone.",
    code: String.raw`import numpy as np
from scipy.stats import skew
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

rng = np.random.default_rng(42)
n = 2000
api_calls = rng.lognormal(6, 1.2, n)                       # heavily skewed
seats = rng.gamma(2, 10, n)                                # moderately skewed
tenure = rng.normal(24, 6, n)                              # already symmetric
X = np.column_stack([api_calls, seats, tenure])
y = 3 * np.log(api_calls) + 0.8 * np.sqrt(seats) + 0.1 * tenure + rng.normal(0, 1, n)

pt = PowerTransformer(method="yeo-johnson").fit(X)
print("Learned lambdas:", pt.lambdas_.round(2))
print("Skew before:", skew(X).round(2), "after:", skew(pt.transform(X)).round(2))

for name, pre in [("StandardScaler", StandardScaler()), ("PowerTransformer", PowerTransformer())]:
    rmse = -cross_val_score(make_pipeline(pre, Ridge()), X, y, cv=5,
                            scoring="neg_root_mean_squared_error").mean()
    print(f"{name:16s} Ridge CV RMSE = {rmse:.3f}")`,
    output: "Lambdas come out near 0 for API calls (log-like), about 0.25 for seats and about 0.95 for tenure (left almost unchanged). Skewness drops to roughly 0 for all three. Ridge regression's cross-validated RMSE falls from about 2.8 with StandardScaler to about 1.0 with PowerTransformer, because the transformed features are much closer to linear in the target.",
    pitfalls: [
      "Using `method='box-cox'` on data containing zeros or negatives (it raises an error).",
      "Fitting it on all data before splitting.",
      "Adding a StandardScaler after it unnecessarily (it already standardises by default).",
    ],
    related: ['box-cox', 'yeo-johnson', 'log-transform', 'quantile-transformer', 'mle', 'normal-distribution'],
    next: ['box-cox', 'yeo-johnson', 's4'],
    nextText: "Read Box-Cox and Yeo-Johnson for the exact formulas behind this transformer; then move to Stage 4.",
  },

  's3-num-transform': {
    summary: 'Change the shape of skewed numeric distributions with log, square-root, Box-Cox or Yeo-Johnson transforms.',
    simple: "Many business numbers are right-skewed: most values are small and a few are huge (income, prices, counts, durations). Distribution transforms compress the long tail so the feature becomes more symmetric and relationships become more linear. Use log (or log1p with zeros) for multiplicative, strictly positive data; square root for counts; Box-Cox to let the data choose the power (positive data only); and Yeo-Johnson when zeros or negatives are present. Apply transforms before scaling, inside the Pipeline.",
    related: ['distribution-analysis', 'histograms', 'qq-plots', 'power-transformer', 'mathematical-transformations'],
    next: ['log-transform'],
  },

  'log-transform': {
    summary: 'Apply log(x) or log(1 + x) to compress long right tails, turning multiplicative effects into additive ones.',
    simple: "A log transform replaces each value by its logarithm, which turns equal ratios into equal steps: ₹1,000 → ₹10,000 → ₹1,00,000 become evenly spaced. This pulls in the long right tail of money, counts and durations, makes the distribution more symmetric, and often makes relationships with the target linear (“10% more income → X more spending”). `log1p` (log of 1 + x) is used when the data contains zeros.",
    why: "Right-skewed features make linear and distance-based models focus on a handful of huge values, and many real effects are multiplicative rather than additive. Taking logs reduces the influence of extremes without deleting them and often improves both fit and residual behaviour. It is also the standard fix for a skewed regression **target** like price.",
    how: [
      "Check the column is strictly positive (log) or non-negative (log1p); negative values need Yeo-Johnson or a shift.",
      "Wrap it as `FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out='one-to-one')` inside the Pipeline / ColumnTransformer branch.",
      "The log itself learns nothing from data (stateless), so it cannot leak — but keep it in the Pipeline so production applies it too.",
      "Apply it before scaling: log → (impute) → StandardScaler.",
      "For a skewed target, use `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` so predictions come back in rupees.",
      "Check the result with a histogram or skewness value.",
    ],
    whenToUse: [
      "Strictly positive, right-skewed data: income, prices, transaction amounts, populations, file sizes.",
      "Multiplicative relationships (percent changes matter).",
      "Skewed regression targets (house prices, claim amounts, sales).",
      "Count data with zeros via log1p.",
    ],
    whenToAvoid: [
      "Data with negative values (use Yeo-Johnson).",
      "Already symmetric or left-skewed features.",
      "Tree-based models (no benefit from monotonic transforms).",
      "When the business needs coefficients in original units and log interpretation would confuse stakeholders.",
    ],
    pros: [
      "Simple, interpretable (percentage effects) and stateless.",
      "Strongly reduces right skew and outlier influence.",
      "Easily inverted with exp/expm1.",
    ],
    cons: [
      "Undefined for zero (log) or values ≤ −1 (log1p).",
      "Predictions of a log-target, when exponentiated, estimate the median rather than the mean (slight bias).",
      "Changes interpretation of coefficients.",
    ],
    math: {
      formulas: [
        { label: 'Log and log1p', tex: String.raw`x'=\ln x\ \ (x>0),\qquad x'=\ln(1+x)\ \ (x>-1)` },
        { label: 'Inverse', tex: String.raw`x=e^{x'}\quad\text{or}\quad x=e^{x'}-1` },
      ],
      symbols: [[String.raw`\ln`, 'natural logarithm'], ["x'", 'transformed value']],
      notes: 'In a model with log-target and log-feature, a coefficient β means: a 1% increase in x gives roughly a β% change in y (an elasticity).',
    },
    example: "A real-estate portal predicts flat prices in Hyderabad (₹25 lakh to ₹8 crore) from carpet area (300–6,000 sqft). Raw linear regression is dominated by luxury flats and predicts negative prices for small units. Logging both price and area gives a near-linear relationship (price ∝ area^1.1), and the model's median percentage error falls from 31% to 12%.",
    code: String.raw`import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

rng = np.random.default_rng(42)
area = rng.lognormal(7, 0.9, 2000)                         # sqft, right-skewed
price = 2000 * area ** 1.3 * rng.lognormal(0, 0.3, 2000)    # ₹, multiplicative noise
X_train, X_test, y_train, y_test = train_test_split(area.reshape(-1, 1), price, random_state=42)

raw = LinearRegression().fit(X_train, y_train)
log_model = TransformedTargetRegressor(
    regressor=make_pipeline(FunctionTransformer(np.log1p, inverse_func=np.expm1,
                                                feature_names_out="one-to-one"),
                            LinearRegression()),
    func=np.log1p, inverse_func=np.expm1).fit(X_train, y_train)

for name, m in [("raw", raw), ("log-log", log_model)]:
    pred = m.predict(X_test)
    mape_med = np.median(np.abs(pred - y_test) / y_test) * 100
    print(f"{name:8s} median abs error = ₹{median_absolute_error(y_test, pred):,.0f}   "
          f"median % error = {mape_med:.1f}%   min prediction = ₹{pred.min():,.0f}")
print("Elasticity learned (true 1.3):", log_model.regressor_[-1].coef_.round(2))`,
    output: "The raw linear model has a median percentage error of about 34% and even predicts a negative price (about −₹1.35 crore) for the smallest flats. The log-log model's median percentage error is about 20%, every prediction is positive, and the learned coefficient is close to the true elasticity of 1.3.",
    pitfalls: [
      "Taking log of zeros or negatives (−inf / NaN) — use log1p or Yeo-Johnson.",
      "Forgetting to invert predictions of a log-target back to rupees.",
      "Evaluating a log-target model's error on the log scale and reporting it as rupee error.",
    ],
    related: ['sqrt-transform', 'box-cox', 'yeo-johnson', 'power-transformer', 'mathematical-transformations', 'rmsle'],
    next: ['sqrt-transform', 'box-cox', 's4'],
    nextText: "Square root is a milder alternative for counts; Box-Cox lets the data choose the best power.",
  },

  'sqrt-transform': {
    summary: 'Apply √x to non-negative data, especially counts — a milder tail-compression than log that also stabilises Poisson variance.',
    simple: "The square-root transform replaces each value by its square root. It compresses large values less aggressively than a log, handles zeros naturally (√0 = 0), and is the classic choice for count data such as number of orders, calls or defects. For counts that follow a Poisson-like pattern, it has a special property: the spread after the transform is roughly the same whether the average count is 4 or 400.",
    why: "Count data are right-skewed and their variance grows with their mean — busy stores vary more than quiet ones. Many models (linear regression, ANOVA-style comparisons) assume similar spread everywhere. The square root reduces skew and makes the variance roughly constant, without the log's problem at zero.",
    how: [
      "Check values are ≥ 0.",
      "Apply `FunctionTransformer(np.sqrt, inverse_func=np.square, feature_names_out='one-to-one')` inside the Pipeline.",
      "It is stateless — nothing is learned from data.",
      "Scale afterwards if the model needs it.",
      "Compare with log1p and Box-Cox via cross-validation when unsure which strength is right.",
    ],
    whenToUse: [
      "Counts: orders, clicks, calls, complaints, defects.",
      "Moderately right-skewed non-negative data where log over-corrects.",
      "Data with many zeros where log would need the +1 shift.",
    ],
    whenToAvoid: [
      "Negative values.",
      "Very heavy tails (log or Box-Cox compress more).",
      "Tree-based models.",
    ],
    pros: [
      "Handles zeros naturally.",
      "Milder than log; stabilises Poisson variance.",
      "Simple and stateless.",
    ],
    cons: [
      "Undefined for negatives.",
      "Often not strong enough for heavy tails.",
      "Coefficients are harder to interpret than log elasticities.",
    ],
    math: {
      formulas: [
        { label: 'Square-root transform', tex: String.raw`x'=\sqrt{x},\qquad x\ge0` },
        { label: 'Variance stabilisation for Poisson counts', tex: String.raw`X\sim\mathrm{Poisson}(\lambda)\ \Rightarrow\ \operatorname{Var}\big(\sqrt{X}\big)\approx\tfrac14` },
      ],
      symbols: [[String.raw`\lambda`, 'mean count of the Poisson distribution (here not the Box-Cox λ)']],
    },
    example: "A call-centre forecasts hourly complaint calls per branch: quiet branches get 2–5 calls, metro branches 200–400. On the raw scale, the metro branches' large swings dominate the regression; after a square root, the variability is similar across branches and the model's residuals look homogeneous, giving more reliable staffing intervals.",
    code: String.raw`import numpy as np
from scipy.stats import skew

rng = np.random.default_rng(42)
for mean_calls in [4, 25, 100, 400]:
    counts = rng.poisson(mean_calls, 20000)
    print(f"mean={mean_calls:4d}  var(raw)={counts.var():7.1f}   var(sqrt)={np.sqrt(counts).var():.3f}")

orders = rng.negative_binomial(2, 0.05, 5000)          # skewed, over-dispersed order counts
print(f"Skew raw: {skew(orders):.2f}  sqrt: {skew(np.sqrt(orders)):.2f}  log1p: {skew(np.log1p(orders)):.2f}")`,
    output: "The raw variance grows with the mean (about 4, 25, 100, 400), while the variance of the square root stays close to 0.25 once the mean is not tiny (0.31 at a mean of 4) — variance stabilisation. For the skewed order counts, raw skewness of about 1.5 drops to about 0.4 with the square root, while log1p over-corrects to about −0.7 (now left-skewed) — here the milder square root is the better choice.",
    pitfalls: [
      "Applying it to data with negative values.",
      "Expecting it to fix very heavy tails.",
      "Forgetting to square predictions back if the target was transformed.",
    ],
    related: ['log-transform', 'box-cox', 'poisson-distribution', 'variance-std', 's3-num-transform'],
    next: ['box-cox', 's4'],
    nextText: "Box-Cox generalises both log and square root by learning the best power.",
  },

  'box-cox': {
    summary: 'A family of power transforms (x^λ − 1)/λ, with λ learned by maximum likelihood; requires strictly positive data.',
    simple: "Box-Cox is a whole family of transforms controlled by one number, λ. With λ = 1 the data is basically unchanged, λ = 0.5 is like a square root, λ = 0 is exactly the log, and negative λ compresses even harder. Instead of guessing, you let the training data choose the λ that makes the column look most normal. The catch: every value must be strictly greater than zero.",
    why: "Choosing between log, square root or nothing by eye is subjective and differs per column. Box-Cox makes it an estimation problem with a clear objective (normality via maximum likelihood), giving a reproducible transform per feature.",
    how: [
      "Verify all training values are > 0 (zeros or negatives → use Yeo-Johnson, or shift with care).",
      "Estimate λ on training data by maximising the normal log-likelihood of the transformed values.",
      "Apply x′ = (x^λ − 1)/λ, or ln x when λ = 0.",
      "In scikit-learn: `PowerTransformer(method='box-cox')`, which also standardises by default; `scipy.stats.boxcox` returns the transformed data and λ.",
      "Store λ and reuse it for test and production data (the Pipeline does this).",
      "New values ≤ 0 at prediction time will fail — add input validation.",
    ],
    whenToUse: [
      "Strictly positive skewed features or targets (prices, durations, concentrations).",
      "Linear models or statistical analyses that benefit from normality.",
      "When you want an objective choice of transform strength.",
    ],
    whenToAvoid: [
      "Any zeros or negatives in the data (use Yeo-Johnson).",
      "Tree-based models.",
      "Multi-modal data (no power can make it normal).",
    ],
    pros: [
      "Data-driven choice of transform; includes log and sqrt as special cases.",
      "Well-studied, invertible.",
      "Often makes residuals more normal and homoscedastic.",
    ],
    cons: [
      "Strictly positive data only.",
      "λ is sensitive to outliers and sample size.",
      "Transformed units are hard to interpret.",
    ],
    math: {
      formulas: [
        { label: 'Box-Cox transform', tex: String.raw`x^{(\lambda)}=\begin{cases}\dfrac{x^{\lambda}-1}{\lambda} & \lambda\neq0\\[6pt]\ln x & \lambda=0\end{cases}\qquad x>0` },
      ],
      symbols: [[String.raw`\lambda`, 'power parameter estimated on training data'], ['x', 'strictly positive original value']],
      notes: 'Subtracting 1 and dividing by λ makes the family continuous in λ: as λ → 0 the expression tends to ln x.',
    },
    example: "A pathology lab models enzyme concentrations (0.3–950 U/L, strictly positive, heavily skewed) as inputs to a liver-disease logistic regression. Box-Cox chooses λ ≈ −0.1 — slightly stronger than a log — on the training patients. The transformed feature is close to normal, and the model's calibration improves in the high-risk range.",
    code: String.raw`import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

rng = np.random.default_rng(42)
enzyme = rng.lognormal(3, 1.1, 1500).reshape(-1, 1)        # strictly positive, skewed
X_train, X_test = train_test_split(enzyme, test_size=0.2, random_state=42)

pt = PowerTransformer(method="box-cox").fit(X_train)        # lambda learned on TRAIN only
print(f"Learned lambda: {pt.lambdas_[0]:.3f}  (0 = log)")
print(f"Skew test before: {stats.skew(X_test.ravel()):.2f}  after: {stats.skew(pt.transform(X_test).ravel()):.2f}")

_, lam = stats.boxcox(X_train.ravel())                      # SciPy gives the same MLE lambda
print(f"scipy.stats.boxcox lambda: {lam:.3f}")

try:
    PowerTransformer(method="box-cox").fit(np.array([[0.0], [1.0], [5.0]]))
except ValueError as e:
    print("Box-Cox with a zero ->", str(e)[:70])`,
    output: "The learned λ is close to 0, so Box-Cox recognises the log-normal data and behaves almost like a log. Test-set skewness drops from a large positive value to about 0. SciPy's `boxcox` finds essentially the same λ. Fitting on data containing a zero raises a ValueError saying the data must be strictly positive.",
    pitfalls: [
      "Applying it to columns with zeros or negatives.",
      "Re-estimating λ on test or production data.",
      "Shifting data by an arbitrary constant to make it positive without considering how that changes λ.",
    ],
    related: ['yeo-johnson', 'power-transformer', 'log-transform', 'sqrt-transform', 'mle', 'normal-distribution'],
    next: ['yeo-johnson', 's4'],
    nextText: "Yeo-Johnson removes the positivity restriction; after that, move to feature engineering.",
  },

  'yeo-johnson': {
    summary: 'A Box-Cox-like power transform that also works for zero and negative values; λ is learned by maximum likelihood.',
    simple: "Yeo-Johnson extends Box-Cox to the whole number line. Non-negative values are transformed like Box-Cox applied to (x + 1), and negative values get a mirrored version, so the function stays smooth and monotonic through zero. This makes it the practical default for real-world features like profit/loss, balance changes, or temperature, and it is what scikit-learn's `PowerTransformer` uses unless you ask for Box-Cox.",
    why: "Many skewed business variables can be zero or negative — net cash flow, account balance change, returns. Box-Cox cannot handle them, and adding an arbitrary shift is fragile (production may bring a more negative value). Yeo-Johnson handles any real value with one learned λ.",
    how: [
      "Fit `PowerTransformer(method='yeo-johnson')` (the default) on training data; it estimates λ by maximum likelihood.",
      "For x ≥ 0 it applies ((x + 1)^λ − 1)/λ (or ln(x + 1) when λ = 0).",
      "For x < 0 it applies −((1 − x)^(2−λ) − 1)/(2 − λ) (or −ln(1 − x) when λ = 2).",
      "By default the output is then standardised to mean 0, std 1.",
      "Reuse the stored λ for test and production data via the Pipeline.",
    ],
    whenToUse: [
      "Skewed features that include zeros or negatives (profit, change in balance, temperature anomalies).",
      "A general-purpose automatic skew fix for linear, distance-based or neural models.",
      "When you do not want to guarantee positivity of future data.",
    ],
    whenToAvoid: [
      "Tree-based models.",
      "Multi-modal distributions (use QuantileTransformer).",
      "When a simple, explainable transform such as log suffices for strictly positive data.",
    ],
    pros: [
      "Works on any real values.",
      "Data-driven λ per feature; invertible.",
      "Default in scikit-learn's PowerTransformer, with built-in standardisation.",
    ],
    cons: [
      "Less interpretable than log.",
      "λ sensitive to outliers and small samples.",
      "For strictly positive data the result is similar to Box-Cox but on x + 1, which can differ slightly.",
    ],
    math: {
      formulas: [
        { label: 'Yeo-Johnson transform', tex: String.raw`\psi(x,\lambda)=\begin{cases}\dfrac{(x+1)^{\lambda}-1}{\lambda} & x\ge0,\ \lambda\neq0\\[6pt]\ln(x+1) & x\ge0,\ \lambda=0\\[6pt]-\dfrac{(1-x)^{2-\lambda}-1}{2-\lambda} & x<0,\ \lambda\neq2\\[6pt]-\ln(1-x) & x<0,\ \lambda=2\end{cases}` },
      ],
      symbols: [[String.raw`\lambda`, 'power parameter estimated on training data by maximum likelihood'], [String.raw`\psi(x,\lambda)`, 'transformed value']],
      notes: 'λ < 1 compresses the right tail (fixes right skew); λ > 1 compresses the left tail (fixes left skew).',
    },
    example: "A retail bank models monthly net cash flow per SME account (−₹40 lakh to +₹2 crore, heavily right-skewed with a cluster near zero). Box-Cox is impossible, and log would need an arbitrary shift. Yeo-Johnson learns λ ≈ 0.3 on training accounts; the transformed feature is roughly symmetric and becomes one of the strongest predictors in the logistic default model.",
    code: String.raw`import numpy as np
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer

rng = np.random.default_rng(42)
cash_flow = rng.lognormal(1.0, 1.0, 2000) - 2.0             # net cash flow in ₹ lakh, many negatives
X_train, X_test = train_test_split(cash_flow.reshape(-1, 1), test_size=0.2, random_state=42)
print(f"Share of negative values: {(X_train < 0).mean():.0%}")

yj = PowerTransformer(method="yeo-johnson").fit(X_train)    # lambda learned on TRAIN only
print(f"Learned lambda: {yj.lambdas_[0]:.3f}")
print(f"Skew test before: {skew(X_test.ravel()):.2f}  after: {skew(yj.transform(X_test).ravel()):.2f}")
print("Round trip check:", np.allclose(yj.inverse_transform(yj.transform(X_test)), X_test))

try:
    PowerTransformer(method="box-cox").fit(X_train)
except ValueError as e:
    print("Box-Cox on the same data ->", str(e)[:60], "...")`,
    output: "About 39% of the cash flows are negative. Yeo-Johnson learns λ ≈ 0.17 — well below 1, so it compresses the long right tail — and test-set skewness drops from about 2.9 to near 0, and `inverse_transform` recovers the original rupee values exactly. Box-Cox refuses the same data because it is not strictly positive.",
    pitfalls: [
      "Assuming Yeo-Johnson on x equals Box-Cox on x — it works on x + 1 for positive values.",
      "Fitting λ on the full dataset before splitting.",
      "Forgetting that the default `standardize=True` already scales the output.",
    ],
    related: ['box-cox', 'power-transformer', 'log-transform', 'quantile-transformer', 'mle'],
    next: ['s4'],
    nextText: "With distributions reshaped and features scaled, the data is ready for feature engineering and selection in Stage 4.",
  },
};
