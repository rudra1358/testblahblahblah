export default {
  's2-plots': {
    summary: 'A guide to choosing the right EDA chart: match the chart to the question and to the data types involved.',
    simple: "Each chart answers one kind of question. One numeric column: histogram (shape), box plot (spread and outliers), Q-Q plot (is it normal?). One categorical column: count plot. Numeric vs category: box or violin plots, or a bar chart of means. Two numerics: scatter plot. Many numerics: pair plot or correlation heatmap. Pick by asking “what question am I answering, and what types are my variables?”.",
    why: 'The wrong chart hides the pattern you are looking for — a bar of means hides outliers, a scatter of 1 million points becomes a blob. Choosing deliberately makes EDA faster and conclusions more reliable.',
    related: ['s2-eda', 'univariate-analysis', 'bivariate-analysis', 'multivariate-analysis'],
    next: ['histograms'],
  },

  'histograms': {
    summary: 'A histogram groups a numeric variable into bins and shows how many values fall in each — the go-to chart for distribution shape.',
    simple: "A histogram splits the range of a numeric column into equal-width bins (buckets) and draws a bar for how many values land in each bin. It answers “what does the distribution look like?”: where most values are, whether it is symmetric or skewed, whether there are several peaks, gaps, spikes at one value, or a long tail. A KDE curve (a smoothed version of the histogram) is often drawn on top.",
    why: 'Summary numbers like mean and standard deviation cannot show shape. A histogram instantly reveals skew that needs a transform, sentinel values (a spike at 0 or 999), hard limits (values capped at 100), and mixtures of populations (two humps). These directly change preprocessing choices.',
    how: [
      'Choose the column and plot it with `sns.histplot(df[col], bins=..., kde=True)`.',
      'Start with an automatic bin rule (e.g. Freedman–Diaconis, `bins="fd"`), then try fewer and more bins — patterns that vanish when bins change are likely noise.',
      'Read the peak (mode), the spread, and which side has the longer tail (that is the skew direction).',
      'Look for spikes at a single value, gaps, or a cut-off edge.',
      'For heavy right tails, also plot on a log scale (or log-transform) to see the bulk of the data.',
      'To compare groups, overlay with `hue=` and `stat="density"`, `common_norm=False` so different group sizes do not mislead.',
    ],
    whenToUse: [
      'Understanding the shape of any numeric feature or a regression target',
      'Deciding on log / power transforms',
      'Spotting default values, caps and data-entry spikes',
      'Comparing distributions between classes or between old and new data',
    ],
    whenToAvoid: [
      'Categorical variables — use a count plot',
      'Very small samples (< ~30 values) — a strip plot or the raw values are more honest',
      'Comparing many groups at once — box or violin plots stay readable',
    ],
    pros: ['Shows shape, modes, gaps and spikes at a glance', 'Simple to read for non-technical audiences', 'Scales to millions of values'],
    cons: ['Appearance depends on bin width and start point', 'Hard to compare more than 2–3 overlaid groups', 'Does not show individual outliers clearly when they are few'],
    example: "A food-delivery company plots `delivery_minutes` for 2,00,000 orders. The histogram peaks at 28 minutes, has a right tail to 120 minutes, and a sharp spike at exactly 45 minutes — the value the app shows when GPS data is missing. That spike is replaced with NaN before modelling.",
    code: String.raw`import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
minutes = rng.gamma(shape=6, scale=5, size=5000)
minutes[:250] = 45  # default written when GPS is missing

counts, edges = np.histogram(minutes, bins="fd")
top = np.argmax(counts)
print(f"Number of bins (Freedman-Diaconis): {len(counts)}")
print(f"Tallest bin: {edges[top]:.1f}-{edges[top + 1]:.1f} min with {counts[top]} orders")
print(f"Median = {np.median(minutes):.1f}, mean = {minutes.mean():.1f}")
print(f"Share of values exactly 45: {(minutes == 45).mean():.1%}")

fig, ax = plt.subplots(figsize=(6, 3))
sns.histplot(minutes, bins="fd", kde=True, ax=ax)
ax.set_xlabel("Delivery time (minutes)")`,
    output: 'Prints the number of bins chosen automatically, the tallest bin — which is the narrow bin containing 45 because of the injected default value — the median and mean (mean slightly higher, right skew), and that 5% of values are exactly 45. On the chart, look for the tall needle at 45 standing out from the smooth gamma-shaped hump.',
    pitfalls: [
      'Using too few bins and hiding a spike or second peak; too many bins and seeing noise as structure.',
      'Overlaying groups with raw counts when group sizes differ hugely — use density.',
      'Reading the KDE curve beyond the data range (e.g. negative times) as real.',
    ],
    related: ['distribution-analysis', 'univariate-analysis', 'box-plots', 'violin-plots', 'qq-plots', 'log-transform'],
    next: ['box-plots'],
    nextText: 'Box plots summarise the same distributions more compactly and make outliers and group comparisons easier.',
  },

  'box-plots': {
    summary: 'A box plot summarises a numeric variable with its median, quartiles and outliers — ideal for comparing groups and spotting extremes.',
    simple: "A box plot (box-and-whisker plot) draws a box from the 25th percentile (Q1) to the 75th percentile (Q3), with a line at the median. The whiskers extend to the most extreme points within 1.5 × IQR of the box (IQR, the interquartile range, is Q3 − Q1), and anything beyond is drawn as an individual dot — a potential outlier. Placing boxes side by side, one per category or class, is the fastest way to compare a numeric variable across groups.",
    why: 'You often need to know “is this numeric feature different between groups?” and “are there extreme values?”. Box plots answer both compactly and are robust: medians and quartiles are not pulled by extreme values like means are.',
    how: [
      'Plot `sns.boxplot(data=df, x=category, y=numeric)` for a group comparison, or a single box for one variable.',
      'Compare medians (centre lines) between groups — non-overlapping boxes suggest a real difference.',
      'Compare box heights (IQR) for spread; a box with one long whisker indicates skew.',
      'Inspect the dots beyond the whiskers: are they errors, rare-but-real values, or the signal you want?',
      'For skewed data, put the axis on a log scale so the boxes are not squashed.',
      'Remember that the 1.5 × IQR rule is a convention, not a law — it flags many points in large or heavy-tailed data.',
    ],
    whenToUse: [
      'Comparing a numeric feature across classes of the target',
      'Comparing many categories side by side',
      'A quick, robust view of outliers',
    ],
    whenToAvoid: [
      'Multimodal data — a box hides two humps; use a violin plot or histogram',
      'Very small groups (< ~10 points) — show the raw points instead',
    ],
    pros: ['Compact; many groups fit in one chart', 'Robust to extreme values', 'Shows outliers explicitly'],
    cons: ['Hides the shape inside the box (bimodality, gaps)', 'Large datasets show many “outlier” dots that are just tail values', 'Hides sample size of each group'],
    math: {
      formulas: [
        { label: 'Interquartile range', tex: String.raw`\mathrm{IQR}=Q_3-Q_1` },
        { label: 'Outlier fences', tex: String.raw`[\,Q_1-1.5\,\mathrm{IQR},\ Q_3+1.5\,\mathrm{IQR}\,]` },
      ],
      symbols: [['Q_1', '25th percentile (a quarter of values are below it)'], ['Q_3', '75th percentile'], [String.raw`\mathrm{IQR}`, 'range covering the middle 50% of the data']],
      notes: 'For perfectly normal data the fences mark about 0.7% of points as outliers; heavy-tailed data will show many more.',
    },
    example: "A bank compares `monthly_balance` across four customer segments for 60,000 accounts. On a log axis, the Premium segment's median is ₹4.2 lakh versus ₹38,000 for Mass, and the Mass segment shows dozens of dots above ₹20 lakh — customers who are probably misclassified and should be reviewed by the segment team.",
    code: String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "segment": np.repeat(["Mass", "Affluent", "Premium"], [3000, 1500, 500]),
    "balance": np.concatenate([rng.lognormal(10.5, 0.9, 3000),
                               rng.lognormal(11.8, 0.7, 1500),
                               rng.lognormal(12.9, 0.6, 500)]),
})

def iqr_summary(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
    return pd.Series({"Q1": q1, "median": s.median(), "Q3": q3, "n_outliers": out})

print(df.groupby("segment")["balance"].apply(iqr_summary).unstack().round(0))

ax = sns.boxplot(data=df, x="segment", y="balance", order=["Mass", "Affluent", "Premium"])
ax.set_yscale("log")
ax.set_ylabel("Monthly balance (₹, log scale)")
plt.tight_layout()`,
    output: 'Prints Q1, median, Q3 and the number of 1.5×IQR outliers per segment. Medians rise clearly from Mass (~₹36,000) to Premium (~₹4 lakh). The Mass segment has the most outlier dots because its lognormal tail is long on the raw scale — a reminder that “outliers” in skewed data are often just the tail.',
    pitfalls: [
      'Deleting every point beyond the whiskers — in skewed business data that removes real, valuable customers.',
      'Comparing boxes without knowing group sizes.',
      'Drawing box plots of skewed data on a linear axis, where boxes collapse to lines.',
    ],
    related: ['iqr-method', 'violin-plots', 'histograms', 'dec-outliers', 'bivariate-analysis', 'target-analysis'],
    next: ['violin-plots', 'dec-outliers'],
    nextText: 'Violin plots add the shape that box plots hide; the outlier decision tells you what to do with the dots you found.',
  },

  'violin-plots': {
    summary: 'A violin plot combines a box plot with a mirrored density curve, showing both summary statistics and the full shape per group.',
    simple: "A violin plot draws, for each group, a smoothed density curve (KDE) mirrored on both sides so it looks like a violin, often with a mini box plot inside. Wide parts mean many values; narrow parts mean few. It answers the same question as a box plot — how does this numeric variable differ across groups? — but also shows shape, such as two peaks, that a box plot hides.",
    why: 'Two groups can have the same median and quartiles but completely different shapes, for example one group made of two distinct customer types. Violin plots expose this multimodality, which often signals a missing feature (a hidden segment) worth engineering.',
    how: [
      'Plot `sns.violinplot(data=df, x=group, y=value, inner="quartile")`.',
      'Compare widths at each height: where is each group concentrated?',
      'Look for more than one bulge (bimodality) — ask what hidden variable separates the bulges.',
      'Use `cut=0` so the density is not drawn beyond the observed min and max.',
      'For two classes, `split=True` with `hue=` puts both halves in one violin for direct comparison.',
    ],
    whenToUse: [
      'Comparing distributions across a handful of groups when shape matters',
      'Suspected bimodal or multimodal data',
      'Feature vs class comparisons in classification EDA',
    ],
    whenToAvoid: [
      'Small groups (< ~30 points) — the density estimate is unreliable; show raw points',
      'Non-technical audiences who may misread the shape; box plots are more familiar',
      'Many groups (> ~10) — the chart becomes cluttered',
    ],
    pros: ['Shows full shape plus quartiles', 'Reveals multimodality hidden by box plots', 'Compact group comparison'],
    cons: ['KDE smoothing can invent bumps or smear real spikes', 'Can extend beyond realistic values unless `cut=0`', 'Less familiar to business audiences'],
    example: "A ride-hailing company compares trip fares by city. Pune and Hyderabad have similar box plots, but Hyderabad's violin has two bulges — around ₹180 for city rides and ₹750 for airport trips. Adding an `is_airport_trip` feature substantially improves the fare model.",
    code: String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
pune = rng.normal(400, 160, 2000)
hyd = np.concatenate([rng.normal(220, 60, 1200), rng.normal(640, 80, 800)])
df = pd.DataFrame({"city": ["Pune"] * 2000 + ["Hyderabad"] * 2000,
                   "fare": np.concatenate([pune, hyd]).clip(50)})

print(df.groupby("city")["fare"].describe()[["25%", "50%", "75%"]].round(0))
# Count values in the 'valley' between the two Hyderabad peaks
for city, g in df.groupby("city"):
    share_mid = g["fare"].between(380, 460).mean()
    print(f"{city}: share of fares between 380 and 460 = {share_mid:.1%}")

ax = sns.violinplot(data=df, x="city", y="fare", inner="quartile", cut=0)
ax.set_ylabel("Fare (₹)")
plt.tight_layout()`,
    output: 'The quartile table shows overlapping ranges and medians that differ only moderately (about ₹280 vs ₹396), yet the share of fares in the middle band (₹380–460) is much lower for Hyderabad — its values sit in two clusters with a valley between them. In the chart, Pune is one bulge while Hyderabad is an hourglass with two bulges.',
    pitfalls: [
      'Interpreting smoothing artefacts as real peaks when the group is small.',
      'Forgetting `cut=0`, so the violin suggests negative fares.',
      'Using violins with very unequal group sizes without stating the counts.',
    ],
    related: ['box-plots', 'histograms', 'distribution-analysis', 'kernel-density-estimation', 'target-analysis'],
    next: ['scatter-plots'],
    nextText: 'For relationships between two numeric variables, move to scatter plots.',
  },

  'scatter-plots': {
    summary: 'A scatter plot shows one point per row for two numeric variables, revealing the form, strength and oddities of their relationship.',
    simple: "A scatter plot places each row as a dot with one variable on the x-axis and another on the y-axis. It answers “how does y change when x changes?”: is the relationship straight, curved, flat beyond a threshold? Are there clusters, outliers, or a funnel shape where spread grows with x (heteroscedasticity — unequal spread)? You can colour points by a category (`hue`) to add a third variable.",
    why: 'A correlation coefficient compresses a relationship into one number and can be badly misleading — curved, clustered and outlier-driven relationships all produce deceptive values. The scatter plot is the ground truth view and tells you whether a linear model, a transform or a tree model is appropriate.',
    how: [
      'Plot `sns.scatterplot(data=df, x=feature, y=target)`.',
      'With many points, reduce overplotting: `alpha=0.2`, smaller markers, a random sample, or a hexbin plot.',
      'Add a trend line (`sns.regplot` with `lowess=True`) to see the average shape without assuming linearity.',
      'Look for curvature, thresholds, clusters, funnels and isolated points.',
      'Colour by a category to check whether the relationship differs by group.',
      'If the spread grows with x, try a log transform of y (or both axes) and re-plot.',
    ],
    whenToUse: [
      'Any numeric feature vs a numeric target (regression EDA)',
      'Checking a correlation before trusting it',
      'Spotting heteroscedasticity and outliers',
      'Looking at residuals vs predictions after modelling',
    ],
    whenToAvoid: [
      'Categorical axes — use box/violin/bar plots',
      'Millions of points without sampling or hexbin — the plot becomes an unreadable blob',
    ],
    pros: ['Shows the full relationship, not a summary', 'Reveals non-linearity, clusters and outliers', 'Can encode a third variable by colour'],
    cons: ['Overplotting with large data', 'Only two variables at a time (three with colour)', 'Discrete or rounded values stack on top of each other'],
    example: "An e-commerce analyst plots ad spend vs revenue for 1,500 campaigns. Revenue rises steeply up to about ₹2 lakh of spend then flattens (diminishing returns), and the spread of revenue widens with spend. A log–log plot straightens the curve, suggesting a log-transformed model.",
    code: String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
spend = rng.uniform(5_000, 500_000, 1500)
revenue = 40 * spend ** 0.75 * rng.lognormal(0, 0.25, 1500)
df = pd.DataFrame({"spend": spend, "revenue": revenue})

print("Pearson r (raw):     ", round(df["spend"].corr(df["revenue"]), 3))
print("Pearson r (log-log): ", round(np.log(df["spend"]).corr(np.log(df["revenue"])), 3))
low = df[df.spend < 100_000]["revenue"].std()
high = df[df.spend > 400_000]["revenue"].std()
print(f"Revenue std, low spend: {low:,.0f} | high spend: {high:,.0f}  (funnel shape)")
slope = np.polyfit(np.log(df["spend"]), np.log(df["revenue"]), 1)[0]
print(f"Log-log slope (elasticity): {slope:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
sns.scatterplot(data=df, x="spend", y="revenue", alpha=0.3, s=10, ax=axes[0])
sns.scatterplot(x=np.log(df["spend"]), y=np.log(df["revenue"]), alpha=0.3, s=10, ax=axes[1])
axes[1].set_xlabel("log spend"); axes[1].set_ylabel("log revenue")
plt.tight_layout()`,
    output: 'Shows a raw correlation that is already high but a log–log correlation that is higher, a much larger revenue spread at high spend (the funnel), and a log–log slope close to 0.75 — meaning a 1% increase in spend brings about 0.75% more revenue. The right-hand plot is a tidy straight band.',
    pitfalls: [
      'Overplotting large datasets and concluding there is “no pattern”.',
      'Fitting a straight line through a clearly curved cloud.',
      'Ignoring the funnel shape, which violates the constant-variance assumption of linear regression.',
    ],
    related: ['correlation-analysis', 'bivariate-analysis', 'pair-plots', 'log-transform', 'residual-analysis'],
    next: ['pair-plots'],
    nextText: 'Pair plots repeat the scatter plot for every pair of several features at once.',
  },

  'pair-plots': {
    summary: 'A pair plot is a grid of scatter plots for every pair of selected features, with distributions on the diagonal, often coloured by class.',
    simple: "A pair plot (scatter-plot matrix) puts every chosen numeric feature on both the rows and columns of a grid. Each off-diagonal cell is a scatter plot of two features, and the diagonal shows each feature's own distribution. Colouring points by the target class lets you see which features, alone or in pairs, separate the classes. It is a quick multivariate overview for a handful of features.",
    why: 'Checking pairs one by one is slow. A pair plot shows all pairwise relationships, redundancies (points along a tight line) and class separation in one picture, helping you shortlist features and guess which model families (linear vs non-linear boundaries) will work.',
    how: [
      'Pick 3–6 important numeric features (from target analysis or domain knowledge).',
      'Run `sns.pairplot(df[cols + [target]], hue=target, corner=True, plot_kws={"alpha": 0.4, "s": 12})`.',
      'Diagonal: does one class sit clearly to one side for a feature? That feature separates classes on its own.',
      'Off-diagonal: tight lines mean redundant features; separated colour clouds mean good pairs.',
      'Curved boundaries between colours suggest non-linear models or engineered features.',
      'Sample rows if the dataset is large (pair plots are slow above ~10,000 points).',
    ],
    whenToUse: [
      'Small-to-medium numbers of features (≤ 6–8)',
      'Classification EDA to see class separation',
      'Spotting redundant feature pairs and clusters',
    ],
    whenToAvoid: [
      'Dozens of features — the grid grows quadratically; use a correlation heatmap instead',
      'Very large datasets without sampling — rendering is slow',
    ],
    pros: ['All pairwise views at once', 'Class colouring shows separability', 'Diagonal gives per-feature distributions'],
    cons: ['Quadratic growth with features', 'Small panels hide detail', 'Only pairwise — still misses higher-order interactions'],
    example: "A pharmaceutical QA team inspects 4 measurements of 600 tablets labelled pass/fail. The pair plot shows `hardness` vs `thickness` lie on a tight diagonal (redundant), while `dissolution_time` alone nearly separates failing tablets. They keep dissolution_time and one of the two redundant features.",
    code: String.raw`import pandas as pd
import matplotlib
import seaborn as sns
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
cols = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]

print("Correlation between petal length and width:",
      round(df["petal length (cm)"].corr(df["petal width (cm)"]), 3))
print("\nPetal length range per species:")
print(df.groupby("species")["petal length (cm)"].agg(["min", "max"]))

g = sns.pairplot(df[cols + ["species"]], hue="species", corner=True,
                 plot_kws={"alpha": 0.5, "s": 15})
print("\nGrid size:", g.axes.shape)`,
    output: 'Prints a petal length–width correlation of about 0.96 (largely redundant), and petal-length ranges showing setosa (1.0–1.9 cm) never overlaps the others — a single feature separates it perfectly. The 4×4 corner grid shows setosa as an isolated cluster and versicolor/virginica slightly overlapping.',
    pitfalls: [
      'Including too many features so each panel is tiny and unreadable.',
      'Forgetting `hue`, losing the most useful information (class separation).',
      'Reading non-overlap in 2D as proof the classes are easy — the test set may differ.',
    ],
    related: ['scatter-plots', 'multivariate-analysis', 'heatmaps', 'correlation-analysis', 'multicollinearity'],
    next: ['heatmaps'],
    nextText: 'When there are too many features for a pair plot, summarise all pairs with a correlation heatmap.',
  },

  'heatmaps': {
    summary: 'A correlation heatmap colours every cell of the correlation matrix, making blocks of related and redundant features easy to spot.',
    simple: "A correlation heatmap is a coloured table: rows and columns are features, and each cell's colour shows their correlation, from strong negative (one colour) through zero (white/neutral) to strong positive (another colour). It answers “which features move together, and which relate to the target?” for dozens of features at once. Use a diverging colour map centred at 0 and annotate values when there are few features.",
    why: 'With 30+ numeric features you cannot inspect every scatter plot. A heatmap finds groups of highly correlated features (multicollinearity) that make linear model coefficients unstable, and highlights the features most correlated with the target.',
    how: [
      'Compute `corr = df.corr(method="spearman")` (Spearman is robust to outliers and curved monotonic links).',
      'Plot with `sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1)`.',
      'Mask the upper triangle (`np.triu`) since the matrix is symmetric.',
      'Look for dark blocks (groups of redundant features) and for the target row/column.',
      'List pairs above a threshold (e.g. |r| > 0.9) programmatically rather than by eye.',
      'Reorder features with clustering (`sns.clustermap`) to make blocks visible.',
    ],
    whenToUse: [
      'Many numeric features (10–100)',
      'Checking multicollinearity before linear/logistic regression',
      'A one-page overview of relationships for reports',
    ],
    whenToAvoid: [
      'Non-linear or non-monotonic relationships — correlation will understate them',
      'Hundreds of features — cells become pixels; list top pairs instead',
      'Categorical features encoded as arbitrary integers',
    ],
    pros: ['Compact overview of all pairs', 'Highlights redundancy blocks', 'Easy to read with a diverging palette'],
    cons: ['Only linear/monotonic association', 'Colour perception is imprecise; annotate or list values', 'Says nothing about significance or sample size'],
    example: "A telecom churn dataset has 25 usage features. The heatmap reveals a block of five features (total minutes, day minutes, day charge, evening charge, total charge) with |r| > 0.95 — charge is computed from minutes. The team keeps minutes and drops the derived charges for their logistic regression.",
    code: String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

X = load_breast_cancer(as_frame=True).frame.iloc[:, :10]  # the 10 'mean' features
corr = X.corr(method="spearman")

pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
             .stack().rename("rho").reset_index())
strong = pairs[pairs["rho"].abs() > 0.9].sort_values("rho", ascending=False)
print("Feature pairs with |Spearman rho| > 0.9:")
print(strong.round(3).to_string(index=False))

mask = np.triu(np.ones_like(corr, dtype=bool))
plt.figure(figsize=(7, 5))
sns.heatmap(corr, mask=mask, cmap="vlag", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 7})
plt.tight_layout()`,
    output: 'Lists the strongly related pairs — mean radius, mean perimeter and mean area all correlate near 1.0 (they are geometric functions of each other), plus concavity-related pairs. The heatmap shows these as a dark block. These are candidates to drop or combine before fitting a linear model.',
    pitfalls: [
      'Using a sequential (non-diverging) colour map so strong negative correlations look weak.',
      'Dropping features purely from the heatmap without considering domain meaning.',
      'Forgetting that a near-zero cell can still hide a strong non-linear relationship.',
    ],
    related: ['correlation-analysis', 'multicollinearity', 'vif', 'pair-plots', 'correlation-selection', 'dec-multicollinearity'],
    next: ['count-plots'],
    nextText: 'Numeric relationships covered — now visualise categorical columns with count plots.',
  },

  'count-plots': {
    summary: 'A count plot is a bar chart of how many rows fall in each category — the histogram for categorical data.',
    simple: "A count plot draws one bar per category with its height equal to the number of rows in that category. It answers “how common is each category?”. It reveals dominant categories, rare categories (which may need grouping), unexpected spellings (“Mumbai” vs “mumbai”), and class imbalance in the target. Add `hue=` to split each bar by the target and see differences between groups.",
    why: 'Encoding choices depend on category frequencies: rare levels make one-hot encoding sparse and target encoding noisy; a near-constant column carries little information; misspelled duplicates split one real category into several. A count plot makes these visible in seconds.',
    how: [
      'Plot `sns.countplot(data=df, y=col, order=df[col].value_counts().index)` — horizontal bars make long labels readable.',
      'Sort bars by frequency so the long tail of rare categories is obvious.',
      'Look for near-duplicate labels (case, spaces, abbreviations).',
      'Add `hue=target` to compare the target split within each category.',
      'Annotate percentages if the audience cares about shares rather than counts.',
      'For very high cardinality, plot only the top 20 and an “Other” bar.',
    ],
    whenToUse: [
      'Any categorical feature or a classification target',
      'Deciding on rare-category grouping and encoding',
      'Spotting inconsistent labels',
    ],
    whenToAvoid: [
      'Numeric variables — use a histogram',
      'Hundreds of categories without grouping the tail',
      'When you need an average of another variable per category — that is a bar chart',
    ],
    pros: ['Immediate view of frequencies', 'Exposes typos and rare categories', '`hue` adds target comparison'],
    cons: ['Raw counts can hide rates when groups differ in size', 'Unreadable with many categories', 'Only one categorical variable at a time (plus hue)'],
    example: "An online grocery dataset has a `city` column with 42 values. The count plot shows Bengaluru, Delhi and Mumbai covering 70% of orders, 25 cities with fewer than 50 orders, and both “Bangalore” and “Bengaluru”. The team merges the spellings and groups cities with < 100 orders into “Other”.",
    code: String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
cities = ["Bengaluru", "Delhi", "Mumbai", "Pune", "Bangalore", "Jaipur", "Kochi", "Indore"]
probs = [0.30, 0.22, 0.20, 0.12, 0.06, 0.05, 0.03, 0.02]
df = pd.DataFrame({"city": rng.choice(cities, 3000, p=probs)})
df["reordered"] = (rng.random(3000) < 0.4).astype(int)

vc = df["city"].value_counts()
print(vc)
print("\nCategories with < 100 rows:", list(vc[vc < 100].index))
print("Possible duplicate spelling:", [c for c in vc.index if c.lower().startswith("bang")])

ax = sns.countplot(data=df, y="city", order=vc.index, hue="reordered")
ax.set_xlabel("Number of orders")
plt.tight_layout()`,
    output: 'Prints counts per city sorted by frequency, the rare cities below 100 rows (e.g. Indore, Kochi), and flags “Bangalore” as a likely duplicate of “Bengaluru”. The chart shows horizontal bars split by whether the customer reordered.',
    pitfalls: [
      'Leaving bars in alphabetical order, which hides the frequency ranking.',
      'Comparing hue splits by raw height when category sizes differ — compare rates instead.',
      'Missing spelling variants because they sit far apart in the sorted list.',
    ],
    related: ['class-imbalance-visualization', 'unique-values-cardinality', 'rare-category-grouping', 'inconsistent-values', 'bar-charts'],
    next: ['bar-charts'],
    nextText: 'Count plots show how many; bar charts show an aggregated value (like an average) per category.',
  },

  'bar-charts': {
    summary: 'A bar chart shows an aggregated value — mean, rate or total — per category, ideal for comparing groups on a target or KPI.',
    simple: "A bar chart draws one bar per category, and the bar height is a summary of another variable: average order value per city, churn rate per plan, total revenue per region. In seaborn, `sns.barplot` computes the mean by default and adds an error bar showing uncertainty. It answers “how does this quantity differ between groups?” — different from a count plot, which only counts rows.",
    why: 'Stakeholders think in group comparisons (“which plan churns most?”). For modelling, the target rate per category shows whether a categorical feature carries signal and whether categories can be merged. The error bars stop you over-interpreting differences that come from tiny groups.',
    how: [
      'Decide the aggregation: mean (default), median, sum, or a rate (mean of a 0/1 target).',
      'Plot `sns.barplot(data=df, x=category, y=value, estimator="mean", errorbar=("ci", 95))`.',
      'Sort bars by value for readability; start the y-axis at zero so heights are honest.',
      'Check the error bars: overlapping wide bars mean the difference may be noise.',
      'Print group sizes next to the chart — small groups give unstable averages.',
      'For skewed values (revenue), consider the median estimator to avoid a few huge rows dominating.',
    ],
    whenToUse: [
      'Target rate per category (churn rate per plan, default rate per state)',
      'Comparing a KPI across a small number of groups',
      'Communicating results to non-technical stakeholders',
    ],
    whenToAvoid: [
      'Showing distributions — a bar of the mean hides spread and outliers; use box/violin plots',
      'Continuous x-axes or time series — use a line chart',
      'Truncated y-axes, which exaggerate small differences',
    ],
    pros: ['Universally understood', 'Error bars communicate uncertainty', 'Directly shows target signal per category'],
    cons: ['Hides distribution shape and group size', 'Mean is sensitive to outliers', 'Misleading if the axis does not start at zero'],
    example: "A telecom operator plots monthly churn rate by plan type for 90,000 subscribers: prepaid basic 6.8%, prepaid unlimited 4.1%, postpaid 1.9%, corporate 0.7% (only 400 subscribers, wide error bar). The plan type is clearly informative; the corporate rate is noted as uncertain.",
    code: String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)
plans = ["prepaid_basic", "prepaid_unlimited", "postpaid", "corporate"]
sizes = [4000, 3000, 2500, 150]
rates = [0.068, 0.041, 0.019, 0.007]
df = pd.concat([pd.DataFrame({"plan": p, "churn": (rng.random(n) < r).astype(int)})
                for p, n, r in zip(plans, sizes, rates)], ignore_index=True)

summary = df.groupby("plan")["churn"].agg(n="size", churn_rate="mean")
summary["std_error"] = np.sqrt(summary.churn_rate * (1 - summary.churn_rate) / summary.n)
print(summary.sort_values("churn_rate", ascending=False).round(4))

ax = sns.barplot(data=df, x="plan", y="churn", order=plans, errorbar=("ci", 95))
ax.set_ylabel("Churn rate")
plt.xticks(rotation=20)
plt.tight_layout()`,
    output: 'Prints group sizes, churn rates and their standard errors. Prepaid basic churns most (~7%), postpaid around 2%. The corporate group has only 150 rows and, in this sample, zero churners — so its observed rate is 0% with a standard error of 0. That does not mean corporate customers never churn; with so few rows the simple formula breaks down and the true rate is simply unknown. Small groups need more data or a pooled estimate before you act on them.',
    pitfalls: [
      'Using a bar of means to describe a skewed variable.',
      'Truncating the y-axis so a 1-point difference looks huge.',
      'Ignoring group size and error bars, then acting on noise.',
    ],
    related: ['count-plots', 'target-analysis', 'box-plots', 'bivariate-analysis', 'confidence-intervals'],
    next: ['qq-plots', 's2-health'],
    nextText: 'Use Q-Q plots when you need to check normality; otherwise move on to the data health checks.',
  },

  'qq-plots': {
    summary: 'A Q-Q plot compares the quantiles of your data with those of a reference distribution (usually normal) to check how well it fits.',
    simple: "A quantile-quantile (Q-Q) plot sorts your data and plots each value against where it would be expected if the data came from a normal distribution. If the data is normal, the points lie on a straight diagonal line. Systematic bends tell you how it differs: an upward curve at the right end means a heavier right tail (right skew); an S-shape means heavier tails on both sides than normal.",
    why: 'Some methods assume normality — z-score outlier rules, confidence intervals for linear-regression coefficients, Gaussian Naive Bayes. A histogram is a poor normality check because bins hide the tails, and formal tests reject trivial deviations with large data. A Q-Q plot shows exactly where and how strongly the data departs from normal.',
    how: [
      'Use `scipy.stats.probplot(x, dist="norm", plot=ax)` or `statsmodels.api.qqplot(x, line="s")`.',
      'Points on the line: approximately normal.',
      'Right end curving above the line (and left end above too): right-skewed data.',
      'Both ends pulling away from the line in opposite directions (S-shape): heavy tails.',
      'Steps or flat segments: discrete or rounded values.',
      'Most common use: check residuals of a linear regression, not raw features.',
    ],
    whenToUse: [
      'Checking residual normality of linear models',
      'Deciding whether a z-score outlier rule is reasonable',
      'Comparing before/after a log or Box-Cox transform',
    ],
    whenToAvoid: [
      'Tree-based or other models that make no distributional assumption',
      'Categorical or heavily discrete variables',
    ],
    pros: ['More sensitive in the tails than a histogram', 'Shows the type of departure, not just yes/no', 'No binning choice'],
    cons: ['Requires practice to read', 'Small samples wiggle even when normal', 'One distribution at a time'],
    math: {
      formulas: [{ label: 'Plotted points', tex: String.raw`\left(\Phi^{-1}\!\left(\tfrac{i-0.5}{n}\right),\ x_{(i)}\right),\quad i=1,\dots,n` }],
      symbols: [[String.raw`x_{(i)}`, 'i-th smallest observed value'], [String.raw`\Phi^{-1}`, 'inverse CDF of the standard normal (theoretical quantile)'], ['n', 'number of observations']],
      notes: 'Different libraries use slightly different plotting positions (e.g. Filliben in scipy), but the idea is the same.',
    },
    example: "A healthcare analytics team models length of hospital stay with linear regression. The residual Q-Q plot curves sharply upward at the right — a few very long stays. After modelling log(length of stay), the residual points hug the line, so the coefficient confidence intervals become trustworthy.",
    code: String.raw`import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
samples = {
    "normal": rng.normal(50, 10, 500),
    "right_skewed": rng.lognormal(3, 0.6, 500),
    "heavy_tailed": rng.standard_t(df=3, size=500),
}

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, (name, x) in zip(axes, samples.items()):
    (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm", plot=ax)
    ax.set_title(name)
    print(f"{name:13s} Q-Q correlation r = {r:.4f}")
x = samples["right_skewed"]
r_log = stats.probplot(np.log(x), dist="norm")[1][2]
print(f"right_skewed after log: r = {r_log:.4f}")
plt.tight_layout()`,
    output: 'Prints the correlation between the sorted data and the normal quantiles: about 0.999 for the normal sample, lower for the skewed and heavy-tailed samples, and back near 0.999 for the skewed data after a log transform. The plots show a straight line, an upward-bending curve and an S-shape respectively.',
    pitfalls: [
      'Expecting a perfect line from small samples — some wiggle at the ends is normal.',
      'Testing features for normality when the model only cares about residuals (or nothing at all).',
      'Confusing the S-shape (heavy tails) with skew.',
    ],
    related: ['distribution-analysis', 'normal-distribution', 'histograms', 'residual-analysis', 'box-cox', 'z-score-method'],
    next: ['s2-health'],
    nextText: 'With the distributions understood, run the data health checks.',
  },

  's2-health': {
    summary: 'Five yes/no checks — balance, missing values, outliers, duplicates, suspicious values — that route you to the right cleaning step.',
    simple: "These decisions turn EDA findings into actions. For each check, answer the question honestly and follow the branch: it leads either to the next stage (preprocessing) or to the specific cleaning or modelling technique that fixes the problem. Run all five; most real datasets trigger at least two.",
    why: 'Each unhandled issue — imbalance, missing data, outliers, duplicates, leakage — can silently inflate or ruin model performance. A fixed checklist makes sure none is skipped.',
    related: ['data-quality-assessment', 's2-eda', 's3'],
    next: ['dec-balanced', 'dec-missing'],
  },

  'dec-balanced': {
    summary: 'Decide whether the class distribution is balanced enough for standard training and metrics, or needs imbalance handling.',
    simple: "Look at the share of each class in the target. If the classes are roughly equal, you can continue with standard preprocessing. If one class is rare — below roughly 10–20% — you need stratified splits, class weights or resampling, and metrics such as PR-AUC, F1 or recall instead of accuracy. Even for balanced data, accuracy alone is rarely the whole story.",
    why: 'Imbalance changes what “good” means. A 99%-accurate fraud model can catch zero fraud. Detecting imbalance now changes how you split, train, threshold and evaluate.',
    how: [
      'Compute `y.value_counts(normalize=True)` and the count of the smallest class.',
      'If the smallest class is roughly ≥ 20–30% of rows (binary) → treat as balanced → go to preprocessing (s3).',
      'If it is below about 10–20%, or the business cares mainly about the rare class → follow the imbalance branch (s8-imbalance).',
      'Consider absolute counts too: 5% of 1 million rows is 50,000 positives — plenty to learn from; 5% of 600 rows is 30 — very limited.',
      'Ask what errors cost: if missing a rare positive is expensive, treat it as an imbalance problem even at 25%.',
      'Whichever branch, choose metrics now: never accuracy alone for the rare-class case.',
    ],
    example: "A bank's credit-card fraud dataset has 2,84,000 transactions with 490 frauds (0.17%). The answer is clearly “No — a rare class”: the team uses stratified splits, class weights, PR-AUC and recall at a fixed alert budget. A separate product-category classifier with 4 categories at 22–28% each is treated as balanced and goes straight to preprocessing.",
    code: String.raw`import pandas as pd
from sklearn.datasets import make_classification

for name, w in [("product_category", None), ("fraud", [0.995])]:
    if w is None:
        _, y = make_classification(n_samples=4000, n_classes=4, n_informative=4, random_state=42)
    else:
        _, y = make_classification(n_samples=20000, weights=w, flip_y=0, random_state=42)
    shares = pd.Series(y).value_counts(normalize=True)
    ratio = shares.max() / shares.min()  # majority : minority
    verdict = "balanced -> s3" if ratio < 4 else "imbalanced -> s8-imbalance"
    print(f"{name}: minority share = {shares.min():.2%}, ratio = {ratio:.1f}:1, smallest class rows = {pd.Series(y).value_counts().min()} -> {verdict}")`,
    output: 'Prints a minority share of about 25% for the 4-class problem (balanced → preprocessing) and about 0.5% with roughly 100 positive rows for the fraud problem (imbalanced → imbalance handling). The cut-off (majority/minority ratio of 4, i.e. a minority of about 20% in binary problems) is a rough rule of thumb, not a law — business costs matter more.',
    pitfalls: [
      'Using accuracy as the headline metric on imbalanced data.',
      'Resampling before splitting, which leaks synthetic copies into the test set.',
      'Assuming balanced data needs no further thought about error costs.',
    ],
    related: ['class-imbalance-visualization', 'class-distribution', 's8-imbalance', 'stratified-split', 'pr-auc', 'accuracy'],
    next: ['s3', 's8-imbalance'],
  },

  'dec-missing': {
    summary: 'Decide how to route missing values: none, numeric gaps, categorical gaps, or a column so empty it may need dropping.',
    simple: "Count missing values per column. If there are none, continue (but re-check after joins and on production data). If numeric columns have gaps, go to numeric imputation; if categorical columns have gaps, go to categorical handling. If a column is mostly empty (more than about 60%), consider dropping it or keeping just a “was it missing?” indicator.",
    why: 'Most scikit-learn models refuse NaNs, and the way you fill them can create bias or leakage. Missingness is also often informative (e.g. “no previous loan”), so the decision is about both mechanics and meaning.',
    how: [
      'Compute `df.isna().mean().sort_values(ascending=False)` — the missing share per column.',
      'Check for disguised missing values: empty strings, “NA”, “-”, 0 or -999 used as placeholders.',
      'No missing values → continue to preprocessing (s3).',
      'Numeric columns with gaps → numeric missing-value handling (median/KNN/iterative imputation, indicators).',
      'Categorical columns with gaps → categorical handling (“Missing” category or mode).',
      'A column > ~60% missing → consider dropping it, unless the fact that it is missing is itself predictive (then keep a missing indicator).',
      'Ask why it is missing (MCAR/MAR/MNAR) — it affects which method is safe.',
    ],
    example: "In a 45,000-row loan dataset: `employment_years` is 8% missing (numeric → median imputation + indicator), `education` 3% missing (categorical → “Unknown” category), and `co_applicant_income` 78% missing because most applicants have no co-applicant. The team drops the raw column but adds `has_co_applicant` — the missingness itself carries meaning.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "employment_years": np.where(rng.random(n) < 0.08, np.nan, rng.integers(0, 30, n)),
    "education": np.where(rng.random(n) < 0.03, None, rng.choice(["UG", "PG", "School"], n)),
    "co_applicant_income": np.where(rng.random(n) < 0.78, np.nan, rng.normal(40000, 9000, n)),
    "city": rng.choice(["Pune", "-", "Delhi"], n, p=[0.5, 0.05, 0.45]),
})
df["city"] = df["city"].replace("-", np.nan)  # disguised missing value

share = df.isna().mean().sort_values(ascending=False)
for col, s in share.items():
    kind = "numeric" if pd.api.types.is_numeric_dtype(df[col]) else "categorical"
    route = ("drop / indicator" if s > 0.6 else
             "s3-num-missing" if kind == "numeric" and s > 0 else
             "s3-cat-missing" if s > 0 else "none")
    print(f"{col:20s} {s:6.1%}  {kind:11s} -> {route}")`,
    output: 'Prints each column with its missing share, type and suggested route: co_applicant_income (~78%) → drop / indicator, employment_years (~8%) → numeric imputation, city (~5%, after converting “-” to NaN) and education (~3%) → categorical handling.',
    pitfalls: [
      'Missing disguised placeholders like “-”, 0 or -999.',
      'Imputing using statistics from the whole dataset instead of the training set only.',
      'Dropping a mostly-empty column whose missingness is itself a strong signal.',
    ],
    related: ['missing-value-identification', 'missing-mechanisms', 's3-num-missing', 's3-cat-missing', 'drop-missing', 'missing-indicator'],
    next: ['s3-num-missing', 's3-cat-missing', 'drop-missing'],
  },

  'dec-outliers': {
    summary: 'Decide what extreme values are — errors, genuine extremes, or the very events you want to detect — and route accordingly.',
    simple: "Finding outliers is easy; deciding what they are is the real task. If they are data-entry errors (an age of 250, a negative quantity), fix or remove them. If they are real but extreme (a ₹50 lakh transaction from a corporate client), keep them and reduce their influence by capping, transforming or using robust models. If the extremes are exactly what you are trying to find (fraud, machine faults), they are the signal — go to anomaly detection.",
    why: 'Removing genuine extremes throws away important cases and makes the model fail on them in production; keeping errors teaches the model nonsense. Treating anomalies as noise destroys the signal in fraud and fault problems.',
    how: [
      'Flag candidates with box plots, the IQR rule or robust z-scores.',
      'Inspect the flagged rows with a domain expert: is the value physically or logically possible?',
      'Impossible or clearly mistyped values → data entry errors → invalid-records handling.',
      'Possible but rare values (rich customers, bulk orders) → genuine extremes → cap, log-transform, or use robust/tree models (s3-num-outliers).',
      'If the business goal is to find rare unusual events → the outliers are the target → anomaly detection (s6-anomaly).',
      'No meaningful extremes → continue to preprocessing (s3).',
      'Decide rules on the training data and apply the same rules to validation, test and production.',
    ],
    example: "A logistics firm's shipment-weight column has 0.4% values above 5,000 kg. Values of 99,999 kg turn out to be a system placeholder (error → invalid records). Genuine container loads of 6,000–20,000 kg are real (genuine extremes → log-transform). A separate fraud team cares about shipments whose declared weight is far below the weight scanned at the hub — those outliers are the signal (anomaly detection).",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
w = pd.Series(rng.lognormal(5, 1.0, 5000), name="weight_kg")
w.iloc[:15] = 99999          # placeholder errors
w.iloc[15:25] = -5           # impossible negative weights

q1, q3 = w.quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
flagged = w[(w > upper) | (w < 0)]
errors = flagged[(flagged == 99999) | (flagged < 0)]
genuine = flagged.drop(errors.index)
print(f"IQR upper fence: {upper:,.0f} kg")
print(f"Flagged rows: {len(flagged)}")
print(f"  data-entry errors -> invalid-records: {len(errors)}")
print(f"  genuine extremes  -> s3-num-outliers: {len(genuine)} (max {genuine.max():,.0f} kg)")`,
    output: 'Prints the upper IQR fence, the total flagged rows, and splits them into 25 obvious errors (placeholders and negatives) and a few hundred genuine heavy shipments. Most flagged points are real tail values of a skewed distribution, so blindly deleting all of them would be a mistake.',
    pitfalls: [
      'Deleting all IQR-flagged rows in skewed data.',
      'Removing outliers from the test set, which makes evaluation unrealistically easy.',
      'Treating fraud or failure cases as noise to clean away.',
    ],
    related: ['box-plots', 'iqr-method', 'invalid-records', 's3-num-outliers', 's6-anomaly', 'robust-methods'],
    next: ['invalid-records', 's3-num-outliers', 's6-anomaly'],
  },

  'dec-duplicates': {
    summary: 'Decide whether duplicate records exist; if so, remove them before splitting so they cannot inflate scores or leak across splits.',
    simple: "Duplicates are rows that appear more than once — fully identical, or identical on the key fields (same customer, same timestamp, same amount). If there are none, continue. If there are, remove or merge them first. Duplicates make some examples count twice in training, and if copies land in both training and test sets, the model is tested on rows it has already seen.",
    why: 'Bad joins, retries in data pipelines and repeated form submissions create duplicates constantly. They inflate evaluation scores (train/test contamination), bias the model towards duplicated patterns, and distort counts and rates in EDA.',
    how: [
      'Count exact duplicates: `df.duplicated().sum()`.',
      'Count key-based duplicates: `df.duplicated(subset=["customer_id", "txn_time", "amount"]).sum()`.',
      'Ask whether repeats are legitimate (two identical purchases) or errors (a retry). Domain knowledge decides.',
      'If none → continue to preprocessing (s3).',
      'If yes → duplicate removal: drop or merge, and fix the upstream join if possible.',
      'Do this before the train/test split so copies cannot end up on both sides.',
    ],
    example: "An e-commerce returns dataset has 1,20,000 rows, but a join with a shipments table that has one row per parcel produces 9,400 duplicated orders. A model trained before de-duplication showed 0.91 AUC on a random split; after removing duplicates the honest AUC is 0.84.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
orders = pd.DataFrame({"order_id": np.arange(1000),
                       "amount": rng.integers(200, 5000, 1000),
                       "returned": rng.integers(0, 2, 1000)})
# shipments table: some orders were shipped in 2-3 parcels
parcels = pd.DataFrame({"order_id": np.repeat(orders.order_id, rng.choice([1, 2, 3], 1000, p=[0.85, 0.1, 0.05]))})
merged = orders.merge(parcels, on="order_id")  # one row per parcel -> repeated orders

print("Rows after join:", len(merged), "| unique orders:", merged.order_id.nunique())
print("Exact duplicate rows:", merged.duplicated().sum())
print("Duplicates on order_id:", merged.duplicated(subset="order_id").sum())
clean = merged.drop_duplicates(subset="order_id")
print("Rows after de-duplication:", len(clean))`,
    output: 'Shows that the join produced many more rows than unique orders, counts the exact and key-based duplicates, and confirms that de-duplicating on order_id restores one row per order. The decision is “Yes” → duplicate removal.',
    pitfalls: [
      'Checking only exact duplicates when rows differ in an irrelevant field like an ingestion timestamp.',
      'Removing legitimate repeated events (a customer genuinely buying the same item twice).',
      'De-duplicating after the split, when copies are already on both sides.',
    ],
    related: ['duplicate-removal', 'train-test-contamination', 'data-quality-assessment', 'data-leakage', 'why-split-data'],
    next: ['duplicate-removal', 's3'],
  },

  'dec-suspicious': {
    summary: 'Decide whether values are inconsistent, impossible, wrongly typed or “too good” (leakage), and route each to its fix.',
    simple: "This is a catch-all sanity check. Inconsistent spellings or units (“Delhi” vs “New Delhi”, kg vs g) go to fixing inconsistent values. Impossible values (age = 250, discharge before admission) go to invalid-record handling. Numbers stored as text (“1,200”, “₹500”) go to data type conversion. And a feature that predicts the target almost perfectly is a red flag for data leakage. If nothing looks wrong, continue.",
    why: 'Each issue silently damages models: inconsistent labels split one category into many, impossible values distort distributions, text-typed numbers get one-hot encoded as thousands of categories, and leaked features produce brilliant offline scores followed by failure in production.',
    how: [
      'Inspect `df.dtypes` — numeric-looking columns of type object → wrong data types → data-type conversion.',
      'Look at `value_counts()` of categorical columns for spelling/case/unit variants → inconsistent values.',
      'Check ranges and logical rules (age 0–110, end ≥ start, quantity ≥ 0) → impossible values → invalid records.',
      'Fit a quick single-feature model or check feature–target association; a feature with near-perfect separation → ask when it is recorded → data leakage.',
      'If everything passes → continue to preprocessing (s3).',
      'Several issues can apply at once — route each column separately.',
    ],
    example: "In a hospital readmission dataset: `weight` mixes kg and lb (inconsistent units), `age` contains 0 and 199 (impossible), `bill_amount` is text like “₹12,400” (wrong type), and `discharge_disposition = expired` perfectly predicts “no readmission” — patients who died cannot be readmitted, so these rows should be excluded rather than learned from. Each finding goes to its own fix.",
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(42)
n = 2000
y = rng.integers(0, 2, n)
df = pd.DataFrame({
    "city": rng.choice(["Delhi", "delhi", "New Delhi", "Mumbai"], n),
    "age": np.where(rng.random(n) < 0.01, 199, rng.integers(18, 90, n)),
    "bill": [f"₹{v:,}" for v in rng.integers(1000, 90000, n)],
    "followup_call_done": y ^ (rng.random(n) < 0.02),  # recorded after the outcome
    "visits": rng.poisson(2, n) + y,
})
print("Object columns:", list(df.select_dtypes("object").columns))
print("City variants:", sorted(df.city.unique()))
print("Impossible ages:", int((df.age > 110).sum()))
for col in ["visits", "followup_call_done"]:
    acc = cross_val_score(DecisionTreeClassifier(max_depth=3), df[[col]], y, cv=5).mean()
    print(f"Single-feature CV accuracy using {col}: {acc:.3f}")`,
    output: 'Lists object-typed columns (city, bill — bill should be numeric), three spellings of Delhi, around 17 impossible ages, and single-feature accuracies: visits gives a modest score (~0.6) while followup_call_done gives ~0.98 — far too good for one feature, a classic leakage signal to investigate.',
    pitfalls: [
      'Celebrating a “very predictive” feature without asking when it is recorded.',
      'Fixing inconsistencies by hand in a notebook instead of in a reusable pipeline step.',
      'Coercing text to numbers with `errors="coerce"` and not counting how many became NaN.',
    ],
    related: ['inconsistent-values', 'invalid-records', 'data-type-conversion', 'data-leakage', 'target-analysis', 'data-quality-assessment'],
    next: ['inconsistent-values', 'invalid-records', 'data-leakage'],
  },
};
