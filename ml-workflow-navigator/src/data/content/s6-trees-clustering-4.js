// Stage 6 — Clustering: hierarchical, model-based and graph-based algorithms
export default {
  's6-clu-hier': {
    summary: "Build a tree (dendrogram) of nested clusters by repeatedly merging the closest groups; cut it at any level.",
    simple: "Hierarchical methods give you a family tree of clusters rather than one fixed answer. Use the hierarchical-clustering overview to understand dendrograms and linkage types; use scikit-learn's AgglomerativeClustering (Ward linkage by default) for labels on up to ~20k rows; use BIRCH when data is too large and you need a fast, memory-light summary first.",
    related: ['hierarchical-clustering', 'agglomerative-clustering', 'birch'],
    next: ['hierarchical-clustering'],
  },

  's6-clu-model': {
    summary: "Clusters as probability distributions (GMM) or as connected parts of a similarity graph (spectral, affinity propagation).",
    simple: "Choose GMM when you want soft, probabilistic memberships and elliptical clusters of different sizes, with BIC to pick the number of components. Choose spectral clustering when clusters are non-convex but well connected (rings, moons, communities in a graph). Choose Affinity Propagation when you want real exemplar points and the number of clusters picked automatically on small data.",
    related: ['gmm', 'spectral-clustering', 'affinity-propagation', 'fuzzy-cmeans'],
    next: ['gmm'],
  },

  'hierarchical-clustering': {
    summary: "Builds a tree of nested clusters (dendrogram), merging bottom-up (agglomerative) or splitting top-down (divisive); linkage defines cluster distance.",
    simple: "Hierarchical clustering starts with every point as its own cluster and keeps merging the two closest clusters until only one remains. The full merge history is drawn as a dendrogram — a tree whose branch heights show how far apart merged groups were. Cutting the tree horizontally at a chosen height gives your clusters; long vertical branches suggest natural cut points. How 'closest clusters' is measured is the linkage: single, complete, average or Ward.",
    why: "Many questions are naturally hierarchical — product categories, customer segments within segments, gene families. A dendrogram lets stakeholders see the structure at every level and choose the number of clusters after the fact, instead of committing to k beforehand.",
    how: [
      "Scale features and choose a distance metric (Euclidean for Ward).",
      "Start with n singleton clusters and compute pairwise distances.",
      "Merge the two clusters with the smallest linkage distance.",
      "Update the distances between the new cluster and all others according to the linkage rule.",
      "Repeat until one cluster remains, recording each merge and its height → linkage matrix.",
      "Plot the dendrogram (scipy.cluster.hierarchy.dendrogram) and look for a large vertical gap.",
      "Cut the tree with fcluster (by height or by number of clusters) to obtain labels.",
      "Check the cophenetic correlation: how faithfully dendrogram heights preserve original distances.",
    ],
    whenToUse: [
      "You want to see structure at multiple levels or choose k visually",
      "Small-to-medium data (up to ~10–20k rows)",
      "Taxonomies, document/gene clustering, segment-within-segment analysis",
    ],
    whenToAvoid: [
      "Large datasets — O(n²) memory and O(n²)–O(n³) time",
      "Need to assign new points later (no predict; train a classifier on the labels instead)",
      "Noisy data with single linkage (chaining)",
    ],
    pros: [
      "No need to fix k in advance; dendrogram shows all levels",
      "Deterministic (no random initialisation)",
      "Works with any distance (except Ward, which needs Euclidean)",
      "Linkage choice adapts it to compact or elongated clusters",
    ],
    cons: [
      "Quadratic memory, slow on large data",
      "Greedy merges cannot be undone",
      "Sensitive to noise and outliers (especially single linkage)",
      "Dendrograms of thousands of leaves are hard to read (truncate them)",
    ],
    math: {
      formulas: [
        { label: 'Single linkage', tex: String.raw`d(A,B) = \min_{a\in A,\, b\in B} d(a,b)` },
        { label: 'Complete linkage', tex: String.raw`d(A,B) = \max_{a\in A,\, b\in B} d(a,b)` },
        { label: 'Average linkage (UPGMA)', tex: String.raw`d(A,B) = \frac{1}{|A||B|}\sum_{a\in A}\sum_{b\in B} d(a,b)` },
        { label: 'Ward linkage (increase in within-cluster SS)', tex: String.raw`\Delta(A,B) = \frac{|A||B|}{|A|+|B|}\,\lVert \mu_A - \mu_B \rVert^2` },
      ],
      symbols: [
        ['A, B', 'two clusters'],
        [String.raw`\mu_A`, 'centroid of cluster A'],
        ['d(a,b)', 'distance between points a and b'],
      ],
      notes: "Single linkage follows chains and finds elongated shapes but suffers from 'chaining'; complete linkage gives compact clusters; average is a compromise; Ward minimises variance like K-Means and is the usual default for numeric data.",
    },
    example: "A pharmacy chain clusters 1,200 products by monthly sales patterns across 52 weeks. The Ward dendrogram shows two big branches (seasonal vs steady sellers); cutting lower yields 6 groups such as 'monsoon (anti-fungal, ORS)', 'winter (cough syrups)' and 'chronic (diabetes, BP)'. Category managers use the higher cut for strategy and the lower cut for replenishment rules.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, dendrogram
from scipy.spatial.distance import pdist

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=42)
X = StandardScaler().fit_transform(X)

for method in ["single", "complete", "average", "ward"]:
    Z = linkage(X, method=method)                      # (n-1) x 4 merge history
    c, _ = cophenet(Z, pdist(X))
    labels = fcluster(Z, t=4, criterion="maxclust")
    print(f"{method:8s} cophenetic corr={c:.3f}  silhouette(k=4)={silhouette_score(X, labels):.3f}")

Z = linkage(X, method="ward")
print("Heights of the last 5 merges:", Z[-5:, 2].round(2))   # big jump => natural number of clusters
# import matplotlib.pyplot as plt
# dendrogram(Z, truncate_mode="lastp", p=20); plt.ylabel("merge distance")
d = dendrogram(Z, truncate_mode="lastp", p=10, no_plot=True)
print("Truncated dendrogram leaf labels:", d["ivl"])`,
    output: "Prints the cophenetic correlation and silhouette for each linkage (on these well-separated blobs all linkages agree, silhouette ≈ 0.82, with average/Ward preserving distances best — on noisy data single linkage would chain and fall behind), the heights of the last merges showing a big jump after 4 clusters, and the leaf labels of a truncated dendrogram.",
    pitfalls: [
      "Using Ward linkage with non-Euclidean distances (invalid)",
      "Not scaling features",
      "Plotting a dendrogram with 10,000 leaves — use truncate_mode='lastp'",
      "Single linkage on noisy data → one giant chained cluster",
    ],
    related: ['agglomerative-clustering', 'birch', 'kmeans', 'silhouette-score', 'correlation-analysis'],
    next: ['agglomerative-clustering', 'silhouette-score'],
    nextText: "Use AgglomerativeClustering for labels in a scikit-learn pipeline and validate the cut with silhouette.",
    advanced: "Divisive (top-down) clustering, e.g. DIANA or bisecting K-Means (sklearn.cluster.BisectingKMeans), splits clusters recursively and is cheaper for large n when only the top levels matter. The Lance–Williams formula updates linkage distances for all classic linkages in O(1) per pair, giving O(n²) memory and O(n² log n) time with efficient implementations.",
    mathConcepts: ['norms', 'variance-std', 'central-tendency', 'correlation'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Repeatedly merge the two closest clusters under a linkage rule, recording a dendrogram that can be cut at any level.',
      dataTypes: 'Numerical; any data with a distance matrix (except Ward)',
      dataRequirements: 'Small to medium (≤ ~20k rows)',
      scaling: 'required',
      scalingNote: 'Linkage distances are computed from feature distances, so unscaled large-unit features dominate merges.',
      assumptions: ['Meaningful distance', 'Nested structure is plausible', 'Ward: Euclidean, compact clusters'],
      hyperparams: [
        ['method (linkage)', 'single (elongated, chaining), complete (compact), average, ward (variance-minimising).'],
        ['metric', "Distance; must be 'euclidean' for ward."],
        ['cut height t / number of clusters', 'Too low → many small clusters; too high → few coarse ones.'],
      ],
      complexity: 'O(n²) memory; O(n² log n) to O(n³) time',
      overfitting: 'Not applicable; cut level controls granularity',
      evaluation: 'Dendrogram gaps, cophenetic correlation, silhouette at the chosen cut',
      trainSpeed: 2, predictSpeed: 1, interpretability: 5,
      library: 'scipy.cluster.hierarchy (linkage, fcluster, dendrogram)',
    },
  },

  'agglomerative-clustering': {
    summary: "scikit-learn's bottom-up hierarchical clustering: merge closest clusters under ward/complete/average/single linkage until n_clusters (or a distance threshold) remains.",
    simple: "AgglomerativeClustering is the scikit-learn implementation of bottom-up hierarchical clustering. You give it either the number of clusters or a distance threshold and a linkage, and it returns a label per row. It can also respect a connectivity graph (e.g. only merge neighbouring pixels or adjacent regions), which makes it faster and produces spatially contiguous clusters.",
    why: "It provides hierarchical clustering inside the scikit-learn API (fit_predict, pipelines, metrics), adds connectivity constraints, and can still expose the full tree (compute_full_tree, distances_) for dendrograms.",
    how: [
      "Scale features.",
      "Choose linkage: 'ward' (default, Euclidean, compact similar-size clusters), 'complete', 'average' or 'single'.",
      "Set n_clusters, or set n_clusters=None with distance_threshold to cut the tree at a height.",
      "Optionally pass connectivity (e.g. kneighbors_graph) so only neighbouring points/clusters may merge.",
      "fit_predict returns labels; with compute_distances=True you can rebuild a scipy dendrogram from children_ and distances_.",
      "Evaluate several k / linkages with silhouette and inspect cluster profiles.",
    ],
    whenToUse: [
      "Small-to-medium data where you want hierarchical structure with sklearn ergonomics",
      "Spatially contiguous segmentation (regions, image pixels) via connectivity",
      "Non-globular clusters with single/average linkage plus connectivity",
    ],
    whenToAvoid: [
      "More than ~20–50k rows without connectivity (memory/time)",
      "When you need predict() for new data",
      "Very noisy data (noise points get merged somewhere)",
    ],
    pros: [
      "Flexible linkages; distance_threshold avoids fixing k",
      "Connectivity constraints for structured data",
      "Deterministic; integrates with sklearn metrics",
    ],
    cons: [
      "Quadratic memory without connectivity",
      "No predict / transform for new points",
      "Linkage choice strongly changes results",
    ],
    math: {
      formulas: [
        { label: 'Ward merge cost', tex: String.raw`\Delta(A,B) = \sum_{x\in A\cup B}\lVert x-\mu_{A\cup B}\rVert^2 - \sum_{x\in A}\lVert x-\mu_A\rVert^2 - \sum_{x\in B}\lVert x-\mu_B\rVert^2` },
        { label: 'Average linkage', tex: String.raw`d(A,B) = \frac{1}{|A||B|}\sum_{a\in A}\sum_{b\in B} d(a,b)` },
      ],
      symbols: [
        [String.raw`\mu_A`, 'mean of cluster A'],
        ['A, B', 'clusters being considered for merging'],
      ],
      notes: "Ward merges the pair whose union increases the total within-cluster sum of squares the least — the same objective K-Means minimises, but optimised greedily and hierarchically.",
    },
    example: "A state electricity board groups 2,500 neighbouring feeder areas by load profile. AgglomerativeClustering with Ward linkage and a k-nearest-neighbour connectivity graph on lat/long produces 12 geographically contiguous zones with similar peak-hour demand, used to plan load-shedding rotations.",
    code: String.raw`from sklearn.datasets import make_moons, make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score, silhouette_score
import numpy as np

X, y = make_moons(n_samples=500, noise=0.05, random_state=42)
X = StandardScaler().fit_transform(X)
conn = kneighbors_graph(X, n_neighbors=10, include_self=False)
for linkage in ["ward", "complete", "average", "single"]:
    for c in [None, conn]:
        lab = AgglomerativeClustering(n_clusters=2, linkage=linkage, connectivity=c).fit_predict(X)
        print(f"{linkage:8s} connectivity={'yes' if c is not None else 'no ':3s}  ARI={adjusted_rand_score(y, lab):.3f}")

# Let a distance threshold decide k on blob data
Xb, _ = make_blobs(n_samples=400, centers=5, random_state=42)
Xb = StandardScaler().fit_transform(Xb)
agg = AgglomerativeClustering(n_clusters=None, distance_threshold=5.0, linkage="ward").fit(Xb)
print(f"Clusters chosen by threshold: {agg.n_clusters_}, silhouette = {silhouette_score(Xb, agg.labels_):.3f}")
print("Largest merge distances:", np.sort(agg.distances_)[-5:].round(2))`,
    output: "Shows ARI on the two-moons data for each linkage with and without a connectivity graph: single linkage, and complete/average linkage with connectivity, recover the moons perfectly (ARI 1.0), while Ward stays ≈ 0.66 because it always prefers compact clusters; then the number of clusters chosen by a distance threshold on blobs with its silhouette and the largest merge distances.",
    pitfalls: [
      "Expecting predict() — train a KNN/classifier on the labels to assign new rows",
      "Using ward with a non-Euclidean metric",
      "Choosing distance_threshold without looking at distances_ / the dendrogram",
      "Forgetting to scale",
    ],
    related: ['hierarchical-clustering', 'birch', 'spectral-clustering', 'kmeans', 'silhouette-score'],
    next: ['silhouette-score', 'birch'],
    nextText: "Validate the cut with silhouette; move to BIRCH if the data is too large.",
    advanced: "With a sparse connectivity matrix the algorithm only considers merges between connected clusters, reducing cost dramatically and enabling image segmentation of millions of pixels. FeatureAgglomeration applies the same idea to features (columns) for dimensionality reduction.",
    mathConcepts: ['norms', 'variance-std', 'central-tendency'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Bottom-up merging of the closest clusters under a chosen linkage, optionally restricted by a connectivity graph.',
      dataTypes: 'Numerical; any precomputed distance (except ward)',
      dataRequirements: 'Small to medium (≤ ~20k rows, more with connectivity)',
      scaling: 'required',
      scalingNote: 'Merges depend on pairwise distances, which are dominated by large-unit features if unscaled.',
      assumptions: ['Meaningful distance metric', 'Linkage matches expected cluster shape'],
      hyperparams: [
        ['n_clusters / distance_threshold', 'Granularity: too few → merged segments; too many → fragmented.'],
        ['linkage', "'ward' (default), 'complete', 'average', 'single'."],
        ['metric', 'Distance metric (ward requires euclidean).'],
        ['connectivity', 'Graph limiting which clusters can merge — faster, contiguous clusters.'],
      ],
      complexity: 'O(n²) memory, O(n² log n)–O(n³) time; much less with sparse connectivity',
      overfitting: 'Not applicable',
      evaluation: 'Silhouette / Davies-Bouldin at the chosen cut; ARI/NMI if labels exist; dendrogram review',
      trainSpeed: 2, predictSpeed: 1, interpretability: 4,
      library: 'sklearn.cluster.AgglomerativeClustering',
    },
  },

  'birch': {
    summary: "Balanced Iterative Reducing and Clustering using Hierarchies: compresses data into a CF-tree of subclusters in one pass, then clusters those summaries.",
    simple: "BIRCH reads the data once and builds a compact tree of small subclusters, each summarised by just three numbers: how many points it has, their sum, and their sum of squares. Each new point joins the closest subcluster if it stays within a radius (threshold); otherwise it starts a new one. Finally a regular clustering method (agglomerative by default) groups these few thousand summaries into the final clusters. It is fast, memory-light and supports partial_fit for streaming.",
    why: "Hierarchical clustering cannot handle millions of rows, and even K-Means needs multiple passes. BIRCH summarises the data in a single scan with bounded memory, making hierarchical-style clustering feasible on large datasets.",
    how: [
      "Scale features; choose threshold (subcluster radius) and branching_factor (max children per node).",
      "For each point, descend the CF-tree to the closest leaf subcluster.",
      "If adding the point keeps that subcluster's radius below threshold, update its clustering feature (N, linear sum, squared sum); otherwise create a new subcluster.",
      "Split nodes that exceed branching_factor (like a B-tree), keeping the tree balanced.",
      "After the pass, run a global clustering (n_clusters: AgglomerativeClustering by default, or any estimator) on the subcluster centroids.",
      "predict assigns new points to the nearest subcluster centroid's final label.",
    ],
    whenToUse: [
      "Large numeric datasets (hundreds of thousands to millions of rows) with roughly spherical clusters",
      "Streaming data (partial_fit) or limited memory",
      "As a data-reduction step before a more expensive clustering",
    ],
    whenToAvoid: [
      "High-dimensional data (> ~20 features) — CF radii become less meaningful",
      "Non-convex shapes",
      "Categorical data",
    ],
    pros: [
      "Single pass, low memory; supports partial_fit",
      "Scales to large n",
      "Can feed any global clusterer; has predict()",
    ],
    cons: [
      "Sensitive to threshold and to data order",
      "Assumes spherical subclusters; weak in high dimensions",
      "Less known; harder to explain",
    ],
    math: {
      formulas: [
        { label: 'Clustering feature of a subcluster', tex: String.raw`CF = (N,\ LS,\ SS) = \Big(N,\ \sum_{i=1}^{N} x_i,\ \sum_{i=1}^{N} \lVert x_i\rVert^2\Big)` },
        { label: 'Additivity (merging two subclusters)', tex: String.raw`CF_1 + CF_2 = (N_1+N_2,\ LS_1+LS_2,\ SS_1+SS_2)` },
        { label: 'Centroid and radius from CF', tex: String.raw`\mu = \frac{LS}{N},\qquad R = \sqrt{\frac{SS}{N} - \lVert \mu \rVert^2}` },
      ],
      symbols: [
        ['N', 'number of points in the subcluster'],
        ['LS', 'linear sum of points'],
        ['SS', 'sum of squared norms'],
        ['R', 'radius, compared against threshold'],
      ],
      notes: "Because CFs are additive, merging subclusters or adding points never needs the raw data — the key to BIRCH's single pass and small memory footprint.",
    },
    example: "A payments company clusters 5 million merchants by transaction features (avg ticket ₹, daily volume, refund rate, peak-hour share). BIRCH with threshold 0.5 compresses them into ~12,000 subclusters in one pass; agglomerative clustering of those summaries yields 10 merchant segments in minutes on a laptop.",
    code: String.raw`import time
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import Birch
from sklearn.metrics import adjusted_rand_score, silhouette_score

X, y = make_blobs(n_samples=50000, centers=6, n_features=4, cluster_std=1.0, random_state=42)
X = StandardScaler().fit_transform(X)

for thr in [0.3, 0.6, 1.0]:
    t0 = time.time()
    b = Birch(threshold=thr, branching_factor=50, n_clusters=6).fit(X)
    print(f"threshold={thr}: subclusters={len(b.subcluster_centers_):5d}  "
          f"ARI={adjusted_rand_score(y, b.labels_):.3f}  time={time.time() - t0:.2f}s")

# Streaming with partial_fit
stream = Birch(threshold=0.6, n_clusters=6)
for start in range(0, len(X), 10000):
    stream.partial_fit(X[start:start + 10000])
labels = stream.predict(X)
print(f"Streaming ARI={adjusted_rand_score(y, labels):.3f}, "
      f"silhouette (5k sample)={silhouette_score(X, labels, sample_size=5000, random_state=42):.3f}")`,
    output: "Shows how the threshold trades off the number of subclusters (memory) against accuracy and speed, with ARI near 1.0 on well-separated blobs, then a streaming partial_fit run with its ARI and sampled silhouette.",
    pitfalls: [
      "Threshold too small → too many subclusters (slow, memory-heavy); too large → distinct groups merged",
      "Not scaling features",
      "Using it on high-dimensional embeddings without PCA first",
    ],
    related: ['agglomerative-clustering', 'minibatch-kmeans', 'hierarchical-clustering', 'online-learning', 'kmeans'],
    next: ['silhouette-score', 'agglomerative-clustering'],
    nextText: "Evaluate with sampled silhouette; refine the global step with agglomerative clustering if needed.",
    advanced: "Zhang, Ramakrishnan & Livny (1996). Setting n_clusters=None returns the leaf subclusters themselves as clusters. Setting n_clusters to an estimator (e.g. KMeans) changes the global step. BIRCH is order-dependent; shuffling or multiple passes improve stability.",
    mathConcepts: ['norms', 'central-tendency', 'variance-std'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Summarise data in one pass into a CF-tree of small subclusters, then cluster the subcluster centroids globally.',
      dataTypes: 'Numerical, low-to-moderate dimensions',
      dataRequirements: 'Large datasets and streams (100k+ rows)',
      scaling: 'required',
      scalingNote: 'The threshold is a single radius in feature space; features must share a scale for it to be meaningful.',
      assumptions: ['Roughly spherical clusters', 'Low-to-moderate dimensionality'],
      hyperparams: [
        ['threshold', 'Subcluster radius. Too low → huge tree; too high → coarse, merged clusters.'],
        ['branching_factor', 'Max children per node (default 50).'],
        ['n_clusters', 'Final number of clusters, or an estimator for the global step, or None.'],
      ],
      complexity: 'O(n) single pass for the CF-tree + cost of global clustering on subclusters',
      overfitting: 'Not applicable',
      evaluation: 'Sampled silhouette, Davies-Bouldin; ARI/NMI if labels exist',
      trainSpeed: 4, predictSpeed: 4, interpretability: 3,
      library: 'sklearn.cluster.Birch',
    },
  },

  'gmm': {
    summary: "Gaussian Mixture Model: data as a mix of k Gaussians fitted by EM; gives soft cluster probabilities and elliptical clusters of different sizes.",
    simple: "A GMM assumes your data was produced by k overlapping bell-shaped (Gaussian) blobs, each with its own centre, shape and size. It learns these blobs with the Expectation-Maximisation (EM) algorithm and then tells you, for every point, the probability it came from each blob. So instead of \"customer 17 is in segment 2\" you get \"60% segment 2, 35% segment 1, 5% segment 3\". The number of components is chosen with BIC/AIC.",
    why: "K-Means only finds round, equally sized clusters and gives hard labels. GMM models elliptical, tilted and differently sized clusters, provides calibrated-ish membership probabilities, and is a proper density model — so it can also score how unusual a point is (anomaly detection) and generate samples.",
    how: [
      "Scale features; choose n_components (k) and covariance_type: 'full' (any ellipse per cluster), 'tied' (same ellipse for all), 'diag' (axis-aligned), 'spherical' (round, like K-Means).",
      "Initialise means (by default from K-Means), covariances and mixing weights.",
      "E-step: for every point, compute responsibilities — the posterior probability that each component generated it (Bayes' theorem).",
      "M-step: update each component's weight, mean and covariance using the responsibility-weighted points.",
      "Repeat E and M steps until the log-likelihood improves by less than tol.",
      "Run several initialisations (n_init) because EM finds local optima.",
      "Choose k and covariance_type by the lowest BIC across a grid; predict_proba gives soft memberships, score_samples gives log-density.",
    ],
    whenToUse: [
      "Clusters are elliptical, overlapping or of different sizes/orientations",
      "You need soft membership probabilities",
      "Density estimation and anomaly scoring (low likelihood = unusual)",
      "Choosing k in a principled way with BIC",
    ],
    whenToAvoid: [
      "Non-Gaussian shapes (moons, rings) — use density or spectral methods",
      "Very high dimensions with 'full' covariance (p² parameters per component) — use 'diag' or reduce dimensions",
      "Heavy outliers (they distort means/covariances)",
    ],
    pros: [
      "Soft assignments with probabilities",
      "Flexible elliptical clusters; principled model selection with BIC/AIC",
      "Generative: score_samples for anomaly detection, sample() to simulate",
      "predict() for new points",
    ],
    cons: [
      "Assumes Gaussian components",
      "EM converges to local optima; sensitive to initialisation",
      "Many parameters with full covariance → needs more data",
      "Can produce singular covariances (use reg_covar)",
    ],
    math: {
      formulas: [
        { label: 'Mixture density', tex: String.raw`p(x) = \sum_{j=1}^{k} \pi_j\, \mathcal{N}(x \mid \mu_j, \Sigma_j),\qquad \sum_j \pi_j = 1` },
        { label: 'Log-likelihood maximised by EM', tex: String.raw`\ell(\theta) = \sum_{i=1}^{n} \log \sum_{j=1}^{k} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)` },
        { label: 'E-step: responsibilities', tex: String.raw`\gamma_{ij} = \frac{\pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}{\sum_{l} \pi_l\, \mathcal{N}(x_i \mid \mu_l, \Sigma_l)}` },
        { label: 'M-step', tex: String.raw`N_j = \sum_i \gamma_{ij},\quad \pi_j = \frac{N_j}{n},\quad \mu_j = \frac{1}{N_j}\sum_i \gamma_{ij} x_i,\quad \Sigma_j = \frac{1}{N_j}\sum_i \gamma_{ij}(x_i-\mu_j)(x_i-\mu_j)^\top` },
        { label: 'Bayesian Information Criterion', tex: String.raw`\text{BIC} = -2\,\ell(\hat\theta) + d \ln n` },
      ],
      symbols: [
        [String.raw`\pi_j`, 'mixing weight of component j'],
        [String.raw`\mu_j, \Sigma_j`, 'mean vector and covariance matrix of component j'],
        [String.raw`\gamma_{ij}`, 'responsibility: P(component j | x_i)'],
        ['d', 'number of free parameters'],
      ],
      notes: "The E-step is Bayes' theorem; the M-step is weighted maximum-likelihood estimation. BIC penalises extra parameters more strongly than AIC, so it prefers simpler models — pick the k and covariance_type with the lowest BIC.",
    },
    example: "A bank segments credit-card customers by monthly spend (₹), number of transactions and revolve ratio. A GMM with full covariance and k = 4 chosen by BIC reveals an elongated 'transactors' cluster and a small, tilted 'heavy revolvers' cluster K-Means split incorrectly. Customers with < 50% top membership are routed to a mixed-offer campaign, and points with very low likelihood are sent to the fraud team.",
    code: String.raw`import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(42)
X = np.vstack([
    rng.multivariate_normal([0, 0], [[6, 3.5], [3.5, 2.5]], 400),    # long, tilted cluster
    rng.multivariate_normal([5, -3], [[0.4, 0], [0, 0.4]], 250),     # small, tight cluster
    rng.multivariate_normal([1, -5], [[3, 0], [0, 0.5]], 250),       # wide, flat cluster
])
y = np.repeat([0, 1, 2], [400, 250, 250])
X = StandardScaler().fit_transform(X)

best, best_bic = None, np.inf
for cov in ["spherical", "diag", "tied", "full"]:
    for k in range(1, 7):
        gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=3, random_state=42).fit(X)
        bic = gm.bic(X)
        if bic < best_bic:
            best, best_bic = gm, bic
print(f"Best by BIC: k={best.n_components}, covariance_type={best.covariance_type}, BIC={best_bic:.1f}")

labels = best.predict(X)
print(f"ARI  GMM={adjusted_rand_score(y, labels):.3f}   "
      f"KMeans={adjusted_rand_score(y, KMeans(3, n_init=10, random_state=42).fit_predict(X)):.3f}")
probs = best.predict_proba(X)
print("Soft memberships of 3 points:\n", probs[[0, 450, 700]].round(3))
print(f"Ambiguous points (max prob < 0.8): {(probs.max(axis=1) < 0.8).mean():.1%}")
print("Lowest log-likelihood (most unusual) point index:", np.argmin(best.score_samples(X)))`,
    output: "Prints the k and covariance type chosen by BIC (k = 3, 'full'), a much higher ARI for GMM (≈ 0.97) than K-Means (≈ 0.70) on these elongated, differently sized clusters, soft membership probabilities, the share of ambiguous points, and the index of the most anomalous point.",
    pitfalls: [
      "Choosing k by log-likelihood alone (always increases with k) — use BIC/AIC",
      "Using 'full' covariance with many features and little data — overfits; try 'diag'",
      "Not scaling features",
      "Treating predict_proba as perfectly calibrated when the Gaussian assumption is wrong",
    ],
    related: ['kmeans', 'fuzzy-cmeans', 'kernel-density-estimation', 'elliptic-envelope', 'anomaly-detection', 'silhouette-score'],
    next: ['silhouette-score', 'anomaly-detection'],
    nextText: "Validate clusters (BIC, silhouette, business review); reuse the fitted density for anomaly scoring if useful.",
    advanced: "BayesianGaussianMixture places a Dirichlet (process) prior on weights, effectively switching off unneeded components so you can set a generous n_components. K-Means is the limit of a spherical GMM with shared variance → 0 (hard assignments). EM monotonically increases the likelihood but can collapse a component onto one point (singularity); reg_covar adds a small diagonal term to prevent it.",
    mathConcepts: ['normal-distribution', 'mle', 'bayes-theorem', 'covariance', 'probability-distributions', 'convergence'],
    algo: {
      tasks: ['clustering', 'density-estimation', 'anomaly-detection'],
      family: 'probabilistic',
      principle: 'Fit a weighted sum of k Gaussians with Expectation-Maximisation; clusters are components, memberships are posterior probabilities.',
      dataTypes: 'Numerical (continuous)',
      dataRequirements: 'Hundreds to hundreds of thousands of rows; more data for full covariance in many dimensions',
      scaling: 'recommended',
      scalingNote: "Full covariance adapts to feature scales in principle, but scaling improves numerical stability, K-Means initialisation and is essential for 'spherical'/'diag' types.",
      assumptions: ['Each cluster is approximately Gaussian', 'Rows independent', 'Enough data per component to estimate covariances'],
      hyperparams: [
        ['n_components', 'k; too few → merges groups; too many → splits groups/overfits. Choose by BIC.'],
        ['covariance_type', "'full' (flexible, many params), 'tied', 'diag', 'spherical' (K-Means-like)."],
        ['n_init', 'EM restarts; more = more reliable.'],
        ['reg_covar', 'Added to covariance diagonals to avoid singularities.'],
        ['init_params', "'kmeans' (default), 'k-means++', 'random'."],
      ],
      complexity: 'O(n · k · p²) per EM iteration for full covariance (plus O(k · p³) inversions)',
      overfitting: 'Moderate with many components/full covariance; controlled via BIC and reg_covar',
      evaluation: 'BIC/AIC across k and covariance types, silhouette on hard labels, membership entropy, ARI/NMI if labels exist',
      trainSpeed: 3, predictSpeed: 4, interpretability: 3,
      library: 'sklearn.mixture.GaussianMixture / BayesianGaussianMixture',
    },
  },

  'spectral-clustering': {
    summary: "Builds a similarity graph, embeds points with eigenvectors of the graph Laplacian, then runs K-Means in that space — finds non-convex, connected clusters.",
    simple: "Spectral clustering thinks of your data as a social network: points are people, and nearby points are 'friends'. It finds groups that are well connected internally and weakly connected to each other — like communities in a network. Mathematically it uses eigenvectors of a graph matrix to create a new representation in which these communities become easy blobs, then applies K-Means. It handles rings, moons and other shapes that K-Means cannot.",
    why: "Distance-to-centre methods fail when a cluster's points are connected but not compact (a ring). Graph cuts capture connectivity; spectral clustering solves a relaxed version of the graph-cut problem efficiently with linear algebra.",
    how: [
      "Scale features; build an affinity (similarity) matrix W: RBF kernel exp(−γ‖x−y‖²) or a k-nearest-neighbour graph.",
      "Compute degrees D (row sums of W) and the normalised graph Laplacian L = I − D^{-1/2} W D^{-1/2}.",
      "Compute the k eigenvectors of L with the smallest eigenvalues.",
      "Stack them as columns → each point gets a k-dimensional spectral embedding; normalise rows.",
      "Cluster the embedded points with K-Means (or 'discretize' / 'cluster_qr').",
      "Map labels back to the original points.",
    ],
    whenToUse: [
      "Non-convex but well-separated, connected clusters (rings, moons, manifolds)",
      "Data naturally given as a graph or similarity matrix (social networks, co-purchase graphs)",
      "Small-to-medium data (≤ ~10k rows)",
    ],
    whenToAvoid: [
      "Large n — the affinity matrix and eigen-decomposition are expensive",
      "Unknown k (still needed) or heavy noise between clusters",
      "You need predict() for new points",
    ],
    pros: [
      "Finds arbitrarily shaped clusters defined by connectivity",
      "Works directly on any similarity/graph",
      "Strong theoretical grounding (graph cuts)",
    ],
    cons: [
      "O(n²) memory, up to O(n³) eigen-decomposition",
      "Sensitive to affinity choice (gamma, n_neighbors)",
      "Requires k; no out-of-sample predict",
    ],
    math: {
      formulas: [
        { label: 'RBF affinity', tex: String.raw`W_{ij} = \exp\!\big(-\gamma \lVert x_i - x_j \rVert^2\big)` },
        { label: 'Normalised graph Laplacian', tex: String.raw`L_{\text{sym}} = I - D^{-1/2} W D^{-1/2},\qquad D_{ii} = \sum_j W_{ij}` },
        { label: 'Normalised cut objective (relaxed by eigenvectors)', tex: String.raw`\text{Ncut}(A_1,\dots,A_k) = \sum_{j=1}^{k} \frac{\text{cut}(A_j, \bar A_j)}{\text{vol}(A_j)}` },
      ],
      symbols: [
        ['W', 'affinity (similarity) matrix'],
        ['D', 'diagonal degree matrix'],
        [String.raw`\gamma`, 'RBF kernel width parameter'],
        [String.raw`\text{cut}(A,\bar A)`, 'total edge weight leaving cluster A'],
        [String.raw`\text{vol}(A)`, 'total degree of nodes in A'],
      ],
      notes: "If the graph has exactly k disconnected components, the Laplacian has k zero eigenvalues whose eigenvectors are indicator vectors of the components — so K-Means in the eigenvector space recovers them perfectly.",
    },
    example: "An e-commerce company builds a co-purchase similarity graph of 3,000 products (two products are similar if often bought together). Spectral clustering with k = 12 on this precomputed affinity finds 'baby care', 'home fitness' and 'pooja essentials' communities that are not compact in any feature space, powering 'frequently bought together' bundles.",
    code: String.raw`from sklearn.datasets import make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import adjusted_rand_score

X, y = make_circles(n_samples=600, factor=0.45, noise=0.05, random_state=42)
X = StandardScaler().fit_transform(X)

km = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)
print(f"KMeans ARI: {adjusted_rand_score(y, km):.3f}")
for affinity, kw in [("nearest_neighbors", {"n_neighbors": 10}), ("rbf", {"gamma": 1.0}), ("rbf", {"gamma": 20.0})]:
    sc = SpectralClustering(n_clusters=2, affinity=affinity, assign_labels="kmeans", random_state=42, **kw)
    print(f"Spectral ({affinity}, {kw}) ARI: {adjusted_rand_score(y, sc.fit_predict(X)):.3f}")`,
    output: "Shows K-Means failing on concentric circles (ARI ≈ 0) while spectral clustering with a nearest-neighbour graph recovers both rings (ARI ≈ 1.0); the RBF results depend strongly on gamma.",
    pitfalls: [
      "Leaving RBF gamma at a default that does not match the data scale — try a kNN affinity first",
      "Running on 100k points (memory blow-up)",
      "Not scaling features before building the affinity",
    ],
    related: ['kmeans', 'agglomerative-clustering', 'dbscan', 'kernel-pca', 'affinity-propagation'],
    next: ['silhouette-score', 'adjusted-rand-index'],
    nextText: "Evaluate with silhouette (or ARI/NMI when labels exist); compare against DBSCAN/HDBSCAN for non-convex shapes.",
    advanced: "Ng, Jordan & Weiss (2002) and Shi & Malik (2000). For large graphs use sparse kNN affinities with eigen_solver='amg' (pyamg) or Nyström approximations. The eigengap heuristic — a large jump between consecutive eigenvalues — suggests the number of clusters. Spectral clustering is closely related to kernel K-Means and Laplacian Eigenmaps.",
    mathConcepts: ['eigen', 'matrix-multiplication', 'norms', 'scalars-vectors-matrices'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Embed points using the smallest eigenvectors of a similarity-graph Laplacian, then cluster the embedding with K-Means.',
      dataTypes: 'Numerical features or a precomputed similarity/graph',
      dataRequirements: 'Small to medium (≤ ~10k rows; more with sparse graphs)',
      scaling: 'required',
      scalingNote: 'RBF or kNN affinities are built from feature distances, so unscaled features distort the graph.',
      assumptions: ['Clusters are well connected internally and weakly connected to each other', 'k known'],
      hyperparams: [
        ['n_clusters', 'k; the eigengap can guide it.'],
        ['affinity', "'rbf', 'nearest_neighbors', 'precomputed'."],
        ['gamma (rbf)', 'Too small → everything similar, clusters merge; too large → graph falls apart into fragments.'],
        ['n_neighbors', 'kNN graph size; too small → disconnected graph, too large → bridges clusters.'],
        ['assign_labels', "'kmeans', 'discretize', 'cluster_qr'."],
      ],
      complexity: 'O(n²) memory for dense affinity; O(n³) dense eigen-decomposition (less with sparse solvers)',
      overfitting: 'Not applicable; affinity parameters control granularity',
      evaluation: 'Silhouette (can understate quality for non-convex clusters), ARI/NMI if labels exist, eigengap inspection',
      trainSpeed: 2, predictSpeed: 1, interpretability: 2,
      library: 'sklearn.cluster.SpectralClustering',
    },
  },

  'affinity-propagation': {
    summary: "Finds exemplar points by passing 'responsibility' and 'availability' messages between all pairs; the number of clusters emerges from the preference parameter.",
    simple: "In Affinity Propagation every data point 'votes' for which other point should represent it. Points exchange messages: \"you would be a good representative for me\" (responsibility) and \"I am available to represent you\" (availability). After many rounds, a set of exemplars — real data points — emerges, and each point joins its exemplar. You do not set k; instead the preference value controls how many exemplars appear.",
    why: "It picks k automatically and returns actual representative points, which is handy when you want 'the most typical item' for each group (e.g. a representative product, sentence or face) and when similarities are not Euclidean or not even symmetric.",
    how: [
      "Compute a similarity matrix S (default: negative squared Euclidean distance); scale features first.",
      "Set each point's preference S(k,k) — its willingness to be an exemplar (default: median similarity → moderate number of clusters).",
      "Responsibility update: r(i,k) = s(i,k) − max over other candidates k′ of [a(i,k′) + s(i,k′)] — how well k suits i compared with alternatives.",
      "Availability update: a(i,k) = min(0, r(k,k) + sum of positive responsibilities others send to k) — how much support k has to be an exemplar.",
      "Apply damping (e.g. 0.5–0.9) to avoid oscillation; iterate until exemplars are stable for convergence_iter rounds.",
      "Exemplars are points with r(k,k) + a(k,k) > 0; every other point joins the exemplar maximising a(i,k) + r(i,k).",
    ],
    whenToUse: [
      "Small datasets (≤ a few thousand rows) where you want exemplars and k chosen automatically",
      "Custom, possibly asymmetric similarities (e.g. text similarity, user-defined scores)",
      "Picking representative items for summaries or catalogues",
    ],
    whenToAvoid: [
      "Large n — O(n²) memory and time per iteration",
      "When you have a firm k (K-Means/K-Medoids are simpler)",
      "When results must be stable across parameter tweaks (sensitive to preference and damping)",
    ],
    pros: [
      "No need to specify k",
      "Exemplars are real data points",
      "Works with arbitrary (even non-metric) similarities",
      "Deterministic given parameters",
    ],
    cons: [
      "Quadratic memory/time; slow",
      "Number of clusters depends on preference, which is not intuitive",
      "Can fail to converge (tune damping)",
      "Often produces many small clusters with default preference",
    ],
    math: {
      formulas: [
        { label: 'Responsibility', tex: String.raw`r(i,k) \leftarrow s(i,k) - \max_{k' \ne k}\big\{a(i,k') + s(i,k')\big\}` },
        { label: 'Availability', tex: String.raw`a(i,k) \leftarrow \min\Big(0,\ r(k,k) + \sum_{i' \notin \{i,k\}} \max\big(0, r(i',k)\big)\Big)` },
        { label: 'Self-availability', tex: String.raw`a(k,k) \leftarrow \sum_{i' \ne k} \max\big(0, r(i',k)\big)` },
        { label: 'Damped update', tex: String.raw`m_{\text{new}} = \lambda\, m_{\text{old}} + (1-\lambda)\, m_{\text{computed}}` },
      ],
      symbols: [
        ['s(i,k)', 'similarity of point i to candidate exemplar k (s(k,k) = preference)'],
        ['r(i,k)', 'responsibility message from i to k'],
        ['a(i,k)', 'availability message from k to i'],
        [String.raw`\lambda`, 'damping factor (0.5–1)'],
      ],
      notes: "Lower (more negative) preferences mean fewer points want to be exemplars → fewer clusters; setting preference to the minimum similarity gives few clusters, the median gives a moderate number.",
    },
    example: "A news aggregator groups 1,500 daily headlines using cosine similarity of sentence embeddings. Affinity Propagation finds 140 story clusters without a preset k, and each cluster's exemplar headline is displayed as the story title on the app's home screen.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.7, random_state=42)
X = StandardScaler().fit_transform(X)
S = -euclidean_distances(X, squared=True)

for name, pref in [("median (default)", np.median(S)), ("min similarity", S.min()), ("10x min", 10 * S.min())]:
    ap = AffinityPropagation(preference=pref, damping=0.8, max_iter=500, random_state=42).fit(X)
    k = len(ap.cluster_centers_indices_)
    sil = silhouette_score(X, ap.labels_) if 1 < k < len(X) else float("nan")
    print(f"preference={name:16s} clusters={k:2d}  ARI={adjusted_rand_score(y, ap.labels_):.3f}  silhouette={sil:.3f}")

ap = AffinityPropagation(preference=S.min(), damping=0.8, random_state=42).fit(X)
print("Exemplar row indices:", ap.cluster_centers_indices_)`,
    output: "On these clean, well-separated blobs both the median and the minimum preference find the 4 true clusters (ARI 1.0), while a much lower preference merges two of them (3 clusters, lower ARI and silhouette) — preference directly controls the cluster count. Also prints the indices of the real data points chosen as exemplars.",
    pitfalls: [
      "Leaving the default (median) preference on noisy real data and getting dozens of tiny clusters",
      "Running on 50k points (n² messages)",
      "Ignoring ConvergenceWarning — increase damping/max_iter",
      "Not scaling features when using Euclidean similarity",
    ],
    related: ['kmedoids', 'kmeans', 'spectral-clustering', 'sentence-embeddings', 'silhouette-score'],
    next: ['silhouette-score'],
    nextText: "Tune preference while monitoring silhouette and the number of clusters; check exemplars make business sense.",
    advanced: "Frey & Dueck (2007). Affinity Propagation can be derived as max-sum belief propagation on a factor graph for the exemplar-selection problem (a relative of the facility-location problem). With sparse similarities (only kNN pairs), memory drops to O(nk).",
    mathConcepts: ['norms', 'dot-product', 'convergence'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Exchange responsibility/availability messages between all point pairs until a set of exemplar points emerges.',
      dataTypes: 'Numerical features or any (even asymmetric) precomputed similarity',
      dataRequirements: 'Small (≤ ~5k rows)',
      scaling: 'required',
      scalingNote: 'Default similarity is negative squared Euclidean distance, which is dominated by large-unit features unless scaled.',
      assumptions: ['Meaningful similarity', 'Clusters can be represented by a real exemplar point'],
      hyperparams: [
        ['preference', 'Exemplar willingness. Higher (closer to 0) → more clusters; lower → fewer.'],
        ['damping', '0.5–0.99; higher → slower but more stable convergence.'],
        ['max_iter / convergence_iter', 'Iteration limits and stability window.'],
        ['affinity', "'euclidean' or 'precomputed'."],
      ],
      complexity: 'O(n² · iterations) time and O(n²) memory',
      overfitting: 'Not applicable; preference controls granularity',
      evaluation: 'Silhouette, number of clusters vs preference, exemplar review; ARI/NMI if labels exist',
      trainSpeed: 1, predictSpeed: 4, interpretability: 4,
      library: 'sklearn.cluster.AffinityPropagation',
    },
  },
};
