// Stage 6 — Clustering: groups, decision, centroid-based and density-based algorithms
export default {
  's6-clu': {
    summary: "Unsupervised grouping of similar rows when no labels exist — customer segments, store clusters, anomaly-adjacent structure.",
    simple: "Clustering finds natural groups in data without being told the answers. Pick the family by the shape of your problem: centroid methods (K-Means) when you roughly know the number of compact groups; density methods (DBSCAN/HDBSCAN) for odd shapes, unknown cluster count and noise; hierarchical methods when you want a tree of groups; model/graph methods (GMM, spectral) for soft memberships or non-convex, graph-like structure. Always scale features and judge results by both metrics (silhouette) and business sense.",
    why: "Labels are expensive or non-existent for many business questions (\"what kinds of customers do we have?\"). Clustering turns raw behaviour into actionable segments, compresses data, and creates features for later supervised models.",
    related: ['dec-clu-algo', 'kmeans', 'dbscan', 'gmm', 'silhouette-score', 'standard-scaler'],
    next: ['dec-clu-algo'],
    nextText: "Answer the decision questions to pick a clustering family.",
  },

  'dec-clu-algo': {
    summary: "Choose a clustering family from what you know about the number, shape and nature of the groups.",
    simple: "Ask four questions. Do I roughly know how many groups there are and expect compact, blob-like clusters? → centroid-based (K-Means). Is the number unknown, are shapes irregular, and should outliers be left unassigned? → density-based (DBSCAN, HDBSCAN). Do I want a tree of nested groups to cut at any level? → hierarchical. Do I need soft (probabilistic) membership or are clusters defined by connectivity in a similarity graph? → model & graph-based (GMM, spectral).",
    why: "Every clustering algorithm has a built-in definition of what a cluster is: a centre (K-Means), a dense region (DBSCAN), a merge history (hierarchical) or a probability distribution / graph component (GMM, spectral). Picking an algorithm whose definition does not match your data produces confident-looking but meaningless groups.",
    how: [
      "Do you know (or can you bound) the number of clusters k, and are clusters roughly round and of similar size? → Centroid-based: K-Means (Mini-Batch for millions of rows, K-Medoids for robustness/custom distances, Fuzzy C-Means for partial membership).",
      "Is k unknown, are shapes elongated or curved, and do you expect noise/outliers that should not be forced into a cluster? → Density-based: HDBSCAN first, DBSCAN if density is uniform, OPTICS to explore varying density, Mean Shift for mode-seeking.",
      "Do stakeholders want to see a hierarchy (sub-segments within segments) or a dendrogram to choose the cut? → Hierarchical: agglomerative with Ward/average linkage; BIRCH for very large data.",
      "Do you need a probability of belonging to each cluster, elliptical clusters of different sizes, or clusters defined by graph connectivity? → Model & graph-based: GMM (soft, elliptical, BIC to pick k), Spectral (non-convex via similarity graph), Affinity Propagation (exemplars, k chosen automatically).",
      "How big is the data? > 100k rows rules out O(n²) methods (agglomerative, spectral, affinity propagation, OPTICS without care); prefer Mini-Batch K-Means, BIRCH, HDBSCAN.",
      "In every case: scale features, try 2–3 candidates, compare silhouette / Davies-Bouldin and — most importantly — whether the clusters make business sense.",
    ],
    example: "A retail chain with 2.4 lakh loyalty customers wants marketing segments using RFM features (recency, frequency, monetary value in ₹). Marketing wants 4–6 segments of comparable size to target campaigns → centroid branch, K-Means with k chosen by silhouette (k = 5). Separately, the fraud team wants to find unusual purchase-location patterns with unknown count and lots of noise → density branch, HDBSCAN, which leaves 3% of customers as 'noise' for review.",
    pitfalls: [
      "Picking K-Means by habit for data with curved or very unequal clusters",
      "Forgetting to scale features — distance-based clustering is dominated by large-unit columns (₹ vs counts)",
      "Trusting a single metric: silhouette favours convex clusters and can mislead for density-based results",
      "Running O(n²) algorithms on hundreds of thousands of rows",
    ],
    related: ['kmeans', 'dbscan', 'hdbscan', 'agglomerative-clustering', 'gmm', 'spectral-clustering', 'silhouette-score'],
    next: ['s6-clu-centroid', 's6-clu-density', 's6-clu-model'],
  },

  's6-clu-centroid': {
    summary: "Clusters defined by a centre point: K-Means, Mini-Batch K-Means, K-Medoids and Fuzzy C-Means.",
    simple: "Centroid methods assign each row to its nearest centre and move the centres to the middle of their rows. Use K-Means by default; Mini-Batch K-Means for millions of rows; K-Medoids when outliers or a non-Euclidean distance matter (centres are real data points); Fuzzy C-Means when a row can belong partly to several clusters.",
    related: ['kmeans', 'minibatch-kmeans', 'kmedoids', 'fuzzy-cmeans', 'inertia'],
    next: ['kmeans'],
  },

  's6-clu-density': {
    summary: "Clusters are dense regions separated by sparse ones: DBSCAN, HDBSCAN, OPTICS and Mean Shift.",
    simple: "Density methods grow clusters through crowded areas and label isolated points as noise, so they find arbitrary shapes and do not need k. Start with HDBSCAN (handles varying density, few parameters); use DBSCAN when density is uniform and you can pick eps from a k-distance plot; OPTICS to visualise structure at many densities; Mean Shift to find density peaks (modes) on small, low-dimensional data.",
    related: ['dbscan', 'hdbscan', 'optics', 'mean-shift', 'local-outlier-factor'],
    next: ['hdbscan', 'dbscan'],
  },

  'kmeans': {
    summary: "Partitions data into k clusters by repeatedly assigning points to the nearest centroid and moving centroids to the cluster mean.",
    simple: "K-Means places k centre points, assigns every row to its closest centre, then moves each centre to the average of its rows — and repeats until nothing changes. The result is k compact, roughly round groups. You must choose k yourself, usually by trying several values and looking at the elbow of the inertia curve and the silhouette score.",
    why: "It is the simplest, fastest and most widely used clustering method: easy to explain (\"each segment has an average customer\"), scales to large data, and the centroids are directly interpretable profiles.",
    how: [
      "Scale features (StandardScaler) so each contributes equally to Euclidean distance.",
      "Choose k and initialise k centroids with k-means++ (spreads initial centres apart).",
      "Assignment step: assign each point to the nearest centroid (squared Euclidean distance).",
      "Update step: move each centroid to the mean of the points assigned to it.",
      "Repeat assignment and update until assignments stop changing or the improvement is below tol.",
      "Run several initialisations (n_init) and keep the solution with the lowest inertia, because K-Means finds only local minima.",
      "Choose k: plot inertia vs k (elbow) and silhouette vs k; combine with business constraints (e.g. marketing can run 5 campaigns).",
    ],
    whenToUse: [
      "Customer/product segmentation with numeric features and a rough idea of k",
      "Clusters expected to be compact, convex and similar in size",
      "Large data needing a fast, simple method; vector quantisation / colour compression",
      "Creating cluster-ID or distance-to-centroid features for supervised models",
    ],
    whenToAvoid: [
      "Non-convex shapes (moons, rings) or very different cluster sizes/densities",
      "Lots of outliers (means are pulled by them — try K-Medoids or HDBSCAN)",
      "Categorical-only data (use K-Modes / K-Prototypes or Gower + K-Medoids)",
      "Very high-dimensional sparse data without dimensionality reduction",
    ],
    pros: [
      "Fast: linear in n; scales to millions with Mini-Batch",
      "Simple to explain; centroids are interpretable cluster profiles",
      "predict() assigns new points instantly",
      "Guaranteed convergence (to a local optimum)",
    ],
    cons: [
      "Must specify k",
      "Assumes spherical, equal-variance clusters; sensitive to scaling",
      "Sensitive to outliers and initialisation",
      "Every point is forced into a cluster (no noise label)",
    ],
    math: {
      formulas: [
        { label: 'Objective (inertia / within-cluster sum of squares)', tex: String.raw`J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert^2` },
        { label: 'Assignment step', tex: String.raw`c_i = \arg\min_{j} \lVert x_i - \mu_j \rVert^2` },
        { label: 'Update step', tex: String.raw`\mu_j = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i` },
        { label: 'Silhouette of point i', tex: String.raw`s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}` },
      ],
      symbols: [
        [String.raw`\mu_j`, 'centroid of cluster j'],
        ['C_j', 'set of points in cluster j'],
        ['a(i)', 'mean distance from i to points in its own cluster'],
        ['b(i)', 'mean distance from i to points in the nearest other cluster'],
      ],
      notes: "Both steps can only decrease J, so the algorithm always converges — but only to a local minimum, hence n_init restarts. Silhouette ranges from −1 to 1; values above ~0.5 indicate well-separated clusters.",
    },
    example: "A D2C skincare brand clusters 80,000 customers on scaled RFM features: days since last order, orders per year, and annual spend (₹). Silhouette peaks at k = 4: \"loyal high spenders\" (avg ₹14,500/yr), \"new customers\", \"discount-driven\", and \"lapsed\". Each centroid becomes a persona for the CRM team, and new customers are assigned to a segment with predict() at sign-up.",
    code: String.raw`from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import numpy as np

X, _ = make_blobs(n_samples=1000, centers=4, cluster_std=[1.0, 1.5, 0.8, 1.2], random_state=42)
X = X * np.array([1.0, 500.0])               # second feature in rupees: very different scale
X_scaled = StandardScaler().fit_transform(X)

print(" k   inertia   silhouette")
for k in range(2, 8):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(X_scaled)
    print(f"{k:2d} {km.inertia_:9.1f}   {silhouette_score(X_scaled, km.labels_):.3f}")

best = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X_scaled)
print("Cluster sizes:", np.bincount(best.labels_))
print(f"Davies-Bouldin (lower is better): {davies_bouldin_score(X_scaled, best.labels_):.3f}")
print("New point assigned to cluster:", best.predict(X_scaled[:1]))`,
    output: "Prints inertia (steadily falling, with an elbow at k = 4) and silhouette (peaking at k = 4, ≈ 0.77) for k = 2…7, then cluster sizes, the Davies-Bouldin index and the cluster assigned to a new point.",
    pitfalls: [
      "Not scaling: a feature in ₹ dominates one measured in counts",
      "Choosing k only by the elbow, which is often ambiguous — combine with silhouette and business needs",
      "Interpreting clusters on the scaled data — inverse-transform centroids to original units for reporting",
      "Using K-Means on one-hot categorical data (means of 0/1 columns are not meaningful)",
      "Single run with n_init=1 — results vary with initialisation",
    ],
    related: ['minibatch-kmeans', 'kmedoids', 'gmm', 'inertia', 'silhouette-score', 'standard-scaler', 'pca'],
    next: ['silhouette-score', 'inertia'],
    nextText: "Choose k with the elbow (inertia) and silhouette score, then profile clusters in original units.",
    advanced: "K-Means is a special case of a GMM with equal, spherical covariances and hard assignments (the 'hard EM' limit). Lloyd's algorithm is O(n·k·p) per iteration; Elkan's variant uses the triangle inequality to skip distance computations. k-means++ seeding gives an O(log k) approximation guarantee in expectation. For mixed numeric/categorical data use K-Prototypes (kmodes package).",
    mathConcepts: ['norms', 'central-tendency', 'variance-std', 'local-minima', 'convergence', 'cost-function'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Alternate assigning points to the nearest centroid and moving centroids to cluster means, minimising within-cluster squared distance.',
      dataTypes: 'Numerical (continuous); categorical only after careful encoding',
      dataRequirements: 'Hundreds to millions of rows; low-to-moderate dimensions (reduce with PCA if many)',
      scaling: 'required',
      scalingNote: 'Euclidean distance is scale-dependent: a column in ₹ (thousands) would dominate a column of counts (single digits). Standardise first.',
      assumptions: ['Clusters are spherical/convex', 'Similar size and variance', 'k known or chosen by validation', 'Euclidean distance is meaningful'],
      hyperparams: [
        ['n_clusters (k)', 'Too low → merges distinct groups; too high → splits natural groups. Choose by elbow/silhouette.'],
        ['init', "'k-means++' (default, recommended) or 'random'."],
        ['n_init', 'Number of restarts; more = more stable, slower.'],
        ['max_iter / tol', 'Convergence controls.'],
      ],
      complexity: 'O(n · k · p · iterations); prediction O(k · p) per point',
      overfitting: 'Not overfitting in the supervised sense; too large k fragments clusters',
      evaluation: 'Inertia (elbow), silhouette, Davies-Bouldin, Calinski-Harabasz; ARI/NMI if reference labels exist; business validation',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.cluster.KMeans',
    },
  },

  'minibatch-kmeans': {
    summary: "K-Means that updates centroids from small random batches instead of the full dataset — much faster on millions of rows, slightly less precise.",
    simple: "Mini-Batch K-Means does the same job as K-Means but looks at only a small random handful of rows (say 1,024) at each step to nudge the centroids. That makes it dramatically faster and memory-friendly for huge datasets or streaming data, at the cost of slightly higher inertia (a little less tight clusters).",
    why: "Standard K-Means scans every row each iteration, which is slow for tens of millions of rows. Using small batches (stochastic updates, like SGD) gives nearly the same clusters in a fraction of the time and supports partial_fit for data that arrives in chunks.",
    how: [
      "Scale features and initialise k centroids (k-means++ on a sample).",
      "Draw a random mini-batch of batch_size rows.",
      "Assign each batch point to its nearest centroid.",
      "Update each centroid as a running average: move it towards its assigned batch points with a per-centroid learning rate 1/(count of points it has seen).",
      "Repeat for many batches until centroids stabilise (max_no_improvement batches without improvement).",
      "For streaming data call partial_fit on each new chunk.",
    ],
    whenToUse: [
      "More than ~100k rows, or data that does not fit in memory",
      "Streaming/online segmentation with partial_fit",
      "Quick exploratory clustering of big data before a refined K-Means on a sample",
    ],
    whenToAvoid: [
      "Small data — regular K-Means is fast and slightly better",
      "When the last bit of cluster quality matters more than speed",
      "Same shape limitations as K-Means (non-convex, varying density)",
    ],
    pros: [
      "Orders of magnitude faster than K-Means on big data",
      "Low memory; supports partial_fit for streams",
      "Same interpretable centroids and predict()",
    ],
    cons: [
      "Slightly worse inertia than full K-Means",
      "Results vary more between runs",
      "Inherits K-Means assumptions (spherical clusters, need for k and scaling)",
    ],
    math: {
      formulas: [
        { label: 'Objective (same as K-Means)', tex: String.raw`J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert^2` },
        { label: 'Per-sample centroid update', tex: String.raw`\mu_j \leftarrow (1-\eta_j)\,\mu_j + \eta_j\, x,\qquad \eta_j = \frac{1}{N_j}` },
      ],
      symbols: [
        ['N_j', 'number of points assigned to centroid j so far'],
        [String.raw`\eta_j`, 'per-centroid learning rate (decreases as more points are seen)'],
      ],
      notes: "The update is a stochastic gradient step on the K-Means objective; the decreasing learning rate makes each centroid converge to the running mean of its points.",
    },
    example: "A telecom operator clusters 30 million subscribers' daily usage profiles (data GB, voice minutes, recharge ₹, night-time share) to design plans. Mini-Batch K-Means with k = 8 and batch_size = 4096 finishes in under 2 minutes versus ~40 for K-Means, with inertia only 1.5% higher. New subscribers are assigned nightly with predict().",
    code: String.raw`import time
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

X, y_true = make_blobs(n_samples=30000, centers=6, n_features=5, random_state=42)
X = StandardScaler().fit_transform(X)

for name, model in [("KMeans", KMeans(n_clusters=6, n_init=3, random_state=42)),
                    ("MiniBatchKMeans", MiniBatchKMeans(n_clusters=6, batch_size=1024, n_init=3, random_state=42))]:
    t0 = time.time()
    model.fit(X)
    print(f"{name:16s} time={time.time() - t0:.2f}s  inertia={model.inertia_:,.0f}  "
          f"ARI vs truth={adjusted_rand_score(y_true, model.labels_):.3f}")

# Streaming: feed data in chunks
stream = MiniBatchKMeans(n_clusters=6, random_state=42, n_init=3)
for chunk in range(0, len(X), 5000):
    stream.partial_fit(X[chunk:chunk + 5000])
print("Streaming model cluster centres shape:", stream.cluster_centers_.shape)`,
    output: "Shows Mini-Batch K-Means training faster than K-Means with nearly identical inertia and an ARI close to 1.0 against the true blobs, then fits a streaming model chunk by chunk with partial_fit.",
    pitfalls: [
      "Too small batch_size → noisy centroids; 1024–4096 is a good starting range",
      "Forgetting to scale data before partial_fit — fit the scaler on an initial sample and reuse it",
      "Comparing inertia across different scalings",
    ],
    related: ['kmeans', 'birch', 'online-learning', 'inertia', 'silhouette-score'],
    next: ['silhouette-score', 'inertia'],
    nextText: "Evaluate on a sample with silhouette (it is O(n²)) and inertia; compare with full K-Means on a subset.",
    advanced: "Sculley (2010) introduced the algorithm for web-scale clustering. scikit-learn re-assigns centroids that receive too few points (reassignment_ratio) to avoid dead clusters. Silhouette on millions of rows is expensive; use `silhouette_score(..., sample_size=10000)`.",
    mathConcepts: ['stochastic-gradient-descent', 'mini-batch-gradient-descent', 'norms', 'central-tendency', 'convergence'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'K-Means with stochastic centroid updates computed on small random batches.',
      dataTypes: 'Numerical',
      dataRequirements: 'Shines from ~100k rows to hundreds of millions; streaming data',
      scaling: 'required',
      scalingNote: 'Same Euclidean-distance objective as K-Means — unscaled large-unit features dominate.',
      assumptions: ['Spherical, similar-size clusters', 'k known', 'Batches are random samples of the data'],
      hyperparams: [
        ['n_clusters', 'As in K-Means.'],
        ['batch_size', 'Too small → noisy, unstable centroids; too large → slower, approaches K-Means.'],
        ['max_no_improvement', 'Early-stopping patience in batches.'],
        ['reassignment_ratio', 'Re-seeds centroids that get too few points.'],
      ],
      complexity: 'O(batch_size · k · p) per step — effectively independent of n per iteration',
      overfitting: 'Not applicable in the supervised sense; same k-selection concerns as K-Means',
      evaluation: 'Inertia and sampled silhouette; compare with K-Means on a subset',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.cluster.MiniBatchKMeans',
    },
  },

  'kmedoids': {
    summary: "Like K-Means but each cluster centre is an actual data point (medoid), making it robust to outliers and usable with any distance metric.",
    simple: "K-Medoids picks k real rows as cluster representatives (medoids) and assigns every other row to its closest medoid. It then tries swapping medoids with other points to reduce the total distance. Because centres must be real points and it minimises plain distances (not squared), a few extreme values cannot drag a centre away. It also works with any distance — Manhattan, cosine, or Gower distance for mixed numeric/categorical data.",
    why: "K-Means' means are pulled by outliers and only make sense for Euclidean distance on numeric data. Many business problems need a different distance (e.g. route distance between stores, Gower distance for mixed customer data) or want a representative that actually exists (\"this real customer is the typical member of segment 2\").",
    how: [
      "Choose k and a distance metric; optionally precompute the full distance matrix.",
      "Initialise k medoids (k-medoids++ or the BUILD step of PAM).",
      "Assign each point to its nearest medoid.",
      "Update: within each cluster, choose as new medoid the point with the smallest total distance to the other members (alternate method) — or try swapping medoids with non-medoids and keep swaps that reduce total cost (PAM).",
      "Repeat until the medoids stop changing.",
      "Report the medoids as the cluster representatives.",
    ],
    whenToUse: [
      "Outliers are present and should not distort centres",
      "Non-Euclidean distances: Manhattan, cosine, DTW for time series, Gower for mixed types",
      "You need real, explainable exemplars (an actual store or customer)",
    ],
    whenToAvoid: [
      "Large n (> ~20k) — the distance matrix is O(n²) memory and PAM is slow; use CLARA/CLARANS or K-Means",
      "Arbitrarily shaped clusters (still partition-based)",
    ],
    pros: [
      "Robust to outliers and noise",
      "Works with any distance or dissimilarity matrix",
      "Medoids are real data points — easy to explain",
    ],
    cons: [
      "O(n²) memory/time for the distance matrix; PAM is slower still",
      "Need to choose k",
      "Not in core scikit-learn (scikit-learn-extra or kmedoids packages)",
    ],
    math: {
      formulas: [
        { label: 'Objective', tex: String.raw`J = \sum_{j=1}^{k} \sum_{x_i \in C_j} d(x_i, m_j),\qquad m_j \in \{x_1,\dots,x_n\}` },
        { label: 'Medoid update (alternate method)', tex: String.raw`m_j = \arg\min_{x \in C_j} \sum_{x_i \in C_j} d(x_i, x)` },
      ],
      symbols: [
        ['m_j', 'medoid (an actual data point) of cluster j'],
        ['d', 'any dissimilarity: Euclidean, Manhattan, cosine, Gower…'],
      ],
      notes: "Using an unsquared distance (e.g. Manhattan) makes K-Medoids a multivariate analogue of the median — the reason for its robustness.",
    },
    example: "A cement distributor wants to choose 6 hub warehouses among 900 dealer locations in Maharashtra, using road-travel time as the distance. K-Medoids on the precomputed travel-time matrix picks 6 actual dealer sites as hubs (medoids) and assigns each dealer to its nearest hub — K-Means could have placed a 'centre' in the middle of a hill range.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances, silhouette_score
# pip install scikit-learn-extra  ->  from sklearn_extra.cluster import KMedoids
# Below: a tiny, readable implementation of the alternate K-Medoids algorithm.

def kmedoids(D, k, n_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    medoids = rng.choice(len(D), k, replace=False)
    for _ in range(n_iter):
        labels = np.argmin(D[:, medoids], axis=1)                 # assign to nearest medoid
        new = np.array([np.where(labels == j)[0][np.argmin(D[np.ix_(labels == j, labels == j)].sum(axis=1))]
                        for j in range(k)])                        # most central member
        if set(new) == set(medoids):
            break
        medoids = new
    return medoids, np.argmin(D[:, medoids], axis=1)

X, _ = make_blobs(n_samples=600, centers=3, random_state=42)
X = np.vstack([X, [[40, 40], [45, -35], [-40, 38]]])          # three extreme outliers
D = pairwise_distances(X, metric="manhattan")
medoids, labels = kmedoids(D, k=3)
print("Medoid row indices:", medoids)
print("Medoid coordinates:\n", X[medoids].round(2))
print(f"Silhouette (manhattan): {silhouette_score(D, labels, metric='precomputed'):.3f}")`,
    output: "Prints the indices and coordinates of the three medoids — real points near the blob centres, unaffected by the three extreme outliers — and the silhouette score computed on the Manhattan distance matrix.",
    pitfalls: [
      "Running on 200k rows and running out of memory for the n × n distance matrix",
      "Forgetting to scale numeric features when using Euclidean/Manhattan distance",
      "Assuming scikit-learn-extra is installed in production environments",
    ],
    related: ['kmeans', 'affinity-propagation', 'robust-methods', 'silhouette-score', 'agglomerative-clustering'],
    next: ['silhouette-score'],
    nextText: "Evaluate with silhouette on the same distance metric you clustered with.",
    advanced: "PAM (Partitioning Around Medoids) with BUILD + SWAP gives better optima but is O(k(n−k)²) per iteration; FasterPAM (kmedoids package) reduces this dramatically. CLARA runs PAM on samples to scale to large n. With Gower distance it is a standard choice for mixed-type customer data.",
    mathConcepts: ['norms', 'central-tendency', 'local-minima', 'cost-function'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Choose k actual data points as centres that minimise the total distance from members to their medoid.',
      dataTypes: 'Any data with a distance: numeric, mixed (Gower), sequences, geo',
      dataRequirements: 'Small to medium (≤ ~20k rows) because of the O(n²) distance matrix',
      scaling: 'required',
      scalingNote: 'With Euclidean/Manhattan distances on numeric features, unscaled large-unit columns dominate; not needed for a precomputed domain distance (e.g. travel time) or Gower.',
      assumptions: ['Meaningful distance metric', 'Roughly compact clusters', 'k known'],
      hyperparams: [
        ['n_clusters', 'k; choose by silhouette.'],
        ['metric', 'Distance function — the main modelling choice.'],
        ['method', "'alternate' (fast) or 'pam' (better, slower)."],
        ['init', "'k-medoids++', 'build', 'random'."],
      ],
      complexity: 'O(n²) memory; alternate O(n² ) per iteration, PAM O(k(n−k)²)',
      overfitting: 'Not applicable; too large k fragments clusters',
      evaluation: 'Silhouette with the same metric (precomputed), total deviation vs k, business review of medoids',
      trainSpeed: 2, predictSpeed: 4, interpretability: 5,
      library: 'sklearn_extra.cluster.KMedoids (scikit-learn-extra) or kmedoids package',
    },
  },

  'fuzzy-cmeans': {
    summary: "Soft version of K-Means: every point gets a membership degree (0–1) in every cluster instead of one hard label.",
    simple: "Fuzzy C-Means is K-Means with partial membership. A customer could be 70% \"budget shopper\" and 30% \"festive splurger\". Each centre is a weighted average of all points, where points with higher membership pull harder. A fuzziness parameter m controls how soft the memberships are: m close to 1 behaves like K-Means; larger m makes memberships more spread out.",
    why: "Real entities often sit between groups. Hard clustering throws that information away, while memberships show ambiguity, help prioritise borderline cases and give smoother features for downstream models. It is widely used in image segmentation and customer analytics.",
    how: [
      "Scale features; choose the number of clusters c and fuzziness m (typically 2).",
      "Initialise a random membership matrix U (rows sum to 1).",
      "Update centres as membership-weighted means using weights u^m.",
      "Update memberships from relative distances to all centres (closer centres get higher membership).",
      "Repeat until memberships change less than a tolerance.",
      "Hard labels, if needed, are the cluster with the highest membership; the fuzzy partition coefficient (FPC) measures how crisp the partition is.",
    ],
    whenToUse: [
      "Overlapping groups where partial membership is meaningful (customer personas, land-cover pixels, medical images)",
      "You want a confidence-like score of cluster assignment without a full probabilistic model",
    ],
    whenToAvoid: [
      "You need calibrated probabilities with a statistical model (use GMM)",
      "Outlier-heavy data (outliers still get memberships summing to 1)",
      "Non-convex shapes or unknown number of clusters",
    ],
    pros: [
      "Captures overlap and ambiguity",
      "Simple, K-Means-like iterations",
      "Memberships are useful features",
    ],
    cons: [
      "Needs c and m; sensitive to initialisation",
      "Slower than K-Means (computes all point–centre memberships)",
      "Not in scikit-learn (scikit-fuzzy or a short custom implementation)",
      "Same spherical-cluster assumption as K-Means",
    ],
    math: {
      formulas: [
        { label: 'Objective', tex: String.raw`J_m = \sum_{i=1}^{n}\sum_{j=1}^{c} u_{ij}^{\,m}\,\lVert x_i - v_j\rVert^2,\qquad \sum_{j} u_{ij} = 1` },
        { label: 'Centre update', tex: String.raw`v_j = \frac{\sum_i u_{ij}^{\,m} x_i}{\sum_i u_{ij}^{\,m}}` },
        { label: 'Membership update', tex: String.raw`u_{ij} = \left[\sum_{l=1}^{c}\left(\frac{\lVert x_i - v_j\rVert}{\lVert x_i - v_l\rVert}\right)^{\frac{2}{m-1}}\right]^{-1}` },
        { label: 'Fuzzy partition coefficient', tex: String.raw`\text{FPC} = \frac{1}{n}\sum_{i}\sum_{j} u_{ij}^2` },
      ],
      symbols: [
        ['u_{ij}', 'membership of point i in cluster j'],
        ['m', 'fuzziness (> 1); m → 1 gives hard K-Means'],
        ['v_j', 'centre of cluster j'],
      ],
      notes: "FPC is 1 for a perfectly crisp partition and 1/c when all memberships are equal; compare FPC across c to choose the number of clusters.",
    },
    example: "A grocery app segments 50,000 shoppers. Fuzzy C-Means with c = 4 shows 18% of users have no membership above 0.5 — they mix 'weekly staples' and 'late-night snacks' behaviour. Marketing targets these mixed users with combo offers instead of forcing them into one segment.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
# Library option: pip install scikit-fuzzy -> skfuzzy.cluster.cmeans(X.T, c, m, error, maxiter)

def fuzzy_cmeans(X, c, m=2.0, n_iter=150, tol=1e-5, seed=42):
    rng = np.random.default_rng(seed)
    U = rng.random((len(X), c))
    U /= U.sum(axis=1, keepdims=True)
    for _ in range(n_iter):
        W = U ** m
        V = (W.T @ X) / W.sum(axis=0)[:, None]                       # centres
        d = np.linalg.norm(X[:, None, :] - V[None, :, :], axis=2) + 1e-12
        U_new = 1.0 / ((d[:, :, None] / d[:, None, :]) ** (2 / (m - 1))).sum(axis=2)
        if np.abs(U_new - U).max() < tol:
            U = U_new
            break
        U = U_new
    return V, U

X, _ = make_blobs(n_samples=500, centers=3, cluster_std=1.8, random_state=42)
X = StandardScaler().fit_transform(X)
for c in [2, 3, 4]:
    V, U = fuzzy_cmeans(X, c)
    print(f"c={c}: fuzzy partition coefficient = {(U ** 2).sum() / len(X):.3f}")
V, U = fuzzy_cmeans(X, 3)
print("Memberships of first 3 points:\n", U[:3].round(2))
print(f"Share of ambiguous points (max membership < 0.6): {(U.max(axis=1) < 0.6).mean():.2%}")`,
    output: "Prints the fuzzy partition coefficient for c = 2, 3, 4, the membership vectors of three points (rows summing to 1), and the share of ambiguous points that sit between clusters.",
    pitfalls: [
      "Using m too large (≥ 3) — memberships become nearly uniform and uninformative",
      "Interpreting memberships as calibrated probabilities",
      "Not scaling features",
    ],
    related: ['kmeans', 'gmm', 'silhouette-score', 'standard-scaler'],
    next: ['gmm', 'silhouette-score'],
    nextText: "If you need statistically grounded soft assignments, compare with a Gaussian Mixture Model.",
    advanced: "Fuzzy C-Means (Bezdek, 1981) is the soft counterpart of K-Means just as EM for GMM is the probabilistic counterpart. Variants: Possibilistic C-Means (memberships need not sum to 1, more robust to outliers) and Gustafson-Kessel (per-cluster covariance for elliptical clusters).",
    mathConcepts: ['norms', 'partial-derivatives', 'convergence', 'cost-function', 'local-minima'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Alternate membership-weighted centre updates and distance-based membership updates to minimise a fuzzy within-cluster objective.',
      dataTypes: 'Numerical',
      dataRequirements: 'Hundreds to ~100k rows (computes n × c memberships each iteration)',
      scaling: 'required',
      scalingNote: 'Memberships depend on Euclidean distances to centres; unscaled features dominate the distances.',
      assumptions: ['Roughly spherical clusters', 'c known', 'Overlap is meaningful'],
      hyperparams: [
        ['c (n_clusters)', 'Choose with FPC / silhouette.'],
        ['m (fuzziness)', 'Close to 1 → hard K-Means; too large → all memberships ≈ 1/c. 1.5–2.5 typical.'],
        ['tol / max_iter', 'Convergence controls.'],
      ],
      complexity: 'O(n · c² · p) per iteration (O(n · c · p) with an efficient update)',
      overfitting: 'Not applicable; too many clusters fragments data',
      evaluation: 'Fuzzy partition coefficient, partition entropy, silhouette on hard labels',
      trainSpeed: 3, predictSpeed: 4, interpretability: 4,
      library: 'skfuzzy.cluster.cmeans (scikit-fuzzy) or custom numpy',
    },
  },

  'dbscan': {
    summary: "Density-based clustering: points with at least min_samples neighbours within eps form dense cores; clusters grow through cores; isolated points are noise.",
    simple: "DBSCAN draws a small circle of radius eps around every point. If a circle contains at least min_samples points, that point is a \"core\" point in a dense area. Core points that are within eps of each other are chained into the same cluster, border points join their nearby core's cluster, and everything else is labelled noise (−1). It finds clusters of any shape and works out the number of clusters by itself.",
    why: "K-Means assumes round clusters and forces every point into one. Many real patterns — GPS hotspots, delivery zones along roads, fraud rings — are irregularly shaped and surrounded by noise. DBSCAN defines clusters by density connectivity, so it can follow any shape and explicitly flags outliers.",
    how: [
      "Scale features (distances must be comparable).",
      "Choose min_samples (rule of thumb: ≥ dimensions + 1, often 2 × dimensions) and eps.",
      "Pick eps with a k-distance plot: compute each point's distance to its k-th nearest neighbour (k = min_samples), sort, and choose eps at the 'knee' where the curve bends sharply upward.",
      "Mark core points: points with ≥ min_samples neighbours (including itself) within eps.",
      "Connect core points within eps of each other into clusters (density-reachability).",
      "Assign border points (within eps of a core but not core themselves) to that core's cluster.",
      "Label all remaining points as noise (−1).",
    ],
    whenToUse: [
      "Unknown number of clusters with arbitrary shapes (geo/spatial data, sensor patterns)",
      "Data with noise/outliers that should not be forced into clusters",
      "Clusters of roughly similar density",
    ],
    whenToAvoid: [
      "Clusters with very different densities — one eps cannot fit all (use HDBSCAN/OPTICS)",
      "High-dimensional data where distances become uniform (reduce dimensions first)",
      "You need to assign new points with predict() (DBSCAN has no predict; use HDBSCAN or a KNN on core points)",
    ],
    pros: [
      "No need to specify the number of clusters",
      "Finds arbitrary shapes; explicit noise labelling",
      "Only two intuitive parameters; deterministic for core points",
      "Works with any distance metric (e.g. haversine for lat/long)",
    ],
    cons: [
      "Very sensitive to eps; one global density threshold",
      "Struggles with varying densities and high dimensions",
      "No predict() for new points",
      "Border points can be assigned differently depending on order",
    ],
    math: {
      formulas: [
        { label: 'ε-neighbourhood', tex: String.raw`N_\varepsilon(p) = \{\, q \in D : d(p, q) \le \varepsilon \,\}` },
        { label: 'Core point condition', tex: String.raw`|N_\varepsilon(p)| \ge \text{min\_samples}` },
        { label: 'Directly density-reachable', tex: String.raw`q \in N_\varepsilon(p)\ \text{and}\ p\ \text{is a core point}` },
      ],
      symbols: [
        [String.raw`\varepsilon`, 'eps: neighbourhood radius'],
        ['d', 'distance metric (Euclidean, haversine, cosine…)'],
        ['D', 'the dataset'],
      ],
      notes: "A cluster is a maximal set of points that are density-connected: linked through a chain of core points, each within ε of the next.",
    },
    example: "A food-delivery company runs DBSCAN with haversine distance on 2 lakh customer drop-off GPS points in Mumbai (eps = 150 m, min_samples = 30). It finds 340 dense delivery hotspots following the shapes of housing societies and markets, while scattered one-off addresses become noise. Hotspots guide where to place micro-kitchens.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

X, y_true = make_moons(n_samples=600, noise=0.06, random_state=42)
X = np.vstack([X, np.random.default_rng(42).uniform(-1.5, 2.5, (30, 2))])   # add noise points
y_true = np.concatenate([y_true, -np.ones(30, dtype=int)])
X = StandardScaler().fit_transform(X)

# k-distance plot data: distance to the min_samples-th nearest neighbour, sorted
min_samples = 5
dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
k_dist = np.sort(dist[:, -1])
print("k-distance percentiles (50/90/95/99):", np.percentile(k_dist, [50, 90, 95, 99]).round(3))
# import matplotlib.pyplot as plt; plt.plot(k_dist); plt.ylabel("5-NN distance")  # look for the knee

db = DBSCAN(eps=0.25, min_samples=min_samples).fit(X)
labels = db.labels_
print("Clusters found:", len(set(labels)) - (1 if -1 in labels else 0), "| noise points:", (labels == -1).sum())
mask = y_true != -1
print(f"ARI on the moons  DBSCAN: {adjusted_rand_score(y_true[mask], labels[mask]):.3f}   "
      f"KMeans: {adjusted_rand_score(y_true[mask], KMeans(2, n_init=10, random_state=42).fit_predict(X)[mask]):.3f}")`,
    output: "Prints percentiles of the k-distance curve (the jump between the 95th and 99th percentile suggests eps), the number of clusters found (2) and noise points, and an ARI near 1.0 for DBSCAN versus ≈ 0.45 for K-Means on the moon shapes.",
    pitfalls: [
      "Choosing eps by guesswork instead of a k-distance plot",
      "Forgetting to scale features (eps is in feature units)",
      "Using Euclidean distance on raw lat/long — use metric='haversine' with radians",
      "Computing silhouette including noise points (−1) — exclude them or use DBCV",
      "Expecting good results in 50+ dimensions without PCA/UMAP first",
    ],
    related: ['hdbscan', 'optics', 'mean-shift', 'local-outlier-factor', 'anomaly-detection', 'geographical-features', 'silhouette-score'],
    next: ['hdbscan', 'silhouette-score'],
    nextText: "If densities vary or eps is hard to pick, try HDBSCAN; evaluate clusters without the noise points.",
    advanced: "With a spatial index (ball tree / k-d tree) average complexity is about O(n log n); worst case O(n²). The original paper (Ester et al., 1996) suggests min_samples = 4 for 2-D data. DBCV is a density-based validity index better suited than silhouette for non-convex clusters.",
    mathConcepts: ['norms', 'probability-distributions'],
    algo: {
      tasks: ['clustering', 'anomaly-detection'],
      family: 'clustering',
      principle: 'Connect points in dense ε-neighbourhoods into clusters; points in sparse regions are noise.',
      dataTypes: 'Numerical (low-to-moderate dimensions), geo-coordinates with haversine, any metric',
      dataRequirements: 'Hundreds to millions of rows (with spatial index); low dimensions preferred',
      scaling: 'required',
      scalingNote: 'eps is a single radius applied to all features, so features must share a comparable scale (except naturally comparable units like lat/long with haversine).',
      assumptions: ['Clusters are regions of similar density', 'Noise is sparser than clusters', 'Distance metric is meaningful'],
      hyperparams: [
        ['eps', 'Neighbourhood radius. Too small → most points noise, many tiny clusters; too large → clusters merge into one.'],
        ['min_samples', 'Points needed for a core. Too low → noise becomes clusters; too high → small clusters become noise.'],
        ['metric', "'euclidean', 'haversine', 'cosine', 'precomputed'…"],
      ],
      complexity: 'About O(n log n) with an index; O(n²) worst case / memory with precomputed distances',
      overfitting: 'Not applicable; too-small eps fragments data',
      evaluation: 'Silhouette/DBCV on non-noise points, noise fraction, ARI/NMI if labels exist, visual check on 2-D projections',
      trainSpeed: 4, predictSpeed: 2, interpretability: 3,
      library: 'sklearn.cluster.DBSCAN',
    },
  },

  'hdbscan': {
    summary: "Hierarchical DBSCAN: builds a density hierarchy over all eps values and keeps the most stable clusters — handles varying densities with no eps to tune.",
    simple: "HDBSCAN is DBSCAN without the headache of choosing eps. It effectively runs DBSCAN at every possible radius, builds a tree of how clusters split as density increases, and keeps the clusters that persist (are stable) over the widest range. You mainly set min_cluster_size — the smallest group you care about. It finds clusters of different densities and labels noise.",
    why: "DBSCAN's single eps fails when one cluster is tight and another is spread out. HDBSCAN removes eps by considering all density levels at once, making it the most practical default density-based method.",
    how: [
      "Scale features; choose min_cluster_size (and optionally min_samples, which controls how conservative the noise labelling is).",
      "Compute each point's core distance: the distance to its min_samples-th nearest neighbour (a local density estimate).",
      "Define mutual reachability distance between points: max(core distance of a, core distance of b, d(a, b)) — this pushes sparse points away from dense ones.",
      "Build a minimum spanning tree on mutual reachability distances.",
      "Turn the tree into a cluster hierarchy by removing edges from largest to smallest (equivalent to decreasing eps).",
      "Condense the hierarchy: splits that produce groups smaller than min_cluster_size are treated as points 'falling out' as noise.",
      "Select the clusters with maximum stability (how long they persist across density levels); points outside are noise (−1). Probabilities give the strength of membership.",
    ],
    whenToUse: [
      "Unknown number of clusters with varying densities and noise",
      "Exploratory clustering of embeddings (e.g. after UMAP) — a very common pairing",
      "You want density clustering with minimal parameter tuning",
    ],
    whenToAvoid: [
      "You need every point assigned to a cluster (noise is a feature, not a bug)",
      "Very high-dimensional raw data (reduce dimensions first)",
      "Strictly equal-size segments demanded by the business (use K-Means)",
    ],
    pros: [
      "No eps; handles varying densities",
      "Robust noise labelling and membership strength (probabilities_)",
      "Intuitive main parameter: minimum cluster size",
      "Built into scikit-learn ≥ 1.3",
    ],
    cons: [
      "Slower than DBSCAN on large data",
      "Can label many points as noise on diffuse data",
      "No predict() in scikit-learn's version (the standalone hdbscan package has approximate_predict)",
      "Results harder to explain than K-Means centroids",
    ],
    math: {
      formulas: [
        { label: 'Core distance', tex: String.raw`\text{core}_k(a) = d\big(a,\ \text{k-th nearest neighbour of } a\big)` },
        { label: 'Mutual reachability distance', tex: String.raw`d_{\text{mreach}}(a,b) = \max\{\text{core}_k(a),\ \text{core}_k(b),\ d(a,b)\}` },
        { label: 'Cluster stability (λ = 1/distance)', tex: String.raw`S(C) = \sum_{p \in C} \big(\lambda_p - \lambda_{\text{birth}}(C)\big)` },
      ],
      symbols: [
        ['k', 'min_samples'],
        [String.raw`\lambda_p`, 'density level at which point p leaves cluster C'],
        [String.raw`\lambda_{\text{birth}}`, 'density level at which cluster C appears'],
      ],
      notes: "Selecting the set of clusters that maximises total stability (without choosing both a parent and its child) is what replaces the single eps of DBSCAN.",
    },
    example: "A ride-hailing company clusters 1 lakh pickup points in Delhi NCR. Airport and metro-station hotspots are extremely dense, while residential pickups are spread out. DBSCAN either merges residential areas or loses them as noise; HDBSCAN with min_cluster_size = 50 finds both the dense hubs and the broader residential zones, flagging 7% of pickups as noise.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN, DBSCAN
from sklearn.metrics import adjusted_rand_score

# Three clusters with very different densities + uniform noise
X, y = make_blobs(n_samples=[300, 300, 300], centers=[[0, 0], [6, 6], [12, 0]],
                  cluster_std=[0.3, 1.0, 2.0], random_state=42)
rng = np.random.default_rng(42)
X = np.vstack([X, rng.uniform(-4, 18, (60, 2))])
y = np.concatenate([y, -np.ones(60, dtype=int)])
X = StandardScaler().fit_transform(X)

hdb = HDBSCAN(min_cluster_size=25, min_samples=10).fit(X)
db = DBSCAN(eps=0.15, min_samples=10).fit(X)
for name, lab in [("HDBSCAN", hdb.labels_), ("DBSCAN eps=0.15", db.labels_)]:
    k = len(set(lab)) - (1 if -1 in lab else 0)
    print(f"{name:16s} clusters={k}  noise={np.sum(lab == -1):3d}  ARI={adjusted_rand_score(y, lab):.3f}")
print("Mean membership strength per cluster:",
      [round(hdb.probabilities_[hdb.labels_ == c].mean(), 2) for c in sorted(set(hdb.labels_) - {-1})])`,
    output: "Shows HDBSCAN recovering the 3 clusters of very different densities (ARI ≈ 0.93), while DBSCAN with a single eps splits the sparse cluster into pieces and marks many of its points as noise (4 clusters, ARI ≈ 0.82). Also prints HDBSCAN's mean membership strength per cluster.",
    pitfalls: [
      "Setting min_cluster_size too small — dozens of micro-clusters",
      "Feeding raw 300-dimensional embeddings — reduce with UMAP/PCA first",
      "Treating noise as an error to eliminate rather than a useful signal",
      "Expecting predict() for new data in sklearn's implementation",
    ],
    related: ['dbscan', 'optics', 'umap', 'agglomerative-clustering', 'anomaly-detection', 'silhouette-score'],
    next: ['silhouette-score', 'umap'],
    nextText: "Evaluate on non-noise points and visualise clusters in a 2-D UMAP/t-SNE projection.",
    advanced: "Campello, Moulavi & Sander (2013). cluster_selection_method='eom' (excess of mass, default) favours larger stable clusters; 'leaf' gives finer, more homogeneous clusters. cluster_selection_epsilon merges clusters closer than a threshold, combining DBSCAN- and HDBSCAN-like behaviour. Complexity is roughly O(n log n) with spatial indexing for low dimensions.",
    mathConcepts: ['norms', 'probability-distributions'],
    algo: {
      tasks: ['clustering', 'anomaly-detection'],
      family: 'clustering',
      principle: 'Build a hierarchy of density-based clusters over all radii (via mutual-reachability MST) and keep the most stable ones.',
      dataTypes: 'Numerical (low-to-moderate dimensions), embeddings after reduction, any metric',
      dataRequirements: 'Hundreds to a few million rows (low dimensions)',
      scaling: 'required',
      scalingNote: 'Core and mutual-reachability distances are computed across all features; unscaled features distort density estimates.',
      assumptions: ['Clusters are denser than surrounding noise', 'Meaningful distance metric'],
      hyperparams: [
        ['min_cluster_size', 'Smallest meaningful group. Too small → many micro-clusters; too large → real small clusters become noise.'],
        ['min_samples', 'Conservativeness (defaults to min_cluster_size). Higher → more points labelled noise.'],
        ['cluster_selection_method', "'eom' (larger clusters) or 'leaf' (finer clusters)."],
        ['cluster_selection_epsilon', 'Merge clusters closer than this distance.'],
      ],
      complexity: 'About O(n log n) in low dimensions; up to O(n²) in high dimensions',
      overfitting: 'Not applicable; small min_cluster_size fragments data',
      evaluation: 'Noise fraction, DBCV / silhouette on non-noise points, membership probabilities, ARI/NMI if labels exist',
      trainSpeed: 3, predictSpeed: 2, interpretability: 3,
      library: 'sklearn.cluster.HDBSCAN (sklearn ≥ 1.3) or hdbscan package',
    },
  },

  'optics': {
    summary: "Ordering Points To Identify the Clustering Structure: produces a reachability plot revealing clusters at all density levels, then extracts clusters from it.",
    simple: "OPTICS is a relative of DBSCAN that, instead of committing to one eps, orders the points so that neighbours in dense regions stay together and records how 'reachable' each point is. Plotting that reachability in order gives valleys (clusters) and peaks (gaps between clusters). You can then cut the plot at any level or let the xi method find steep valleys automatically.",
    why: "When densities vary, DBSCAN needs a different eps per cluster. OPTICS computes the structure for all eps at once and exposes it visually, which is great for exploring nested or varying-density clusters before committing to a final segmentation.",
    how: [
      "Scale features; choose min_samples (and optionally max_eps to speed up).",
      "Compute the core distance of each point (distance to its min_samples-th neighbour).",
      "Start from an unprocessed point; repeatedly visit the point with the smallest reachability distance from already-processed points (a priority queue), building an ordering.",
      "Reachability distance of p from o = max(core distance of o, d(o, p)).",
      "Plot reachability distance in visit order — valleys are clusters, peaks separate them.",
      "Extract clusters with cluster_method='xi' (steepness threshold) or 'dbscan' (a horizontal cut at eps).",
    ],
    whenToUse: [
      "Exploring data with clusters of varying density or nested clusters",
      "You want a visual diagnostic (reachability plot) to justify cluster choices",
      "Choosing eps for DBSCAN in a principled way",
    ],
    whenToAvoid: [
      "Large datasets (> ~50k rows) — slow in scikit-learn",
      "You just want labels quickly — HDBSCAN is usually simpler and faster",
    ],
    pros: [
      "Handles varying density; no single eps required",
      "Reachability plot is an informative visual summary",
      "Labels noise like DBSCAN",
    ],
    cons: [
      "Slower than DBSCAN/HDBSCAN",
      "xi parameter is less intuitive",
      "No predict() for new points",
    ],
    math: {
      formulas: [
        { label: 'Core distance', tex: String.raw`\text{core}(o) = d\big(o,\ \text{min\_samples-th neighbour of } o\big)` },
        { label: 'Reachability distance of p from o', tex: String.raw`\text{reach}(p, o) = \max\{\text{core}(o),\ d(o, p)\}` },
      ],
      symbols: [
        ['o', 'already-processed point'],
        ['p', 'candidate point being reached'],
      ],
      notes: "A horizontal cut of the reachability plot at height ε gives exactly DBSCAN's clustering with that ε — OPTICS contains all DBSCAN solutions at once.",
    },
    example: "A city planning team clusters 20,000 shop locations in Kolkata. The reachability plot shows deep, narrow valleys for dense markets (New Market, Gariahat) nested within a broader valley for central Kolkata, and shallower valleys for suburban strips — guiding a two-level zoning scheme.",
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import OPTICS, cluster_optics_dbscan
from sklearn.metrics import adjusted_rand_score

X, y = make_blobs(n_samples=[250, 250, 250], centers=[[0, 0], [5, 5], [10, 0]],
                  cluster_std=[0.4, 1.0, 1.8], random_state=42)
X = StandardScaler().fit_transform(X)

opt = OPTICS(min_samples=15, xi=0.05, min_cluster_size=0.05).fit(X)
reach = opt.reachability_[opt.ordering_]               # data for the reachability plot
print("Reachability (ordered) — min/median/max:", np.round([np.nanmin(reach[1:]), np.nanmedian(reach), np.nanmax(reach[1:])], 3))
lab = opt.labels_
print(f"xi extraction:   clusters={len(set(lab) - {-1})}, noise={np.sum(lab == -1)}, ARI={adjusted_rand_score(y, lab):.3f}")

lab_db = cluster_optics_dbscan(reachability=opt.reachability_, core_distances=opt.core_distances_,
                               ordering=opt.ordering_, eps=0.3)
print(f"DBSCAN-style cut at eps=0.3: clusters={len(set(lab_db) - {-1})}, ARI={adjusted_rand_score(y, lab_db):.3f}")
# import matplotlib.pyplot as plt; plt.plot(reach); plt.ylabel("reachability")  # valleys = clusters`,
    output: "Prints summary statistics of the reachability profile, then the clusters and ARI from the automatic xi extraction and from a DBSCAN-style horizontal cut — showing one OPTICS run supports multiple extractions.",
    pitfalls: [
      "Running on hundreds of thousands of points without max_eps — very slow",
      "Not scaling features",
      "Misreading the first reachability value (it is infinite by definition)",
    ],
    related: ['dbscan', 'hdbscan', 'mean-shift', 'agglomerative-clustering', 'silhouette-score'],
    next: ['hdbscan', 'silhouette-score'],
    nextText: "Use the reachability plot to understand structure, then finalise with HDBSCAN or DBSCAN and evaluate.",
    advanced: "Ankerst et al. (1999). The xi method finds 'steep down' and 'steep up' areas whose reachability changes by at least a factor (1 − xi). OPTICS' ordering is closely related to the minimum spanning tree used by HDBSCAN; HDBSCAN adds a principled stability-based extraction.",
    mathConcepts: ['norms'],
    algo: {
      tasks: ['clustering', 'anomaly-detection'],
      family: 'clustering',
      principle: 'Order points by density reachability to reveal clusters at every density level, then extract valleys of the reachability plot.',
      dataTypes: 'Numerical (low dimensions), any metric',
      dataRequirements: 'Small to medium (≤ ~50k rows)',
      scaling: 'required',
      scalingNote: 'Core and reachability distances combine all features; unscaled features dominate.',
      assumptions: ['Clusters are density-connected regions', 'Meaningful distance metric'],
      hyperparams: [
        ['min_samples', 'Density smoothing. Too low → noisy plot; too high → small clusters vanish.'],
        ['xi', 'Steepness threshold for xi extraction. Lower → more, finer clusters.'],
        ['min_cluster_size', 'Smallest cluster extracted.'],
        ['max_eps', 'Upper bound on neighbourhood search; smaller = faster.'],
      ],
      complexity: 'O(n²) worst case; O(n log n) with index and bounded max_eps',
      overfitting: 'Not applicable',
      evaluation: 'Reachability plot inspection, silhouette/DBCV on non-noise points, ARI/NMI if labels exist',
      trainSpeed: 2, predictSpeed: 1, interpretability: 3,
      library: 'sklearn.cluster.OPTICS',
    },
  },

  'mean-shift': {
    summary: "Mode-seeking clustering: shifts each point uphill toward the nearest peak of a kernel density estimate; points reaching the same peak form a cluster.",
    simple: "Imagine the data as a landscape where crowded areas are hills. Mean Shift places a window (of radius = bandwidth) on each point, moves it to the average of the points inside, and repeats — so it climbs to the top of the nearest hill. All points that end at the same hilltop form one cluster. The number of clusters is decided by how many hills there are, which depends on the bandwidth.",
    why: "It needs no k and makes few shape assumptions: clusters are simply the basins of attraction of density peaks. That suits problems like finding modes in colour space (image segmentation) or locating hotspots.",
    how: [
      "Scale features; choose a bandwidth (or estimate it with estimate_bandwidth using a quantile of pairwise distances).",
      "Start a window at each point (or at binned seeds for speed: bin_seeding=True).",
      "Compute the mean of all points within the window (flat kernel) — the mean shift vector points uphill in density.",
      "Move the window to that mean; repeat until it stops moving (converges to a mode).",
      "Merge modes that are within bandwidth of each other.",
      "Assign each point to the mode its window converged to.",
    ],
    whenToUse: [
      "Small, low-dimensional data where k is unknown",
      "Finding density peaks: image colour segmentation, hotspot detection, object tracking",
    ],
    whenToAvoid: [
      "Large datasets (O(n²) per iteration) or high dimensions (density estimation breaks down)",
      "Clusters with different scales — one bandwidth does not fit all",
    ],
    pros: [
      "No need to specify the number of clusters",
      "Single intuitive parameter (bandwidth); arbitrary cluster shapes (basins)",
      "Has predict() to assign new points to the nearest mode",
    ],
    cons: [
      "Slow: quadratic in n",
      "Bandwidth choice drives everything",
      "Poor in high dimensions",
    ],
    math: {
      formulas: [
        { label: 'Mean shift update (kernel K, bandwidth h)', tex: String.raw`m(x) = \frac{\sum_{i} K\!\left(\frac{x_i - x}{h}\right) x_i}{\sum_{i} K\!\left(\frac{x_i - x}{h}\right)}, \qquad x \leftarrow m(x)` },
        { label: 'Kernel density estimate being climbed', tex: String.raw`\hat f(x) = \frac{1}{n h^p} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right)` },
      ],
      symbols: [
        ['h', 'bandwidth (window radius)'],
        ['K', 'kernel (flat in sklearn; Gaussian in many texts)'],
        ['p', 'number of features'],
      ],
      notes: "m(x) − x is proportional to the gradient of the density estimate, so mean shift is gradient ascent on the kernel density estimate with an adaptive step.",
    },
    example: "A fashion e-commerce site segments product photos into dominant colours. Running Mean Shift on the scaled RGB values of 10,000 sampled pixels per image (bandwidth from estimate_bandwidth) finds 4–7 colour modes per image without choosing k, powering a 'shop by colour' filter.",
    code: String.raw`from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import adjusted_rand_score

X, y = make_blobs(n_samples=800, centers=[[1, 1], [-1, -1], [1, -1]], cluster_std=0.4, random_state=42)
X = StandardScaler().fit_transform(X)

for q in [0.1, 0.2, 0.4]:
    bw = estimate_bandwidth(X, quantile=q, random_state=42)
    ms = MeanShift(bandwidth=bw, bin_seeding=True).fit(X)
    print(f"quantile={q}: bandwidth={bw:.2f}  clusters={len(ms.cluster_centers_)}  ARI={adjusted_rand_score(y, ms.labels_):.3f}")

ms = MeanShift(bandwidth=estimate_bandwidth(X, quantile=0.2, random_state=42), bin_seeding=True).fit(X)
print("Modes (cluster centres):\n", ms.cluster_centers_.round(2))
print("New point goes to cluster:", ms.predict([[0.9, 0.9]]))`,
    output: "Shows how the bandwidth controls the number of clusters (small bandwidth → more clusters, large → fewer), the ARI for each setting, the three density modes found with a medium bandwidth, and assignment of a new point via predict().",
    pitfalls: [
      "Using the default bandwidth estimation blindly — check a few quantiles",
      "Running on 100k+ points without bin_seeding or sampling",
      "Not scaling features (bandwidth is one radius for all features)",
    ],
    related: ['kernel-density-estimation', 'dbscan', 'hdbscan', 'kmeans', 'gmm'],
    next: ['silhouette-score', 'kernel-density-estimation'],
    nextText: "Evaluate clusters with silhouette and understand the underlying density with KDE.",
    advanced: "Comaniciu & Meer (2002) popularised Mean Shift for computer vision. With a Gaussian kernel, mean shift is equivalent to EM-like fixed-point iteration on the KDE. Bandwidth can be chosen with KDE bandwidth selectors (Scott/Silverman rules) or adaptively per point.",
    mathConcepts: ['gradients', 'gradient-based-optimization', 'probability-distributions', 'normal-distribution', 'convergence'],
    algo: {
      tasks: ['clustering'],
      family: 'clustering',
      principle: 'Move each point iteratively to the mean of its neighbourhood, climbing to a density mode; points sharing a mode form a cluster.',
      dataTypes: 'Numerical, low dimensions (≤ ~10)',
      dataRequirements: 'Small (≤ ~10k rows, or sampled)',
      scaling: 'required',
      scalingNote: 'A single bandwidth radius applies to all features, so they must be on a common scale.',
      assumptions: ['Clusters correspond to density peaks', 'One bandwidth suits all clusters'],
      hyperparams: [
        ['bandwidth', 'Window radius. Too small → many tiny clusters; too large → everything merges into one.'],
        ['bin_seeding', 'Seed from a grid instead of every point — much faster.'],
        ['cluster_all', 'If False, orphan points far from any mode are labelled −1.'],
      ],
      complexity: 'O(n² · iterations) (fewer with bin seeding)',
      overfitting: 'Not applicable; small bandwidth fragments data',
      evaluation: 'Silhouette, number of modes vs bandwidth, ARI/NMI if labels exist',
      trainSpeed: 1, predictSpeed: 4, interpretability: 3,
      library: 'sklearn.cluster.MeanShift',
    },
  },
};
