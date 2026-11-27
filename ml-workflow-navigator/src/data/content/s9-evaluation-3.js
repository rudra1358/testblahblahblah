// Stage 9 — Model Evaluation: clustering metrics and ranking metrics.
// Running toy example for clustering: 1-D points [1, 2, 8, 9] split into {1, 2} and {8, 9}.
export default {
  's9-clu': {
    summary: 'Metrics for judging clusters: internal scores (silhouette, Davies-Bouldin, Calinski-Harabasz, inertia) without labels, external scores (ARI, NMI) with reference labels.',
    simple: 'Clustering has no correct answer to compare against, so most metrics judge the shape of the groups: are points close to their own cluster and far from others? These internal metrics help choose the number of clusters. If you happen to have reference labels (e.g. known customer types), external metrics like ARI and NMI measure how well the clusters match them. In the end, clusters must also make business sense.',
    why: 'Clustering algorithms always return clusters, even on random data. Metrics give a first, objective check of whether the structure is real and help compare settings such as k or eps.',
    related: ['kmeans', 'dbscan', 'silhouette-score', 'inertia', 'dec-clu-algo'],
    next: ['silhouette-score', 'inertia'],
  },

  'silhouette-score': {
    summary: 'For each point, how much closer it is to its own cluster than to the nearest other cluster, averaged; ranges from −1 to 1.',
    simple: 'For every point the silhouette compares two distances: a = the average distance to the other points in its own cluster, and b = the average distance to the points in the nearest other cluster. If a is much smaller than b, the point sits comfortably in its cluster (score near 1). Near 0 means it lies on a border; negative means it is probably in the wrong cluster. The silhouette score is the average over all points.',
    why: 'You need a label-free way to judge whether clusters are compact and well separated, and to compare different numbers of clusters. Silhouette combines both ideas in one bounded, interpretable number.',
    how: [
      'For point i compute a(i): mean distance to all other points in its cluster.',
      'Compute b(i): for each other cluster, mean distance from i to its points; take the smallest.',
      's(i) = (b − a) / max(a, b).',
      'Average s(i) over all points (or a random sample for big data, using `sample_size`).',
      'Repeat for several k and prefer the k with the highest score; also look at per-cluster silhouette plots.',
    ],
    whenToUse: ['Choosing the number of clusters for K-Means, GMM or agglomerative clustering', 'Comparing clustering algorithms on the same data', 'No ground-truth labels available'],
    whenToAvoid: ['Very large datasets without sampling (O(n²) distances)', 'Non-convex or varying-density clusters (it favours round blobs)', 'Density-based methods with noise points labelled −1 (exclude them first)'],
    pros: ['Bounded and interpretable (−1 to 1)', 'Per-point values highlight badly assigned points', 'Works with any distance metric'],
    cons: ['O(n²) cost', 'Biased towards convex, similar-size clusters', 'Undefined for k = 1 or k = n'],
    math: {
      formulas: [
        { label: 'Point silhouette', tex: String.raw`s(i)=\frac{b(i)-a(i)}{\max\{a(i),\,b(i)\}}` },
        { label: 'Score', tex: String.raw`S=\frac{1}{n}\sum_{i=1}^{n}s(i)` },
      ],
      symbols: [['a(i)', 'mean distance from i to other points in its own cluster'], ['b(i)', 'smallest mean distance from i to the points of another cluster'], ['n', 'number of points']],
      notes: 'Points in single-point clusters get s(i) = 0 by convention.',
    },
    metric: { range: '−1 to 1', better: 'higher', misleading: 'Rewards round, evenly sized, well-separated blobs, so it can rate a correct DBSCAN solution with elongated or nested clusters poorly; a high score does not mean the clusters are useful for the business.' },
    example: 'Toy 1-D data [1, 2, 8, 9] clustered as {1, 2} and {8, 9}. For point 1: a = 1, b = mean(7, 8) = 7.5, s = 6.5/7.5 = 0.867. For point 2: a = 1, b = mean(6, 7) = 6.5, s = 0.846. By symmetry points 8 and 9 give 0.846 and 0.867, so the score is 0.856. A clothing retailer in Surat then runs the same metric on customer RFM features for k = 2…6 and finds k = 4 scores best.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

X_toy = np.array([[1], [2], [8], [9]])
labels = np.array([0, 0, 1, 1])
print("Per-point:", silhouette_samples(X_toy, labels).round(3))
print("Toy silhouette:", round(silhouette_score(X_toy, labels), 3))

X, _ = make_blobs(n_samples=600, centers=4, cluster_std=1.0, random_state=42)
for k in range(2, 7):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(f"k={k}: silhouette={silhouette_score(X, lab):.3f}")`,
    output: 'Per-point: [0.867 0.846 0.846 0.867]\nToy silhouette: 0.856\nThen one line per k; the highest silhouette appears at the true number of blobs (k=4).',
    pitfalls: ['Computing silhouette on unscaled features, so one large-unit feature dominates distances.', 'Including DBSCAN noise points (label −1) as if they were a cluster.', 'Choosing k purely by silhouette without checking business meaning.'],
    related: ['davies-bouldin', 'calinski-harabasz', 'inertia', 'kmeans', 'standard-scaler'],
    next: ['davies-bouldin', 'inertia'],
    nextText: 'Confirm the choice of k with Davies-Bouldin and the elbow plot.',
  },

  'davies-bouldin': {
    summary: 'Average, over clusters, of the worst ratio of within-cluster scatter to between-centroid distance; lower is better, 0 is the minimum.',
    simple: 'For each cluster, Davies-Bouldin finds its most "confusable" neighbour — the other cluster whose combined spread is largest relative to how far apart their centres are. It then averages these worst-case ratios. Compact clusters far from each other give small values, so lower is better, unlike silhouette.',
    why: 'It is a cheap, label-free check of cluster separation that only needs centroids and average distances, so it scales to bigger datasets than silhouette.',
    how: [
      'For each cluster i compute s_i: average distance of its points to its centroid.',
      'For each pair (i, j) compute R_ij = (s_i + s_j) / d(c_i, c_j).',
      'For each cluster take the worst (largest) R_ij over j ≠ i.',
      'Average these over all k clusters.',
      'Compare across k: lower is better.',
    ],
    whenToUse: ['Selecting k for centroid-based clustering', 'Large datasets where silhouette is too slow', 'Quick comparison of clustering runs'],
    whenToAvoid: ['Non-convex clusters (centroids are meaningless)', 'Density-based clustering with noise', 'When you need an absolute, interpretable scale'],
    pros: ['Fast: O(n·k) once centroids are known', 'No labels needed', 'Simple intuition (spread vs separation)'],
    cons: ['Assumes roughly spherical clusters', 'Uses Euclidean centroids', 'No upper bound, so values are only relative'],
    math: {
      formulas: [
        { label: 'Davies-Bouldin index', tex: String.raw`DB=\frac{1}{k}\sum_{i=1}^{k}\max_{j\neq i}\frac{s_i+s_j}{d(c_i,c_j)}` },
      ],
      symbols: [['k', 'number of clusters'], ['s_i', 'average distance of points in cluster i to its centroid'], ['c_i', 'centroid of cluster i'], ['d(c_i,c_j)', 'distance between centroids i and j']],
    },
    metric: { range: '0 to ∞', better: 'lower', misleading: 'Centroid-based, so it misjudges elongated, ring-shaped or density-based clusters and can favour a wrong k on such data.' },
    example: 'Toy data [1, 2, 8, 9] → clusters {1, 2} with centroid 1.5 and {8, 9} with centroid 8.5. Each s = 0.5, centroid distance = 7, R = (0.5 + 0.5)/7 = 0.143, so DB = 0.143 — very well separated.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score

print("Toy DB:", round(davies_bouldin_score(np.array([[1], [2], [8], [9]]), [0, 0, 1, 1]), 3))

X, _ = make_blobs(n_samples=600, centers=4, random_state=42)
for k in range(2, 7):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(f"k={k}: Davies-Bouldin={davies_bouldin_score(X, lab):.3f}")`,
    output: 'Toy DB: 0.143\nThen one line per k; the lowest value appears at k=4, the true number of blobs.',
    pitfalls: ['Forgetting that lower is better (opposite of silhouette and Calinski-Harabasz).', 'Not scaling features first.'],
    related: ['silhouette-score', 'calinski-harabasz', 'inertia', 'kmeans'],
    next: ['calinski-harabasz', 'inertia'],
    nextText: 'Cross-check with Calinski-Harabasz and the elbow plot.',
  },

  'calinski-harabasz': {
    summary: 'Variance ratio criterion: between-cluster dispersion divided by within-cluster dispersion, each scaled by degrees of freedom; higher is better.',
    simple: 'Calinski-Harabasz is like an ANOVA F-statistic for clusters. It compares how spread out the cluster centres are (between-cluster dispersion) with how spread out points are inside clusters (within-cluster dispersion). Big separation and tight clusters give a large value. It is very fast to compute.',
    why: 'It gives another fast, label-free way to rank candidate values of k and is cheap even for hundreds of thousands of rows.',
    how: [
      'Compute the overall centroid c and each cluster centroid c_k.',
      'Between dispersion B = Σ n_k ‖c_k − c‖².',
      'Within dispersion W = Σ over clusters Σ over points ‖x − c_k‖² (this is inertia).',
      'CH = (B / (k − 1)) / (W / (n − k)).',
      'Compare across k: higher is better; look for a clear peak.',
    ],
    whenToUse: ['Choosing k for K-Means on large data', 'Fast comparison of many clustering runs', 'Convex, roughly spherical clusters'],
    whenToAvoid: ['Density-based or non-convex clusters', 'Comparing across datasets', 'Single-cluster solutions (undefined for k = 1)'],
    pros: ['Very fast', 'No labels needed', 'Statistically motivated (F-ratio)'],
    cons: ['Unbounded, only relative', 'Favours convex clusters', 'Tends to increase with k on some data'],
    math: {
      formulas: [
        { label: 'Calinski-Harabasz index', tex: String.raw`CH=\frac{B/(k-1)}{W/(n-k)}` },
        { label: 'Dispersions', tex: String.raw`B=\sum_{j=1}^{k}n_j\lVert c_j-c\rVert^2,\qquad W=\sum_{j=1}^{k}\sum_{x\in C_j}\lVert x-c_j\rVert^2` },
      ],
      symbols: [['n', 'number of points'], ['k', 'number of clusters'], ['n_j', 'points in cluster j'], ['c_j', 'centroid of cluster j'], ['c', 'overall centroid'], ['C_j', 'set of points in cluster j']],
    },
    metric: { range: '0 to ∞', better: 'higher', misleading: 'It assumes convex clusters and can keep rising with k, so it may recommend too many clusters; values are not comparable between datasets.' },
    example: 'Toy data [1, 2, 8, 9]: overall centroid 5. B = 2·(1.5 − 5)² + 2·(8.5 − 5)² = 49. W = 4 × 0.5² = 1. CH = (49/1)/(1/2) = 98.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score

print("Toy CH:", calinski_harabasz_score(np.array([[1], [2], [8], [9]]), [0, 0, 1, 1]))

X, _ = make_blobs(n_samples=600, centers=4, random_state=42)
for k in range(2, 7):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    print(f"k={k}: Calinski-Harabasz={calinski_harabasz_score(X, lab):.0f}")`,
    output: 'Toy CH: 98.0\nThen one line per k; the peak is at k=4.',
    pitfalls: ['Comparing CH values across different datasets or feature scalings.', 'Using it for DBSCAN results with noise points.'],
    related: ['silhouette-score', 'davies-bouldin', 'inertia', 'anova-f-test', 'kmeans'],
    next: ['inertia'],
    nextText: 'Combine with the elbow plot of inertia for the final choice of k.',
  },

  inertia: {
    summary: 'Within-cluster sum of squared distances to centroids (WCSS); always decreases as k grows, so use the "elbow" where gains flatten.',
    simple: 'Inertia adds up the squared distance from every point to its cluster centre — it is what K-Means minimises. Smaller means tighter clusters. But inertia always goes down when you add clusters (with k = n it is 0), so you cannot just pick the lowest. Instead you plot inertia against k and look for the "elbow", where adding another cluster stops helping much.',
    why: 'It is free (K-Means reports it as `inertia_`) and the elbow plot is the most common first look at how many clusters the data supports.',
    how: [
      'Fit K-Means for k = 1, 2, …, 10 (scale features first).',
      'Record `inertia_` for each k.',
      'Plot inertia vs k.',
      'Find the elbow: the k after which the curve flattens.',
      'If there is no clear elbow, use silhouette/Davies-Bouldin and business judgement.',
    ],
    whenToUse: ['First look at k for K-Means', 'Comparing K-Means runs with the same k (lower = better fit)', 'Explaining clustering to beginners'],
    whenToAvoid: ['Comparing different k values directly (it always decreases)', 'Non-convex or density-based clusters', 'Comparing across differently scaled data'],
    pros: ['Free from K-Means', 'Intuitive (compactness)', 'Elbow plot is easy to read'],
    cons: ['Always decreases with k', 'Elbow is often ambiguous', 'Scale-dependent', 'Ignores separation between clusters'],
    math: {
      formulas: [{ label: 'Inertia / WCSS', tex: String.raw`\mathrm{WCSS}=\sum_{j=1}^{k}\sum_{x\in C_j}\lVert x-\mu_j\rVert^2` }],
      symbols: [['k', 'number of clusters'], ['C_j', 'points in cluster j'], [String.raw`\mu_j`, 'centroid of cluster j'], [String.raw`\lVert\cdot\rVert`, 'Euclidean distance']],
      notes: 'The optimum WCSS is non-increasing in k and reaches 0 when k = n.',
    },
    metric: { range: '0 to ∞', better: 'lower', misleading: 'It always decreases as k increases, so "lowest inertia" always picks the most clusters; it also says nothing about separation between clusters.' },
    example: 'Toy data [1, 2, 8, 9]: k = 1 (centre 5) gives 16 + 9 + 9 + 16 = 50; k = 2 gives 4 × 0.25 = 1; k = 4 gives 0. The drop from 50 to 1 is huge, from 1 to 0 tiny — the elbow is at k = 2.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X_toy = np.array([[1], [2], [8], [9]])
for k in [1, 2, 4]:
    print(f"toy k={k}: inertia={KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_toy).inertia_:.1f}")

X, _ = make_blobs(n_samples=600, centers=4, random_state=42)
inertias = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in range(1, 9)]
for k, (a, b) in enumerate(zip(inertias, inertias[1:]), start=1):
    print(f"k={k}->{k + 1}: inertia {a:8.0f} -> {b:8.0f}  (drop {100 * (a - b) / a:4.1f}%)")
# import matplotlib.pyplot as plt; plt.plot(range(1, 9), inertias, "o-")`,
    output: 'toy k=1: inertia=50.0\ntoy k=2: inertia=1.0\ntoy k=4: inertia=0.0\nThen the percentage drop per added cluster: large drops up to k=4, small ones afterwards — the elbow.',
    pitfalls: ['Picking the k with lowest inertia.', 'Forgetting to scale features.', 'Comparing inertia from runs on differently preprocessed data.'],
    related: ['kmeans', 'silhouette-score', 'davies-bouldin', 'calinski-harabasz', 'standard-scaler'],
    next: ['silhouette-score', 'adjusted-rand-index'],
    nextText: 'Confirm the elbow with silhouette; if you have reference labels, check ARI/NMI.',
  },

  'adjusted-rand-index': {
    summary: 'Agreement between a clustering and ground-truth labels, counting pairs of points, corrected for chance; 1 = identical, ≈0 = random.',
    simple: 'ARI needs reference labels. It looks at every pair of points and asks: are they together in both groupings, or apart in both? It then corrects for the agreement random clusterings would achieve. 1.0 means a perfect match (cluster ids do not need to match — only the grouping), around 0 means random, and slightly negative means worse than random.',
    why: 'When you have labels for part of the data, or want to compare a clustering with a known segmentation or with another clustering run (stability), you need an external, chance-corrected score.',
    how: [
      'Build the contingency table: how many points of true class i fall in cluster j.',
      'Count agreeing pairs using combinations C(n, 2) of each cell.',
      'Subtract the expected count for random labelling with the same cluster sizes.',
      'Normalise so that perfect agreement = 1.',
      'Use it to compare algorithms or check stability across random seeds or bootstrap samples.',
    ],
    whenToUse: ['Ground-truth or expert labels exist (at least for a sample)', 'Benchmarking clustering algorithms', 'Measuring stability between two clustering runs'],
    whenToAvoid: ['No reference labels — then it cannot be computed', 'Reference labels are themselves unreliable', 'Very imbalanced cluster sizes where pair counts are dominated by one cluster'],
    pros: ['Chance-corrected (random ≈ 0)', 'Invariant to cluster id permutation', 'Handles different numbers of clusters'],
    cons: ['Needs ground-truth labels', 'Pair-counting can be dominated by large clusters', 'Less intuitive than accuracy'],
    math: {
      formulas: [
        { label: 'ARI', tex: String.raw`\mathrm{ARI}=\frac{\sum_{ij}\binom{n_{ij}}{2}-\left[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\right]\big/\binom{n}{2}}{\tfrac12\left[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\right]-\left[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\right]\big/\binom{n}{2}}` },
      ],
      symbols: [['n_{ij}', 'points in true class i and cluster j'], ['a_i', 'points in true class i'], ['b_j', 'points in cluster j'], [String.raw`\binom{m}{2}`, 'number of pairs among m points'], ['n', 'total points']],
    },
    metric: { range: '−0.5 to 1 (≈0 random)', better: 'higher', misleading: 'Requires ground-truth labels that are often unavailable in real clustering problems, and pair-counting lets large clusters dominate the score.' },
    example: 'True customer types [A, A, B, B, C, C] and clusters [1, 1, 0, 0, 2, 2]: the groupings are identical even though ids differ, so ARI = 1.0. A clustering [0, 0, 1, 1, 1, 1] that merges B and C gets ARI ≈ 0.44.',
    code: String.raw`from sklearn.metrics import adjusted_rand_score
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

true = [0, 0, 1, 1, 2, 2]
print("Same grouping, different ids:", adjusted_rand_score(true, [1, 1, 0, 0, 2, 2]))
print("Two classes merged:", round(adjusted_rand_score(true, [0, 0, 1, 1, 1, 1]), 3))

X, y = load_iris(return_X_y=True)
lab = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(X))
print("Iris K-Means vs species ARI:", round(adjusted_rand_score(y, lab), 3))`,
    output: 'Same grouping, different ids: 1.0\nTwo classes merged: 0.444\nIris K-Means vs species ARI: 0.62 (setosa is found cleanly; versicolor and virginica overlap).',
    pitfalls: ['Using accuracy instead of ARI — cluster ids are arbitrary.', 'Treating ARI on a tiny labelled sample as precise.'],
    related: ['nmi', 'silhouette-score', 'kmeans', 'gmm'],
    next: ['nmi'],
    nextText: 'Cross-check with NMI, an information-theoretic alternative.',
  },

  nmi: {
    summary: 'Normalized Mutual Information: how much knowing the cluster tells you about the true label, scaled to 0–1; needs ground-truth labels.',
    simple: 'NMI measures shared information between two labellings. If knowing a point’s cluster tells you its true class exactly, NMI = 1; if it tells you nothing, NMI = 0. Like ARI, it ignores the actual id numbers and needs reference labels. Unlike ARI, the plain version is not corrected for chance, so with many small clusters it can be above 0 even for random assignments (use AMI then).',
    why: 'It is a standard external metric that works naturally when the number of clusters differs from the number of classes, and it is popular in research benchmarks.',
    how: [
      'Build the contingency table of true labels vs clusters.',
      'Compute mutual information I(Y; C) from the joint and marginal frequencies.',
      'Compute entropies H(Y) and H(C).',
      'NMI = I / mean(H(Y), H(C)) (sklearn default: arithmetic mean).',
      'If you have many clusters relative to points, prefer `adjusted_mutual_info_score`.',
    ],
    whenToUse: ['Ground-truth labels available', 'Number of clusters differs from number of classes', 'Benchmark comparisons in papers'],
    whenToAvoid: ['No reference labels', 'Many small clusters (not chance-corrected; use AMI)', 'Stakeholder communication (hard to explain)'],
    pros: ['Bounded 0–1', 'Permutation-invariant', 'Information-theoretic and widely used'],
    cons: ['Needs labels', 'Not chance-corrected — inflated with many clusters', 'Several normalisation variants exist'],
    math: {
      formulas: [
        { label: 'NMI (arithmetic normalisation)', tex: String.raw`\mathrm{NMI}(Y,C)=\frac{I(Y;C)}{\tfrac12\left[H(Y)+H(C)\right]}` },
        { label: 'Mutual information', tex: String.raw`I(Y;C)=\sum_{i}\sum_{j}p_{ij}\log\frac{p_{ij}}{p_i\,p_j}` },
      ],
      symbols: [['Y', 'true labels'], ['C', 'cluster assignments'], ['p_{ij}', 'fraction of points in class i and cluster j'], ['p_i, p_j', 'marginal fractions'], [String.raw`H(\cdot)`, 'entropy']],
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'Not corrected for chance: splitting data into many tiny clusters raises NMI even if they are meaningless; and it needs ground-truth labels.' },
    example: 'True labels [A, A, B, B, C, C] vs clusters [1, 1, 0, 0, 2, 2] → NMI = 1.0. Giving every point its own cluster [0…5] still yields NMI ≈ 0.76 because each cluster trivially "predicts" its label — a classic trap; AMI for that case is 0.',
    code: String.raw`from sklearn.metrics import normalized_mutual_info_score, adjusted_mutual_info_score

true = [0, 0, 1, 1, 2, 2]
print("Perfect:", normalized_mutual_info_score(true, [1, 1, 0, 0, 2, 2]))
singletons = [0, 1, 2, 3, 4, 5]
print("Every point its own cluster: NMI =", round(normalized_mutual_info_score(true, singletons), 3),
      " AMI =", round(adjusted_mutual_info_score(true, singletons), 3))`,
    output: 'Perfect: 1.0\nEvery point its own cluster: NMI = 0.76  AMI = 0.0 — NMI is fooled, AMI is not.',
    pitfalls: ['Comparing NMI across solutions with very different numbers of clusters.', 'Mixing normalisation variants (min, max, geometric, arithmetic).'],
    related: ['adjusted-rand-index', 'mutual-information', 'silhouette-score'],
    next: ['s9-general'],
    nextText: 'With metrics chosen, move on to evaluation practice: CV scores, error analysis and comparisons.',
  },

  'ranking-metrics': {
    summary: 'Metrics for ordered lists (search, recommendations): Precision@k, Recall@k, MAP and NDCG reward putting relevant items near the top.',
    simple: 'Recommenders and search engines produce ranked lists, and users only look at the first few items. Precision@k asks what fraction of the top k items are relevant. MAP (mean average precision) rewards placing all relevant items early. NDCG (normalised discounted cumulative gain) handles graded relevance (e.g. 3 = perfect, 1 = somewhat relevant) and discounts gains lower in the list, then divides by the best possible ordering so the score is 0–1.',
    why: 'Accuracy or RMSE on predicted ratings ignores what users experience: a great item at position 50 is worthless. Ranking metrics measure the quality of the top of the list, which drives clicks and sales.',
    how: [
      'For each user/query, sort items by model score and keep the top k.',
      'Precision@k = relevant items in top k / k; Recall@k = relevant in top k / all relevant.',
      'Average precision: average of Precision@i at each rank i where a relevant item appears; MAP = mean over users.',
      'DCG@k = Σ rel_i / log₂(i + 1); IDCG@k = DCG of the ideal ordering; NDCG@k = DCG/IDCG.',
      'Average over users/queries; evaluate on a time-based split (future interactions) to avoid leakage.',
    ],
    whenToUse: ['Recommendation systems', 'Search and learning-to-rank', 'Any setting where only the top-k positions are seen', 'Graded relevance (NDCG)'],
    whenToAvoid: ['Plain classification/regression problems', 'When relevance labels are unavailable or very sparse', 'When diversity, novelty or business value matter more than relevance alone (add other metrics)'],
    pros: ['Match user behaviour (top of list)', 'NDCG handles graded relevance', 'Standard in IR and recsys literature'],
    cons: ['Need relevance judgements (often implicit clicks with bias)', 'Sensitive to choice of k', 'Offline gains may not translate to online A/B results'],
    math: {
      formulas: [
        { label: 'Precision@k', tex: String.raw`P@k=\frac{1}{k}\sum_{i=1}^{k}\mathbb{1}[\mathrm{rel}_i>0]` },
        { label: 'Average precision', tex: String.raw`\mathrm{AP}=\frac{1}{R}\sum_{i=1}^{N}P@i\cdot\mathbb{1}[\mathrm{rel}_i>0]` },
        { label: 'NDCG@k', tex: String.raw`\mathrm{DCG}@k=\sum_{i=1}^{k}\frac{\mathrm{rel}_i}{\log_2(i+1)},\qquad \mathrm{NDCG}@k=\frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k}` },
      ],
      symbols: [['k', 'cut-off position'], [String.raw`\mathrm{rel}_i`, 'relevance of the item at rank i'], ['R', 'total number of relevant items for the user'], ['N', 'length of the ranked list'], [String.raw`\mathrm{IDCG}@k`, 'DCG of the ideal (sorted by relevance) list'], [String.raw`\mathbb{1}[\cdot]`, 'indicator: 1 if relevant']],
      notes: String.raw`Some libraries use the exponential gain $2^{\mathrm{rel}_i}-1$ instead of $\mathrm{rel}_i$; sklearn's ndcg_score uses the linear gain shown.`,
    },
    metric: { range: '0 to 1', better: 'higher', misleading: 'Offline ranking scores depend on which items were logged and labelled (exposure bias), so a model that recommends unseen but good items can score low; scores also change a lot with k.' },
    example: 'A Flipkart-style app shows 5 products to a user; graded relevance in shown order is [3, 2, 3, 0, 1]. DCG@5 = 3/1 + 2/1.585 + 3/2 + 0/2.322 + 1/2.585 = 6.149. Ideal order [3, 3, 2, 1, 0] gives IDCG = 3 + 1.893 + 1 + 0.431 + 0 = 6.323, so NDCG@5 = 0.972. Precision@3 = 3/3 = 1.0. Relevant items at ranks 1, 2, 3, 5 give AP = (1 + 1 + 1 + 0.8)/4 = 0.95.',
    code: String.raw`import numpy as np
from sklearn.metrics import ndcg_score

rel = np.array([3, 2, 3, 0, 1])          # relevance in the order shown
scores = np.array([5, 4, 3, 2, 1])       # model scores (defines that order)

def dcg(r):
    return np.sum(r / np.log2(np.arange(2, len(r) + 2)))

print("Manual NDCG@5 :", round(dcg(rel) / dcg(np.sort(rel)[::-1]), 4))
print("sklearn NDCG@5:", round(ndcg_score([rel], [scores], k=5), 4))

hits = rel > 0
print("Precision@3:", hits[:3].mean())
prec_at_i = np.cumsum(hits) / np.arange(1, len(hits) + 1)
print("Average precision:", round(prec_at_i[hits].mean(), 3))`,
    output: 'Manual NDCG@5 : 0.9724\nsklearn NDCG@5: 0.9724\nPrecision@3: 1.0\nAverage precision: 0.95',
    pitfalls: ['Randomly splitting interactions instead of splitting by time — leaks future behaviour.', 'Comparing NDCG computed with linear vs exponential gain.', 'Ignoring users with no relevant items (they make AP undefined — decide how to handle them).'],
    related: ['learning-to-rank', 'recommendation-systems', 'lambdamart', 'precision', 'ab-testing'],
    next: ['business-metric-alignment', 'ab-testing'],
    nextText: 'Link offline ranking metrics to business KPIs and confirm with an online A/B test.',
  },
};
