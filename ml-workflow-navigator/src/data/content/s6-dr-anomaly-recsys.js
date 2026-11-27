// Stage 6 — D. Dimensionality reduction (groups, decision and 10 algorithms)
export default {
  's6-dr': {
    summary: 'Algorithms that turn many columns into a few informative ones — for compression, latent factors, or 2-D pictures of your data.',
    simple: 'Dimensionality reduction squeezes a wide table (hundreds of columns) into a handful of new columns that keep most of the useful information. Pick by goal: linear projections (PCA, Truncated SVD, Random Projection) to compress features before a model; latent factor models (Factor Analysis, ICA) when you believe a few hidden causes generate the data; non-linear methods (Kernel PCA, t-SNE, UMAP) to unfold curved structure or draw a 2-D map for humans.',
    why: 'Wide data is slow to train on, hard to visualise, full of redundant/correlated columns and suffers from the "curse of dimensionality" (distances become less meaningful as dimensions grow). Reducing dimensions fights all four problems.',
    how: [
      'Decide the goal: model input (needs a reusable transform), interpretation (latent factors) or a picture (2-D/3-D).',
      'Scale numeric features first for almost every method here.',
      'Fit the reducer on training data only and apply the same transform to validation/test data.',
      'Judge the result by the goal: explained variance / reconstruction error, downstream model score, or visual inspection plus trustworthiness.',
    ],
    example: 'A telecom company has 300 usage columns per customer. PCA keeps 25 components (95 % of variance) for a churn model, while a UMAP plot of the same customers helps the marketing team see segments.',
    related: ['dimensionality-reduction-overview', 'selection-vs-extraction', 'feature-extraction', 'multicollinearity'],
    next: ['dec-dr-algo'],
  },

  'dec-dr-algo': {
    summary: 'Choose a dimensionality-reduction family by asking what the reduced columns are for: model input, hidden factors, or a visual map.',
    simple: 'The right method depends less on the data and more on what you will do with the output. If the new columns feed another model, use a fast linear projection with a reusable transform. If you want to explain the data as a few hidden causes, use a latent factor model. If the structure is curved or you just want a 2-D picture, use a non-linear method.',
    why: 'People often reach for t-SNE to "compress features" (it cannot transform new rows) or for PCA to "find causes" (components are not causes). Matching the method to the purpose avoids these silent mistakes.',
    how: [
      'Will the reduced features be fed into a downstream model and applied to new data in production? → "Compress features before a model (linear)": PCA (dense data), Truncated SVD (sparse text/one-hot data), Incremental PCA (does not fit in memory), Random Projection (huge dimension, need speed).',
      'Do you believe a few unobserved variables (e.g. customer "price sensitivity", mixed audio sources) generate the observed columns, and you want to name or separate them? → "Find latent factors / independent signals": Factor Analysis (correlated survey/psychometric items, per-feature noise) or ICA (mixed independent non-Gaussian sources).',
      'Is the structure clearly non-linear (spirals, rings, manifolds) or is the goal a 2-D/3-D plot for humans? → "Non-linear structure / 2-D visualisation": Kernel PCA (non-linear features with a transform), t-SNE (best local-cluster pictures, visual only), UMAP (faster, keeps more global layout, can transform new data).',
      'Unsure? Start with PCA: it is fast, deterministic, and its explained-variance curve tells you how much compression is possible. Move to the other branches only when PCA clearly fails your goal.',
    ],
    example: 'An e-commerce team has 5,000 TF-IDF columns from product descriptions. They want features for a price model → Truncated SVD (sparse input, linear). Separately, the merchandising head wants to "see" product groups on a slide → UMAP to 2-D. Same data, two branches, because the goals differ.',
    pitfalls: [
      'Using t-SNE/UMAP coordinates as model features without checking that they generalise to new data.',
      'Interpreting PCA components as real-world causes.',
      'Fitting the reducer on the full dataset before splitting (leakage).',
    ],
    related: ['pca', 'truncated-svd', 'factor-analysis', 'tsne', 'umap', 'dimensionality-reduction-overview'],
    next: ['s6-dr-linear', 's6-dr-latent', 's6-dr-nonlinear'],
  },

  's6-dr-linear': {
    summary: 'Linear projections compress features by projecting rows onto a smaller set of directions — fast, reusable, ideal before a model.',
    simple: 'These methods find (or randomly choose) a few directions and project every row onto them. Use PCA as the default for dense numeric data, Truncated SVD for sparse matrices (TF-IDF, one-hot), Incremental PCA when data does not fit in memory, Sparse PCA when you want components that use only a few original features, and Random Projection when dimensions are huge and speed matters more than optimality.',
    related: ['pca', 'truncated-svd', 'incremental-pca', 'random-projection', 'sparse-pca'],
    next: ['pca'],
  },

  's6-dr-latent': {
    summary: 'Latent factor models explain observed columns as mixtures of a few hidden variables you may want to name or separate.',
    simple: 'Here the goal is understanding, not just compression. Factor Analysis assumes a few Gaussian hidden factors plus feature-specific noise — good for survey items and psychometrics. ICA assumes the observed signals are mixtures of statistically independent, non-Gaussian sources — good for un-mixing sensor or audio signals.',
    related: ['factor-analysis', 'ica', 'pca'],
    next: ['factor-analysis', 'ica'],
  },

  's6-dr-nonlinear': {
    summary: 'Non-linear methods unfold curved structure or draw 2-D maps that preserve neighbourhoods.',
    simple: 'When data lies on a curved surface, straight-line projections mash it together. Kernel PCA gives non-linear features that can still transform new rows. t-SNE and UMAP are mainly for visualisation: they keep close neighbours close, but distances between far-apart clusters and cluster sizes are not meaningful. Prefer UMAP for large data or when you need to place new points; prefer t-SNE for the crispest local picture on small/medium data.',
    related: ['kernel-pca', 'tsne', 'umap'],
    next: ['tsne', 'umap'],
  },

  pca: {
    summary: 'Principal Component Analysis: rotates data onto orthogonal directions of maximum variance and keeps the top few.',
    simple: 'PCA looks for the directions in which your data spreads out the most. The first principal component is the single direction with the largest spread, the second is the next largest at a right angle to the first, and so on. Keeping only the first few components gives you a compact version of the data that loses as little variation as possible.',
    why: 'Many datasets have dozens of correlated columns that carry overlapping information (height in cm and height in inches, or 12 monthly spend columns). PCA replaces them with fewer uncorrelated columns, speeding up models, removing multicollinearity and making 2-D plots possible.',
    how: [
      'Standardise each feature (subtract the mean, divide by the standard deviation) so no feature dominates just because of its units.',
      'Compute the covariance matrix of the centred data (p × p): how every pair of features varies together.',
      'Find its eigenvectors (directions) and eigenvalues (variance along each direction). In practice sklearn uses the SVD of the centred data matrix, which gives the same directions more stably.',
      'Sort components by eigenvalue; the explained-variance ratio of a component is its eigenvalue divided by the sum of all eigenvalues.',
      'Choose k: e.g. the smallest k whose cumulative explained variance reaches 90–95 %, or the "elbow" of the scree plot, or the k that maximises downstream CV score.',
      'Project: multiply the centred data by the top-k eigenvectors to get k new columns (the scores). `inverse_transform` maps them back to approximate the original data.',
    ],
    whenToUse: [
      'Many correlated numeric features feeding a linear model, KNN, SVM or clustering',
      'Need a quick 2-D/3-D view of data before trying fancier methods',
      'Noise reduction (drop low-variance components) and compression',
      'Removing multicollinearity for regression',
    ],
    whenToAvoid: [
      'Structure is strongly non-linear (use Kernel PCA, UMAP)',
      'Data is a huge sparse matrix (centring destroys sparsity — use Truncated SVD)',
      'Stakeholders need to interpret individual original features (components mix all features)',
      'Tree-based models with few features — they rarely benefit',
    ],
    pros: [
      'Fast, deterministic, well understood',
      'Components are uncorrelated — fixes multicollinearity',
      'Explained-variance ratio tells you how much information you keep',
      'Has `transform` and `inverse_transform` — usable in production pipelines',
    ],
    cons: [
      'Only captures linear structure',
      'Components are hard to interpret (every component mixes all features)',
      'Sensitive to scaling and outliers',
      'High-variance directions are not always the ones that predict the target',
    ],
    math: {
      formulas: [
        { label: 'Covariance matrix of centred data', tex: String.raw`\Sigma = \frac{1}{n-1} X_c^\top X_c` },
        { label: 'Eigendecomposition', tex: String.raw`\Sigma\, v_j = \lambda_j v_j,\quad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p` },
        { label: 'Via SVD', tex: String.raw`X_c = U S V^\top,\qquad \lambda_j = \frac{s_j^2}{n-1}` },
        { label: 'Explained-variance ratio', tex: String.raw`\text{EVR}_j = \frac{\lambda_j}{\sum_{i=1}^{p}\lambda_i}` },
        { label: 'Projection and reconstruction', tex: String.raw`Z = X_c V_k,\qquad \hat X = Z V_k^\top + \mu` },
      ],
      symbols: [
        ['X_c', 'centred (and usually standardised) data matrix, n × p'],
        [String.raw`\lambda_j`, 'variance along component j (eigenvalue)'],
        ['v_j', 'j-th principal direction (eigenvector, unit length)'],
        ['V_k', 'matrix of the top-k eigenvectors (p × k)'],
        ['s_j', 'j-th singular value of the centred data'],
        [String.raw`\mu`, 'feature means removed during centring'],
      ],
      notes: 'PCA minimises reconstruction error and maximises retained variance at the same time — these are two views of the same optimum.',
    },
    example: 'A bank has 60 monthly behaviour features per credit-card customer (spends by category, payment ratios, balance trends), many highly correlated. Standardising and keeping 12 principal components retains 92 % of the variance; a logistic-regression default model on the 12 components trains 5× faster with the same AUC, and the coefficients are now stable.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)          # 30 correlated features
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)

# 1) How much variance does each component explain?
scaler = StandardScaler().fit(X_tr)
pca_full = PCA().fit(scaler.transform(X_tr))
cum = np.cumsum(pca_full.explained_variance_ratio_)
k95 = int(np.argmax(cum >= 0.95)) + 1
print("First 5 EVRs:", np.round(pca_full.explained_variance_ratio_[:5], 3))
print("Components for 95% variance:", k95)

# 2) Reconstruction error for a few k
Xs = scaler.transform(X_te)
for k in [2, 5, k95]:
    p = PCA(n_components=k).fit(scaler.transform(X_tr))
    rec = p.inverse_transform(p.transform(Xs))
    print(f"k={k:2d}  reconstruction MSE={np.mean((Xs - rec) ** 2):.3f}")

# 3) Downstream usefulness: PCA inside a pipeline (fit on train folds only)
pipe = make_pipeline(StandardScaler(), PCA(n_components=0.95), LogisticRegression(max_iter=1000))
print("CV accuracy with PCA(0.95):", cross_val_score(pipe, X_tr, y_tr, cv=5).mean().round(3))
pipe.fit(X_tr, y_tr)
print("Test accuracy:", round(pipe.score(X_te, y_te), 3))`,
    output: 'Prints the first five explained-variance ratios (≈0.44, 0.19, …), that about 10 components keep 95 % of variance, reconstruction MSE falling as k grows, and CV/test accuracy around 0.97–0.98.',
    pitfalls: [
      'Not scaling first — a feature in rupees (0–10,00,000) will dominate a feature in percent.',
      'Fitting PCA on all data before the train/test split (leakage). Put it in a Pipeline.',
      'Assuming the top components are the most predictive — check downstream CV score.',
      'Reading component signs as meaningful: an eigenvector and its negative are equally valid.',
    ],
    related: ['truncated-svd', 'incremental-pca', 'kernel-pca', 'factor-analysis', 'dimensionality-reduction-overview', 'multicollinearity', 'standard-scaler'],
    next: ['sklearn-pipeline', 'explained-variance'],
    nextText: 'Put scaler + PCA in a Pipeline so it is fit on training folds only, and choose k from the explained-variance curve or by CV.',
    advanced: 'sklearn chooses the SVD solver automatically ("full", "arpack", "randomized" or "covariance_eigh"). Randomized SVD is O(n·p·k) and ideal when k ≪ p. `whiten=True` rescales components to unit variance, which helps some downstream models but amplifies noise in small components. Probabilistic PCA (`pca.score`) gives a log-likelihood that can be used to choose k by cross-validation.',
    mathConcepts: ['eigen', 'svd-math', 'covariance', 'variance-std', 'orthogonality', 'matrix-multiplication'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'decomposition',
      principle: 'Project data onto orthogonal directions of maximum variance (top eigenvectors of the covariance matrix).',
      dataTypes: 'Dense numerical features; categorical only after encoding (but prefer other methods for mostly-categorical data)',
      dataRequirements: 'n should comfortably exceed p for stable components; works from a few hundred rows',
      scaling: 'required',
      scalingNote: 'Variance depends on units; without standardisation the largest-unit feature dominates the first component.',
      assumptions: ['Important structure is linear', 'High variance ≈ signal, low variance ≈ noise', 'Features are centred (done automatically)'],
      hyperparams: [
        ['n_components', 'Number of components (int) or variance fraction (e.g. 0.95). Too low → information loss and underfitting downstream; too high → little compression, noise kept.'],
        ['whiten', 'Rescale components to unit variance. Helps some models; amplifies noise in weak components.'],
        ['svd_solver', '"auto", "full", "randomized"… randomized is much faster for k ≪ p with negligible accuracy loss.'],
      ],
      complexity: 'Full SVD O(n·p·min(n,p)); randomized O(n·p·k); transform O(p·k) per row',
      overfitting: 'Unsupervised, so it does not overfit labels, but keeping too many components passes noise to the downstream model; fitting on test data leaks information.',
      evaluation: 'Cumulative explained-variance ratio (scree plot), reconstruction MSE on held-out data, and — most importantly — downstream model CV score with PCA inside the pipeline.',
      trainSpeed: 5, predictSpeed: 5, interpretability: 3,
      library: 'sklearn.decomposition.PCA',
    },
  },

  'incremental-pca': {
    summary: 'PCA computed in mini-batches with partial_fit, so you can reduce datasets that do not fit in memory.',
    simple: 'Incremental PCA gives (almost) the same result as normal PCA but reads the data a chunk at a time. You feed it batches of rows with `partial_fit`, and it keeps updating its estimate of the principal components. Memory use depends on the batch size, not the total number of rows.',
    why: 'Standard PCA needs the whole matrix in RAM. Clickstream logs, sensor archives or image collections with millions of rows can exceed memory; Incremental PCA processes them as a stream.',
    how: [
      'Standardise using statistics computed over the full data (e.g. a first pass with `StandardScaler.partial_fit`).',
      'Read the data in batches (from disk, a database cursor or a NumPy memmap).',
      'For each batch call `partial_fit`: it merges the batch with the current low-rank summary (mean, singular values, components) via a small SVD.',
      'After all batches, call `transform` batch-by-batch to project the data.',
      'Check the explained-variance ratio exactly as with PCA.',
    ],
    whenToUse: ['Data too large for RAM but you still want PCA', 'Data arrives over time and components should be updated', 'Memory-constrained machines'],
    whenToAvoid: ['Data fits in memory — normal PCA (randomized solver) is simpler and faster', 'Sparse matrices (use Truncated SVD)', 'Non-linear structure'],
    pros: ['Constant memory per batch', 'Results very close to batch PCA', 'Can update with new data via partial_fit'],
    cons: ['Slower than in-memory randomized PCA', 'Each batch must contain at least n_components rows', 'Needs two passes if you also scale'],
    math: {
      formulas: [
        { label: 'Same objective as PCA', tex: String.raw`\max_{V_k^\top V_k=I}\ \operatorname{tr}\!\left(V_k^\top \Sigma V_k\right)` },
        { label: 'Batch update (sketch)', tex: String.raw`\begin{bmatrix} S_{old}V_{old}^\top \\ X_{batch}-\bar x_{batch} \\ \text{mean-correction row}\end{bmatrix} = U' S' V'^\top` },
      ],
      symbols: [[String.raw`S_{old}, V_{old}`, 'singular values and components from previous batches'], ['X_{batch}', 'the new chunk of rows']],
      notes: 'Only the k-dimensional summary is stored between batches, so memory is O(batch_size·p + k·p).',
    },
    example: 'A food-delivery app stores 40 million order rows with 120 numeric features in Parquet files. Reading 100,000 rows at a time, Incremental PCA builds 20 components on a 16 GB laptop, which are then used as inputs to a delivery-time model.',
    code: String.raw`import numpy as np
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.datasets import make_classification

# Pretend this is too big for memory: we only ever touch 2,000 rows at a time
X, _ = make_classification(n_samples=10000, n_features=50, n_informative=10, n_redundant=30, random_state=42)
X = (X - X.mean(0)) / X.std(0)

ipca = IncrementalPCA(n_components=10)
for start in range(0, len(X), 2000):
    ipca.partial_fit(X[start:start + 2000])

pca = PCA(n_components=10).fit(X)                  # reference, in-memory
print("IPCA cum. EVR:", ipca.explained_variance_ratio_.sum().round(4))
print("PCA  cum. EVR:", pca.explained_variance_ratio_.sum().round(4))
Z = np.vstack([ipca.transform(X[s:s + 2000]) for s in range(0, len(X), 2000)])
rec = ipca.inverse_transform(Z)
print("Reduced shape:", Z.shape, " reconstruction MSE:", np.mean((X - rec) ** 2).round(4))`,
    output: 'Shows nearly identical cumulative explained variance for IncrementalPCA and in-memory PCA, the reduced shape (10000, 10) and a small reconstruction MSE.',
    pitfalls: ['Batches smaller than n_components raise an error.', 'Scaling each batch separately (use global statistics).', 'Shuffled vs time-ordered batches can give slightly different components — order matters a little.'],
    related: ['pca', 'truncated-svd', 'online-learning', 'minibatch-kmeans'],
    next: ['sklearn-pipeline', 'explained-variance'],
    nextText: 'Use the reduced features in your model pipeline and check explained variance.',
    mathConcepts: ['svd-math', 'eigen', 'covariance'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'decomposition',
      principle: 'Update a low-rank SVD summary of the data batch by batch to approximate PCA.',
      dataTypes: 'Dense numerical features',
      dataRequirements: 'Each batch ≥ n_components rows; suited to millions of rows',
      scaling: 'required',
      scalingNote: 'Same reason as PCA — variance is unit-dependent; compute scaling statistics over all data, not per batch.',
      assumptions: ['Linear structure', 'Data distribution stable across batches'],
      hyperparams: [
        ['n_components', 'Too low → information loss; too high → little compression and more memory.'],
        ['batch_size', 'Rows per batch. Too small → slow and noisy; too large → memory pressure.'],
      ],
      complexity: 'O(batch_size·p·k) per batch; memory O(batch_size·p + k·p)',
      overfitting: 'Same as PCA: keeps noise if k too large; no label leakage unless fit on test data.',
      evaluation: 'Explained-variance ratio, reconstruction error on held-out batches, downstream model score.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 3,
      library: 'sklearn.decomposition.IncrementalPCA',
    },
  },

  'sparse-pca': {
    summary: 'PCA variant with an L1 penalty so each component uses only a few original features — easier to interpret.',
    simple: 'Normal PCA components are weighted mixes of every feature, which makes them hard to explain. Sparse PCA forces most weights to exactly zero, so each component involves only a handful of features. You trade a little explained variance for components you can actually name.',
    why: 'Business users ask "what does component 1 mean?". If it uses 4 out of 200 features, you can answer; if it uses all 200, you cannot.',
    how: [
      'Standardise the features.',
      'Solve a dictionary-learning problem: approximate X as U·V where V (the components) has an L1 penalty (alpha) that pushes many entries to zero.',
      'Alternate between updating U (codes) and V (sparse components) with coordinate descent / LARS until convergence.',
      'Inspect each component: list its non-zero features and name it.',
      'Transform data by projecting onto the sparse components (ridge-regularised least squares).',
    ],
    whenToUse: ['Interpretability of components matters (reporting, science)', 'Many features where only a few drive each pattern', 'Gene-expression, survey or sensor data with grouped signals'],
    whenToAvoid: ['You need maximum variance compression (plain PCA)', 'Large datasets — it is much slower', 'Non-linear structure'],
    pros: ['Components are readable (few non-zero loadings)', 'Acts like feature selection inside each component', 'Still a linear, reusable transform'],
    cons: ['Slower than PCA (iterative optimisation)', 'Components are not orthogonal and explained variance is not cleanly additive', 'Extra hyperparameter alpha to tune'],
    math: {
      formulas: [
        { label: 'Objective', tex: String.raw`\min_{U,V}\ \tfrac12\lVert X - UV\rVert_F^2 + \alpha \lVert V\rVert_{1}\quad \text{s.t. } \lVert U_k\rVert_2 = 1` },
      ],
      symbols: [['U', 'n × k codes (component scores)'], ['V', 'k × p sparse components (loadings)'], [String.raw`\alpha`, 'sparsity strength']],
      notes: 'With alpha = 0 this reduces to an ordinary low-rank approximation (PCA-like).',
    },
    example: 'An HR analytics team has 40 engagement-survey questions. Sparse PCA with 5 components yields one component using only the 4 "manager support" questions and another using the 3 "pay fairness" questions — directly presentable to leadership.',
    code: String.raw`import numpy as np
from sklearn.decomposition import SparsePCA, PCA
from sklearn.preprocessing import StandardScaler

rng = np.random.RandomState(42)
n = 300
manager = rng.normal(size=n)          # hidden driver 1
pay = rng.normal(size=n)              # hidden driver 2
cols = [manager + 0.3 * rng.normal(size=n) for _ in range(4)] + \
       [pay + 0.3 * rng.normal(size=n) for _ in range(3)] + \
       [rng.normal(size=n) for _ in range(5)]                 # pure noise items
X = StandardScaler().fit_transform(np.column_stack(cols))

dense = PCA(n_components=2).fit(X)
sparse = SparsePCA(n_components=2, alpha=2.0, random_state=42).fit(X)
print("PCA non-zero loadings per component:   ", (np.abs(dense.components_) > 1e-6).sum(1))
print("SparsePCA non-zero loadings per comp.: ", (np.abs(sparse.components_) > 1e-6).sum(1))
for i, comp in enumerate(sparse.components_):
    print(f"Sparse component {i}: uses questions {np.flatnonzero(np.abs(comp) > 1e-6).tolist()}")`,
    output: 'PCA uses all 12 questions in each component; Sparse PCA uses only the 4 "manager" questions (0–3) in one component and the 3 "pay" questions (4–6) in the other.',
    pitfalls: ['Comparing explained_variance like PCA — Sparse PCA has no explained_variance_ratio_.', 'alpha too high gives empty components; too low gives dense ones.', 'Forgetting to scale.'],
    related: ['pca', 'factor-analysis', 'l1-regularization', 'lasso-regression'],
    next: ['feature-importance'],
    nextText: 'Name each component by its non-zero loadings and check how useful the components are downstream.',
    mathConcepts: ['l1-regularization', 'norms', 'matrix-multiplication', 'svd-math'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'decomposition',
      principle: 'Low-rank approximation of X with an L1 penalty on the component loadings.',
      dataTypes: 'Dense numerical features',
      dataRequirements: 'Small to medium data (up to ~10⁴–10⁵ rows, hundreds of features)',
      scaling: 'required',
      scalingNote: 'Both the reconstruction loss and the L1 penalty treat features equally, so features must share a scale.',
      assumptions: ['Each latent pattern involves only a few features', 'Linear structure'],
      hyperparams: [
        ['n_components', 'Number of sparse components; too few misses patterns, too many splits them.'],
        ['alpha', 'L1 strength. Too low → dense, PCA-like components; too high → many all-zero components.'],
        ['ridge_alpha', 'Regularisation used when transforming new data.'],
      ],
      complexity: 'Iterative; roughly O(iterations·n·p·k) — much slower than PCA',
      overfitting: 'Low alpha can fit noise in small samples; check stability of components across bootstrap samples.',
      evaluation: 'Reconstruction error vs PCA, number of non-zero loadings, component stability, and downstream model score.',
      trainSpeed: 2, predictSpeed: 4, interpretability: 4,
      library: 'sklearn.decomposition.SparsePCA',
    },
  },

  'truncated-svd': {
    summary: 'Keeps the top-k singular vectors of a matrix without centring it — the go-to reducer for sparse data such as TF-IDF (LSA).',
    simple: 'Truncated SVD is PCA\'s cousin that works directly on sparse matrices. It does not subtract the column means (which would turn millions of zeros into non-zeros), so it can handle huge text or one-hot matrices. Applied to TF-IDF it is called Latent Semantic Analysis (LSA): related words and documents end up close together.',
    why: 'Text, click and one-hot data produce matrices with 10,000+ columns that are 99 % zeros. PCA would densify them and run out of memory; Truncated SVD keeps them sparse and still finds the main directions.',
    how: [
      'Build a sparse matrix (e.g. TF-IDF of documents, user × item clicks).',
      'Compute only the top-k singular values/vectors using randomized SVD or ARPACK: X ≈ U_k S_k V_kᵀ.',
      'Transform rows to k dense columns: Z = X·V_k (= U_k S_k for training rows).',
      'Optionally L2-normalise Z (common for LSA) before cosine similarity or a classifier.',
      'Choose k from explained_variance_ratio_ (typically 100–300 for LSA) or downstream CV.',
    ],
    whenToUse: ['Sparse high-dimensional data: TF-IDF, bag-of-words, one-hot, user-item matrices', 'Latent Semantic Analysis for topic-like features and semantic search', 'Speeding up linear models on huge sparse inputs'],
    whenToAvoid: ['Dense numeric data where centring matters (use PCA)', 'You need interpretable components', 'Strongly non-linear structure'],
    pros: ['Works on scipy sparse matrices without densifying', 'Fast randomized algorithm', 'Reusable transform for new rows'],
    cons: ['No centring, so the first component often just captures overall magnitude/length', 'Components are mixed and hard to name', 'Linear only'],
    math: {
      formulas: [
        { label: 'Rank-k approximation', tex: String.raw`X \approx U_k S_k V_k^\top` },
        { label: 'Eckart–Young (best rank-k)', tex: String.raw`\min_{\operatorname{rank}(\hat X)=k}\lVert X-\hat X\rVert_F^2 = \sum_{j>k}s_j^2` },
        { label: 'Transform', tex: String.raw`Z = X V_k` },
      ],
      symbols: [['U_k', 'top-k left singular vectors (rows)'], ['S_k', 'diagonal matrix of the k largest singular values'], ['V_k', 'top-k right singular vectors (features)'], ['s_j', 'j-th singular value']],
      notes: 'Without centring, Truncated SVD is not exactly PCA; with already-centred data the two coincide.',
    },
    example: 'A legal-tech startup indexes 200,000 Indian court judgements as TF-IDF vectors with 50,000 terms. LSA with 200 components lets them find similar judgements by cosine similarity in milliseconds and feeds a case-type classifier.',
    code: String.raw`import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.metrics.pairwise import cosine_similarity

docs = [
    "refund not received for cancelled order", "money refund pending after cancellation",
    "order cancelled but refund still not credited", "delivery boy was late and rude",
    "late delivery food arrived cold", "delivery partner very late again",
    "app crashes when I open payment page", "payment page keeps crashing on android",
    "upi payment failed but money debited", "upi transaction failed amount deducted",
]
tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(docs)                          # sparse matrix
print("TF-IDF shape:", X.shape, " non-zeros:", X.nnz)

lsa = make_pipeline(TruncatedSVD(n_components=4, random_state=42), Normalizer(copy=False))
Z = lsa.fit_transform(X)
svd = lsa.named_steps["truncatedsvd"]
print("Explained variance ratio:", np.round(svd.explained_variance_ratio_, 3), "total:", svd.explained_variance_ratio_.sum().round(3))

query = lsa.transform(tfidf.transform(["refund for cancelled order not credited"]))
sims = cosine_similarity(query, Z).ravel()
for i in sims.argsort()[::-1][:3]:
    print(f"{sims[i]:.2f}  {docs[i]}")`,
    output: 'Prints the sparse TF-IDF shape, the explained variance of 4 LSA components, and the three complaints most similar to a new refund query (all refund/cancellation tickets).',
    pitfalls: ['Calling PCA on a sparse matrix (it will densify or error).', 'Expecting explained variance to be as high as PCA\'s — text is very high-rank.', 'Forgetting to normalise LSA vectors before cosine similarity.'],
    related: ['pca', 'tf-idf', 'bag-of-words', 'matrix-factorization', 'svd-math'],
    next: ['sklearn-pipeline', 'explained-variance'],
    nextText: 'Chain TF-IDF → TruncatedSVD → model in one Pipeline and tune n_components with CV.',
    mathConcepts: ['svd-math', 'matrix-multiplication', 'norms', 'orthogonality'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'decomposition',
      principle: 'Keep the k largest singular values/vectors of the (uncentred) data matrix.',
      dataTypes: 'Sparse matrices: TF-IDF, counts, one-hot, user–item interactions; also dense numeric',
      dataRequirements: 'Scales to millions of rows × hundreds of thousands of sparse columns',
      scaling: 'recommended',
      scalingNote: 'TF-IDF is already normalised; for other data scale columns (e.g. MaxAbsScaler, which keeps sparsity) so one column does not dominate.',
      assumptions: ['Linear low-rank structure', 'Magnitude/frequency information is meaningful'],
      hyperparams: [
        ['n_components', 'Too low → loses meaning (synonyms merge with unrelated words); too high → little compression, more noise. 100–300 typical for LSA.'],
        ['algorithm', '"randomized" (fast, default) or "arpack" (exact).'],
        ['n_iter', 'Power iterations for randomized SVD; more = more accurate, slower.'],
      ],
      complexity: 'Randomized: O(nnz·k) per iteration; transform O(nnz_row·k)',
      overfitting: 'Unsupervised; too many components keep noise for the downstream model.',
      evaluation: 'explained_variance_ratio_, reconstruction error, retrieval quality (precision@k on known-similar pairs), downstream classifier CV score.',
      trainSpeed: 5, predictSpeed: 5, interpretability: 2,
      library: 'sklearn.decomposition.TruncatedSVD',
    },
  },

  'random-projection': {
    summary: 'Multiplies data by a random matrix to cut dimensions fast while approximately preserving pairwise distances (Johnson–Lindenstrauss).',
    simple: 'Instead of carefully searching for the best directions like PCA, Random Projection just picks random ones. Surprisingly, a mathematical result (the Johnson–Lindenstrauss lemma) guarantees that if you keep enough random directions, distances between points barely change. It is extremely fast and needs no fitting on the data values.',
    why: 'When you have 100,000+ features (hashed text, genomics, image pixels), even randomized PCA can be slow. Random Projection reduces dimension in one matrix multiplication with a provable bound on distance distortion — perfect before KNN, clustering or a linear model.',
    how: [
      'Choose the target dimension k, e.g. with `johnson_lindenstrauss_min_dim(n_samples, eps)` for allowed distortion eps.',
      'Generate a random p × k matrix R: Gaussian entries (GaussianRandomProjection) or mostly-zero ±1 entries (SparseRandomProjection, faster).',
      'Project: Z = X·R (scaled by 1/√k so lengths are preserved on average).',
      'Use Z in a distance-based method or linear model. New rows use the same R.',
    ],
    whenToUse: ['Very high-dimensional data (10⁴–10⁶ features)', 'Speed matters more than optimal compression', 'Distance-based methods (KNN, clustering, near-duplicate search)', 'Streaming data — R does not depend on the data'],
    whenToAvoid: ['Moderate dimensions where PCA is cheap and better', 'Need interpretable components', 'Need a small k (e.g. 2–10): the guarantee requires k in the hundreds/thousands'],
    pros: ['Extremely fast, almost no fitting', 'Distance-preservation guarantee', 'Works on sparse input (sparse variant)', 'Data-independent, so no leakage risk'],
    cons: ['Needs relatively large k for small distortion', 'Random, not optimal — PCA keeps more variance for the same k', 'Components meaningless'],
    math: {
      formulas: [
        { label: 'Projection', tex: String.raw`z = \tfrac{1}{\sqrt{k}}\, R^\top x,\quad R_{ij}\sim\mathcal N(0,1)` },
        { label: 'Johnson–Lindenstrauss guarantee', tex: String.raw`(1-\varepsilon)\lVert x_i-x_j\rVert^2 \le \lVert z_i-z_j\rVert^2 \le (1+\varepsilon)\lVert x_i-x_j\rVert^2` },
        { label: 'Sufficient dimension', tex: String.raw`k \ge \frac{4\ln n}{\varepsilon^2/2-\varepsilon^3/3}` },
      ],
      symbols: [['R', 'random p × k matrix'], [String.raw`\varepsilon`, 'allowed relative distortion of squared distances'], ['n', 'number of samples']],
      notes: 'Remarkably, the required k depends on the number of samples, not on the original dimension p.',
    },
    example: 'A marketplace detects near-duplicate listings using 2^18 hashed text features. Sparse random projection to 1,000 dimensions keeps pairwise distances within ±20 %, making nearest-neighbour search 50× faster.',
    code: String.raw`import numpy as np
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection, johnson_lindenstrauss_min_dim
from sklearn.metrics.pairwise import euclidean_distances

rng = np.random.RandomState(42)
X = rng.rand(500, 10000)                                   # 500 rows, 10k features
print("JL min dim for eps=0.3:", johnson_lindenstrauss_min_dim(n_samples=500, eps=0.3))

for Proj in [GaussianRandomProjection, SparseRandomProjection]:
    for k in [100, 1000]:
        Z = Proj(n_components=k, random_state=42).fit_transform(X)
        d_orig = euclidean_distances(X[:100])[np.triu_indices(100, 1)]
        d_proj = euclidean_distances(Z[:100])[np.triu_indices(100, 1)]
        ratio = d_proj / d_orig
        print(f"{Proj.__name__:26s} k={k:4d}  distance ratio mean={ratio.mean():.3f} std={ratio.std():.3f}")`,
    output: 'Prints the JL minimum dimension (~600 for eps=0.3) and shows that distance ratios stay close to 1.0, with a much smaller spread at k=1000 than at k=100.',
    pitfalls: ['Choosing k=2 for plotting — random projections are useless for visualisation.', 'Expecting PCA-level variance retention.', 'Changing random_state between training and serving (R must be identical).'],
    related: ['pca', 'truncated-svd', 'hash-encoding', 'knn'],
    next: ['knn', 'kmeans'],
    nextText: 'Use the projected data in distance-based models and compare their accuracy and speed to the original features.',
    mathConcepts: ['matrix-multiplication', 'norms', 'normal-distribution', 'dot-product'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'decomposition',
      principle: 'Multiply by a random matrix; Johnson–Lindenstrauss guarantees pairwise distances are approximately preserved.',
      dataTypes: 'Dense or sparse numerical (text hashes, counts, pixels)',
      dataRequirements: 'Best when p is very large (thousands+); k chosen from the number of samples and eps',
      scaling: 'recommended',
      scalingNote: 'Projection preserves distances in the original space, so features should already be on a meaningful common scale.',
      assumptions: ['Euclidean distances in the original space are what matters'],
      hyperparams: [
        ['n_components', 'Too low → large distance distortion; too high → little speed-up. "auto" uses the JL bound with eps.'],
        ['eps', 'Allowed distortion when n_components="auto"; smaller eps → larger k.'],
        ['density', 'SparseRandomProjection only: fraction of non-zero entries; lower is faster.'],
      ],
      complexity: 'Fit O(p·k) to draw R; transform O(nnz·k) (sparse) or O(n·p·k)',
      overfitting: 'None from fitting (data-independent); downstream model may overfit if k is large relative to n.',
      evaluation: 'Distribution of projected/original pairwise distance ratios, downstream KNN/cluster quality and speed.',
      trainSpeed: 5, predictSpeed: 5, interpretability: 1,
      library: 'sklearn.random_projection.GaussianRandomProjection / SparseRandomProjection',
    },
  },

  'factor-analysis': {
    summary: 'Probabilistic model that explains correlated features as a few hidden Gaussian factors plus feature-specific noise.',
    simple: 'Factor Analysis assumes that what you measure (e.g. 20 survey answers) is caused by a few unmeasured traits (e.g. "satisfaction with service", "price sensitivity") plus some noise unique to each question. It estimates how strongly each question "loads" on each trait and how noisy each question is. Unlike PCA, it separates shared variation from per-feature noise.',
    why: 'In surveys, psychometrics and economics the goal is to discover and name the underlying constructs, not just compress. PCA lumps noise and signal together; Factor Analysis models them separately, giving cleaner, more interpretable factors.',
    how: [
      'Standardise the features.',
      'Assume x = W·z + μ + ε, where z (k hidden factors) ~ N(0, I) and ε ~ N(0, Ψ) with a diagonal Ψ (each feature has its own noise variance).',
      'Fit W (loadings) and Ψ by maximum likelihood, usually with the EM algorithm or SVD-based iterations.',
      'Optionally rotate the loadings (varimax) so each feature loads strongly on one factor — easier to name.',
      'Inspect loadings, name the factors, compute factor scores for each row with `transform`.',
      'Choose k by comparing held-out log-likelihood (`score`) across k, or by interpretability.',
    ],
    whenToUse: ['Survey / questionnaire analysis', 'Features measured with different noise levels', 'You want interpretable latent constructs', 'Building composite indices (e.g. a "financial stress" score)'],
    whenToAvoid: ['Pure compression for a predictive model (PCA is simpler)', 'Non-Gaussian or strongly non-linear data', 'Very few rows relative to features'],
    pros: ['Separates shared signal from feature-specific noise', 'Probabilistic: gives a likelihood to compare models', 'Rotations give interpretable factors'],
    cons: ['Assumes linear Gaussian factors', 'Factors are identifiable only up to rotation', 'Slower than PCA; choice of k and rotation is partly subjective'],
    math: {
      formulas: [
        { label: 'Generative model', tex: String.raw`x = Wz + \mu + \varepsilon,\quad z\sim\mathcal N(0,I_k),\ \varepsilon\sim\mathcal N(0,\Psi)` },
        { label: 'Implied covariance', tex: String.raw`\operatorname{Cov}(x) = WW^\top + \Psi,\quad \Psi = \operatorname{diag}(\psi_1,\dots,\psi_p)` },
      ],
      symbols: [['W', 'p × k loading matrix'], ['z', 'k hidden factors'], [String.raw`\Psi`, 'diagonal matrix of per-feature noise variances (uniquenesses)']],
      notes: 'Probabilistic PCA is the special case where all noise variances are equal (Ψ = σ²I).',
    },
    example: 'A bank surveys 2,000 customers with 12 questions about its mobile app. Factor Analysis with 3 factors and varimax rotation reveals "ease of use", "trust & security" and "speed" — the bank tracks these three factor scores monthly instead of 12 raw answers.',
    code: String.raw`import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

rng = np.random.RandomState(42)
n = 1000
ease, trust = rng.normal(size=n), rng.normal(size=n)
noise_levels = [0.3, 0.5, 0.4, 0.8, 0.3, 0.6]
X = np.column_stack([ease + s * rng.normal(size=n) for s in noise_levels[:3]] +
                    [trust + s * rng.normal(size=n) for s in noise_levels[3:]])
X = StandardScaler().fit_transform(X)

# choose k by held-out log-likelihood
for k in [1, 2, 3, 4]:
    ll = cross_val_score(FactorAnalysis(n_components=k, random_state=42), X, cv=5).mean()
    print(f"k={k}: mean held-out log-likelihood={ll:.3f}")

fa = FactorAnalysis(n_components=2, rotation="varimax", random_state=42).fit(X)
print("Loadings (rows=factors, cols=questions):")
print(np.round(fa.components_, 2))
print("Noise variance per question:", np.round(fa.noise_variance_, 2))`,
    output: 'Held-out log-likelihood jumps from k=1 to k=2 and then stays flat, so 2 factors suffice; the rotated loadings show questions 0–2 loading on one factor and 3–5 on the other; noisier questions have larger noise variances.',
    pitfalls: ['Treating factors as proven causes — they are a statistical model.', 'Skipping rotation and then struggling to name factors.', 'Using it on heavily skewed or categorical items without transformation.'],
    related: ['pca', 'ica', 'sparse-pca', 'gmm'],
    next: ['coefficients-interpretation'],
    nextText: 'Name the factors from their loadings and validate them with domain experts before using factor scores in reports or models.',
    mathConcepts: ['normal-distribution', 'covariance', 'mle', 'matrix-multiplication', 'eigen'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'probabilistic',
      principle: 'Model each feature as a linear combination of a few Gaussian latent factors plus its own Gaussian noise; fit by maximum likelihood.',
      dataTypes: 'Continuous numerical (Likert-scale survey items are commonly treated as numeric)',
      dataRequirements: 'Rule of thumb ≥ 5–10 rows per feature; hundreds of rows minimum',
      scaling: 'required',
      scalingNote: 'Loadings are only comparable across features when every feature is standardised.',
      assumptions: ['Linear relationship between factors and features', 'Gaussian factors and noise', 'Noise independent across features'],
      hyperparams: [
        ['n_components', 'Number of factors. Too few → distinct constructs merged; too many → factors that fit noise and are unnameable.'],
        ['rotation', 'None, "varimax" or "quartimax"; rotation changes interpretability, not fit.'],
        ['max_iter / tol', 'Convergence controls.'],
      ],
      complexity: 'O(iterations·n·p·k)',
      overfitting: 'Too many factors overfit — check held-out log-likelihood.',
      evaluation: 'Held-out log-likelihood (`score`) across k, interpretability of rotated loadings, stability across samples.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 4,
      library: 'sklearn.decomposition.FactorAnalysis',
    },
  },

  ica: {
    summary: 'Independent Component Analysis un-mixes observed signals into statistically independent, non-Gaussian source signals.',
    simple: 'Imagine three microphones in a room recording two people talking at once — each microphone hears a different mix. ICA recovers the original voices by finding a way to "un-mix" the recordings so the resulting signals are as statistically independent as possible. It is the classic solution to the "cocktail party problem".',
    why: 'PCA finds uncorrelated directions, which is not enough to separate mixed sources. ICA demands full statistical independence (using non-Gaussianity), which lets it recover the real underlying signals in audio, EEG, sensor and financial data.',
    how: [
      'Centre the data and whiten it (PCA to uncorrelated, unit-variance components).',
      'Assume X = S·Aᵀ: observed signals are linear mixtures of independent sources S.',
      'Search for an un-mixing matrix W that makes the outputs as non-Gaussian as possible (FastICA maximises negentropy with a fixed-point iteration). By the central limit theorem, mixtures are "more Gaussian" than the sources, so maximising non-Gaussianity undoes mixing.',
      'Recovered sources S = X·Wᵀ come back in arbitrary order, sign and scale.',
      'Inspect/label the components (e.g. "heartbeat artefact") and optionally remove some and re-mix.',
    ],
    whenToUse: ['Blind source separation: audio, EEG/ECG, vibration sensors', 'Removing artefacts (e.g. eye blinks from EEG)', 'Finding independent drivers in financial returns'],
    whenToAvoid: ['Sources are Gaussian (ICA cannot separate them)', 'Goal is compression for prediction (PCA)', 'Mixing is non-linear or time-delayed'],
    pros: ['Recovers true sources when assumptions hold', 'Goes beyond correlation to independence', 'Fast with FastICA'],
    cons: ['Order, sign and scale of components are arbitrary', 'Fails for Gaussian sources', 'Results can vary with random initialisation'],
    math: {
      formulas: [
        { label: 'Mixing model', tex: String.raw`x = A s,\qquad \hat s = W x,\ \ W \approx A^{-1}` },
        { label: 'Negentropy approximation (FastICA)', tex: String.raw`J(y) \propto \big[\mathbb E\{G(y)\} - \mathbb E\{G(\nu)\}\big]^2,\ \ G(u)=\log\cosh u` },
      ],
      symbols: [['A', 'unknown mixing matrix'], ['s', 'independent source signals'], ['W', 'learned un-mixing matrix'], [String.raw`\nu`, 'standard Gaussian variable used as reference']],
      notes: 'At most one source may be Gaussian; otherwise the problem is not identifiable.',
    },
    example: 'A factory places 3 vibration sensors on a conveyor line. Each records a mix of motor hum, a bearing fault signature and belt slap. ICA separates the three sources so the bearing component can be monitored directly for predictive maintenance.',
    code: String.raw`import numpy as np
from sklearn.decomposition import FastICA, PCA

rng = np.random.RandomState(42)
t = np.linspace(0, 8, 2000)
s1 = np.sin(2 * t)                          # motor hum
s2 = np.sign(np.sin(3 * t))                 # square-wave fault signature
s3 = ((t * 1.5) % 2) - 1                    # saw-tooth belt slap
S = np.c_[s1, s2, s3] + 0.05 * rng.normal(size=(2000, 3))
A = np.array([[1, 1, 1], [0.5, 2, 1.0], [1.5, 1.0, 2.0]])   # mixing matrix
X = S @ A.T                                  # what the sensors record

ica = FastICA(n_components=3, whiten="unit-variance", random_state=42)
S_ica = ica.fit_transform(X)
S_pca = PCA(n_components=3).fit_transform(X)

def best_abs_corr(est, true):
    c = np.abs(np.corrcoef(est.T, true.T)[:3, 3:])
    return c.max(axis=0).round(3)

print("ICA: best |corr| with each true source:", best_abs_corr(S_ica, S))
print("PCA: best |corr| with each true source:", best_abs_corr(S_pca, S))`,
    output: 'ICA recovers each true source with |correlation| ≈ 0.99, while PCA components correlate much less with the individual sources.',
    pitfalls: ['Expecting components in a fixed order or sign.', 'Using ICA when sources are roughly Gaussian.', 'Asking for more components than true sources (splits noise).'],
    related: ['pca', 'factor-analysis', 'sensors-iot', 'image-audio-features'],
    next: ['anomaly-detection'],
    nextText: 'Monitor or model the separated sources, e.g. anomaly detection on the fault component.',
    mathConcepts: ['matrix-inverse', 'probability-distributions', 'normal-distribution', 'central-limit-theorem', 'covariance'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'decomposition',
      principle: 'Find an un-mixing matrix that makes output signals maximally non-Gaussian, hence statistically independent.',
      dataTypes: 'Continuous numerical signals (time series, sensor channels)',
      dataRequirements: 'Thousands of samples per channel; #channels ≥ #sources',
      scaling: 'required',
      scalingNote: 'ICA whitens (centres and decorrelates to unit variance) internally; this step is essential for FastICA to converge.',
      assumptions: ['Sources are statistically independent', 'At most one source is Gaussian', 'Linear, instantaneous mixing'],
      hyperparams: [
        ['n_components', 'Number of sources; too few merges sources, too many splits noise into fake sources.'],
        ['fun', '"logcosh" (general), "exp" (super-Gaussian, robust), "cube".'],
        ['max_iter / tol', 'Increase if FastICA warns it did not converge.'],
      ],
      complexity: 'O(iterations·n·k²)',
      overfitting: 'Low; but extra components fit noise and results vary with random_state.',
      evaluation: 'With known sources: correlation with ground truth. Otherwise: kurtosis/non-Gaussianity of components, domain inspection, stability across seeds.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 3,
      library: 'sklearn.decomposition.FastICA',
    },
  },

  'kernel-pca': {
    summary: 'PCA performed in an implicit high-dimensional feature space via a kernel, capturing non-linear structure.',
    simple: 'Kernel PCA first imagines mapping your data into a much richer space where curved patterns become straight, and then runs PCA there. Thanks to the "kernel trick" it never builds that space explicitly — it only needs similarity scores between pairs of rows. Two concentric rings, which plain PCA cannot separate, become linearly separable after Kernel PCA.',
    why: 'Plain PCA is limited to straight-line directions. When classes or clusters lie on curved shapes, Kernel PCA provides non-linear features while still offering a `transform` for new data (unlike t-SNE).',
    how: [
      'Scale the features.',
      'Compute the n × n kernel matrix K, e.g. RBF: K_ij = exp(−γ‖x_i − x_j‖²).',
      'Centre K in feature space.',
      'Eigendecompose the centred K; the top eigenvectors give the component scores of the training rows.',
      'For a new row, compute its kernel values with all training rows and project with the stored eigenvectors.',
      'Tune kernel and γ by the score of a downstream model (GridSearchCV over a pipeline).',
    ],
    whenToUse: ['Non-linear structure with small–medium data (≤ ~10k rows)', 'Need non-linear features for a linear model', 'De-noising with `fit_inverse_transform=True`'],
    whenToAvoid: ['Large n — the n × n kernel matrix is O(n²) memory', 'You only want a 2-D picture (UMAP/t-SNE are better)', 'Interpretability needed'],
    pros: ['Captures non-linear patterns', 'Has transform for new data', 'Flexible via kernel choice'],
    cons: ['O(n²) memory and O(n³) time', 'Kernel and γ need tuning', 'No explained-variance ratio in the original feature space; components uninterpretable'],
    math: {
      formulas: [
        { label: 'RBF kernel', tex: String.raw`k(x_i,x_j)=\exp\!\left(-\gamma\lVert x_i-x_j\rVert^2\right)` },
        { label: 'Centred kernel', tex: String.raw`\tilde K = K - \mathbf 1_n K - K\mathbf 1_n + \mathbf 1_n K \mathbf 1_n` },
        { label: 'Eigenproblem', tex: String.raw`\tilde K \alpha_j = n\lambda_j \alpha_j,\qquad z_j(x)=\sum_{i=1}^{n}\alpha_{ij}\,\tilde k(x_i,x)` },
      ],
      symbols: [['K', 'n × n kernel (similarity) matrix'], [String.raw`\mathbf 1_n`, 'n × n matrix with every entry 1/n'], [String.raw`\alpha_j`, 'j-th eigenvector of the centred kernel'], [String.raw`\gamma`, 'RBF width parameter']],
    },
    example: 'A fintech classifies merchants as genuine or shell companies from 2 engineered ratios whose classes form concentric rings. Kernel PCA (RBF) + logistic regression reaches ~100 % accuracy where linear PCA + logistic regression stays near 50 %.',
    code: String.raw`from sklearn.datasets import make_circles
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_circles(n_samples=600, factor=0.3, noise=0.05, random_state=42)

linear = Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=2)), ("lr", LogisticRegression())])
print("Linear PCA + LR accuracy:", cross_val_score(linear, X, y, cv=5).mean().round(3))

kpca = Pipeline([("sc", StandardScaler()), ("kpca", KernelPCA(n_components=2, kernel="rbf")), ("lr", LogisticRegression())])
grid = GridSearchCV(kpca, {"kpca__gamma": [0.1, 1, 5, 20]}, cv=5).fit(X, y)
print("Best gamma:", grid.best_params_["kpca__gamma"], " Kernel PCA + LR accuracy:", round(grid.best_score_, 3))`,
    output: 'Linear PCA + logistic regression scores about 0.5 (chance); Kernel PCA with a tuned gamma scores close to 1.0.',
    pitfalls: ['Running it on 100k rows and running out of memory.', 'Not tuning γ — too small behaves like linear PCA, too large memorises points.', 'Forgetting to scale features before the RBF kernel.'],
    related: ['pca', 'kernel-svm', 'spectral-clustering', 'umap'],
    next: ['grid-search'],
    nextText: 'Tune the kernel and gamma with a grid search over a full pipeline.',
    mathConcepts: ['eigen', 'dot-product', 'norms', 'matrix-multiplication'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'kernel',
      principle: 'Eigendecompose the centred kernel (similarity) matrix — PCA in an implicit non-linear feature space.',
      dataTypes: 'Numerical features',
      dataRequirements: 'Small–medium n (up to ~10,000 rows) because of the n × n kernel',
      scaling: 'required',
      scalingNote: 'RBF and polynomial kernels use distances / dot products, which are dominated by large-scale features.',
      assumptions: ['The chosen kernel matches the shape of the structure'],
      hyperparams: [
        ['kernel', '"rbf", "poly", "sigmoid", "cosine" — determines the type of non-linearity.'],
        ['gamma', 'RBF width. Too low → behaves like linear PCA; too high → every point is its own island (overfits).'],
        ['n_components', 'Too few loses structure; too many keeps noise.'],
        ['fit_inverse_transform', 'Learn an approximate pre-image map for de-noising/reconstruction.'],
      ],
      complexity: 'Training O(n²·p + n³); memory O(n²); transform O(n·p) per row',
      overfitting: 'High γ or many components fit noise; tune with CV on the downstream task.',
      evaluation: 'Downstream model CV score; reconstruction error when fit_inverse_transform=True.',
      trainSpeed: 2, predictSpeed: 3, interpretability: 1,
      library: 'sklearn.decomposition.KernelPCA',
    },
  },

  tsne: {
    summary: 't-SNE maps high-dimensional data to 2-D/3-D for visualisation by keeping each point\'s nearest neighbours close.',
    simple: 't-SNE (t-distributed Stochastic Neighbour Embedding) draws a 2-D map where points that were neighbours in the original space stay neighbours. It is excellent at revealing clusters visually. But it is only a picture: distances between far-apart clusters, cluster sizes and empty space mean nothing, and it cannot place new points onto an existing map.',
    why: 'Humans cannot look at 64-dimensional data. t-SNE gives an intuitive map to sanity-check labels, spot clusters, find mislabelled examples and explain structure to stakeholders.',
    how: [
      'Scale the data and (for > 50 features) reduce to ~50 dimensions with PCA first for speed and noise removal.',
      'In the original space, turn distances into neighbour probabilities p_ij with a Gaussian around each point; each point\'s Gaussian width is chosen so its effective number of neighbours equals the perplexity.',
      'Place points randomly (or via PCA init) in 2-D and define low-dimensional similarities q_ij with a heavy-tailed Student-t distribution (this prevents crowding).',
      'Minimise the KL divergence between P and Q with gradient descent; an "early exaggeration" phase first pulls clusters apart.',
      'Plot the 2-D result coloured by known labels or metadata. Run a few perplexities/seeds to see which patterns are stable.',
    ],
    whenToUse: ['Visualising clusters in embeddings, images, documents, customer features', 'Sanity-checking labels or clustering results', 'Exploratory analysis on up to ~100k points'],
    whenToAvoid: ['As features for a downstream model (no transform for new data, non-deterministic)', 'Interpreting inter-cluster distances or cluster sizes', 'Very large data (UMAP is faster)', 'Preserving global structure'],
    pros: ['Outstanding local cluster separation in pictures', 'Works with any distance metric', 'Widely used and understood'],
    cons: ['Slow (Barnes-Hut O(n log n), still minutes for 100k)', 'Non-deterministic; results depend on perplexity and seed', 'Global geometry is not preserved', 'No `transform` for new data'],
    math: {
      formulas: [
        { label: 'High-dimensional affinities', tex: String.raw`p_{j\mid i}=\frac{\exp(-\lVert x_i-x_j\rVert^2/2\sigma_i^2)}{\sum_{k\ne i}\exp(-\lVert x_i-x_k\rVert^2/2\sigma_i^2)},\quad p_{ij}=\frac{p_{j\mid i}+p_{i\mid j}}{2n}` },
        { label: 'Low-dimensional affinities (Student-t)', tex: String.raw`q_{ij}=\frac{(1+\lVert y_i-y_j\rVert^2)^{-1}}{\sum_{k\ne l}(1+\lVert y_k-y_l\rVert^2)^{-1}}` },
        { label: 'Objective', tex: String.raw`\min_{Y}\ \mathrm{KL}(P\,\Vert\,Q)=\sum_{i\ne j}p_{ij}\log\frac{p_{ij}}{q_{ij}}` },
        { label: 'Perplexity', tex: String.raw`\operatorname{Perp}(P_i)=2^{H(P_i)},\quad H(P_i)=-\sum_j p_{j\mid i}\log_2 p_{j\mid i}` },
      ],
      symbols: [['x_i', 'original high-dimensional point'], ['y_i', '2-D map position'], [String.raw`\sigma_i`, 'Gaussian width chosen to match the perplexity'], ['P, Q', 'neighbour distributions in high/low dimension']],
      notes: 'KL(P‖Q) heavily penalises putting true neighbours far apart, but barely penalises putting non-neighbours close — that is why local structure is kept and global structure is not.',
    },
    example: 'A product team embeds 20,000 customer-support tickets (sentence embeddings, 384 dims) and plots them with t-SNE coloured by the agent-assigned category. Tight islands confirm most categories, but a "Payments" island split in two reveals UPI failures and card failures should be separate categories.',
    code: String.raw`import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # keeps this demo fast on busy/shared machines
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

X, y = load_digits(return_X_y=True)                 # 8x8 digit images = 64 pixels
X, y = X[:800], y[:800]                             # subsample to keep the demo fast
X30 = PCA(n_components=30, random_state=42).fit_transform(StandardScaler().fit_transform(X))

for perp in [5, 30]:
    emb = TSNE(n_components=2, perplexity=perp, init="pca", max_iter=500, random_state=42).fit_transform(X30)
    tw = trustworthiness(X, emb, n_neighbors=10)
    print(f"perplexity={perp:2d}  trustworthiness@10={tw:.3f}")

plt.figure(figsize=(6, 5))
plt.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=5)
plt.title("t-SNE of digits (axes have no meaning)")
plt.savefig("tsne_digits.png", dpi=100)
print("Saved tsne_digits.png - remember: only local neighbourhoods are meaningful")`,
    output: 'Prints trustworthiness (≈0.985 at perplexity 5, ≈0.989 at 30 — how well local neighbours are preserved) for two perplexities and saves a scatter plot with ten well-separated digit clusters.',
    pitfalls: [
      'Reading the distance between two clusters as "how different" they are — it is not meaningful.',
      'Reading cluster size or density from the plot — t-SNE equalises them.',
      'Trying to "transform" new customers onto an old t-SNE map — there is no transform; refit or use UMAP/parametric methods.',
      'Using a single perplexity/seed and trusting every detail.',
      'Running clustering on t-SNE coordinates and reporting it as real structure.',
    ],
    related: ['umap', 'pca', 'kernel-pca', 'scatter-plots', 'multivariate-analysis'],
    next: ['umap', 'silhouette-score'],
    nextText: 'Compare with UMAP for global layout, and validate any clusters you see with a proper clustering algorithm and metrics on the original features.',
    advanced: 'Gradient: ∂C/∂y_i = 4 Σ_j (p_ij − q_ij)(y_i − y_j)(1 + ‖y_i − y_j‖²)⁻¹. sklearn uses Barnes-Hut (`method="barnes_hut"`, 2-D/3-D only) for O(n log n); openTSNE implements FFT-accelerated interpolation and supports adding new points to an existing embedding approximately.',
    mathConcepts: ['probability-distributions', 'gradient-descent', 'norms', 'normal-distribution', 'loss-functions'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'other',
      principle: 'Match neighbour-probability distributions between high-D (Gaussian) and 2-D (Student-t) by minimising KL divergence.',
      dataTypes: 'Numerical features or embeddings; any precomputed distance matrix',
      dataRequirements: 'Hundreds to ~100k points; more needs FFT-based implementations or UMAP',
      scaling: 'required',
      scalingNote: 'Neighbour probabilities come from Euclidean distances, which are dominated by large-scale features.',
      assumptions: ['Local neighbourhoods in the original space are meaningful', 'Only used for visual exploration'],
      hyperparams: [
        ['perplexity', 'Effective number of neighbours (5–50). Too low → many tiny fragmented clusters; too high → clusters merge and it gets slower.'],
        ['learning_rate', '"auto" recommended; too low → points stuck in a ball, too high → scattered points.'],
        ['max_iter', 'Too few iterations → unconverged, messy map.'],
        ['early_exaggeration', 'Higher pulls clusters further apart early on.'],
        ['init', '"pca" gives more stable global layout than "random".'],
      ],
      complexity: 'Barnes-Hut O(n log n) per iteration; exact O(n²)',
      overfitting: 'Very prone to misinterpretation: random noise can form apparent clusters at low perplexity.',
      evaluation: 'No ground-truth score. Use trustworthiness / neighbourhood preservation, stability across seeds and perplexities, and colour by known labels.',
      trainSpeed: 2, predictSpeed: 1, interpretability: 2,
      library: 'sklearn.manifold.TSNE',
    },
  },

  umap: {
    summary: 'UMAP builds a neighbour graph and lays it out in 2-D or more; faster than t-SNE, keeps more global structure, can transform new data.',
    simple: 'UMAP (Uniform Manifold Approximation and Projection) connects each point to its nearest neighbours, forming a fuzzy graph, and then finds a low-dimensional layout where that graph looks the same. Like t-SNE it is mainly a visualisation tool and the distances between clusters are only roughly meaningful. Unlike t-SNE it is fast on large data and has a `transform` method for new points.',
    why: 't-SNE is slow and cannot embed new rows. UMAP scales to millions of points, tends to preserve more of the big-picture arrangement, and can reduce to 5–50 dimensions as a preprocessing step for clustering (e.g. HDBSCAN).',
    how: [
      'Scale the data (or choose a suitable metric such as cosine for embeddings).',
      'Find each point\'s n_neighbors nearest neighbours (approximate nearest-neighbour search).',
      'Convert neighbour distances into fuzzy edge weights, normalised per point by its distance to its nearest neighbour, and symmetrise into one weighted graph.',
      'Initialise a low-dimensional layout (spectral embedding) and optimise it with stochastic gradient descent on a fuzzy cross-entropy: pull connected points together, push random non-neighbours apart.',
      'min_dist controls how tightly points pack in the output.',
      'For new data, `transform` places new points relative to the learned training graph.',
    ],
    whenToUse: ['Visualising large datasets (100k–millions of rows)', 'Pre-reduction to 5–50 dims before density clustering (HDBSCAN)', 'Need to embed new points into an existing map'],
    whenToAvoid: ['Need exact, interpretable distances or variances (PCA)', 'Production features where determinism/stability is critical', 'Tiny datasets where PCA suffices'],
    pros: ['Fast and scalable', 'Preserves local and somewhat more global structure than t-SNE', 'Has transform; supports many metrics and supervised mode'],
    cons: ['Still a visualisation-first method — distances and sizes can mislead', 'Stochastic; depends on n_neighbors/min_dist', 'Extra dependency (umap-learn) and slower first run (numba compilation)'],
    math: {
      formulas: [
        { label: 'Fuzzy edge weight', tex: String.raw`w_{j\mid i}=\exp\!\left(-\frac{\max(0,\ d(x_i,x_j)-\rho_i)}{\sigma_i}\right),\quad w_{ij}=w_{j\mid i}+w_{i\mid j}-w_{j\mid i}w_{i\mid j}` },
        { label: 'Low-dimensional similarity', tex: String.raw`v_{ij}=\left(1+a\lVert y_i-y_j\rVert^{2b}\right)^{-1}` },
        { label: 'Fuzzy cross-entropy', tex: String.raw`C=\sum_{i\ne j}\Big[w_{ij}\log\frac{w_{ij}}{v_{ij}}+(1-w_{ij})\log\frac{1-w_{ij}}{1-v_{ij}}\Big]` },
      ],
      symbols: [[String.raw`\rho_i`, 'distance from x_i to its nearest neighbour'], [String.raw`\sigma_i`, 'per-point scale set from n_neighbors'], ['a, b', 'constants fitted from min_dist'], ['y_i', 'embedding coordinates']],
      notes: 'The second (repulsive) term is what gives UMAP more global structure than t-SNE\'s KL objective.',
    },
    example: 'A streaming platform has 2 million users × 128-dim taste embeddings. UMAP to 2-D in a few minutes shows genre-based islands for the content team; UMAP to 10-D followed by HDBSCAN produces audience segments, and new sign-ups are placed with `transform` each night.',
    code: String.raw`# pip install umap-learn
import umap
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import trustworthiness

X, y = load_digits(return_X_y=True)
X = StandardScaler().fit_transform(X)
X_old, X_new = X[:1500], X[1500:]

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
emb_old = reducer.fit_transform(X_old)
emb_new = reducer.transform(X_new)          # unlike t-SNE, new points can be embedded
print("Embedding shapes:", emb_old.shape, emb_new.shape)
print("Trustworthiness@10:", round(trustworthiness(X_old, emb_old, n_neighbors=10), 3))`,
    output: 'Prints the embedding shapes (1500, 2) and (297, 2) and a trustworthiness around 0.98; new rows are mapped into the existing layout.',
    pitfalls: ['Treating the gap between clusters as a precise distance.', 'Using the default Euclidean metric for text embeddings instead of cosine.', 'Clustering on a 2-D UMAP — cluster on 5–50 dims instead.', 'Forgetting random_state when you need reproducible plots.'],
    related: ['tsne', 'pca', 'hdbscan', 'kernel-pca', 'sentence-embeddings'],
    next: ['hdbscan', 'silhouette-score'],
    nextText: 'Use the UMAP output to explore or as input to density clustering, then validate clusters with metrics on meaningful features.',
    mathConcepts: ['probability-distributions', 'stochastic-gradient-descent', 'norms', 'loss-functions'],
    algo: {
      tasks: ['dimensionality-reduction'],
      family: 'other',
      principle: 'Build a fuzzy k-nearest-neighbour graph and optimise a low-dimensional layout that preserves it (fuzzy cross-entropy).',
      dataTypes: 'Numerical features, embeddings, sparse vectors; many metrics (cosine, Hamming, …)',
      dataRequirements: 'Scales from ~1k to millions of rows',
      scaling: 'required',
      scalingNote: 'Neighbour search relies on distances; scale features or choose a scale-free metric like cosine.',
      assumptions: ['Data lies near a low-dimensional manifold', 'Neighbourhoods in the original metric are meaningful'],
      hyperparams: [
        ['n_neighbors', 'Local vs global balance. Too low (2–5) → noisy fragments; too high (200+) → loses fine detail, slower.'],
        ['min_dist', 'How tightly points pack (0.0–0.99). Low → dense clumps (good for clustering); high → evenly spread (good for viewing).'],
        ['n_components', '2–3 for plots, 5–50 as preprocessing.'],
        ['metric', 'Distance used for neighbours (euclidean, cosine, …).'],
      ],
      complexity: 'Approx. O(n^1.14) for neighbour search + O(n·epochs) layout; transform per row is fast',
      overfitting: 'Can create spurious clusters at small n_neighbors; validate clusters on the original data.',
      evaluation: 'Trustworthiness / neighbourhood preservation, stability across seeds and hyperparameters, downstream clustering quality, visual check with known labels.',
      trainSpeed: 3, predictSpeed: 3, interpretability: 2,
      library: 'umap.UMAP (umap-learn)',
    },
  },
};
