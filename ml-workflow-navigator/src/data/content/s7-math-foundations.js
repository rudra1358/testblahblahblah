// Stage 7 — Mathematics foundations, part 1: stage overview + linear algebra
export default {
  s7: {
    summary: 'The math that powers ML — linear algebra, calculus, statistics, probability, inference and optimization — explained with intuition and tiny numeric examples.',
    simple: 'You do not need to be a mathematician to do machine learning, but a little math turns models from black boxes into tools you understand. Linear algebra is how data is stored and combined, calculus is how models learn, statistics describes your data, probability handles uncertainty, and inference tells you whether a difference is real or just luck. Each topic here starts with a small worked example before any formula.',
    why: 'When a model misbehaves you need to know *why*: a matrix that cannot be inverted (perfectly correlated features), gradients that explode (unscaled inputs), a "significant" A/B result that is just noise, or a correlation that is not causation. Libraries hide the math, but they do not hide its consequences. Knowing the basics lets you choose algorithms sensibly, read documentation, debug training, and explain results honestly to the business.',
    how: [
      'Start with descriptive statistics (mean, median, variance, correlation) — you already use them in EDA and they need no new notation.',
      'Learn vectors, matrices, the dot product and matrix multiplication — every dataset is a matrix and every linear model is a dot product.',
      'Add transpose, inverse and norms — enough to read the linear-regression closed form and understand L1/L2 regularization.',
      'Learn functions, derivatives, partial derivatives, the chain rule and gradients — this is exactly how models are trained.',
      'Move to probability: conditional probability, Bayes’ theorem and the common distributions (Bernoulli, binomial, Poisson, normal, uniform).',
      'Learn the Central Limit Theorem, then statistical inference: hypothesis tests, p-values and confidence intervals — needed for A/B tests and honest model comparison.',
      'Then study optimization (loss functions, gradient descent, learning rate) and regularization (bias–variance, overfitting) in the next sections of this stage.',
      'Finally the advanced topics when you need them: eigenvectors & SVD (for PCA), determinant, orthogonality, Jacobian/Hessian, MLE and MAP.',
    ],
    whenToUse: [
      'Before or alongside choosing algorithms (stage 6) so the "math concepts" listed on each algorithm make sense',
      'When debugging training problems such as non-convergence or unstable coefficients',
      'When you must judge whether a metric difference or an A/B test result is statistically meaningful',
    ],
    example: 'A Bengaluru fintech builds a loan-default model. Linear algebra stores 2 lakh applications as a matrix; calculus (gradients) trains the logistic regression; probability turns the output into a default probability; and a confidence interval on the validation AUC tells the risk team whether the new model (0.81) is really better than the old one (0.79).',
    pitfalls: [
      'Trying to master all the math before writing any code — learn each concept when a model you are using needs it.',
      'Memorising formulas without a numeric example — always compute a tiny case by hand or in numpy.',
      'Skipping statistics because it looks "easy" — misread p-values and correlations cause more real-world damage than missing calculus.',
    ],
    related: ['s7-linalg', 's7-calculus', 's7-stats', 's7-prob', 's7-inference', 'gradient-descent'],
    next: ['s8', 'gradient-descent'],
    nextText: 'With the math in place, move to stage 8 to train and tune models — gradient descent is the bridge between the two.',
  },

  's7-linalg': {
    summary: 'Vectors, matrices and the operations on them — the language in which data, models and most ML algorithms are written.',
    simple: 'A dataset is a table of numbers, which mathematicians call a matrix; one row (one customer) is a vector. Linear algebra is the set of rules for combining these: the dot product scores a row with weights, matrix multiplication does it for all rows at once, and eigenvectors/SVD find the most important directions in the data (used by PCA). Most of scikit-learn is linear algebra under the hood.',
    next: ['scalars-vectors-matrices'],
  },

  'scalars-vectors-matrices': {
    summary: 'A scalar is one number, a vector a list of numbers, a matrix a table, and a tensor an array with any number of dimensions.',
    simple: 'A scalar is a single number like a price of ₹499. A vector is an ordered list, like one customer’s [age, income, visits] = [29, 65000, 12]. A matrix stacks many such vectors as rows — your whole pandas DataFrame of numbers. A tensor generalises this to more dimensions, e.g. a batch of colour images is 4-D: (images, height, width, colour channels).',
    why: 'ML libraries do not see "customers" or "products"; they see arrays of numbers. Thinking in vectors and matrices lets you understand shapes (why `X` is `(n_samples, n_features)` and `y` is `(n_samples,)`), avoid shape errors, and read every algorithm description, which is written in this notation.',
    how: [
      'Scalar: a single number, written in lowercase italics such as $a = 3$.',
      'Vector: an ordered list of $p$ numbers, written in bold lowercase, e.g. a customer x = [29, 65000, 12] has $p = 3$ features.',
      'Matrix: $n$ rows × $p$ columns, written in uppercase, e.g. $X$ with one row per customer and one column per feature.',
      'Element $x_{ij}$ is the value in row $i$, column $j$ — like `df.iloc[i, j]`.',
      'Tensor: an array with 3+ axes; numpy calls the number of axes `ndim` and the sizes `shape`.',
      'Element-wise operations (add, multiply by a scalar) need matching shapes; numpy "broadcasting" stretches smaller arrays when shapes are compatible.',
    ],
    whenToUse: [
      'Where you meet it in ML: the feature matrix `X` and target vector `y` passed to every `.fit(X, y)`',
      'Model weights in linear models are a vector `coef_` of length $p$',
      'Images and audio are tensors; text after TF-IDF becomes a (sparse) matrix',
      'Embeddings (word, sentence, product) are vectors you compare with dot products',
    ],
    whenToAvoid: [
      'Limitation: arrays lose column names and units — keep a DataFrame or a feature-name list alongside to stay interpretable',
      'Common misreading: a 1-D numpy array of shape `(n,)` is not the same as a column matrix `(n, 1)`; sklearn often wants 2-D `X`',
      'Categorical labels stored as numbers in a vector do not become "quantities" — encoding still matters',
    ],
    pros: [
      'One compact notation covers datasets of any size',
      'Vectorised numpy operations are 10–100× faster than Python loops',
      'Shapes act as a built-in sanity check for your pipeline',
    ],
    cons: [
      'Shape/axis confusion (rows vs columns) is the most common beginner bug',
      'Dense matrices can exhaust memory for very wide data (use sparse matrices for text)',
    ],
    math: {
      formulas: [
        { label: 'Vector', tex: String.raw`\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_p \end{bmatrix} \in \mathbb{R}^p` },
        { label: 'Data matrix', tex: String.raw`X = \begin{bmatrix} x_{11} & \cdots & x_{1p} \\ \vdots & \ddots & \vdots \\ x_{n1} & \cdots & x_{np} \end{bmatrix} \in \mathbb{R}^{n \times p}` },
      ],
      symbols: [
        [String.raw`\mathbf{x}`, 'a vector (one row / one sample)'],
        ['x_j', 'the j-th entry of the vector (feature j)'],
        ['p', 'number of features (columns)'],
        ['n', 'number of samples (rows)'],
        ['X', 'the data matrix'],
        [String.raw`x_{ij}`, 'value of feature j for sample i'],
        [String.raw`\mathbb{R}^{n \times p}`, 'the set of real-valued matrices with n rows and p columns'],
      ],
      notes: 'By ML convention vectors are column vectors, and a dataset has samples as rows.',
    },
    example: 'An e-commerce team in Pune has 50,000 customers with 8 numeric features (age, monthly spend in ₹, orders, returns…). `X.shape == (50000, 8)` is the matrix; each customer is a length-8 vector; the churn labels form `y.shape == (50000,)`. Product photos for the same catalogue form a tensor of shape (12000, 224, 224, 3).',
    code: String.raw`import numpy as np
import pandas as pd

price = 499.0                                   # scalar
customer = np.array([29, 65000, 12])            # vector: age, income, visits
X = np.array([[29, 65000, 12],
              [41, 120000, 3],
              [23, 30000, 25]])                 # matrix: 3 customers x 3 features
images = np.zeros((2, 4, 4, 3))                 # tensor: 2 tiny RGB images

for name, a in [("scalar", np.array(price)), ("vector", customer), ("matrix", X), ("tensor", images)]:
    print(f"{name:7s} ndim={a.ndim} shape={a.shape}")

print("X[1, 2] (visits of customer 2):", X[1, 2])
df = pd.DataFrame(X, columns=["age", "income", "visits"])
print("Same thing from pandas:", df.to_numpy().shape)
print("Broadcasting, income in thousands:", (X[:, 1] / 1000).tolist())`,
    output: 'Prints ndim/shape for each object (scalar ndim=0, vector (3,), matrix (3, 3), tensor (2, 4, 4, 3)), the element X[1, 2] = 3, the DataFrame shape (3, 3) and incomes [65.0, 120.0, 30.0].',
    pitfalls: [
      'Passing a 1-D array to sklearn for a single feature — reshape with `x.reshape(-1, 1)`.',
      'Mixing up `axis=0` (down the rows, per column) and `axis=1` (across columns, per row).',
      'Forgetting that integer arrays do integer-like maths in some operations — cast to float when needed.',
    ],
    related: ['dot-product', 'matrix-multiplication', 'transpose', 'dataset-dimensions', 'numerical-features', 'image-audio-features'],
    next: ['dot-product'],
    nextText: 'The first operation to learn on vectors is the dot product — it is the heart of every linear model.',
  },

  'dot-product': {
    summary: 'Multiply two vectors element by element and add up the results — one number that measures weighted sum and alignment.',
    simple: 'Take two equal-length lists, multiply matching entries and sum. With weights w = [2, 3] and features x = [4, 1], the dot product is 2·4 + 3·1 = 11. A linear model’s prediction is exactly this: weights · features + bias. Geometrically, a large positive dot product means the vectors point in a similar direction; zero means they are perpendicular.',
    why: 'Almost every model needs to turn many features into one score. The dot product does exactly that, cheaply. It also measures similarity: cosine similarity (dot product of normalised vectors) is how recommenders and search engines find "similar" items.',
    how: [
      'Check both vectors have the same length $p$.',
      String.raw`Multiply entry by entry: $w_1x_1, w_2x_2, \dots$ — e.g. [2·4, 3·1] = [8, 3].`,
      'Add them up: 8 + 3 = 11.',
      String.raw`Geometric view: $\mathbf{w}\cdot\mathbf{x} = \lVert\mathbf{w}\rVert\,\lVert\mathbf{x}\rVert\cos\theta$ — the sign tells you which side of a boundary a point lies on.`,
      'Divide by both lengths to get cosine similarity in [−1, 1], which ignores magnitude and keeps only direction.',
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: linear and multiple regression predictions $\hat y = \mathbf{w}\cdot\mathbf{x} + b$`,
      'Logistic regression, the perceptron and linear SVMs: the sign of w·x + b decides the class',
      'Kernel SVMs replace the dot product with a "kernel" (a dot product in a richer space)',
      'Cosine similarity between TF-IDF vectors or embeddings in content-based recommenders and search',
    ],
    whenToAvoid: [
      'Limitation: the raw dot product grows with vector length, so unscaled features dominate — scale features or use cosine similarity',
      'Common misreading: a dot product of 0 means "perpendicular / uncorrelated direction", not "unrelated in every way"',
      'It only captures linear combinations; interactions need extra features or non-linear models',
    ],
    pros: ['Extremely fast (one pass over the data, highly optimised in BLAS)', 'Directly interpretable as a weighted sum', 'Doubles as a similarity measure'],
    cons: ['Sensitive to feature scale', 'Purely linear — cannot express "if-then" interactions on its own'],
    math: {
      formulas: [
        { label: 'Algebraic definition', tex: String.raw`\mathbf{w}\cdot\mathbf{x} = \mathbf{w}^\top\mathbf{x} = \sum_{j=1}^{p} w_j x_j` },
        { label: 'Geometric form & cosine similarity', tex: String.raw`\mathbf{w}\cdot\mathbf{x} = \lVert\mathbf{w}\rVert\,\lVert\mathbf{x}\rVert\cos\theta \quad\Rightarrow\quad \cos\theta = \frac{\mathbf{w}\cdot\mathbf{x}}{\lVert\mathbf{w}\rVert\,\lVert\mathbf{x}\rVert}` },
      ],
      symbols: [
        [String.raw`\mathbf{w}, \mathbf{x}`, 'two vectors of the same length p (e.g. weights and features)'],
        ['w_j, x_j', 'their j-th entries'],
        [String.raw`\mathbf{w}^\top`, 'transpose of w (row vector), so the product is 1×p times p×1'],
        [String.raw`\lVert\mathbf{w}\rVert`, 'length (L2 norm) of w'],
        [String.raw`\theta`, 'angle between the two vectors'],
      ],
      notes: 'Worked example: w = [2, 3], x = [4, 1] gives 11. Lengths are √13 and √17, so cos θ = 11 / √221 ≈ 0.74.',
    },
    example: 'A house-price model in Hyderabad has weights w = [4500 ₹ per sq ft, 2,00,000 ₹ per bedroom] and bias ₹5,00,000. A flat with x = [1200 sq ft, 2 bedrooms] is priced at w·x + b = 54,00,000 + 4,00,000 + 5,00,000 = ₹63,00,000. The same dot product, on normalised TF-IDF vectors, tells a news app that two articles are 0.82 similar.',
    code: String.raw`import numpy as np
from sklearn.linear_model import LinearRegression

w = np.array([2.0, 3.0])
x = np.array([4.0, 1.0])
print("manual   :", sum(wi * xi for wi, xi in zip(w, x)))
print("np.dot   :", np.dot(w, x), "| w @ x:", w @ x)

cos = w @ x / (np.linalg.norm(w) * np.linalg.norm(x))
print(f"cosine similarity: {cos:.3f}")

# A fitted linear regression predicts exactly w.x + b
rng = np.random.default_rng(42)
X = rng.normal(size=(100, 2))
y = 2 * X[:, 0] + 3 * X[:, 1] + 1 + rng.normal(scale=0.1, size=100)
model = LinearRegression().fit(X, y)
manual = X[:3] @ model.coef_ + model.intercept_
print("sklearn predict:", np.round(model.predict(X[:3]), 4))
print("dot product    :", np.round(manual, 4))`,
    output: 'Prints 11.0 three ways, cosine similarity 0.740, and shows that sklearn’s predictions for three rows equal X @ coef_ + intercept_ exactly.',
    pitfalls: [
      'Using `*` instead of `@` in numpy — `*` multiplies element-wise and returns a vector, not the sum.',
      'Comparing embeddings with raw dot products when their lengths differ a lot — normalise first.',
    ],
    related: ['multiple-linear-regression', 'logistic-regression', 'linear-svm', 'svm', 'perceptron', 'content-based-filtering', 'norms', 'orthogonality'],
    next: ['matrix-multiplication'],
    nextText: 'Matrix multiplication is just many dot products at once — the way models score a whole dataset.',
  },

  'matrix-multiplication': {
    summary: 'Combine two matrices by taking dot products of rows of the first with columns of the second — how models process a whole dataset at once.',
    simple: 'If each row of X is a customer and w is a weight vector, then X @ w computes every customer’s score in one shot. In general, entry (i, j) of A·B is the dot product of row i of A with column j of B. Tiny example: [[1, 2], [3, 4]] @ [10, 1] = [1·10 + 2·1, 3·10 + 4·1] = [12, 34].',
    why: 'Looping over millions of rows in Python is slow. Expressing the work as a matrix product hands it to highly optimised libraries (BLAS, GPUs). It is also the notation in which linear regression, PCA projections, recommendation models and neural networks are written.',
    how: [
      'Check shapes: A is (n × k), B is (k × m) — the inner sizes must match (k).',
      'The result C has shape (n × m).',
      'Each entry $c_{ij}$ is the dot product of row $i$ of A and column $j$ of B.',
      'Order matters: in general A·B ≠ B·A (and B·A may not even be defined).',
      'It is associative: (A·B)·C = A·(B·C), which lets libraries pick the cheapest order.',
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: batch predictions of linear models, $\hat{\mathbf{y}} = X\mathbf{w} + b$`,
      'PCA projects data onto components with $Z = X V_k$',
      'Matrix factorization recommenders approximate ratings as user-factors × item-factors',
      'Random projection and every neural network layer are matrix multiplications',
    ],
    whenToAvoid: [
      'Limitation: cost grows as n·k·m — huge dense products can be slow or not fit in memory (use sparse matrices or batching)',
      'Common misreading: `A * B` in numpy is element-wise (Hadamard) multiplication, not matrix multiplication — use `A @ B`',
    ],
    pros: ['Expresses whole-dataset computations in one line', 'Massively optimised on CPUs and GPUs', 'Composes linear transformations cleanly'],
    cons: ['Not commutative — order errors give wrong results or shape errors', 'Cubic-ish cost for large square matrices'],
    math: {
      formulas: [
        { label: 'Entry of the product', tex: String.raw`(AB)_{ij} = \sum_{k=1}^{K} a_{ik}\, b_{kj}` },
        { label: 'Batch prediction', tex: String.raw`\hat{\mathbf{y}} = X\mathbf{w} + b\mathbf{1}` },
      ],
      symbols: [
        ['A', 'matrix of shape n × K'],
        ['B', 'matrix of shape K × m'],
        [String.raw`a_{ik}, b_{kj}`, 'entries of A (row i, column k) and B (row k, column j)'],
        ['K', 'shared inner dimension'],
        [String.raw`\hat{\mathbf{y}}`, 'vector of n predictions'],
        [String.raw`\mathbf{1}`, 'vector of ones, so the bias b is added to every row'],
      ],
      notes: 'Shape rule: (n × K)·(K × m) → (n × m).',
    },
    example: 'A food-delivery app scores 10 lakh restaurants for one user: a (10,00,000 × 32) restaurant-embedding matrix times the user’s 32-length vector gives all scores in a single multiply, which takes milliseconds instead of minutes in a Python loop.',
    code: String.raw`import numpy as np
import time

A = np.array([[1, 2], [3, 4]])
v = np.array([10, 1])
print("A @ v =", A @ v)                     # [12 34]

B = np.array([[0, 1], [1, 0]])
print("A @ B =\n", A @ B)
print("B @ A =\n", B @ A)                   # different: not commutative
print("A * B (element-wise!) =\n", A * B)

# Speed: loop vs matrix product
rng = np.random.default_rng(42)
X = rng.normal(size=(200_000, 20)); w = rng.normal(size=20)
t = time.perf_counter(); loop = np.array([sum(r[j] * w[j] for j in range(20)) for r in X[:20000]]); t_loop = time.perf_counter() - t
t = time.perf_counter(); fast = X @ w; t_vec = time.perf_counter() - t
print("same result:", np.allclose(loop, fast[:20000]))
print(f"loop on 20k rows: {t_loop:.2f}s | X @ w on 200k rows: {t_vec:.4f}s")`,
    output: 'Prints A @ v = [12 34], shows A @ B ≠ B @ A and the different element-wise result, confirms the loop and X @ w agree, and shows the vectorised product handling 10× more rows in a fraction of the loop’s time (tens of times faster per row).',
    pitfalls: [
      'Using `*` for matrix multiplication in numpy.',
      'Shape mismatches — print `.shape` of both operands before multiplying.',
      'Assuming A·B = B·A.',
    ],
    related: ['dot-product', 'transpose', 'multiple-linear-regression', 'pca', 'matrix-factorization', 'random-projection'],
    next: ['transpose', 'matrix-inverse'],
    nextText: 'Transposes and inverses let you rearrange and "undo" matrix products — both appear in the linear-regression formula.',
  },

  transpose: {
    summary: 'Flip a matrix over its diagonal so rows become columns — written Xᵀ.',
    simple: 'The transpose swaps rows and columns: a (3 × 2) matrix becomes (2 × 3). Example: [[1, 2], [3, 4], [5, 6]]ᵀ = [[1, 3, 5], [2, 4, 6]]. It looks trivial, but it shows up everywhere because it lets you line up shapes for multiplication, e.g. XᵀX is a small feature-by-feature matrix.',
    why: 'Many ML formulas need "features × features" summaries (like covariance) or need a row vector times a column vector. The transpose is how you get those shapes. Reading the linear-regression normal equation, PCA or covariance formulas is impossible without it.',
    how: [
      'Entry (i, j) of the transpose is entry (j, i) of the original.',
      'Shape (n × p) becomes (p × n).',
      String.raw`Transposing twice gives back the original: $(A^\top)^\top = A$.`,
      String.raw`Product rule (order flips!): $(AB)^\top = B^\top A^\top$.`,
      String.raw`A matrix equal to its own transpose is called symmetric — covariance and $X^\top X$ are always symmetric.`,
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: the normal equation $\hat{\mathbf w} = (X^\top X)^{-1}X^\top\mathbf y$ for linear regression`,
      String.raw`Covariance matrix of centred data: $\frac{1}{n-1}X^\top X$ — the core of PCA and LDA`,
      String.raw`Writing a dot product as $\mathbf w^\top\mathbf x$`,
      String.raw`Gradient of squared error loss: $X^\top(X\mathbf w - \mathbf y)$`,
    ],
    whenToAvoid: [
      'Common misreading: in numpy, `.T` on a 1-D array does nothing — a shape `(n,)` array has no rows/columns to swap; reshape to 2-D first',
      'Limitation: transposing does not invert anything — Aᵀ is not A⁻¹ (except for orthogonal matrices)',
    ],
    pros: ['Free in numpy (just a view, no copy)', 'Makes many formulas compact', 'Produces symmetric matrices with nice properties (real eigenvalues)'],
    cons: ['Easy to forget the order flip in (AB)ᵀ', '1-D array behaviour in numpy surprises beginners'],
    math: {
      formulas: [
        { label: 'Definition', tex: String.raw`(A^\top)_{ij} = A_{ji}` },
        { label: 'Product rule', tex: String.raw`(AB)^\top = B^\top A^\top` },
        { label: 'Gram matrix', tex: String.raw`G = X^\top X \in \mathbb{R}^{p\times p},\quad G = G^\top` },
      ],
      symbols: [
        ['A, B', 'matrices with compatible shapes'],
        [String.raw`A^\top`, 'transpose of A'],
        [String.raw`A_{ji}`, 'entry in row j, column i of A'],
        ['X', 'data matrix (n samples × p features)'],
        ['G', 'Gram matrix: dot products between every pair of feature columns'],
      ],
      notes: 'If X has been mean-centred, XᵀX / (n − 1) is exactly the covariance matrix.',
    },
    example: 'For 1,000 Swiggy-style orders with 5 features, X is (1000 × 5). XᵀX is just (5 × 5): it summarises how every pair of features moves together, and linear regression only needs this tiny matrix plus Xᵀy to find its weights.',
    code: String.raw`import numpy as np

A = np.array([[1, 2], [3, 4], [5, 6]])
print("A shape", A.shape, "-> A.T shape", A.T.shape)
print(A.T)

B = np.array([[1, 0, 2], [0, 1, 1]])
print("(AB)^T == B^T A^T:", np.array_equal((A @ B).T, B.T @ A.T))

v = np.array([1, 2, 3])
print("1-D .T does nothing:", v.T.shape, "| as column:", v.reshape(-1, 1).shape)

rng = np.random.default_rng(42)
X = rng.normal(size=(1000, 5))
Xc = X - X.mean(axis=0)
cov_manual = Xc.T @ Xc / (len(X) - 1)
print("X^T X symmetric:", np.allclose(cov_manual, cov_manual.T))
print("matches np.cov:", np.allclose(cov_manual, np.cov(X, rowvar=False)))`,
    output: 'Shows the 3×2 matrix becoming 2×3, confirms (AB)ᵀ = BᵀAᵀ, shows .T leaves a 1-D array as (3,), and verifies that XcᵀXc/(n−1) is symmetric and equals np.cov.',
    pitfalls: [
      'Expecting `.T` to turn a 1-D numpy array into a column vector.',
      'Writing (AB)ᵀ = AᵀBᵀ — the order must flip.',
    ],
    related: ['matrix-multiplication', 'covariance', 'multiple-linear-regression', 'orthogonality', 'pca'],
    next: ['matrix-inverse'],
    nextText: 'Next, the inverse — the "division" of linear algebra that completes the normal equation.',
  },

  'matrix-inverse': {
    summary: 'The matrix A⁻¹ that "undoes" A, so A⁻¹A = I — the linear-algebra version of division.',
    simple: 'For numbers, 5 × (1/5) = 1. For square matrices, the inverse A⁻¹ plays the role of 1/A: multiplying by it gets you back to the identity matrix I (1s on the diagonal, 0s elsewhere). Example: A = [[2, 0], [0, 4]] has inverse [[0.5, 0], [0, 0.25]]. Not every matrix has one — just as you cannot divide by zero.',
    why: 'Solving a system of linear equations A·w = b means w = A⁻¹b. Linear regression is such a system, and its closed-form solution needs (XᵀX)⁻¹. When that inverse does not exist or is numerically unstable — typically because features are perfectly or highly correlated — coefficients become huge and meaningless. Understanding this explains why ridge regression and dropping redundant features help.',
    how: [
      'Only square (p × p) matrices can have an inverse.',
      'A is invertible exactly when its determinant is non-zero, i.e. no column is a linear combination of the others.',
      'For 2 × 2: swap the diagonal, negate the off-diagonal, divide by the determinant.',
      'In practice libraries never form A⁻¹ explicitly; they solve A·w = b with stable factorizations (`np.linalg.solve`, QR, Cholesky).',
      'If A is nearly singular (huge "condition number"), small changes in data cause huge changes in the solution — the multicollinearity problem.',
      'Ridge regression adds αI to XᵀX, which guarantees invertibility and stability.',
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: ordinary least squares closed form $\hat{\mathbf w}=(X^\top X)^{-1}X^\top\mathbf y$`,
      String.raw`Ridge regression: $(X^\top X+\alpha I)^{-1}X^\top\mathbf y$`,
      'LDA/QDA, Gaussian Naive Bayes with full covariance, GMMs and Mahalanobis distance use the inverse covariance matrix',
      'Gaussian processes invert an n × n kernel matrix (why they are slow on big data)',
    ],
    whenToAvoid: [
      'Limitation: computing an explicit inverse is slower and less accurate than solving the system directly',
      'It does not exist for non-square matrices — use the pseudo-inverse (`np.linalg.pinv`, via SVD) instead',
      'Common misreading: "the inverse exists" does not mean it is safe — near-singular matrices give numerically garbage results',
    ],
    pros: ['Gives exact closed-form solutions for linear models', 'Explains multicollinearity and why regularization helps', 'Fast for small p'],
    cons: ['O(p³) cost — impractical for very wide data', 'Numerically unstable for ill-conditioned matrices', 'Only for square matrices'],
    math: {
      formulas: [
        { label: 'Definition', tex: String.raw`A^{-1}A = AA^{-1} = I` },
        { label: '2 × 2 inverse', tex: String.raw`\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad-bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}` },
        { label: 'Least-squares solution', tex: String.raw`\hat{\mathbf w} = (X^\top X)^{-1} X^\top \mathbf y` },
      ],
      symbols: [
        ['A', 'square p × p matrix'],
        [String.raw`A^{-1}`, 'inverse of A'],
        ['I', 'identity matrix (1 on the diagonal, 0 elsewhere)'],
        ['a, b, c, d', 'entries of a 2 × 2 matrix'],
        ['ad - bc', 'determinant of the 2 × 2 matrix; must be ≠ 0'],
        [String.raw`\hat{\mathbf w}`, 'fitted regression weights'],
        [String.raw`\mathbf y`, 'target vector'],
      ],
      notes: 'Worked example: [[4, 7], [2, 6]] has determinant 24 − 14 = 10, so its inverse is [[0.6, −0.7], [−0.2, 0.4]].',
    },
    example: 'A real-estate analyst in Mumbai includes both "area in sq ft" and "area in sq m" as features. The columns are exact multiples, XᵀX has no inverse, and the coefficients explode. Dropping one column (or using ridge) makes the system solvable again.',
    code: String.raw`import numpy as np

A = np.array([[4.0, 7.0], [2.0, 6.0]])
A_inv = np.linalg.inv(A)
print("A^-1 =\n", A_inv)
print("A^-1 @ A = I ?", np.allclose(A_inv @ A, np.eye(2)))

# Normal equation vs sklearn-style solve
rng = np.random.default_rng(42)
X = np.c_[np.ones(200), rng.normal(size=(200, 2))]
y = X @ np.array([1.0, 2.0, -3.0]) + rng.normal(scale=0.1, size=200)
w_inv = np.linalg.inv(X.T @ X) @ X.T @ y
w_solve = np.linalg.solve(X.T @ X, X.T @ y)          # preferred: no explicit inverse
print("weights (inverse):", np.round(w_inv, 3), "| (solve):", np.round(w_solve, 3))

# Perfectly correlated feature -> singular matrix
X_bad = np.c_[X, 2 * X[:, 1]]
print("cond(X^T X) normal:", f"{np.linalg.cond(X.T @ X):.1f}")
print("cond(X^T X) duplicate col:", f"{np.linalg.cond(X_bad.T @ X_bad):.2e}")
ridge = np.linalg.solve(X_bad.T @ X_bad + 1.0 * np.eye(4), X_bad.T @ y)
print("ridge still solvable:", np.round(ridge, 3))`,
    output: 'Prints the inverse [[0.6, −0.7], [−0.2, 0.4]], confirms A⁻¹A = I, recovers weights ≈ [1, 2, −3] both ways, shows the condition number jumping from small to astronomically large with a duplicated column, and shows ridge still returns finite weights.',
    pitfalls: [
      'Using `np.linalg.inv` to solve equations — use `np.linalg.solve` or `lstsq`.',
      'Including one-hot dummies for every category plus an intercept (the "dummy variable trap") — the columns sum to the intercept, so XᵀX is singular.',
      'Ignoring a huge condition number warning; check VIF or use regularization.',
    ],
    related: ['determinant', 'multiple-linear-regression', 'ridge-regression', 'multicollinearity', 'lda', 'gaussian-process'],
    next: ['determinant', 'norms'],
    nextText: 'The determinant tells you whether an inverse exists; norms measure the size of vectors and weights.',
  },

  determinant: {
    summary: 'A single number from a square matrix that measures how it scales area/volume — zero means the matrix squashes space flat and has no inverse.',
    simple: 'Think of a matrix as a transformation that stretches a unit square. The determinant is how much the area changes: det = 6 means areas become 6× larger; det = 0 means everything is squashed onto a line, information is lost, and the transformation cannot be undone. Example: [[2, 0], [0, 3]] stretches x by 2 and y by 3, so det = 6.',
    why: 'You rarely compute determinants by hand in ML, but they answer two practical questions: "is this matrix invertible?" (det ≠ 0) and "how spread out is this multivariate distribution?" (the determinant of a covariance matrix is its generalised variance, appearing in the multivariate normal density used by GMMs and QDA).',
    how: [
      'For 2 × 2: det [[a, b], [c, d]] = ad − bc.',
      'For larger matrices, libraries use LU factorization; det equals the product of the eigenvalues.',
      'det = 0 ⇔ columns are linearly dependent ⇔ no inverse.',
      'The sign tells you whether orientation is flipped (a mirror image).',
      'For high dimensions, use the log-determinant (`np.linalg.slogdet`) to avoid overflow/underflow.',
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: the multivariate normal density (GMM, QDA, Gaussian NB with full covariance) contains $|\Sigma|^{-1/2}$`,
      String.raw`Checking whether a covariance or $X^\top X$ matrix is singular (perfect multicollinearity)`,
      'Log-determinants appear in Gaussian-process likelihoods and in GMM model selection',
    ],
    whenToAvoid: [
      'Limitation: a tiny but non-zero determinant does not reliably mean "nearly singular" (it depends on scale) — use the condition number instead',
      'Raw determinants overflow or underflow in high dimensions — use log-determinants',
      'Only defined for square matrices',
    ],
    pros: ['One-number invertibility test', 'Geometric meaning (volume scaling)', 'Needed for multivariate probability densities'],
    cons: ['Scale-dependent and numerically fragile', 'Rarely useful as a diagnostic on its own'],
    math: {
      formulas: [
        { label: '2 × 2 determinant', tex: String.raw`\det\begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc` },
        { label: 'Via eigenvalues', tex: String.raw`\det(A) = \prod_{i=1}^{p} \lambda_i` },
        { label: 'In the multivariate normal', tex: String.raw`p(\mathbf x) = \frac{1}{(2\pi)^{p/2}|\Sigma|^{1/2}} \exp\!\left(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\right)` },
      ],
      symbols: [
        ['a, b, c, d', 'entries of a 2 × 2 matrix'],
        [String.raw`\lambda_i`, 'eigenvalues of A'],
        ['p', 'dimension (number of features)'],
        [String.raw`\Sigma`, 'covariance matrix; |Σ| is its determinant'],
        [String.raw`\boldsymbol\mu`, 'mean vector'],
        [String.raw`\mathbf x`, 'a data point'],
      ],
      notes: 'Worked example: det [[4, 7], [2, 6]] = 24 − 14 = 10; det [[1, 2], [2, 4]] = 4 − 4 = 0 (second row is 2 × the first).',
    },
    example: 'A GMM segmenting UPI transactions fits one covariance matrix per cluster. A cluster whose transactions all lie along a line (e.g. amount always exactly equals 2 × fee) gets a covariance with determinant ≈ 0, the density blows up, and sklearn needs `reg_covar` to keep it valid.',
    code: String.raw`import numpy as np

A = np.array([[4.0, 7.0], [2.0, 6.0]])
S = np.array([[1.0, 2.0], [2.0, 4.0]])          # second row = 2 * first row
print("det(A) =", round(np.linalg.det(A), 6))
print("det(S) =", round(np.linalg.det(S), 6), "-> singular, no inverse")
print("product of eigenvalues of A:", round(np.prod(np.linalg.eigvals(A)).real, 6))

# Area scaling: unit square -> parallelogram
D = np.array([[2.0, 0.0], [0.0, 3.0]])
print("det(diag(2,3)) =", np.linalg.det(D), "(area x6)")

# log-determinant for a large covariance matrix
rng = np.random.default_rng(42)
X = rng.normal(scale=0.1, size=(500, 200))
C = np.cov(X, rowvar=False)
print("plain det underflows to:", np.linalg.det(C))
sign, logdet = np.linalg.slogdet(C)
print(f"slogdet: sign={sign}, log|C|={logdet:.1f}")`,
    output: 'Prints det(A) = 10, det(S) = 0, the eigenvalue product 10, area scaling 6, and shows a 200-dimensional covariance whose plain determinant underflows to 0.0 while slogdet returns a finite log-determinant.',
    pitfalls: [
      'Using "det is small" as a multicollinearity test — scale features change it; use VIF or condition number.',
      'Computing det of large matrices directly instead of `slogdet`.',
    ],
    related: ['matrix-inverse', 'eigen', 'gmm', 'qda', 'normal-distribution', 'multicollinearity'],
    next: ['norms'],
    nextText: 'Next, norms — how ML measures the size of vectors, errors and weights.',
  },

  norms: {
    summary: 'A norm measures the length or size of a vector; L2 is straight-line distance, L1 is "city-block" distance.',
    simple: 'For v = [3, 4], the L2 norm is √(3² + 4²) = 5 — the straight-line length. The L1 norm is |3| + |4| = 7 — how far you walk along a grid of streets. Norms of the *difference* between two vectors give distances, and norms of the weight vector measure how "big" a model is.',
    why: 'ML constantly needs to measure size: how far apart two customers are (KNN, K-Means), how big the prediction errors are (MAE is L1, RMSE is based on L2), and how large the model weights are (L1/L2 regularization). Choosing L1 vs L2 changes behaviour: L1 is robust to outliers and pushes weights to exactly zero; L2 penalises big values heavily and shrinks smoothly.',
    how: [
      'L2 (Euclidean): square each entry, sum, take the square root.',
      'L1 (Manhattan): sum of absolute values.',
      'L∞ (max norm): the largest absolute entry.',
      String.raw`General Lp norm: $(\sum |v_i|^p)^{1/p}$; L1 and L2 are the special cases p = 1 and 2.`,
      'Distance between points a and b = norm of (a − b).',
      'Unit vectors have norm 1; dividing by the norm "normalises" a vector (what sklearn’s `Normalizer` does row-wise).',
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: L1 regularization (Lasso) $\lambda\lVert\mathbf w\rVert_1$ and L2 regularization (Ridge) $\lambda\lVert\mathbf w\rVert_2^2$`,
      'Distance metrics in KNN, K-Means, DBSCAN (Euclidean = L2, Manhattan = L1)',
      'Error metrics: MAE is the mean L1 error, RMSE is the L2 error divided by √n',
      'Row normalisation of TF-IDF vectors (L2) before cosine similarity',
    ],
    whenToAvoid: [
      'Limitation: norms are scale-sensitive — a feature in ₹ dominates one in years unless you scale first',
      'In very high dimensions, Euclidean distances between points become similar ("curse of dimensionality"), so nearest-neighbour methods lose contrast',
      'Common misreading: the L0 "norm" (count of non-zeros) is not a true norm and is not what Lasso directly optimises',
    ],
    pros: ['Simple, fast and interpretable', 'L1 gives sparsity and robustness; L2 gives smoothness and differentiability', 'Unify distances, errors and regularization under one idea'],
    cons: ['Scale-dependent', 'L1 is not differentiable at 0 (needs special optimisers)', 'Euclidean distance degrades in high dimensions'],
    math: {
      formulas: [
        { label: 'L2 norm', tex: String.raw`\lVert\mathbf v\rVert_2 = \sqrt{\sum_{i=1}^{p} v_i^2}` },
        { label: 'L1 norm', tex: String.raw`\lVert\mathbf v\rVert_1 = \sum_{i=1}^{p} |v_i|` },
        { label: 'General Lp norm', tex: String.raw`\lVert\mathbf v\rVert_q = \Big(\sum_{i=1}^{p} |v_i|^q\Big)^{1/q},\qquad \lVert\mathbf v\rVert_\infty = \max_i |v_i|` },
      ],
      symbols: [
        [String.raw`\mathbf v`, 'a vector (features, errors or weights)'],
        ['v_i', 'i-th entry'],
        ['p', 'length of the vector'],
        ['q', 'order of the norm (q ≥ 1)'],
        [String.raw`|v_i|`, 'absolute value'],
      ],
      notes: 'v = [3, 4]: L1 = 7, L2 = 5, L∞ = 4.',
    },
    example: 'A delivery company in Delhi estimates rider travel. Two drop points 3 km east and 4 km north apart are 5 km apart "as the crow flies" (L2) but 7 km by road on a grid (L1). For KNN on customer data, the same choice decides whether one large difference (L2) or many small ones (L1) matter more.',
    code: String.raw`import numpy as np
from sklearn.linear_model import Lasso, Ridge

v = np.array([3.0, 4.0])
print("L1:", np.linalg.norm(v, 1), "| L2:", np.linalg.norm(v), "| Linf:", np.linalg.norm(v, np.inf))

a, b = np.array([1.0, 2.0]), np.array([4.0, 6.0])
print("Euclidean distance:", np.linalg.norm(a - b), "| Manhattan:", np.linalg.norm(a - b, 1))

# L1 vs L2 penalties on the same data
rng = np.random.default_rng(42)
X = rng.normal(size=(200, 10))
y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.5, size=200)   # only 2 useful features
lasso = Lasso(alpha=0.1).fit(X, y)
ridge = Ridge(alpha=10).fit(X, y)
print("Lasso coefs:", np.round(lasso.coef_, 2), "zeros:", int(np.sum(lasso.coef_ == 0)))
print("Ridge coefs:", np.round(ridge.coef_, 2), "zeros:", int(np.sum(ridge.coef_ == 0)))`,
    output: 'Prints L1 = 7, L2 = 5, L∞ = 4; Euclidean distance 5 vs Manhattan 7; then shows Lasso (L1) setting most of the 8 useless coefficients exactly to 0 while Ridge (L2) only shrinks them close to 0.',
    pitfalls: [
      'Computing distances on unscaled features.',
      'Confusing ‖w‖₂ with ‖w‖₂² — ridge penalises the squared norm.',
    ],
    related: ['l1-regularization', 'l2-regularization', 'lasso-regression', 'ridge-regression', 'knn', 'kmeans', 'normalizer', 'rmse'],
    next: ['orthogonality', 'eigen'],
    nextText: 'With lengths and angles in hand, you can understand orthogonality and the special directions found by eigenvectors.',
  },

  orthogonality: {
    summary: 'Two vectors are orthogonal when their dot product is zero — they point in completely independent directions.',
    simple: 'Orthogonal means "at right angles". [1, 0] and [0, 1] are orthogonal because 1·0 + 0·1 = 0. In data terms, orthogonal directions carry non-overlapping information: moving along one tells you nothing about the other. PCA deliberately finds orthogonal directions so each component captures new information.',
    why: 'Correlated features repeat information and make models unstable. Orthogonal bases remove that redundancy: PCA components are orthogonal, SVD produces orthogonal matrices, and orthogonal (orthonormal) matrices are perfectly numerically stable because they preserve lengths and their inverse is just their transpose.',
    how: [
      'Test: compute the dot product; 0 ⇒ orthogonal.',
      'Orthonormal = orthogonal and each vector has length 1.',
      'A square matrix Q with orthonormal columns satisfies QᵀQ = I, so Q⁻¹ = Qᵀ.',
      'Projection: the part of x along unit vector u is (u·x)u; the remainder is orthogonal to u.',
      'Gram–Schmidt / QR decomposition turn any set of independent vectors into an orthonormal set.',
    ],
    whenToUse: [
      'Where you meet it in ML: PCA components are orthonormal eigenvectors of the covariance matrix',
      'SVD writes any matrix as U Σ Vᵀ with orthogonal U and V (Truncated SVD, LSA, recommenders)',
      'Least-squares residuals are orthogonal to the feature columns — a property used in residual analysis',
      'Orthogonal (uncorrelated) features avoid multicollinearity',
    ],
    whenToAvoid: [
      'Common misreading: orthogonal centred vectors are uncorrelated, but uncorrelated does not mean independent (non-linear relations can remain)',
      'Limitation: orthogonal PCA directions are mathematically convenient but not always the most interpretable (ICA or Factor Analysis may fit better)',
    ],
    pros: ['Removes redundancy between directions', 'Orthogonal matrices are numerically stable and trivially invertible', 'Makes projections and decompositions simple'],
    cons: ['Orthogonal components can be hard to interpret in business terms', 'Requires centring for the "uncorrelated" interpretation to hold'],
    math: {
      formulas: [
        { label: 'Orthogonality', tex: String.raw`\mathbf u \perp \mathbf v \iff \mathbf u^\top\mathbf v = 0` },
        { label: 'Orthogonal matrix', tex: String.raw`Q^\top Q = I \;\Rightarrow\; Q^{-1} = Q^\top,\quad \lVert Q\mathbf x\rVert_2 = \lVert\mathbf x\rVert_2` },
        { label: 'Projection onto a unit vector', tex: String.raw`\operatorname{proj}_{\mathbf u}(\mathbf x) = (\mathbf u^\top\mathbf x)\,\mathbf u` },
      ],
      symbols: [
        [String.raw`\mathbf u, \mathbf v`, 'vectors'],
        [String.raw`\perp`, '"is orthogonal to"'],
        ['Q', 'matrix with orthonormal columns'],
        ['I', 'identity matrix'],
        [String.raw`\mathbf x`, 'a data vector being projected'],
      ],
      notes: 'Least squares: the residual vector r = y − Xŵ satisfies Xᵀr = 0, i.e. it is orthogonal to every feature column.',
    },
    example: 'A retail bank has 12 highly correlated spending features. PCA rotates them into orthogonal components; the first ("overall spend level") and second ("online vs offline mix") are uncorrelated, so a downstream regression on them has stable coefficients.',
    code: String.raw`import numpy as np
from sklearn.decomposition import PCA
from sklearn.datasets import load_wine

u, v = np.array([1.0, 2.0]), np.array([-2.0, 1.0])
print("u . v =", u @ v, "-> orthogonal")

X = load_wine().data
X = (X - X.mean(0)) / X.std(0)
pca = PCA(n_components=4).fit(X)
V = pca.components_.T                       # columns = principal directions
print("V^T V (should be I):\n", np.round(V.T @ V, 6))
Z = pca.transform(X)
print("max |corr| between components:", round(np.abs(np.corrcoef(Z, rowvar=False) - np.eye(4)).max(), 6))

# Least-squares residuals are orthogonal to the feature columns
A = np.c_[np.ones(len(X)), X[:, :3]]
w, *_ = np.linalg.lstsq(A, X[:, 5], rcond=None)
r = X[:, 5] - A @ w
print("A^T r ~ 0:", np.round(A.T @ r, 8))`,
    output: 'Prints u·v = 0, shows the PCA direction matrix satisfies VᵀV = I, that the PCA component scores are uncorrelated (max |corr| ≈ 0), and that least-squares residuals are orthogonal to every feature column (Aᵀr ≈ 0).',
    pitfalls: [
      'Assuming orthogonal ⇒ statistically independent.',
      'Checking orthogonality of uncentred data and concluding features are uncorrelated.',
    ],
    related: ['dot-product', 'pca', 'svd-math', 'eigen', 'multicollinearity', 'residual-analysis'],
    next: ['eigen'],
    nextText: 'Eigenvectors are the orthogonal "natural directions" of a matrix — the core of PCA.',
  },

  eigen: {
    summary: 'An eigenvector is a direction a matrix only stretches (never rotates); the eigenvalue is how much it stretches — the engine of PCA.',
    simple: 'Most vectors change direction when you multiply them by a matrix. Eigenvectors are special: A·v just scales v by a number λ (the eigenvalue). For A = [[2, 0], [0, 3]], the vector [1, 0] becomes [2, 0] (λ = 2) and [0, 1] becomes [0, 3] (λ = 3). For a covariance matrix, eigenvectors are the directions in which the data spreads out most, and eigenvalues are how much variance lies along each.',
    why: 'High-dimensional data often has a few dominant directions. Eigen-decomposition of the covariance matrix finds them, which is exactly PCA: keep the eigenvectors with the largest eigenvalues and you compress data while keeping most of its variance. Eigenvalues also diagnose problems: an eigenvalue near 0 in XᵀX signals multicollinearity, and the eigenvalues of a Hessian tell you whether you are at a minimum or a saddle point.',
    how: [
      'Solve A·v = λ·v: find λ from det(A − λI) = 0, then the matching v.',
      'Symmetric matrices (like covariance) always have real eigenvalues and orthogonal eigenvectors.',
      'Write A = V Λ Vᵀ: V holds eigenvectors as columns, Λ has eigenvalues on the diagonal.',
      'PCA: centre data → covariance matrix → eigen-decompose → sort by eigenvalue → project onto the top k eigenvectors.',
      'Explained-variance ratio of component k = λ_k / Σλ.',
    ],
    whenToUse: [
      'Where you meet it in ML: PCA (eigenvectors of the covariance matrix) and Kernel PCA (of a kernel matrix)',
      'LDA solves a generalised eigenproblem to find class-separating directions',
      'Spectral clustering uses eigenvectors of a graph Laplacian',
      'Diagnosing multicollinearity (tiny eigenvalues of XᵀX) and curvature (eigenvalues of the Hessian)',
      'Google’s PageRank and Markov chains use the dominant eigenvector',
    ],
    whenToAvoid: [
      'Limitation: eigen-decomposition needs a square matrix — for general data matrices use SVD',
      'Common misreading: eigenvectors are only defined up to sign (and scale), so a "flipped" PCA component is the same component',
      'Eigenvectors capture linear directions only; curved structure needs Kernel PCA, t-SNE or UMAP',
      'Variance is not importance for the target — the top eigenvector may be irrelevant to what you predict',
    ],
    pros: ['Reveals the dominant structure of data', 'Basis of PCA, LDA, spectral methods', 'Gives a clean variance breakdown'],
    cons: ['O(p³) for dense matrices', 'Sensitive to feature scaling', 'Components can be hard to name in business terms'],
    math: {
      formulas: [
        { label: 'Eigen equation', tex: String.raw`A\mathbf v = \lambda\mathbf v,\qquad \det(A-\lambda I)=0` },
        { label: 'Eigen-decomposition (symmetric A)', tex: String.raw`A = V\Lambda V^\top` },
        { label: 'PCA explained variance', tex: String.raw`\text{EVR}_k = \frac{\lambda_k}{\sum_{j=1}^{p}\lambda_j}` },
      ],
      symbols: [
        ['A', 'square matrix (e.g. covariance matrix)'],
        [String.raw`\mathbf v`, 'eigenvector (non-zero)'],
        [String.raw`\lambda`, 'eigenvalue (stretch factor)'],
        ['I', 'identity matrix'],
        ['V', 'matrix whose columns are the eigenvectors'],
        [String.raw`\Lambda`, 'diagonal matrix of eigenvalues'],
        [String.raw`\text{EVR}_k`, 'share of total variance explained by component k'],
      ],
      notes: 'Worked example: A = [[2, 1], [1, 2]] has eigenvalues 3 (direction [1, 1]) and 1 (direction [1, −1]). Data spread by this covariance is 3× more variable along the diagonal.',
    },
    example: 'A telecom operator has 30 usage features (call minutes, data GB, SMS, recharges…). Eigen-decomposition of their covariance shows the top 5 eigenvalues explain 85% of the variance, so PCA compresses 30 features to 5 for a churn-clustering project.',
    code: String.raw`import numpy as np
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris

A = np.array([[2.0, 1.0], [1.0, 2.0]])
vals, vecs = np.linalg.eigh(A)              # eigh: for symmetric matrices
print("eigenvalues:", vals)
print("eigenvectors (columns):\n", np.round(vecs, 3))
v = vecs[:, 1]
print("A v =", np.round(A @ v, 3), "= lambda v =", np.round(vals[1] * v, 3))
print("reconstruct V L V^T:\n", np.round(vecs @ np.diag(vals) @ vecs.T, 6))

# PCA is eigen-decomposition of the covariance matrix
X = load_iris().data
Xc = X - X.mean(0)
cov = np.cov(Xc, rowvar=False)
ev, _ = np.linalg.eigh(cov)
ev = ev[::-1]
print("explained variance ratio (eigen):", np.round(ev / ev.sum(), 4))
print("explained variance ratio (PCA)  :", np.round(PCA().fit(X).explained_variance_ratio_, 4))`,
    output: 'Prints eigenvalues [1, 3] with eigenvectors along [1, −1] and [1, 1], verifies Av = λv and that VΛVᵀ rebuilds A, then shows the eigenvalue shares of the iris covariance matrix match sklearn PCA’s explained_variance_ratio_ (≈ [0.9246, 0.0531, 0.0171, 0.0052]).',
    pitfalls: [
      'Running PCA/eigen on unscaled features — the feature with the largest units dominates the first eigenvector.',
      'Using `np.linalg.eig` on symmetric matrices — `eigh` is faster, more stable and returns sorted real values.',
      'Interpreting the sign of an eigenvector as meaningful.',
    ],
    related: ['pca', 'kernel-pca', 'lda', 'spectral-clustering', 'covariance', 'svd-math', 'hessian', 'multicollinearity'],
    next: ['svd-math'],
    nextText: 'SVD generalises eigen-decomposition to any (non-square) matrix and is how PCA is actually computed.',
  },

  'svd-math': {
    summary: 'Singular Value Decomposition factors any matrix into rotate × stretch × rotate (U Σ Vᵀ), revealing its most important patterns.',
    simple: 'Every matrix, even a non-square data table, can be written as U · Σ · Vᵀ: two orthogonal "rotation" matrices and a diagonal of singular values that say how important each pattern is. Keep only the top few singular values and you get the best possible low-rank approximation of the data — a compressed version that keeps the signal and drops noise.',
    why: 'Eigen-decomposition only works for square matrices; SVD works for all of them and is numerically more stable. It is how sklearn computes PCA, how Truncated SVD/LSA compresses sparse text matrices, how classic recommender systems fill in missing ratings, and how the pseudo-inverse solves least squares when XᵀX is singular.',
    how: [
      'Factor X (n × p) as U Σ Vᵀ: U is n × n orthogonal, Σ is n × p diagonal (σ₁ ≥ σ₂ ≥ … ≥ 0), V is p × p orthogonal.',
      'Columns of V are the "feature patterns" (PCA directions if X is centred); columns of U are the "sample patterns".',
      'Singular values relate to eigenvalues: σᵢ² are the eigenvalues of XᵀX.',
      'Truncate: keep the top k singular values/vectors to get X_k = U_k Σ_k V_kᵀ, the best rank-k approximation (Eckart–Young theorem).',
      'Pseudo-inverse: X⁺ = V Σ⁺ Uᵀ (invert the non-zero σᵢ) — solves least squares even with collinear features.',
    ],
    whenToUse: [
      'Where you meet it in ML: sklearn PCA (computed via SVD of the centred data)',
      'Truncated SVD / Latent Semantic Analysis on TF-IDF matrices (works on sparse data, no centring)',
      'Matrix-factorization recommenders (user × item ratings ≈ low-rank product)',
      'Least squares via `np.linalg.lstsq` / pseudo-inverse; image and signal compression; denoising',
    ],
    whenToAvoid: [
      'Limitation: full SVD of very large dense matrices is expensive — use randomized or truncated SVD',
      'Plain SVD cannot handle missing entries; recommender "SVD" is really an optimisation (ALS/SGD) that only fits observed ratings',
      'Common misreading: a low-rank approximation keeps the most variance, not necessarily the most predictive signal',
    ],
    pros: ['Works for any matrix shape', 'Numerically stable', 'Gives the optimal low-rank compression', 'Unifies PCA, LSA, pseudo-inverse'],
    cons: ['Expensive for huge dense matrices', 'Latent factors are hard to interpret', 'Sensitive to scaling and outliers'],
    math: {
      formulas: [
        { label: 'Decomposition', tex: String.raw`X = U\Sigma V^\top` },
        { label: 'Rank-k approximation', tex: String.raw`X_k = \sum_{i=1}^{k}\sigma_i\,\mathbf u_i\mathbf v_i^\top = \arg\min_{\operatorname{rank}(B)\le k}\lVert X-B\rVert_F` },
        { label: 'Link to eigenvalues / PCA', tex: String.raw`X^\top X = V\Sigma^\top\Sigma V^\top,\qquad \lambda_i = \frac{\sigma_i^2}{n-1}` },
      ],
      symbols: [
        ['X', 'data matrix (n × p)'],
        ['U', 'left singular vectors (n × n, orthogonal)'],
        [String.raw`\Sigma`, 'diagonal matrix of singular values'],
        [String.raw`\sigma_i`, 'i-th singular value (sorted, ≥ 0)'],
        ['V', 'right singular vectors (p × p, orthogonal)'],
        [String.raw`\mathbf u_i, \mathbf v_i`, 'i-th columns of U and V'],
        ['k', 'number of components kept'],
        [String.raw`\lVert\cdot\rVert_F`, 'Frobenius norm (square root of the sum of squared entries)'],
        [String.raw`\lambda_i`, 'PCA eigenvalue (variance) of component i when X is centred'],
      ],
      notes: 'Rank-1 example: [[2, 4], [1, 2]] = 5 · [0.894, 0.447]ᵀ[0.447, 0.894]: one singular value (5) explains everything.',
    },
    example: 'A movie platform has a ratings matrix of 1 lakh users × 20,000 titles. A rank-50 SVD-style factorization says each user is a mix of 50 "taste factors" and each movie a mix of the same factors; their product predicts ratings for unseen titles.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = load_digits().data                           # 1797 x 64
Xc = X - X.mean(0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print("shapes U, s, Vt:", U.shape, s.shape, Vt.shape)
print("exact reconstruction:", np.allclose(U @ np.diag(s) @ Vt, Xc))

for k in [5, 20, 40]:
    Xk = U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
    rel_err = np.linalg.norm(Xc - Xk) / np.linalg.norm(Xc)
    print(f"rank {k:2d}: relative error {rel_err:.3f}, variance kept {np.sum(s[:k]**2) / np.sum(s**2):.3f}")

pca = PCA(n_components=5).fit(X)
print("PCA variances == s^2/(n-1):", np.allclose(pca.explained_variance_, s[:5]**2 / (len(X) - 1)))`,
    output: 'Prints the SVD shapes, confirms exact reconstruction, then shows the relative error falling and variance kept rising (≈ 0.55 at rank 5, ≈ 0.89 at rank 20, ≈ 0.99 at rank 40), and verifies PCA variances equal σ²/(n−1).',
    pitfalls: [
      'Forgetting to centre data when you want PCA (Truncated SVD deliberately does not centre).',
      'Computing a full SVD on a huge matrix — use `full_matrices=False`, `TruncatedSVD` or `randomized_svd`.',
    ],
    related: ['truncated-svd', 'pca', 'matrix-factorization', 'collaborative-filtering', 'eigen', 'orthogonality'],
    next: ['s7-calculus'],
    nextText: 'Linear algebra describes data and models; calculus explains how models learn their weights.',
  },
};
