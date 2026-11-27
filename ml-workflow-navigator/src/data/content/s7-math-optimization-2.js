// Stage 7 — Optimization & gradient descent (part 2): momentum-style and adaptive optimizers,
// and the shape of the loss surface (local minima, saddle points, vanishing / exploding gradients).
export default {
  'momentum': {
    summary: 'Gradient descent with a "velocity" that accumulates past gradients, so steps speed up along consistent directions and zig-zags cancel out.',
    simple: 'Picture a heavy ball rolling down the hill instead of a careful walker. The ball builds up speed in directions it keeps going, and side-to-side wobbles cancel out because they keep changing sign. Momentum adds this memory of previous steps to gradient descent, which makes it much faster in long narrow valleys.',
    why: 'Plain gradient descent struggles when the cost surface is a long, narrow valley (ill-conditioned): the steep walls force a small learning rate, so it zig-zags across the valley and crawls along its floor. Momentum averages the gradients over time — the across-valley components cancel, the along-valley components add up.',
    how: [
      String.raw`Keep a velocity vector $v$, initialised to zero.`,
      String.raw`Each step: $v_t=\beta v_{t-1}+\nabla J(\theta_{t-1})$ — mostly the old velocity plus the new gradient.`,
      String.raw`Update: $\theta_t=\theta_{t-1}-\eta\,v_t$.`,
      'β (typically 0.9) controls the memory: the velocity is roughly an average of the last 1/(1−β) = 10 gradients, so effective step size is about η/(1−β).',
      'Because the step can be ~10× bigger, you often need to lower η when adding momentum.',
    ],
    whenToUse: [
      'Neural network training: "SGD with momentum 0.9" is a classic strong baseline (sklearn MLPClassifier: solver="sgd", momentum=0.9).',
      'Any gradient-descent problem with badly scaled or correlated directions.',
      'Built into Adam (its first-moment estimate is momentum).',
    ],
    whenToAvoid: [
      'Limitation: you will rarely set it for classical sklearn models — their solvers (lbfgs, coordinate descent, liblinear) do not expose momentum.',
      'Limitation: too high β overshoots and oscillates around the minimum.',
      'Misconception: momentum fixes bad feature scaling — it helps, but standardizing features still matters more.',
    ],
    pros: [
      'Large speed-up on ill-conditioned problems at almost no extra cost (one extra vector).',
      'Smooths noisy mini-batch gradients.',
      'Can roll through small bumps and flat regions.',
    ],
    cons: [
      'One extra hyperparameter (β) that interacts with η.',
      'Can overshoot the minimum and oscillate.',
      'Mostly relevant for neural nets, not classical ML.',
    ],
    math: {
      formulas: [
        { label: 'Heavy-ball momentum', tex: String.raw`v_t=\beta\,v_{t-1}+\nabla J(\theta_{t-1}),\qquad \theta_t=\theta_{t-1}-\eta\,v_t` },
        { label: 'Equivalent EMA form (used by some libraries)', tex: String.raw`v_t=\beta\,v_{t-1}+(1-\beta)\nabla J(\theta_{t-1}),\qquad \theta_t=\theta_{t-1}-\eta' v_t` },
      ],
      symbols: [
        ['v', 'velocity: decaying sum of past gradients'],
        [String.raw`\beta`, 'momentum coefficient, 0 ≤ β < 1 (0.9 typical); β = 0 is plain GD'],
        [String.raw`\eta`, 'learning rate'],
      ],
      notes: 'The two forms are the same algorithm with rescaled learning rate η′ = η/(1−β).',
    },
    example: 'A team trains a small neural network for credit scoring with plain SGD; loss decreases very slowly. Adding momentum 0.9 (and halving the learning rate) reaches the same loss in a quarter of the epochs.',
    code: String.raw`import numpy as np

# Ill-conditioned bowl: J(x, y) = 0.5 * (x^2 + 50 y^2)  -> a long narrow valley
H = np.diag([1.0, 50.0])
grad = lambda th: H @ th
cost = lambda th: 0.5 * th @ H @ th

def run(eta, beta, max_iter=5000):
    th, v = np.array([10.0, 1.0]), np.zeros(2)
    for t in range(1, max_iter + 1):
        v = beta * v + grad(th)
        th = th - eta * v
        if cost(th) < 1e-8:
            return t
    return max_iter

eta = 0.035                     # close to the stability limit 2/50 for plain GD
print("plain GD       :", run(eta, 0.0), "iterations")
for beta in [0.5, 0.8, 0.9]:
    print(f"momentum b={beta} :", run(0.02, beta), "iterations")`,
    output: 'Plain GD needs ~314 iterations to reach cost < 1e-8 because it crawls along the shallow x-direction; momentum with β = 0.8 needs only ~86. β = 0.9 (~176) shows that too much momentum overshoots and partly wastes the gain — β and η must be tuned together.',
    pitfalls: [
      'Adding momentum without lowering η — the effective step becomes ~10× larger and training diverges.',
      'Comparing optimizers with different effective learning rates and concluding one is "better".',
    ],
    related: ['gradient-descent', 'nesterov-momentum', 'adam', 'mini-batch-gradient-descent', 'learning-rate', 'hessian'],
    next: ['nesterov-momentum', 'adagrad'],
    nextText: 'Nesterov is a smarter momentum; AdaGrad starts the adaptive-learning-rate family.',
  },

  'nesterov-momentum': {
    summary: 'Momentum that computes the gradient at the "look-ahead" point where the velocity is about to carry you — it brakes earlier and overshoots less.',
    simple: 'Ordinary momentum checks the slope where you stand, then adds it to your speed. Nesterov first imagines where your current speed will carry you, checks the slope there, and corrects. It is like a skier looking a few metres ahead: if the slope turns uphill ahead, it starts braking before getting there.',
    why: 'Heavy-ball momentum can overshoot because it reacts late. Evaluating the gradient at the look-ahead point gives an earlier correction. For smooth convex problems Nesterov\'s method is provably optimal among first-order methods: O(1/t²) instead of O(1/t) for plain GD.',
    how: [
      String.raw`Compute the look-ahead point $\tilde\theta=\theta_{t-1}-\eta\beta v_{t-1}$ (where momentum alone would take you).`,
      String.raw`Evaluate the gradient there: $g=\nabla J(\tilde\theta)$.`,
      String.raw`Update velocity $v_t=\beta v_{t-1}+g$ and parameters $\theta_t=\theta_{t-1}-\eta v_t$.`,
      'Same hyperparameters as momentum (η, β ≈ 0.9); usually a drop-in improvement.',
    ],
    whenToUse: [
      'Neural networks trained with SGD (PyTorch SGD(nesterov=True); sklearn MLP nesterovs_momentum=True is the default with solver="sgd").',
      'Convex smooth problems where you want the theoretically fastest first-order method.',
      'The "N" in the NAdam optimizer.',
    ],
    whenToAvoid: [
      'Limitation: with noisy mini-batch gradients the theoretical speed-up largely disappears; gains are modest in practice.',
      'Limitation: not exposed in classical sklearn solvers.',
      'Misconception: it is a different algorithm family — it is a small reordering of the momentum update.',
    ],
    pros: [
      'Less overshoot and oscillation than heavy-ball momentum.',
      'Optimal O(1/t²) rate on smooth convex problems.',
      'No extra cost or memory compared with momentum.',
    ],
    cons: [
      'Slightly more complex to implement correctly.',
      'Benefits shrink with very noisy gradients.',
      'Still needs η and β tuned.',
    ],
    math: {
      formulas: [
        { label: 'Nesterov accelerated gradient', tex: String.raw`v_t=\beta v_{t-1}+\nabla J\big(\theta_{t-1}-\eta\beta v_{t-1}\big),\qquad\theta_t=\theta_{t-1}-\eta v_t` },
        { label: 'Rate on smooth convex problems', tex: String.raw`J(\theta_t)-J(\theta^*)=O\!\left(\frac{1}{t^2}\right)` },
      ],
      symbols: [
        [String.raw`\theta_{t-1}-\eta\beta v_{t-1}`, 'look-ahead point'],
        [String.raw`\beta`, 'momentum coefficient'],
      ],
    },
    example: 'Training a recommendation embedding model with SGD, the team switches from momentum to Nesterov momentum at the same η and β. The validation loss curve has smaller oscillations and reaches the target a few epochs earlier.',
    code: String.raw`import numpy as np

H = np.diag([1.0, 50.0])                 # same narrow valley as the momentum demo
grad = lambda th: H @ th
cost = lambda th: 0.5 * th @ H @ th

def run(eta, beta, nesterov, iters=300):
    th, v = np.array([10.0, 1.0]), np.zeros(2)
    costs = []
    for _ in range(iters):
        g = grad(th - eta * beta * v) if nesterov else grad(th)
        v = beta * v + g
        th = th - eta * v
        costs.append(cost(th))
    return np.array(costs)

for name, nest in [("heavy-ball momentum", False), ("Nesterov momentum ", True)]:
    c = run(0.02, 0.9, nest)
    reached = int(np.argmax(c < 1e-8)) + 1 if (c < 1e-8).any() else None
    print(f"{name}: cost after 50 steps={c[49]:.2e}, steps to cost<1e-8: {reached}")`,
    output: 'Both converge; Nesterov reaches cost < 1e-8 in ~134 steps versus ~176 for heavy-ball momentum, and its cost after 50 steps is about 3× lower, because it damps the oscillation across the narrow direction earlier.',
    pitfalls: [
      'Implementing the look-ahead with the wrong sign or scaling.',
      'Expecting large gains on very noisy small-batch problems.',
    ],
    related: ['momentum', 'adam', 'gradient-descent', 'mini-batch-gradient-descent', 'convergence'],
    next: ['adagrad', 'adam'],
    nextText: 'Next: optimizers that adapt the learning rate per parameter.',
  },

  'adagrad': {
    summary: 'Adaptive gradient: gives every parameter its own learning rate, divided by the square root of all its past squared gradients — great for sparse features.',
    simple: 'AdaGrad keeps a running total of how big each parameter\'s gradients have been. Parameters that get large or frequent gradients get smaller steps; rarely-updated parameters (like a rare word in text data) keep larger steps. The catch: the running total only grows, so all step sizes eventually shrink toward zero.',
    why: 'One global learning rate is a poor fit when parameters see very different gradient sizes — e.g. sparse features that are non-zero in 0.1% of rows. AdaGrad automatically scales each parameter\'s step, removing much of the manual learning-rate tuning and boosting rare features.',
    how: [
      String.raw`Keep a per-parameter accumulator $G$, initialised to 0.`,
      String.raw`Each step add the squared gradient: $G_t=G_{t-1}+g_t\odot g_t$ (element-wise).`,
      String.raw`Update each parameter with its own step: $\theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{G_t}+\epsilon}\odot g_t$.`,
      'Parameters with big historical gradients get small effective learning rates and vice versa.',
      'Because G only increases, the effective learning rate decays like 1/√t — good for convex problems, too aggressive for long neural-network training.',
    ],
    whenToUse: [
      'Sparse, high-dimensional problems: text (bag-of-words, TF-IDF), click logs with hashed features, recommender embeddings.',
      'Convex online learning where a built-in decay is desirable.',
      'Understanding RMSProp and Adam, which fix AdaGrad\'s shrinking step.',
    ],
    whenToAvoid: [
      'Limitation: the accumulated sum never forgets, so learning can stall in long training runs (deep nets).',
      'Limitation: not offered by sklearn estimators; you meet it in deep-learning libraries and some large-scale linear learners.',
      'Misconception: adaptive = no tuning. η still matters.',
    ],
    pros: [
      'Per-parameter learning rates; little manual tuning.',
      'Excellent for sparse features — rare features get larger updates.',
      'Strong theoretical guarantees for convex online learning.',
    ],
    cons: [
      'Learning rate decays monotonically and can become too small.',
      'Extra memory: one accumulator per parameter.',
      'Largely superseded by RMSProp/Adam for neural networks.',
    ],
    math: {
      formulas: [
        { label: 'Accumulate squared gradients', tex: String.raw`G_t=G_{t-1}+g_t\odot g_t` },
        { label: 'Per-parameter update', tex: String.raw`\theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{G_t}+\epsilon}\odot g_t` },
      ],
      symbols: [
        [String.raw`g_t`, 'gradient at step t'],
        [String.raw`\odot`, 'element-wise multiplication'],
        [String.raw`\epsilon`, 'small constant (e.g. 1e-8) to avoid division by zero'],
      ],
      notes: 'Division and square root are element-wise: every parameter has its own effective learning rate η/√Gᵢ.',
    },
    example: 'A spam filter uses 1 million hashed word features; most words appear in a handful of emails. With AdaGrad, a rare but highly spammy word gets large updates whenever it appears, instead of being drowned out by the step size tuned for common words.',
    code: String.raw`import numpy as np

# Two features: one dense (always on) and one sparse (non-zero in 2% of rows)
rng = np.random.default_rng(42)
n = 5_000
dense = rng.normal(size=n)
sparse = (rng.random(n) < 0.02) * rng.normal(1, 0.3, n)
X = np.c_[dense, sparse]
y = X @ np.array([1.0, 2.0]) + rng.normal(0, 0.1, n)

def train(adagrad, eta, epochs=2):
    w, G = np.zeros(2), np.zeros(2)
    for _ in range(epochs):
        for i in rng.permutation(n):
            g = 2 * (X[i] @ w - y[i]) * X[i]
            if adagrad:
                G += g * g
                w -= eta / (np.sqrt(G) + 1e-8) * g
            else:
                w -= eta * g
    return w, G

w_sgd, _ = train(False, eta=0.001)
w_ada, G = train(True, eta=0.5)
print("true weights     : [1.0, 2.0]")
print("plain SGD   (eta=0.001):", w_sgd.round(3))
print("AdaGrad     (eta=0.5)  :", w_ada.round(3))
print("AdaGrad effective learning rates per feature:", (0.5 / np.sqrt(G)).round(5))`,
    output: 'Plain SGD with a small, safe η learns the dense weight (≈1.0) but the sparse weight only reaches ≈0.68 of its true value 2, because that feature rarely gets an update; AdaGrad recovers both (≈1.0 and ≈1.99), and its effective learning rate ends about 2.3× larger for the sparse feature.',
    pitfalls: [
      'Long training runs where AdaGrad\'s step decays to almost zero and learning silently stops.',
      'Forgetting ε, causing division by zero for never-updated parameters.',
    ],
    related: ['rmsprop', 'adam', 'learning-rate', 'stochastic-gradient-descent', 'tf-idf', 'hash-encoding', 'matrix-factorization'],
    next: ['rmsprop'],
    nextText: 'RMSProp fixes AdaGrad\'s ever-shrinking learning rate.',
  },

  'rmsprop': {
    summary: 'AdaGrad with a forgetting factor: divides each step by a moving average of recent squared gradients, so learning rates adapt without decaying to zero.',
    simple: 'RMSProp keeps AdaGrad\'s good idea — each parameter gets a step size based on how big its gradients are — but only looks at recent history. It uses an exponentially decaying average instead of a running sum, so if gradients get small later, the step size can grow again.',
    why: 'AdaGrad\'s accumulator grows forever, so its learning rate drops to near zero during long training. RMSProp (Hinton, 2012) replaces the sum with an exponential moving average (EMA), keeping per-parameter scaling while staying responsive — important for the non-stationary loss surfaces of neural networks.',
    how: [
      String.raw`Keep a per-parameter average of squared gradients $s$, initialised to 0.`,
      String.raw`Each step: $s_t=\rho s_{t-1}+(1-\rho)\,g_t\odot g_t$, with $\rho\approx0.9$ (averages roughly the last 10 steps).`,
      String.raw`Update: $\theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{s_t}+\epsilon}\odot g_t$.`,
      'The ratio g/√s is roughly ±1 in magnitude, so each parameter moves about η per step regardless of its raw gradient scale.',
      'Typical defaults: η = 0.001, ρ = 0.9, ε = 1e-8.',
    ],
    whenToUse: [
      'Neural networks, especially recurrent networks, where it was the go-to optimizer before Adam.',
      'Problems where gradient magnitudes differ a lot between parameters and change over time.',
      'As the second half of Adam (Adam = momentum + RMSProp + bias correction).',
    ],
    whenToAvoid: [
      'Limitation: no bias correction — the average starts at 0, so the very first steps can be too large.',
      'Limitation: not used by classical sklearn models.',
      'Misconception: RMSProp includes momentum — the original does not (some libraries offer it as an option).',
    ],
    pros: [
      'Per-parameter adaptive steps that do not vanish over time.',
      'Robust to badly scaled gradients.',
      'Cheap: one extra vector of memory.',
    ],
    cons: [
      'Extra hyperparameter ρ.',
      'Early steps biased because s starts at 0.',
      'Generally superseded by Adam/AdamW.',
    ],
    math: {
      formulas: [
        { label: 'Moving average of squared gradients', tex: String.raw`s_t=\rho\,s_{t-1}+(1-\rho)\,g_t\odot g_t` },
        { label: 'Update', tex: String.raw`\theta_t=\theta_{t-1}-\frac{\eta}{\sqrt{s_t}+\epsilon}\odot g_t` },
      ],
      symbols: [
        [String.raw`\rho`, 'decay rate of the moving average (≈ 0.9)'],
        [String.raw`s_t`, 'running mean of squared gradients (the "MS" in RMS)'],
        [String.raw`\sqrt{s_t}`, 'root-mean-square of recent gradients'],
      ],
    },
    example: 'Training a small recurrent model on hourly sensor data, the team finds AdaGrad stops improving after a few thousand steps. Switching to RMSProp with the same η keeps the loss falling because the effective learning rate no longer decays to zero.',
    code: String.raw`import numpy as np

# Compare the effective learning rate of AdaGrad vs RMSProp over a long run
rng = np.random.default_rng(42)
eta, rho, eps = 0.01, 0.9, 1e-8
G = s = 0.0
print(" step   AdaGrad eta_eff   RMSProp eta_eff")
for t in range(1, 10_001):
    g = rng.normal(1.0, 0.5)          # gradients of roughly constant size
    G += g * g
    s = rho * s + (1 - rho) * g * g
    if t in (1, 10, 100, 1000, 10000):
        print(f"{t:5d} {eta / (np.sqrt(G) + eps):17.6f} {eta / (np.sqrt(s) + eps):17.6f}")

# RMSProp on a badly scaled bowl J = 0.5*(100 x^2 + 0.01 y^2)
H = np.array([100.0, 0.01])
th, s = np.array([1.0, 1.0]), np.zeros(2)
for t in range(500):
    g = H * th
    s = rho * s + (1 - rho) * g * g
    th -= eta / (np.sqrt(s) + eps) * g
print("RMSProp after 500 steps on badly scaled bowl:", th.round(4))`,
    output: 'AdaGrad\'s effective learning rate falls like 1/√t (≈0.0001 by step 10,000) while RMSProp\'s stays near 0.01; on the badly scaled bowl RMSProp moves both coordinates toward 0 at a similar pace despite a 10,000× difference in curvature.',
    pitfalls: [
      'Using a large η: since steps are ≈ η per parameter regardless of gradient size, η directly sets the step length.',
      'Confusing ρ (RMSProp decay) with momentum β.',
    ],
    related: ['adagrad', 'adam', 'momentum', 'learning-rate', 'mini-batch-gradient-descent'],
    next: ['adam'],
    nextText: 'Adam combines RMSProp with momentum and adds bias correction.',
  },

  'adam': {
    summary: 'Adaptive Moment Estimation: momentum (average gradient) + RMSProp (average squared gradient) + bias correction — the default optimizer for neural networks.',
    simple: 'Adam combines the two best tricks so far: it remembers the average direction of recent gradients (momentum) and it scales each parameter\'s step by how large its gradients usually are (RMSProp). A small "bias correction" fixes the fact that both averages start at zero. It works well with little tuning, which is why it is the default in deep learning — you will mostly meet it there, not in classical sklearn models.',
    why: 'Neural networks have millions of parameters with wildly different gradient scales and noisy mini-batch gradients. Adam handles both with sensible defaults (η = 0.001, β₁ = 0.9, β₂ = 0.999), so practitioners can get a model training without hand-tuning per-layer learning rates.',
    how: [
      String.raw`First moment (momentum): $m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$.`,
      String.raw`Second moment (RMSProp): $v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$.`,
      String.raw`Bias correction — both start at 0, so early averages are too small: $\hat m_t=m_t/(1-\beta_1^t)$, $\hat v_t=v_t/(1-\beta_2^t)$. At t = 1 this exactly recovers $g_1$ and $g_1^2$.`,
      String.raw`Update: $\theta_t=\theta_{t-1}-\eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)$.`,
      'Each parameter moves at most about η per step, in the direction of its recent average gradient.',
      'In sklearn you meet it as MLPClassifier/MLPRegressor(solver="adam") — the default solver for those neural-network models.',
    ],
    whenToUse: [
      'Default first choice for training neural networks (MLPs, CNNs, transformers) — mainly where you will use it.',
      'Problems with noisy or sparse gradients and parameters on very different scales.',
      'When you want something that works reasonably out of the box before careful tuning.',
    ],
    whenToAvoid: [
      'Limitation: not used for linear regression, logistic regression, trees or boosting in sklearn — those have specialised solvers.',
      'Limitation: well-tuned SGD + momentum sometimes generalizes slightly better (e.g. image classification).',
      'Misconception: Adam + L2 penalty = weight decay. It is not; use AdamW for proper weight decay.',
      'Misconception: no tuning needed — η still often needs adjusting, and schedules/warm-up still help.',
    ],
    pros: [
      'Works well with default hyperparameters on many problems.',
      'Per-parameter adaptive steps + momentum smoothing.',
      'Bias correction makes the first steps well-scaled.',
    ],
    cons: [
      'Two extra vectors of memory per parameter (m and v).',
      'Can converge to solutions that generalize slightly worse than SGD.',
      'L2 regularization interacts badly with the adaptive scaling (fixed by AdamW).',
    ],
    math: {
      formulas: [
        { label: 'Moment estimates', tex: String.raw`m_t=\beta_1 m_{t-1}+(1-\beta_1)\,g_t,\qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)\,g_t^2` },
        { label: 'Bias correction', tex: String.raw`\hat m_t=\frac{m_t}{1-\beta_1^{\,t}},\qquad \hat v_t=\frac{v_t}{1-\beta_2^{\,t}}` },
        { label: 'Update', tex: String.raw`\theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}` },
      ],
      symbols: [
        [String.raw`\beta_1`, 'decay for the gradient mean (0.9)'],
        [String.raw`\beta_2`, 'decay for the squared-gradient mean (0.999)'],
        [String.raw`\epsilon`, 'numerical stabilizer (1e-8)'],
        [String.raw`\eta`, 'learning rate (default 0.001)'],
      ],
      notes: 'Without bias correction, with β₂ = 0.999 the first v is only 0.001·g², so the first steps would be ~30× too large.',
    },
    example: 'A startup builds a neural network to classify support tickets. Using Adam with the default 0.001 learning rate, the model trains acceptably on the first try; the team then switches to AdamW with a cosine schedule for the final production model.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

# Logistic regression trained with hand-written Adam vs plain GD (same learning rate)
X, y = make_classification(n_samples=2000, n_features=10, random_state=42)
X = StandardScaler().fit_transform(X)
X = np.c_[X, 100 * X[:, 0]]            # add a badly scaled duplicate feature on purpose

def loss_and_grad(w):
    p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
    loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return loss, X.T @ (p - y) / len(y)

def adam(eta=0.01, b1=0.9, b2=0.999, eps=1e-8, steps=300):
    w = np.zeros(X.shape[1]); m = np.zeros_like(w); v = np.zeros_like(w)
    for t in range(1, steps + 1):
        loss, g = loss_and_grad(w)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
        if t == 1:
            print(f"step 1: |m|={np.abs(m).max():.4f} vs |m_hat|={np.abs(m_hat).max():.4f} (bias correction x10)")
        w -= eta * m_hat / (np.sqrt(v_hat) + eps)
    return loss

def gd(eta=0.01, steps=300):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        loss, g = loss_and_grad(w)
        w -= eta * g
    return loss

print(f"plain GD (eta=0.01) final log loss: {gd():.4f}")
print(f"Adam     (eta=0.01) final log loss: {adam():.4f}")`,
    output: 'Shows that at step 1 the bias-corrected m̂ is 10× the raw m, then the final log loss: plain GD with η = 0.01 is thrown around by the ×100 feature and ends with a huge log loss (≈7.6), while Adam, whose per-parameter scaling neutralises the bad feature, reaches ≈0.27 in the same 300 steps.',
    pitfalls: [
      'Adding an L2 term to the loss and calling it weight decay with Adam — use AdamW.',
      'Using Adam\'s default 1e-3 for fine-tuning large pretrained models (usually needs much smaller η).',
      'Expecting Adam to rescue unscaled inputs completely — standardize inputs anyway.',
    ],
    related: ['adamw', 'rmsprop', 'momentum', 'mini-batch-gradient-descent', 'learning-rate-scheduling', 'vanishing-gradients'],
    next: ['adamw', 'convergence'],
    nextText: 'AdamW fixes how regularization works with Adam; convergence explains when to stop.',
  },

  'adamw': {
    summary: 'Adam with decoupled weight decay: shrink the weights directly each step instead of adding an L2 term to the gradient — the modern default for neural networks.',
    simple: 'Weight decay means "shrink every weight a little each step" to keep the model simple. In plain SGD that is identical to adding an L2 penalty. In Adam it is not: the L2 gradient gets divided by Adam\'s adaptive scale, so weights with big gradients barely get regularized. AdamW applies the shrink separately, after the Adam step, so all weights are decayed evenly.',
    why: 'Loshchilov & Hutter (2019) showed that "Adam + L2" regularizes inconsistently and generalizes worse than SGD with weight decay. Decoupling restores the intended behaviour and makes the best learning rate and weight-decay strength more independent, which simplifies tuning. AdamW is now the standard optimizer for transformers and most deep learning.',
    how: [
      String.raw`Adam + L2 (coupled): add the penalty gradient to g: $g_t=\nabla J(\theta)+\lambda\theta$, then run Adam. The term $\lambda\theta$ gets divided by $\sqrt{\hat v_t}$, so its effect differs per parameter.`,
      String.raw`AdamW (decoupled): compute the Adam step from the plain loss gradient, then separately shrink: $\theta_t=\theta_{t-1}-\eta\big(\hat m_t/(\sqrt{\hat v_t}+\epsilon)+\lambda\theta_{t-1}\big)$.`,
      'Every weight is multiplied by (1 − ηλ) each step regardless of its gradient history.',
      'Typical values: λ (weight_decay) = 0.01–0.1; usually not applied to biases or normalization parameters.',
      'Usually combined with warm-up and cosine learning-rate schedules.',
    ],
    whenToUse: [
      'Default optimizer for modern neural networks (transformers, fine-tuning pretrained models).',
      'Whenever you want regularization while using Adam.',
      'Not relevant for sklearn linear models or trees — they use their own penalty parameters (alpha, C, max_depth).',
    ],
    whenToAvoid: [
      'Misconception: weight decay and L2 regularization are always the same — only true for plain SGD.',
      'Limitation: weight decay strength interacts with the learning-rate schedule (decay is scaled by η).',
      'Limitation: decaying bias and normalization parameters usually hurts; exclude them.',
    ],
    pros: [
      'Consistent regularization across parameters.',
      'Better generalization than Adam + L2 in many benchmarks.',
      'Learning rate and weight decay are easier to tune independently.',
    ],
    cons: [
      'One more hyperparameter (weight_decay).',
      'Still the memory cost of Adam.',
      'Optimum depends on training length and schedule.',
    ],
    math: {
      formulas: [
        { label: 'Adam + L2 (coupled)', tex: String.raw`g_t=\nabla J(\theta_{t-1})+\lambda\theta_{t-1},\qquad\theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}` },
        { label: 'AdamW (decoupled)', tex: String.raw`g_t=\nabla J(\theta_{t-1}),\qquad\theta_t=\theta_{t-1}-\eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\,\theta_{t-1}\right)` },
      ],
      symbols: [
        [String.raw`\lambda`, 'weight-decay coefficient'],
        [String.raw`\hat m_t,\ \hat v_t`, 'bias-corrected Adam moments (computed from g_t)'],
      ],
      notes: 'With plain SGD, θ − η(∇J + λθ) = (1 − ηλ)θ − η∇J, so L2 and weight decay coincide. Adam\'s division by √v̂ breaks that equivalence.',
    },
    example: 'A team fine-tunes a pretrained text model for complaint routing. With Adam + L2 the model overfits the small labelled set; switching to AdamW (weight_decay = 0.01) with the same learning rate improves validation F1 by 2 points.',
    code: String.raw`import numpy as np

# Two features on very different scales, both with true weight 3
rng = np.random.default_rng(42)
n = 500
X = np.c_[rng.normal(0, 10, n), rng.normal(0, 0.1, n)]
y = X @ np.array([3.0, 3.0]) + rng.normal(0, 0.1, n)

def train(decoupled, lam=0.5, eta=0.01, steps=5000, b1=0.9, b2=0.999, eps=1e-8):
    w, m, v = np.zeros(2), np.zeros(2), np.zeros(2)
    for t in range(1, steps + 1):
        g = 2 * X.T @ (X @ w - y) / n
        if not decoupled:
            g = g + lam * w                      # L2 added to the gradient
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
        w -= eta * m_hat / (np.sqrt(v_hat) + eps)
        if decoupled:
            w -= eta * lam * w                   # decoupled weight decay
    return w

print("true weights        : [3. 3.]")
print("Adam + L2 (coupled) :", train(False).round(3))
print("AdamW (decoupled)   :", train(True).round(3))`,
    output: 'Adam + L2 leaves the large-scale feature\'s weight ≈ 3.0 but crushes the small-scale one to ≈ 0.1 (how much each weight shrinks depends on its gradients); AdamW shrinks both weights by the same amount (≈ 1.9 each).',
    pitfalls: [
      'Setting weight_decay in Adam (not AdamW) in PyTorch and expecting decoupled behaviour.',
      'Using the same weight_decay value after changing the learning rate or schedule length.',
      'Applying weight decay to biases and LayerNorm/BatchNorm parameters.',
    ],
    related: ['adam', 'l2-regularization', 'overfitting', 'learning-rate-scheduling', 'ridge-regression'],
    next: ['l2-regularization', 'convergence'],
    nextText: 'See how L2 regularization works in classical models, and how to judge convergence.',
  },

  'local-minima': {
    summary: 'Points where the cost is lower than all nearby points but not the lowest overall; gradient descent can settle there on non-convex problems.',
    simple: 'If the cost landscape has several valleys, walking downhill takes you to whichever valley you started above — not necessarily the deepest one. That nearest valley bottom is a local minimum. For linear and logistic regression there is only one valley (convex), so this never happens; it matters for K-Means, mixture models and neural networks.',
    why: 'It explains why some algorithms give different results from different random starts, and why libraries run them several times (`n_init` in KMeans and GaussianMixture). It also tells you when you can stop worrying: convex models always reach the global optimum.',
    how: [
      String.raw`A point is a local minimum if the gradient is zero and the surface curves upward in every direction (Hessian positive definite): $\nabla J=0$, $H\succ0$.`,
      'Convex cost (linear/logistic regression, Ridge, Lasso, SVM): every local minimum is a global minimum.',
      'Non-convex cost (K-Means inertia, GMM likelihood, neural networks): many local minima; the result depends on initialization.',
      'Remedies: multiple random restarts and keep the best (n_init), smarter initialization (k-means++), noise from SGD, momentum.',
      'In large neural networks, most local minima turn out to have similar loss; saddle points are the bigger obstacle.',
    ],
    whenToUse: [
      'Explaining why KMeans(n_init=10), GaussianMixture(n_init=…) and t-SNE results vary with random_state.',
      'Deciding whether a model\'s solution is guaranteed optimal (convex) or not.',
      'Reading neural-network training curves that plateau.',
    ],
    whenToAvoid: [
      'Misconception: logistic regression can get stuck in a local minimum — its log-loss is convex, so no.',
      'Misconception: in deep learning, local minima are the main problem — saddle points and flat regions are usually more important.',
      'Limitation: there is no practical way to certify a global minimum for non-convex problems.',
    ],
    pros: [
      'Explains run-to-run variability of non-convex methods.',
      'Motivates restarts and good initialization.',
      'Convexity check gives strong guarantees when it holds.',
    ],
    cons: [
      'Hard to detect: a local minimum looks like convergence.',
      'Restarts multiply training cost.',
      'Intuition from 1-D/2-D pictures can mislead in high dimensions.',
    ],
    math: {
      formulas: [
        { label: 'Local minimum conditions', tex: String.raw`\nabla J(\theta^*)=0,\qquad\nabla^2 J(\theta^*)\succ0` },
        { label: 'Convexity (no bad local minima)', tex: String.raw`J(\lambda a+(1-\lambda)b)\le\lambda J(a)+(1-\lambda)J(b)\quad\forall a,b,\ \lambda\in[0,1]` },
      ],
      symbols: [
        [String.raw`\nabla^2 J`, 'Hessian matrix of second derivatives'],
        [String.raw`\succ0`, 'positive definite: all eigenvalues > 0'],
      ],
    },
    example: 'A marketing analyst runs K-Means with n_init=1 on customer data and gets different segments every morning. Each run lands in a different local minimum of the inertia. Setting n_init=10 (keep the best of 10 starts) and fixing random_state makes the segmentation stable.',
    code: String.raw`import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# 1-D non-convex function with two valleys
f = lambda x: x**4 - 3 * x**2 + x
df = lambda x: 4 * x**3 - 6 * x + 1
for x0 in [-2.0, -0.5, 0.5, 2.0]:
    x = x0
    for _ in range(500):
        x -= 0.01 * df(x)
    print(f"start {x0:+.1f} -> x={x:+.3f}, f(x)={f(x):+.3f}")

# K-Means: single random starts land in different local minima
X, _ = make_blobs(n_samples=600, centers=8, cluster_std=1.0, random_state=42)
inertias = [KMeans(8, init="random", n_init=1, random_state=s).fit(X).inertia_ for s in range(8)]
print("inertia of 8 single-start runs:", np.round(inertias, 0))
best = KMeans(8, n_init=10, random_state=42).fit(X).inertia_
print("k-means++ with n_init=10       :", round(best, 0))`,
    output: 'Starts left of the hump reach the global minimum near x = −1.30 (f ≈ −3.51); starts on the right settle in the local minimum near x = +1.13 (f ≈ −1.07). The single-start K-Means runs show several different inertia values; n_init=10 gives the lowest.',
    pitfalls: [
      'Running K-Means or GMM once and treating the result as the answer.',
      'Blaming local minima for convex models when the real cause is non-convergence or scaling.',
    ],
    related: ['saddle-points', 'convergence', 'kmeans', 'gmm', 'hessian', 'momentum', 'stochastic-gradient-descent'],
    next: ['saddle-points'],
    nextText: 'In high dimensions, saddle points are the more common trap.',
  },

  'saddle-points': {
    summary: 'Flat points where the gradient is zero but the surface curves up in some directions and down in others — they stall gradient descent in high dimensions.',
    simple: 'A saddle point looks like a horse saddle or a mountain pass: going forward/back it is a low point, going left/right it is a high point. The slope there is zero, so gradient descent can slow to a crawl even though there is still a way down. In models with millions of parameters, saddle points are far more common than true local minima.',
    why: 'A zero gradient does not mean you are at a minimum. In high dimensions, a random critical point is very unlikely to curve upward in every one of millions of directions, so most critical points are saddles. Understanding this explains long training plateaus and why noise (SGD) and momentum help.',
    how: [
      String.raw`At a saddle, $\nabla J=0$ but the Hessian has both positive and negative eigenvalues.`,
      'Near a saddle the gradient is tiny, so plain GD moves extremely slowly — a plateau in the loss curve.',
      'If you start exactly on the "ridge", deterministic GD converges to the saddle and stays.',
      'Gradient noise (SGD, mini-batches) pushes you off the ridge; momentum then carries you away; adaptive methods enlarge tiny steps.',
      'Second-order methods detect negative curvature directly but are too expensive for large models.',
    ],
    whenToUse: [
      'Explaining plateaus in neural-network training curves.',
      'Understanding why mini-batch noise and momentum are features, not bugs.',
      'Interpreting Hessian eigenvalues (all positive = minimum, mixed signs = saddle).',
    ],
    whenToAvoid: [
      'Not relevant for convex models (linear/logistic regression, SVM) — they have no saddle points.',
      'Misconception: a zero gradient means the model has converged to a minimum.',
      'Limitation: you cannot practically compute the full Hessian of a large model to check.',
    ],
    pros: [
      'Explains plateaus better than "local minima".',
      'Gives a clear reason to keep some gradient noise.',
    ],
    cons: [
      'Hard to diagnose directly in large models.',
      'Escaping can take many iterations.',
    ],
    math: {
      formulas: [
        { label: 'Classic saddle', tex: String.raw`J(x,y)=x^2-y^2,\qquad\nabla J(0,0)=0,\quad H=\begin{pmatrix}2&0\\0&-2\end{pmatrix}` },
        { label: 'Second-order test', tex: String.raw`\nabla J=0:\ \begin{cases}\text{all }\lambda_i(H)>0 & \text{local minimum}\\ \text{mixed signs} & \text{saddle point}\end{cases}` },
      ],
      symbols: [
        ['H', 'Hessian at the critical point'],
        [String.raw`\lambda_i(H)`, 'eigenvalues of the Hessian (curvatures along principal directions)'],
      ],
    },
    example: 'Training a deep model, the loss sits flat at 0.69 for 3 epochs, then suddenly drops. The model was passing near a saddle; mini-batch noise and momentum eventually pushed it off, and training resumed.',
    code: String.raw`import numpy as np

# J(x, y) = x^2 + y^4/4 - y^2/2 : saddle at (0,0), minima at (0, +-1)
J = lambda p: p[0]**2 + p[1]**4 / 4 - p[1]**2 / 2
grad = lambda p: np.array([2 * p[0], p[1]**3 - p[1]])
H0 = np.array([[2.0, 0.0], [0.0, -1.0]])
print("Hessian eigenvalues at (0,0):", np.linalg.eigvalsh(H0), "-> mixed signs = saddle")

rng = np.random.default_rng(42)
for name, noise in [("plain GD", 0.0), ("noisy GD (SGD-like)", 1e-3)]:
    p = np.array([1.0, 0.0])          # starts exactly on the ridge y = 0
    for t in range(2000):
        p = p - 0.05 * (grad(p) + noise * rng.normal(size=2))
    print(f"{name:20s} ends at {p.round(3)}, J={J(p):+.4f}, |grad|={np.linalg.norm(grad(p)):.1e}")`,
    output: 'The Hessian at the origin has eigenvalues −1 and 2 (a saddle). Plain GD from (1, 0) converges to the saddle (0, 0) with J = 0 and zero gradient; the slightly noisy version escapes to a true minimum near (0, ±1) with J ≈ −0.25.',
    pitfalls: [
      'Stopping training on a plateau assuming it has converged.',
      'Removing all noise (huge batches, no momentum) on non-convex problems.',
    ],
    related: ['local-minima', 'hessian', 'eigen', 'stochastic-gradient-descent', 'momentum', 'convergence'],
    next: ['vanishing-gradients'],
    nextText: 'Next, gradients that become too small (or too large) as they flow through many layers.',
  },

  'vanishing-gradients': {
    summary: 'In deep networks, gradients shrink exponentially as they are multiplied backward through many layers, so early layers stop learning.',
    simple: 'A neural network is a stack of layers, and training sends the error signal backward through them using the chain rule — that is, by multiplying many small derivatives together. If each factor is less than 1 (the sigmoid\'s slope is at most 0.25), the product gets tiny very quickly: 0.25 multiplied by itself 10 times is about one in a million. The first layers then receive almost no signal and barely change. You have not studied neural networks yet; this is the key idea to carry into that topic.',
    why: 'It was the main reason deep networks were hard to train before ~2010. Knowing the cause (repeated multiplication via the chain rule) explains the modern fixes: ReLU activations, careful weight initialization (Xavier/He), normalization layers, residual connections, and LSTM gates for sequences.',
    how: [
      String.raw`Backpropagation applies the chain rule: the gradient at layer 1 is a product of one factor per layer, $\frac{\partial L}{\partial h_1}=\frac{\partial L}{\partial h_L}\prod_{l=2}^{L}\frac{\partial h_l}{\partial h_{l-1}}$.`,
      String.raw`Each factor contains $W_l$ and the activation's derivative $\sigma'(z)$; for the sigmoid $\sigma'(z)\le 0.25$.`,
      'If the typical factor size is below 1, the gradient shrinks exponentially with depth.',
      'Symptoms: loss plateaus early, weights of the first layers barely change, gradient norms per layer fall by orders of magnitude.',
      'Fixes: ReLU-family activations (slope 1 for positive inputs), He/Xavier initialization, batch/layer normalization, residual (skip) connections, LSTM/GRU for sequences.',
    ],
    whenToUse: [
      'Training deep neural networks (many layers) or recurrent networks on long sequences.',
      'Choosing activations and initialization (sklearn MLP uses ReLU by default for this reason).',
      'Not an issue for linear models, trees or gradient boosting — boosting adds shallow trees, not deep chained layers.',
    ],
    whenToAvoid: [
      'Misconception: a small gradient always means vanishing gradients — near a minimum gradients are small too; look at the per-layer pattern.',
      'Limitation: this topic is mainly relevant once you study deep learning; classical ML practitioners rarely meet it.',
      'Misconception: ReLU fully solves it — "dead" ReLUs (always zero output) are a related failure.',
    ],
    pros: [
      'Explains why deep networks use ReLU, good initialization, normalization and skip connections.',
      'Gives a concrete diagnostic: inspect gradient norms per layer.',
    ],
    cons: [
      'Hard to see without per-layer monitoring.',
      'Fixes add architectural complexity.',
    ],
    math: {
      formulas: [
        { label: 'Chain rule through L layers', tex: String.raw`\frac{\partial L}{\partial h_1}=\frac{\partial L}{\partial h_L}\prod_{l=2}^{L}W_l^\top\operatorname{diag}\big(\sigma'(z_l)\big)` },
        { label: 'Sigmoid slope bound', tex: String.raw`\sigma'(z)=\sigma(z)\big(1-\sigma(z)\big)\le\tfrac14\ \Rightarrow\ \Big(\tfrac14\Big)^{10}\approx 9.5\times10^{-7}` },
      ],
      symbols: [
        [String.raw`h_l`, 'activations of layer l'],
        [String.raw`W_l`, 'weight matrix of layer l'],
        [String.raw`\sigma'`, 'derivative of the activation function'],
      ],
    },
    example: 'A junior engineer stacks 15 sigmoid layers for a churn model. The loss stops decreasing after a few epochs, and logging gradient norms shows the first layer\'s gradients are 1e-9 while the last layer\'s are 1e-2. Switching to ReLU with He initialization makes all layers learn.',
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
width, depth = 64, 20

def grad_norms(activation):
    # forward pass through all layers, then backpropagate a unit gradient
    h = rng.normal(size=width)
    Ws, zs = [], []
    for _ in range(depth):
        scale = np.sqrt(2 / width) if activation == "relu" else np.sqrt(1 / width)
        W = rng.normal(0, scale, (width, width))
        z = W @ h
        h = np.maximum(z, 0) if activation == "relu" else 1 / (1 + np.exp(-z))
        Ws.append(W); zs.append(z)
    g = np.ones(width)                     # dLoss/dh at the top layer
    norms = []
    for W, z in zip(reversed(Ws), reversed(zs)):
        if activation == "relu":
            dact = (z > 0).astype(float)
        else:
            s = 1 / (1 + np.exp(-z)); dact = s * (1 - s)
        g = W.T @ (g * dact)
        norms.append(np.linalg.norm(g))
    return norms[::-1]                     # index 0 = first layer

for act in ["sigmoid", "relu"]:
    n = grad_norms(act)
    print(f"{act:8s} grad norm  layer20={n[-1]:.2e}  layer10={n[9]:.2e}  layer1={n[0]:.2e}")`,
    output: 'With sigmoid activations the gradient norm collapses by many orders of magnitude from layer 20 down to layer 1; with ReLU and He initialization it stays within the same order of magnitude across all 20 layers.',
    pitfalls: [
      'Using sigmoid/tanh hidden layers in deep networks without normalization or skip connections.',
      'Initialising all weights with a fixed small standard deviation regardless of layer width.',
      'Only monitoring the total loss, not per-layer gradient norms.',
    ],
    related: ['exploding-gradients', 'chain-rule', 'derivatives', 'model-initialization', 'adam', 'saddle-points'],
    next: ['exploding-gradients', 'model-initialization'],
    nextText: 'The mirror-image problem is exploding gradients; good initialization addresses both.',
  },

  'exploding-gradients': {
    summary: 'The opposite of vanishing: gradients grow exponentially through many layers, causing huge updates, oscillating loss and NaN values.',
    simple: 'If each backward multiplication through a layer makes the gradient a bit bigger than before — say ×1.5 — then after 20 layers it is thousands of times larger. One update then throws the weights far away, the loss jumps around or becomes NaN. Like vanishing gradients, you will mostly meet this in deep and recurrent neural networks.',
    why: 'Recognising it saves a lot of debugging: a loss that suddenly becomes NaN or inf is often exploding gradients, not a data bug. The standard defences — gradient clipping, careful initialization, normalization, smaller learning rates — are simple once you know the cause.',
    how: [
      'Cause: the per-layer factors in the chain-rule product are larger than 1 on average (large weights, or the same matrix applied many times in a recurrent network).',
      String.raw`For a recurrent network applying the same $W$ for T time steps, the gradient scales like $\lVert W\rVert^T$ — grows exponentially if the largest singular value exceeds 1.`,
      'Symptoms: loss spikes or becomes NaN/inf, weights become very large, gradient norm jumps by orders of magnitude.',
      String.raw`Gradient clipping by norm: if $\lVert g\rVert>c$, rescale $g\leftarrow c\,g/\lVert g\rVert$ — keeps the direction, caps the length.`,
      'Other fixes: He/Xavier initialization, normalization layers, lower learning rate, LSTM/GRU cells, residual connections.',
    ],
    whenToUse: [
      'Deep networks and especially recurrent networks (RNN, LSTM) on long sequences.',
      'Any gradient-trained model whose loss suddenly turns NaN.',
      'Classical-ML analogue: GD with too large a learning rate also "explodes" — same symptom, different cause (see learning rate).',
    ],
    whenToAvoid: [
      'Misconception: every NaN loss is exploding gradients — also check for log(0), division by zero, or NaN inputs.',
      'Limitation: clipping hides the symptom; very frequent clipping signals that initialization or the learning rate is wrong.',
      'Not relevant for tree models or closed-form linear models.',
    ],
    pros: [
      'Easy to detect by logging the gradient norm.',
      'Gradient clipping is a cheap, reliable safety net.',
    ],
    cons: [
      'Clipping threshold is another hyperparameter.',
      'Root causes (architecture, initialization) may need deeper changes.',
    ],
    math: {
      formulas: [
        { label: 'Growth through depth', tex: String.raw`\Big\lVert\frac{\partial L}{\partial h_1}\Big\rVert\approx\Big\lVert\frac{\partial L}{\partial h_L}\Big\rVert\prod_{l=2}^{L}\gamma_l,\qquad\gamma_l>1\ \Rightarrow\ \text{exponential growth}` },
        { label: 'Gradient clipping by norm', tex: String.raw`g\leftarrow\begin{cases}g & \lVert g\rVert\le c\\ c\,\dfrac{g}{\lVert g\rVert} & \lVert g\rVert>c\end{cases}` },
      ],
      symbols: [
        [String.raw`\gamma_l`, 'typical amplification factor of layer l'],
        ['c', 'clipping threshold (e.g. 1.0 or 5.0)'],
      ],
    },
    example: 'A demand-forecasting team trains an LSTM on 2 years of daily sales. Around epoch 3 the loss jumps to NaN. Logging gradient norms shows spikes of 1e6. Adding gradient clipping at norm 1.0 stabilises training immediately.',
    code: String.raw`import numpy as np

rng = np.random.default_rng(42)
width = 32

def backprop_norms(weight_scale, depth=20):
    g = np.ones(width)
    norms = []
    for _ in range(depth):
        W = rng.normal(0, weight_scale / np.sqrt(width), (width, width))
        g = W.T @ g                           # deep linear network
        norms.append(np.linalg.norm(g))
    return norms

for scale in [0.5, 1.0, 1.5]:
    n = backprop_norms(scale)
    print(f"weight scale {scale}: grad norm after 5 layers={n[4]:.2e}, after 20 layers={n[-1]:.2e}")

def clip_by_norm(g, c=1.0):
    norm = np.linalg.norm(g)
    return g * (c / norm) if norm > c else g

g = np.array([300.0, -400.0])                # an exploded gradient, norm 500
clipped = clip_by_norm(g, c=5.0)
print("before clipping:", g, "norm", np.linalg.norm(g))
print("after  clipping:", clipped, "norm", np.linalg.norm(clipped), "(same direction)")`,
    output: 'With weight scale 0.5 the gradient norm shrinks (vanishes) with depth, around 1.0 it stays roughly stable, and with 1.5 it grows by orders of magnitude after 20 layers. Clipping turns the norm-500 gradient [300, −400] into [3, −4] with norm 5 and the same direction.',
    pitfalls: [
      'Clipping each element separately (changes the direction) when you meant clipping by global norm.',
      'Raising the clip threshold until NaNs disappear instead of fixing the learning rate or initialization.',
      'Not checking inputs for NaN/inf before blaming the optimizer.',
    ],
    related: ['vanishing-gradients', 'learning-rate', 'chain-rule', 'model-initialization', 'norms', 'svd-math'],
    next: ['model-initialization', 'l2-regularization'],
    nextText: 'Good initialization prevents both vanishing and exploding gradients; then move on to regularization.',
  },
};
