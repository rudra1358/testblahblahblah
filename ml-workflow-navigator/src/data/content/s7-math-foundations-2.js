// Stage 7 — Mathematics foundations, part 2: calculus + descriptive statistics
export default {
  's7-calculus': {
    summary: 'Derivatives, gradients and the chain rule — the tools that tell a model which way to adjust its weights to reduce error.',
    simple: 'Training a model means turning knobs (weights) to make the error smaller. Calculus answers "if I nudge this knob a little, does the error go up or down, and by how much?" That answer is the derivative; for many knobs at once it is the gradient. Gradient descent simply keeps stepping against the gradient until the error stops falling.',
    next: ['functions'],
  },

  functions: {
    summary: 'A function is a rule that maps each input to exactly one output — every ML model and every loss is a function.',
    simple: 'A function takes an input and gives back one output: f(x) = 2x + 1 turns 3 into 7. A trained model is a function from features to a prediction; a loss function maps (prediction, truth) to a single "how wrong" number. Knowing the shape of common functions — linear, quadratic, exponential, log, sigmoid — tells you how models behave.',
    why: 'Machine learning is literally "learning a function from data". Recognising function shapes helps you pick models (a straight line cannot fit a U-shape), understand transformations (log compresses large values), and see why some losses are easy to optimise (a bowl-shaped quadratic) and others are not.',
    how: [
      'Identify input(s) and output: a model f maps feature vector x to prediction ŷ.',
      'Linear: f(x) = wx + b — a straight line; slope w, intercept b.',
      'Quadratic: f(x) = x² — a U-shaped bowl with one minimum (squared-error loss looks like this).',
      'Exponential and log: eˣ grows explosively; log x compresses big values (log transforms, log-loss).',
      String.raw`Sigmoid: $\sigma(z) = 1/(1+e^{-z})$ squashes any number into (0, 1) — logistic regression uses it to output probabilities.`,
      'Composition: f(g(x)) chains functions together — every model pipeline (scale → linear → sigmoid) is a composition.',
    ],
    whenToUse: [
      'Where you meet it in ML: the model itself (ŷ = f(x)), the loss function, and the activation/link function',
      'Logistic regression = linear function followed by the sigmoid',
      'Feature transformations (log, square root, Box-Cox) are functions applied to columns',
      'Polynomial regression fits polynomial functions of the inputs',
    ],
    whenToAvoid: [
      'Common misreading: a function must give one output per input — a one-to-many relationship (e.g. the same features with different labels) is noise, not a function to learn perfectly',
      'Limitation: simple function families (lines) cannot represent complex shapes; overly flexible ones overfit',
    ],
    pros: ['Unifies models, losses and transforms in one idea', 'Plotting a function builds intuition quickly', 'Shapes predict optimisation difficulty'],
    cons: ['Real relationships are rarely a clean textbook function', 'High-dimensional functions cannot be plotted directly'],
    math: {
      formulas: [
        { label: 'Linear model', tex: String.raw`f(\mathbf x) = \mathbf w^\top\mathbf x + b` },
        { label: 'Sigmoid (logistic) function', tex: String.raw`\sigma(z) = \frac{1}{1+e^{-z}}` },
        { label: 'Composition', tex: String.raw`(f\circ g)(x) = f(g(x))` },
      ],
      symbols: [
        [String.raw`f`, 'a function (the model or a transformation)'],
        [String.raw`\mathbf x`, 'input feature vector'],
        [String.raw`\mathbf w, b`, 'weights and bias (intercept)'],
        ['z', 'any real number (e.g. the linear score w·x + b)'],
        [String.raw`\sigma(z)`, 'sigmoid output, always between 0 and 1'],
        ['e', "Euler's number ≈ 2.718"],
        [String.raw`\circ`, 'composition: apply g first, then f'],
      ],
      notes: 'Worked example: σ(0) = 0.5, σ(2) ≈ 0.881, σ(−2) ≈ 0.119.',
    },
    example: 'A credit-card issuer scores applicants with z = 0.8·(income in lakhs) − 1.5·(missed payments) − 2. An applicant with income 5 lakh and 1 missed payment gets z = 0.5, and σ(0.5) ≈ 0.62 — a 62% approval probability. The whole model is the composition σ(linear(x)).',
    code: String.raw`import numpy as np

def linear(x, w=2.0, b=1.0):
    return w * x + b

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

print("linear(3) =", linear(3))
for z in [-2, 0, 2]:
    print(f"sigmoid({z:+d}) = {sigmoid(z):.3f}")

# Composition: a tiny logistic model
income_lakh, missed = 5.0, 1
z = 0.8 * income_lakh - 1.5 * missed - 2
print(f"score z = {z:.2f}, probability = {sigmoid(z):.3f}")

# Log compresses large values (why log-transforms help skewed money columns)
amounts = np.array([100, 1_000, 10_000, 1_00_000])
print("log10 of amounts:", np.log10(amounts))`,
    output: 'Prints linear(3) = 7, sigmoid values 0.119 / 0.500 / 0.881, the credit score z = 0.50 with probability 0.622, and log10 of ₹100 … ₹1,00,000 as 2, 3, 4, 5.',
    pitfalls: [
      'Assuming every relationship is linear without plotting it.',
      'Forgetting that composing linear functions only ever gives another linear function — non-linearity must come from somewhere (features, trees, activations).',
    ],
    related: ['simple-linear-regression', 'logistic-regression', 'polynomial-regression', 'loss-functions', 'log-transform', 'derivatives'],
    next: ['limits', 'derivatives'],
    nextText: 'Derivatives measure how a function’s output changes as you nudge its input — built on the idea of a limit.',
  },

  limits: {
    summary: 'A limit describes the value a function approaches as its input gets closer and closer to some point — the foundation of derivatives.',
    simple: 'Sometimes you cannot plug a value in directly, but you can see where things are heading. (x² − 1)/(x − 1) is undefined at x = 1, yet for x = 0.9, 0.99, 0.999 it gives 1.9, 1.99, 1.999 — it approaches 2. That target value is the limit. Derivatives are defined as a limit of "rise over run" as the run shrinks to zero.',
    why: 'Limits make precise the idea of "instantaneous change", which is what derivatives and gradients are. They also describe long-run behaviour in ML: what a loss approaches as training continues (convergence), what the sigmoid does for huge inputs (approaches 0 or 1), and why log(0) in log-loss blows up to infinity.',
    how: [
      'Evaluate the function at inputs ever closer to the target point, from both sides.',
      'If both sides approach the same number L, the limit is L.',
      'Derivative = limit of [f(x + h) − f(x)] / h as h → 0.',
      'Limits at infinity describe long-run behaviour: σ(z) → 1 as z → ∞, → 0 as z → −∞.',
      'Numerically, computers cannot take h to exactly 0, so we use small h (e.g. 1e-5) — the finite-difference approximation.',
    ],
    whenToUse: [
      'Where you meet it in ML: the definition of every derivative and gradient used in training',
      'Convergence of gradient descent (loss approaching a limiting value)',
      'Understanding saturation of the sigmoid and why log-loss explodes when a confident prediction is wrong',
      'Numerical gradient checking with finite differences',
    ],
    whenToAvoid: [
      'Limitation: in floating-point arithmetic, too-small h causes rounding errors — the best h is "small but not tiny" (≈ 1e-5 to 1e-7)',
      'Common misreading: "the loss converges" does not mean it converges to the global minimum or that the model is good',
    ],
    pros: ['Gives precise meaning to change and convergence', 'Explains numerical edge cases (log 0, overflow)'],
    cons: ['Abstract; rarely computed directly in practice', 'Floating-point limits behave differently from exact maths'],
    math: {
      formulas: [
        { label: 'Limit', tex: String.raw`\lim_{x\to a} f(x) = L` },
        { label: 'Worked limit', tex: String.raw`\lim_{x\to 1}\frac{x^2-1}{x-1} = \lim_{x\to 1}(x+1) = 2` },
        { label: 'Derivative as a limit', tex: String.raw`f'(x) = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}` },
      ],
      symbols: [
        [String.raw`\lim_{x\to a}`, 'the value approached as x gets arbitrarily close to a'],
        ['L', 'the limiting value'],
        ['h', 'a small step size shrinking to zero'],
        [String.raw`f'(x)`, 'derivative of f at x'],
      ],
      notes: 'Log-loss contains −log(p); as p → 0 this → ∞, which is why libraries clip probabilities to [1e-15, 1 − 1e-15].',
    },
    example: 'A data scientist training a churn model sees the validation log-loss go 0.52, 0.47, 0.455, 0.451, 0.450, 0.450… It is approaching a limit of about 0.45 — training has converged, and more epochs will not help; better features might.',
    code: String.raw`import numpy as np

f = lambda x: (x**2 - 1) / (x - 1)
for x in [0.9, 0.99, 0.999, 1.001, 1.01]:
    print(f"f({x}) = {f(x):.4f}")

# Finite-difference derivative of x^2 at x = 3 (true value 6)
g = lambda x: x**2
for h in [1e-1, 1e-3, 1e-5, 1e-13]:
    print(f"h={h:.0e}: slope ~ {(g(3 + h) - g(3)) / h:.8f}")

# Sigmoid saturates; -log(p) blows up as p -> 0
sig = lambda z: 1 / (1 + np.exp(-z))
print("sigmoid(10), sigmoid(-10):", round(sig(10), 6), round(sig(-10), 6))
for p in [0.1, 0.01, 1e-6]:
    print(f"-log({p}) = {-np.log(p):.2f}")`,
    output: 'Shows f(x) approaching 2 from both sides, the finite-difference slope approaching 6 as h shrinks (but getting worse again at h = 1e-13 due to rounding), sigmoid saturating near 1 and 0, and −log(p) growing without bound.',
    pitfalls: [
      'Choosing an extremely small h for numerical derivatives — rounding error dominates.',
      'Feeding exact 0 or 1 probabilities to log-loss.',
    ],
    related: ['derivatives', 'functions', 'convergence', 'log-loss', 'gradient-descent'],
    next: ['derivatives'],
    nextText: 'With limits understood, derivatives are just "the limit of the slope".',
  },

  derivatives: {
    summary: 'The derivative is the instantaneous rate of change (slope) of a function — it tells a model which direction reduces its error.',
    simple: 'If the loss is L(w) = (w − 3)², then at w = 5 the derivative is 2(5 − 3) = 4: increasing w a little makes the loss go up about 4× as fast, so we should decrease w. At w = 3 the derivative is 0 — the bottom of the bowl. Gradient descent is just "move against the derivative, repeat".',
    why: 'You cannot try every possible weight value. The derivative gives a local "compass": its sign says which direction to move and its size says how steep the slope is. Setting the derivative to zero also gives closed-form solutions — that is how the formula for the mean and for linear-regression weights are derived.',
    how: [
      'Definition: slope of the tangent line, f′(x) = lim [f(x + h) − f(x)] / h.',
      'Power rule: d/dx xⁿ = n·xⁿ⁻¹ (e.g. d/dx x² = 2x).',
      'Constants and sums: d/dx [a·f + g] = a·f′ + g′.',
      'Useful results: d/dx eˣ = eˣ; d/dx ln x = 1/x; d/dz σ(z) = σ(z)(1 − σ(z)).',
      'f′ = 0 marks a flat point (minimum, maximum or saddle); the second derivative f″ > 0 means a minimum (bowl).',
      'Check analytic derivatives numerically with finite differences.',
    ],
    whenToUse: [
      'Where you meet it in ML: every gradient-descent step uses derivatives of the loss',
      'Deriving closed-form solutions (e.g. the mean minimises squared error because its derivative is zero there)',
      'Understanding the learning rate: step = learning rate × derivative',
      'Sigmoid’s derivative explains why logistic regression’s gradient is so simple (prediction − label)',
    ],
    whenToAvoid: [
      'Limitation: derivatives are local — they say nothing about whether a better minimum exists elsewhere',
      'Not defined at kinks: |x| (MAE, L1 penalty) has no derivative at 0, so optimisers use subgradients or special solvers',
      'Decision trees are not trained with derivatives (splits are discrete) — gradient boosting uses derivatives of the loss, not of the trees',
    ],
    pros: ['Cheap local information that scales to millions of weights', 'Gives closed-form solutions for simple models', 'Easy to verify numerically'],
    cons: ['Only local information', 'Needs smooth (differentiable) functions', 'Steep or flat regions make optimisation hard'],
    math: {
      formulas: [
        { label: 'Definition', tex: String.raw`f'(x) = \frac{df}{dx} = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}` },
        { label: 'Common rules', tex: String.raw`\frac{d}{dx}x^n = n x^{n-1},\quad \frac{d}{dx}e^x = e^x,\quad \frac{d}{dx}\ln x = \frac{1}{x}` },
        { label: 'Squared-error example', tex: String.raw`L(w) = (w-3)^2 \;\Rightarrow\; L'(w) = 2(w-3)` },
      ],
      symbols: [
        [String.raw`f'(x),\ \frac{df}{dx}`, 'derivative of f with respect to x (two notations)'],
        ['h', 'tiny step'],
        ['n', 'exponent in the power rule'],
        ['L(w)', 'loss as a function of a single weight w'],
        [String.raw`\ln`, 'natural logarithm'],
      ],
      notes: 'At w = 5: L′ = 4 (move left). At w = 3: L′ = 0 (minimum). A gradient-descent step with learning rate 0.1 from w = 5 gives w = 5 − 0.1·4 = 4.6.',
    },
    example: 'A ride-hailing firm sets surge multiplier m; estimated daily profit (in ₹ lakh) is P(m) = −4m² + 12m. P′(m) = −8m + 12 = 0 at m = 1.5, and P″ = −8 < 0 confirms a maximum: the best multiplier is 1.5×, earning ₹9 lakh. The same "set the derivative to zero" logic finds model weights.',
    code: String.raw`import numpy as np

L = lambda w: (w - 3) ** 2
dL = lambda w: 2 * (w - 3)                  # analytic derivative

def numeric_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)  # central difference

for w in [5.0, 3.0, 0.0]:
    print(f"w={w}: analytic={dL(w):.5f} numeric={numeric_derivative(L, w):.5f}")

# Sigmoid derivative identity: s'(z) = s(z)(1 - s(z))
s = lambda z: 1 / (1 + np.exp(-z))
z = 0.7
print(f"sigmoid' analytic={s(z) * (1 - s(z)):.6f} numeric={numeric_derivative(s, z):.6f}")

# Five gradient-descent steps on L(w)
w, lr = 5.0, 0.1
for step in range(5):
    w -= lr * dL(w)
    print(f"step {step + 1}: w = {w:.4f}, loss = {L(w):.4f}")`,
    output: 'Shows analytic and numerical derivatives agreeing (4, 0, −6), confirms σ′(z) = σ(z)(1 − σ(z)) at z = 0.7 (≈ 0.2217), and prints five gradient-descent steps moving w from 5 towards 3 (4.6, 4.28, 4.024, …) with the loss shrinking.',
    pitfalls: [
      'Forgetting the minus sign: gradient descent moves against the derivative.',
      'Reading f′ = 0 as "minimum" without checking it is not a maximum or saddle.',
    ],
    related: ['gradient-descent', 'learning-rate', 'partial-derivatives', 'chain-rule', 'loss-functions', 'simple-linear-regression'],
    next: ['partial-derivatives'],
    nextText: 'Real models have many weights, so we need derivatives with respect to each one: partial derivatives.',
  },

  'partial-derivatives': {
    summary: 'The derivative of a multi-input function with respect to one input while holding the others fixed.',
    simple: 'A loss depends on many weights at once. A partial derivative asks: "if I nudge only this one weight and freeze the rest, how does the loss change?" For f(w₁, w₂) = w₁² + 3w₁w₂, the partial with respect to w₁ is 2w₁ + 3w₂ (treat w₂ as a constant), and with respect to w₂ it is 3w₁. At (1, 2) these are 8 and 3.',
    why: 'Every model with more than one parameter — which is every useful model — needs one partial derivative per parameter. Collected together they form the gradient. They also give interpretations: in a linear model, the partial derivative of the prediction with respect to a feature is that feature’s coefficient ("holding everything else constant").',
    how: [
      'Pick the variable you differentiate with respect to; treat all others as constants.',
      'Apply ordinary derivative rules.',
      'Repeat for every variable — p weights give p partial derivatives.',
      'Stack them into a vector: that is the gradient.',
      'Verify numerically by nudging one variable at a time.',
    ],
    whenToUse: [
      String.raw`Where you meet it in ML: $\partial L/\partial w_j$ for each weight in linear/logistic regression and neural networks`,
      'Interpreting linear-regression coefficients as "effect of one feature with others held fixed"',
      'Partial dependence plots estimate an averaged version of this for black-box models',
      'Deriving the normal equations by setting all partials of squared error to zero',
    ],
    whenToAvoid: [
      'Common misreading: "holding others fixed" may be unrealistic when features are correlated (you cannot raise house area without changing room count)',
      'Limitation: partials describe tiny local changes; large changes need the full function',
    ],
    pros: ['Breaks a many-variable problem into one-variable pieces', 'Directly gives coefficient interpretations', 'Easy to check numerically'],
    cons: ['With correlated features, "ceteris paribus" readings can mislead', 'Many parameters → many partials to compute (solved by backprop/autodiff)'],
    math: {
      formulas: [
        { label: 'Definition', tex: String.raw`\frac{\partial f}{\partial w_j} = \lim_{h\to 0}\frac{f(w_1,\dots,w_j+h,\dots,w_p)-f(w_1,\dots,w_p)}{h}` },
        { label: 'Worked example', tex: String.raw`f = w_1^2 + 3w_1w_2:\quad \frac{\partial f}{\partial w_1} = 2w_1+3w_2,\;\; \frac{\partial f}{\partial w_2} = 3w_1` },
        { label: 'MSE w.r.t. one weight', tex: String.raw`\frac{\partial}{\partial w_j}\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2 = \frac{2}{n}\sum_{i=1}^{n}(\hat y_i-y_i)\,x_{ij}` },
      ],
      symbols: [
        [String.raw`\partial`, '"partial" — derivative w.r.t. one variable, others held fixed'],
        ['w_j', 'the j-th weight'],
        ['p', 'number of weights'],
        ['h', 'tiny step applied only to w_j'],
        [String.raw`\hat y_i, y_i`, 'prediction and true value for sample i'],
        [String.raw`x_{ij}`, 'value of feature j for sample i'],
        ['n', 'number of samples'],
      ],
      notes: 'In ŷ = 4500·area + 2,00,000·bedrooms, ∂ŷ/∂area = 4500: one more sq ft adds ₹4,500 if bedrooms stay the same.',
    },
    example: 'A pricing team models monthly revenue R(price, ad_spend). ∂R/∂ad_spend = 2.3 means one extra rupee of advertising, at the current price, brings ₹2.30 of revenue — useful for budgeting, as long as the two inputs can really be changed independently.',
    code: String.raw`import numpy as np

f = lambda w1, w2: w1**2 + 3 * w1 * w2
w1, w2, h = 1.0, 2.0, 1e-6
d1 = (f(w1 + h, w2) - f(w1 - h, w2)) / (2 * h)
d2 = (f(w1, w2 + h) - f(w1, w2 - h)) / (2 * h)
print(f"df/dw1: analytic={2 * w1 + 3 * w2}, numeric={d1:.5f}")
print(f"df/dw2: analytic={3 * w1}, numeric={d2:.5f}")

# Partial derivatives of MSE for a linear model
rng = np.random.default_rng(42)
X = rng.normal(size=(50, 2)); y = X @ np.array([1.5, -2.0]) + 0.5
w = np.array([0.0, 0.0]); b = 0.5
mse = lambda w: np.mean((X @ w + b - y) ** 2)
analytic = 2 / len(X) * X.T @ (X @ w + b - y)
numeric = [(mse(w + h * e) - mse(w - h * e)) / (2 * h) for e in np.eye(2)]
print("MSE partials analytic:", np.round(analytic, 5))
print("MSE partials numeric :", np.round(numeric, 5))`,
    output: 'Prints ∂f/∂w₁ = 8 and ∂f/∂w₂ = 3 both analytically and numerically, then shows the analytic MSE partial derivatives 2/n · Xᵀ(ŷ − y) matching a numerical estimate for each weight.',
    pitfalls: [
      'Forgetting to hold the other variables fixed when differentiating by hand.',
      'Interpreting coefficients causally or "holding others fixed" when features are strongly correlated.',
    ],
    related: ['gradients', 'derivatives', 'multiple-linear-regression', 'coefficients-interpretation', 'partial-dependence', 'gradient-descent'],
    next: ['chain-rule', 'gradients'],
    nextText: 'Models are compositions of functions, so you need the chain rule to get partial derivatives through them.',
  },

  'chain-rule': {
    summary: 'The derivative of a composition is the product of the derivatives along the chain — how gradients flow through a model.',
    simple: 'If price affects demand and demand affects profit, the effect of price on profit is (effect of price on demand) × (effect of demand on profit). Example: y = (3x + 1)². Let u = 3x + 1; dy/du = 2u and du/dx = 3, so dy/dx = 2u · 3 = 6(3x + 1). At x = 1 that is 24.',
    why: 'Models are layered compositions: features → linear score → sigmoid → loss. To train them we need the derivative of the loss with respect to each weight deep inside the chain. The chain rule gives it by multiplying local derivatives — and "backpropagation" in neural networks is nothing more than the chain rule applied efficiently from the loss backwards.',
    how: [
      'Break the computation into simple steps: z = w·x + b, p = σ(z), L = loss(p, y).',
      'Compute each local derivative: ∂L/∂p, ∂p/∂z, ∂z/∂w.',
      'Multiply along the path: ∂L/∂w = ∂L/∂p · ∂p/∂z · ∂z/∂w.',
      'For logistic regression with log-loss this simplifies beautifully to (p − y)·x.',
      'If a variable feeds several paths, add the contributions from each path.',
      'Long chains multiply many factors — if they are all < 1 gradients vanish, if > 1 they explode.',
    ],
    whenToUse: [
      'Where you meet it in ML: the gradient of logistic regression, softmax regression and every neural network (backpropagation)',
      'Gradient boosting computes derivatives of the loss through the link function (e.g. log-odds → probability)',
      'Automatic differentiation libraries (PyTorch, JAX) are chain-rule machines',
      'Understanding vanishing and exploding gradients in deep networks',
    ],
    whenToAvoid: [
      'Limitation: by hand it becomes error-prone for long chains — rely on autodiff and verify with numeric gradients',
      'Common misreading: forgetting to sum over multiple paths when one variable is used in several places',
    ],
    pros: ['Turns a hard derivative into a product of easy ones', 'Makes training deep/composite models feasible', 'Explains gradient pathologies'],
    cons: ['Long products can vanish or explode numerically', 'Manual derivations are error-prone'],
    math: {
      formulas: [
        { label: 'Chain rule', tex: String.raw`\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}` },
        { label: 'Logistic regression gradient', tex: String.raw`\frac{\partial L}{\partial \mathbf w} = \frac{\partial L}{\partial p}\cdot\frac{\partial p}{\partial z}\cdot\frac{\partial z}{\partial \mathbf w} = \Big(\frac{p-y}{p(1-p)}\Big)\cdot p(1-p)\cdot\mathbf x = (p-y)\,\mathbf x` },
      ],
      symbols: [
        [String.raw`y = g(u),\ u = h(x)`, 'in the first formula: y depends on u, which depends on x'],
        [String.raw`z = \mathbf w^\top\mathbf x + b`, 'linear score'],
        [String.raw`p = \sigma(z)`, 'predicted probability'],
        [String.raw`y \in \{0, 1\}`, 'in the second formula: the true label'],
        [String.raw`L = -[y\ln p + (1-y)\ln(1-p)]`, 'log-loss for one sample'],
        [String.raw`\mathbf x`, 'feature vector'],
      ],
      notes: 'Worked example: y = (3x + 1)² at x = 1 → u = 4, dy/du = 8, du/dx = 3, dy/dx = 24.',
    },
    example: 'An insurer’s claim-probability model is p = σ(w·x + b). For a customer with x = [age 0.5 (scaled), prior claims 2] and true label y = 1, the model predicts p = 0.7. The chain rule gives ∂L/∂w = (0.7 − 1)·x = [−0.15, −0.6], so gradient descent increases both weights — mostly the prior-claims weight.',
    code: String.raw`import numpy as np

# y = (3x + 1)^2
x = 1.0
u = 3 * x + 1
chain = 2 * u * 3
numeric = (((3 * (x + 1e-6) + 1) ** 2) - ((3 * (x - 1e-6) + 1) ** 2)) / 2e-6
print(f"chain rule: {chain}, numeric: {numeric:.4f}")

# Logistic regression: chain rule gives (p - y) * x
sig = lambda z: 1 / (1 + np.exp(-z))
def loss(w, b, x, y):
    p = sig(w @ x + b)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

w, b = np.array([0.4, -0.3]), 0.1
xi, yi = np.array([0.5, 2.0]), 1
p = sig(w @ xi + b)
grad_chain = (p - yi) * xi
h = 1e-6
grad_num = np.array([(loss(w + h * e, b, xi, yi) - loss(w - h * e, b, xi, yi)) / (2 * h) for e in np.eye(2)])
print(f"p = {p:.4f}")
print("gradient via chain rule:", np.round(grad_chain, 6))
print("gradient numerically   :", np.round(grad_num, 6))`,
    output: 'Prints 24 for the chain-rule derivative (numeric ≈ 24.0000), then the predicted probability for the sample and a logistic-regression gradient (p − y)·x that matches the numerical gradient to 6 decimals.',
    pitfalls: [
      'Multiplying derivatives in the wrong order for matrices (shapes must line up).',
      'Dropping a path when a variable is reused.',
    ],
    related: ['derivatives', 'gradient-descent', 'logistic-regression', 'jacobian', 'vanishing-gradients', 'exploding-gradients'],
    next: ['gradients'],
    nextText: 'Collect all the partial derivatives into one vector — the gradient — and you know the steepest way downhill.',
  },

  gradients: {
    summary: 'The gradient is the vector of all partial derivatives; it points in the direction of steepest increase, so −gradient points downhill.',
    simple: 'Imagine standing on a hillside in fog. The gradient is an arrow pointing straight uphill, and its length says how steep it is. To reach the valley (minimum loss), step in the opposite direction. For f(w₁, w₂) = w₁² + 4w₂², at (1, 1) the gradient is [2, 8]: the surface is much steeper along w₂.',
    why: 'Gradients are how almost all parametric models learn: linear and logistic regression with SGD, neural networks, matrix factorization, and even gradient boosting (each new tree fits the negative gradient of the loss). One gradient evaluation tells you how to adjust every weight simultaneously.',
    how: [
      'Compute the partial derivative of the loss with respect to each parameter.',
      'Stack them into a vector ∇L with the same shape as the parameters.',
      'The gradient is perpendicular to the contour lines of the loss and points to steepest ascent.',
      'Update parameters: w ← w − η∇L (gradient descent, η = learning rate).',
      'At a minimum the gradient is the zero vector; its norm is a common convergence check.',
      'Very different steepness in different directions (elongated contours) makes descent zig-zag — feature scaling fixes much of this.',
    ],
    whenToUse: [
      'Where you meet it in ML: every gradient-descent variant (batch, SGD, mini-batch, Adam) for linear models, logistic regression and neural networks',
      'Gradient boosting (GBM, XGBoost, LightGBM) fits each new tree to the negative gradient (pseudo-residuals)',
      'Gradient norms are monitored to detect vanishing/exploding gradients',
      'Saliency/attribution methods use gradients of the output with respect to inputs',
    ],
    whenToAvoid: [
      'Limitation: a gradient only describes the local slope — it can lead to a local minimum or stall at a saddle point',
      'Non-differentiable models (trees, k-NN) are not trained by following their own gradients',
      'Common misreading: a large gradient does not mean you are far from the optimum, and a small one does not prove you are at it (plateaus)',
    ],
    pros: ['One vector updates all parameters at once', 'Scales to millions of parameters', 'Cheap to compute with autodiff'],
    cons: ['Sensitive to feature scaling', 'Only local information', 'Noisy when estimated from small batches'],
    math: {
      formulas: [
        { label: 'Gradient', tex: String.raw`\nabla L(\mathbf w) = \Big[\frac{\partial L}{\partial w_1},\ \frac{\partial L}{\partial w_2},\ \dots,\ \frac{\partial L}{\partial w_p}\Big]^\top` },
        { label: 'Gradient-descent update', tex: String.raw`\mathbf w_{t+1} = \mathbf w_t - \eta\,\nabla L(\mathbf w_t)` },
        { label: 'MSE gradient for linear regression', tex: String.raw`\nabla_{\mathbf w}\,\mathrm{MSE} = \frac{2}{n}X^\top(X\mathbf w-\mathbf y)` },
      ],
      symbols: [
        [String.raw`\nabla L`, 'gradient of the loss L (nabla)'],
        [String.raw`\mathbf w_t`, 'parameters at step t'],
        [String.raw`\eta`, 'learning rate (step size)'],
        ['p', 'number of parameters'],
        ['X, y', 'feature matrix and targets'],
        ['n', 'number of samples'],
      ],
      notes: 'Worked example: f = w₁² + 4w₂² at (1, 1): ∇f = [2, 8]. With η = 0.1, the next point is (0.8, 0.2).',
    },
    example: 'A demand-forecasting model for a Kolkata grocery chain has 40 weights. Each epoch computes one 40-length gradient of the MSE and moves all weights together; after 200 epochs the gradient norm falls below 1e-4 and training stops.',
    code: String.raw`import numpy as np

f = lambda w: w[0] ** 2 + 4 * w[1] ** 2
grad = lambda w: np.array([2 * w[0], 8 * w[1]])
w = np.array([1.0, 1.0])
print("gradient at (1,1):", grad(w))
w_next = w - 0.1 * grad(w)
print("one step (lr=0.1):", w_next, "loss", f(w), "->", f(w_next))

# Full-batch gradient descent for linear regression
rng = np.random.default_rng(42)
X = rng.normal(size=(500, 3))
y = X @ np.array([2.0, -1.0, 0.5]) + rng.normal(scale=0.1, size=500)
w = np.zeros(3)
for epoch in range(200):
    g = 2 / len(X) * X.T @ (X @ w - y)
    w -= 0.1 * g
    if epoch in (0, 9, 199):
        print(f"epoch {epoch + 1:3d}: |grad| = {np.linalg.norm(g):.5f}, w = {np.round(w, 3)}")
print("closed-form solution:", np.round(np.linalg.lstsq(X, y, rcond=None)[0], 3))`,
    output: 'Prints the gradient [2, 8] and the step to (0.8, 0.2) with lower loss, then shows gradient descent’s gradient norm shrinking over 200 epochs and the weights converging to ≈ [2, −1, 0.5], matching the closed-form least-squares solution.',
    pitfalls: [
      'Not scaling features — elongated loss contours make gradient descent zig-zag and need tiny learning rates.',
      'Using a learning rate so large that steps overshoot and the loss diverges.',
      'Checking only the loss, not the gradient norm, for convergence.',
    ],
    related: ['gradient-descent', 'stochastic-gradient-descent', 'gradient-boosting', 'partial-derivatives', 'hessian', 'learning-rate', 'standard-scaler'],
    next: ['gradient-based-optimization', 'jacobian'],
    nextText: 'Now see how gradients drive optimisation — and, for advanced readers, how Jacobians and Hessians extend the idea.',
  },

  jacobian: {
    summary: 'The Jacobian is the matrix of all first-order partial derivatives of a vector-valued function — a gradient for functions with many outputs.',
    simple: 'A gradient handles one output (the loss) and many inputs. When a function has several outputs — like a softmax giving probabilities for 3 classes — you need a gradient per output. Stacking them as rows gives the Jacobian: entry (i, j) says how output i changes when input j is nudged. For f(x, y) = [x·y, x + y] at (2, 3), the Jacobian is [[3, 2], [1, 1]].',
    why: 'Inside composite models, intermediate steps map vectors to vectors (a layer, a softmax, a normalisation). The chain rule for such steps multiplies Jacobians. Understanding this explains backpropagation, why long chains of Jacobians can shrink or blow up gradients, and how sensitivity of outputs to inputs is measured.',
    how: [
      'Function f maps p inputs to m outputs.',
      'The Jacobian J is m × p: row i is the gradient of output i.',
      'Chain rule for vector functions: J of f(g(x)) = J_f · J_g (matrix product).',
      'Backprop computes vector–Jacobian products without ever forming full Jacobians (much cheaper).',
      'Singular values of the Jacobian measure how much small input changes are amplified.',
    ],
    whenToUse: [
      'Where you meet it in ML: softmax/multinomial logistic regression gradients (the softmax Jacobian)',
      'Backpropagation through layers of a neural network (products of Jacobians)',
      'Sensitivity/robustness analysis: how much predictions move under small input perturbations',
      'Change of variables in probability (normalising flows) uses the Jacobian determinant',
    ],
    whenToAvoid: [
      'Limitation: full Jacobians are huge (m × p) — libraries compute products with them instead',
      'Common misreading: the Jacobian (first derivatives of a vector function) is not the Hessian (second derivatives of a scalar function), though the Hessian is the Jacobian of the gradient',
    ],
    pros: ['Generalises the gradient to vector outputs', 'Makes the multivariate chain rule a matrix product', 'Quantifies input sensitivity'],
    cons: ['Expensive to form explicitly', 'Mostly hidden inside autodiff libraries'],
    math: {
      formulas: [
        { label: 'Jacobian matrix', tex: String.raw`J = \frac{\partial \mathbf f}{\partial \mathbf x} = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_p} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_p} \end{bmatrix}` },
        { label: 'Chain rule', tex: String.raw`J_{\mathbf f\circ\mathbf g}(\mathbf x) = J_{\mathbf f}(\mathbf g(\mathbf x))\; J_{\mathbf g}(\mathbf x)` },
        { label: 'Softmax Jacobian', tex: String.raw`\frac{\partial s_i}{\partial z_j} = s_i(\delta_{ij} - s_j)` },
      ],
      symbols: [
        [String.raw`\mathbf f`, 'vector-valued function with m outputs'],
        [String.raw`\mathbf x`, 'input vector with p entries'],
        ['J', 'Jacobian (m × p)'],
        [String.raw`s_i`, 'softmax probability of class i'],
        ['z_j', 'score (logit) of class j'],
        [String.raw`\delta_{ij}`, '1 if i = j, else 0'],
      ],
      notes: 'f(x, y) = [xy, x + y] → J = [[y, x], [1, 1]] → at (2, 3): [[3, 2], [1, 1]].',
    },
    example: 'A 3-class sentiment model (negative/neutral/positive) uses softmax on three scores. The 3 × 3 softmax Jacobian shows that raising the "positive" score increases P(positive) and decreases the other two — which is why multinomial logistic regression’s gradients couple the classes.',
    code: String.raw`import numpy as np

def f(v):
    x, y = v
    return np.array([x * y, x + y])

def numeric_jacobian(func, v, h=1e-6):
    cols = [(func(v + h * e) - func(v - h * e)) / (2 * h) for e in np.eye(len(v))]
    return np.stack(cols, axis=1)

v = np.array([2.0, 3.0])
print("numeric Jacobian:\n", np.round(numeric_jacobian(f, v), 6))

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z = np.array([1.0, 0.5, -0.5])
s = softmax(z)
J_analytic = np.diag(s) - np.outer(s, s)
print("softmax:", np.round(s, 4))
print("analytic == numeric:", np.allclose(J_analytic, numeric_jacobian(softmax, z), atol=1e-6))
print("rows sum to 0:", np.round(J_analytic.sum(axis=1), 8))`,
    output: 'Prints the numerical Jacobian [[3, 2], [1, 1]], the softmax probabilities, confirms the analytic softmax Jacobian diag(s) − ssᵀ matches finite differences, and shows each row sums to 0 (probabilities always sum to 1).',
    pitfalls: [
      'Mixing up the row/column convention (outputs as rows is standard).',
      'Forming full Jacobians for large models instead of using autodiff.',
    ],
    related: ['chain-rule', 'gradients', 'hessian', 'logistic-regression', 'vanishing-gradients'],
    next: ['hessian'],
    nextText: 'Second derivatives — the Hessian — describe curvature and power Newton-type optimisers.',
  },

  hessian: {
    summary: 'The Hessian is the matrix of second partial derivatives of a loss — it describes curvature (how the slope itself changes).',
    simple: 'The gradient says which way is downhill; the Hessian says how curved the ground is. For f(w₁, w₂) = w₁² + 4w₂², the Hessian is [[2, 0], [0, 8]]: the bowl is 4× more sharply curved along w₂. If all eigenvalues of the Hessian are positive you are in a bowl (minimum); mixed signs mean a saddle.',
    why: 'Curvature tells you how big a step is safe. Newton’s method divides the gradient by the curvature to jump straight towards a minimum, converging in far fewer steps. XGBoost and LightGBM use second-order (Hessian) information of the loss to compute leaf values, and the Hessian diagnoses whether a flat point is a minimum, maximum or saddle.',
    how: [
      'Compute all second partial derivatives ∂²L/∂wᵢ∂wⱼ → a symmetric p × p matrix H.',
      'Eigenvalues all > 0 ⇒ local minimum (convex bowl); all < 0 ⇒ maximum; mixed ⇒ saddle point.',
      'Ratio of largest to smallest eigenvalue (condition number) shows how elongated the bowl is — high values slow gradient descent.',
      'Newton step: w ← w − H⁻¹∇L. For a quadratic loss this reaches the minimum in one step.',
      'Quasi-Newton methods (L-BFGS, sklearn’s default for logistic regression) approximate H cheaply.',
      'Gradient boosting libraries use per-sample second derivatives (hᵢ) in their split gain and leaf formulas.',
    ],
    whenToUse: [
      'Where you meet it in ML: XGBoost/LightGBM second-order boosting (gradient and Hessian of the loss)',
      'Newton / L-BFGS solvers for logistic regression (`solver="newton-cg"`, `"lbfgs"`)',
      'Diagnosing saddle points and local minima',
      'Standard errors of coefficients in statistics come from the inverse Hessian of the log-likelihood',
    ],
    whenToAvoid: [
      'Limitation: H has p² entries and needs O(p³) to invert — infeasible for millions of parameters (hence first-order methods like Adam)',
      'Common misreading: a positive-definite Hessian guarantees only a local minimum, not the global one (unless the loss is convex)',
    ],
    pros: ['Captures curvature for smarter step sizes', 'Very fast convergence near the optimum', 'Classifies stationary points'],
    cons: ['Memory/compute heavy for many parameters', 'Can be indefinite, making pure Newton steps unsafe'],
    math: {
      formulas: [
        { label: 'Hessian', tex: String.raw`H_{ij} = \frac{\partial^2 L}{\partial w_i\,\partial w_j},\qquad H = H^\top` },
        { label: 'Newton step', tex: String.raw`\mathbf w_{t+1} = \mathbf w_t - H^{-1}\nabla L(\mathbf w_t)` },
        { label: 'Logistic regression Hessian', tex: String.raw`H = X^\top D X,\quad D = \operatorname{diag}\big(p_i(1-p_i)\big)` },
      ],
      symbols: [
        ['H', 'Hessian matrix (p × p)'],
        [String.raw`\frac{\partial^2 L}{\partial w_i\partial w_j}`, 'second partial derivative: how ∂L/∂wᵢ changes with wⱼ'],
        [String.raw`\nabla L`, 'gradient'],
        [String.raw`\mathbf w_t`, 'parameters at step t'],
        ['X', 'feature matrix'],
        ['p_i', 'predicted probability for sample i'],
        ['D', 'diagonal matrix of weights p(1 − p)'],
      ],
      notes: 'Because the logistic Hessian XᵀDX is positive semi-definite, log-loss for logistic regression is convex — any minimum is the global one.',
    },
    example: 'An NBFC’s default model uses logistic regression on 30 features. sklearn’s L-BFGS solver uses approximate curvature and converges in a few dozen iterations, where plain gradient descent with a fixed learning rate typically needs hundreds or thousands of steps to reach the same loss.',
    code: String.raw`import numpy as np

f = lambda w: w[0] ** 2 + 4 * w[1] ** 2 + 2 * w[0] * w[1]
grad = lambda w: np.array([2 * w[0] + 2 * w[1], 8 * w[1] + 2 * w[0]])
H = np.array([[2.0, 2.0], [2.0, 8.0]])
print("Hessian eigenvalues:", np.round(np.linalg.eigvalsh(H), 4), "-> all positive: minimum")

# Newton reaches the minimum of a quadratic in one step
w0 = np.array([3.0, -2.0])
w1 = w0 - np.linalg.solve(H, grad(w0))
print("Newton step from", w0, "->", np.round(w1, 10))

# Gradient descent needs many steps
w, steps = w0.copy(), 0
while np.linalg.norm(grad(w)) > 1e-6:
    w -= 0.1 * grad(w); steps += 1
print("gradient descent steps to converge:", steps)

# Saddle: f = x^2 - y^2
Hs = np.array([[2.0, 0.0], [0.0, -2.0]])
print("saddle Hessian eigenvalues:", np.linalg.eigvalsh(Hs))`,
    output: 'Shows positive Hessian eigenvalues (a minimum), one Newton step jumping from (3, −2) straight to (0, 0), gradient descent needing about 100 steps for the same tolerance, and mixed-sign eigenvalues [−2, 2] for the saddle x² − y².',
    pitfalls: [
      'Trying to form the full Hessian for a big model.',
      'Taking pure Newton steps where the Hessian is not positive definite (it can move towards a maximum or saddle).',
    ],
    related: ['gradients', 'xgboost', 'logistic-regression', 'saddle-points', 'local-minima', 'eigen', 'convergence'],
    next: ['gradient-based-optimization'],
    nextText: 'Put gradients and curvature together to understand how optimisers train models.',
  },

  'gradient-based-optimization': {
    summary: 'Finding the parameters that minimise a loss by repeatedly following gradient information downhill.',
    simple: 'Training is a search: start with some weights, measure the loss, compute the gradient, take a small step downhill, repeat. With loss (w − 3)², starting from w = 0 and learning rate 0.1, the weights go 0 → 0.6 → 1.08 → 1.46 … approaching 3. Every training loop — from linear regression with SGD to deep networks with Adam — is a variation of this.',
    why: 'Most models have no neat formula for their best weights (logistic regression, neural nets, matrix factorization), or the formula is too slow for big data. Gradient-based optimisation works for any differentiable loss, scales to huge datasets with mini-batches, and is what `.fit()` is doing inside many sklearn estimators.',
    how: [
      'Define a differentiable loss L(w) (e.g. MSE, log-loss) plus any regularization.',
      'Initialise the weights (zeros or small random values).',
      'Compute the gradient on all data (batch), one sample (SGD) or a mini-batch.',
      'Update: w ← w − η·∇L. Choose the learning rate η carefully.',
      'Repeat until the loss/gradient stops improving or a max number of iterations is reached.',
      'Improve with momentum, adaptive rates (Adam), learning-rate schedules, or second-order information (L-BFGS, Newton).',
    ],
    whenToUse: [
      'Where you meet it in ML: `LogisticRegression` (L-BFGS/Newton solvers), `SGDClassifier`/`SGDRegressor`, `MLPClassifier`',
      'Gradient boosting performs gradient descent in "function space", adding trees that follow the negative gradient',
      'Matrix factorization recommenders and all neural networks',
      'Any custom loss you write yourself',
    ],
    whenToAvoid: [
      'Limitation: on non-convex losses it can stop in local minima or stall on saddle points/plateaus',
      'Unnecessary when a closed form is cheap (small linear regression) or for non-differentiable models (trees are grown greedily)',
      'Common misreading: lower training loss is not the goal — validation performance is; optimise too hard and you overfit',
    ],
    pros: ['Works for any differentiable model', 'Scales to massive data with mini-batches', 'Well supported by libraries'],
    cons: ['Sensitive to learning rate and feature scaling', 'No global-optimum guarantee for non-convex losses', 'Needs stopping rules and monitoring'],
    math: {
      formulas: [
        { label: 'Optimisation problem', tex: String.raw`\mathbf w^* = \arg\min_{\mathbf w}\; \frac{1}{n}\sum_{i=1}^{n}\ell\big(f(\mathbf x_i;\mathbf w),\,y_i\big) + \lambda R(\mathbf w)` },
        { label: 'Update rule', tex: String.raw`\mathbf w_{t+1} = \mathbf w_t - \eta\,\nabla_{\mathbf w}L(\mathbf w_t)` },
      ],
      symbols: [
        [String.raw`\mathbf w^*`, 'the best (loss-minimising) parameters'],
        [String.raw`\ell`, 'per-sample loss (e.g. squared error, log-loss)'],
        [String.raw`f(\mathbf x_i;\mathbf w)`, 'model prediction for sample i'],
        [String.raw`\lambda R(\mathbf w)`, 'regularization penalty with strength λ'],
        [String.raw`\eta`, 'learning rate'],
        ['t', 'iteration number'],
        ['n', 'number of training samples'],
      ],
      notes: 'For L = (w − 3)², η = 0.1: w_{t+1} = w_t − 0.2(w_t − 3), so the distance to 3 shrinks by 20% each step.',
    },
    example: 'An ed-tech company predicts course completion for 50 lakh learners. A closed-form solution would need the full data in memory, so they use `SGDClassifier(loss="log_loss")` with mini-batches via `partial_fit`, updating the weights as new days of data arrive.',
    code: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=2000, n_features=5, random_state=42)
X = StandardScaler().fit_transform(X)
Xb = np.c_[np.ones(len(X)), X]                # add intercept column

def log_loss(w):
    p = 1 / (1 + np.exp(-Xb @ w))
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

w = np.zeros(Xb.shape[1])
for it in range(1, 501):
    p = 1 / (1 + np.exp(-Xb @ w))
    w -= 0.5 * Xb.T @ (p - y) / len(y)        # gradient of log-loss
    if it in (1, 10, 100, 500):
        print(f"iter {it:3d}: log-loss {log_loss(w):.4f}")

sk = LogisticRegression(penalty=None, max_iter=1000).fit(X, y)
print("our weights    :", np.round(w[1:], 3))
print("sklearn weights:", np.round(sk.coef_[0], 3))`,
    output: 'Prints the log-loss falling over 500 hand-written gradient-descent iterations and shows the learned weights closely matching sklearn’s LogisticRegression (which uses the L-BFGS optimiser).',
    pitfalls: [
      'Not scaling features before gradient-based training.',
      'Stopping on a fixed number of iterations without checking convergence warnings.',
      'Judging success by training loss instead of validation metrics.',
    ],
    related: ['gradient-descent', 'learning-rate', 'adam', 'convergence', 'loss-functions', 'logistic-regression', 'hessian'],
    next: ['gradient-descent', 's7-stats'],
    nextText: 'Dive deeper into gradient descent and its variants in the Optimization section, or continue to descriptive statistics.',
  },

  's7-stats': {
    summary: 'Numbers that summarise data — centre (mean, median), spread (variance, std) and relationships (covariance, correlation).',
    simple: 'Before modelling, you describe. Where is the typical value? How spread out are the values? Do two columns move together? Descriptive statistics answer these in a few numbers, and many ML techniques — scaling, imputation, PCA, feature selection — are built directly on them.',
    next: ['central-tendency'],
  },

  'central-tendency': {
    summary: 'Mean, median and mode — three ways to describe the "typical" value of a column, each with different sensitivity to outliers.',
    simple: 'Monthly salaries in a small team (₹ thousand): 30, 32, 35, 38, 400. The mean is 107 — pulled up by one executive. The median (middle value) is 35 — much more typical. The mode is the most frequent value, useful for categories ("most common city: Pune"). Choosing the right one matters for imputation, reporting and loss functions.',
    why: 'You constantly need a single representative value: to fill missing entries, to build baseline models, to centre data before scaling or PCA, and to report results. The mean, median and mode answer "typical" in different ways, and the choice changes results when data is skewed or has outliers — which money data almost always is.',
    how: [
      'Mean: add all values and divide by the count. Uses every value, so outliers pull it.',
      'Median: sort the values and take the middle one (average the two middle ones for an even count). Robust to outliers.',
      'Mode: the most frequent value. The only one that works for nominal categories.',
      'Compare mean vs median: mean > median suggests right skew (long tail of large values).',
      'Weighted mean: multiply by weights when some observations count more (e.g. revenue-weighted average price).',
      'Loss link: the mean minimises squared error, the median minimises absolute error.',
    ],
    whenToUse: [
      'Where you meet it in ML: mean/median/mode imputation (`SimpleImputer(strategy=...)`)',
      'Centring in StandardScaler (subtract the mean) and RobustScaler (subtract the median)',
      'K-Means centroids are means; K-Medoids uses actual "median-like" points',
      'Baseline models: predict the mean (MSE baseline) or median (MAE baseline); `DummyRegressor`',
      'Explains why MSE-trained models predict conditional means and MAE-trained ones conditional medians',
    ],
    whenToAvoid: [
      'Limitation: the mean is misleading for skewed data (incomes, order values, claim amounts) — report the median too',
      'Common misreading: the "average customer" may not exist — a bimodal distribution’s mean can sit where nobody is',
      'Mode is unstable for continuous data (every value may be unique)',
    ],
    pros: ['Simple and universally understood', 'Median and mode are robust to outliers', 'Mean has nice mathematical properties (linear, differentiable)'],
    cons: ['Mean is outlier-sensitive', 'A single number hides shape (skew, multiple peaks)', 'Median is costlier to update in streaming data'],
    math: {
      formulas: [
        { label: 'Mean', tex: String.raw`\bar x = \frac{1}{n}\sum_{i=1}^{n} x_i` },
        { label: 'Median (sorted values)', tex: String.raw`\tilde x = \begin{cases} x_{((n+1)/2)} & n \text{ odd} \\ \tfrac12\big(x_{(n/2)} + x_{(n/2+1)}\big) & n \text{ even}\end{cases}` },
        { label: 'Loss-minimising property', tex: String.raw`\bar x = \arg\min_c \sum_i (x_i-c)^2,\qquad \tilde x = \arg\min_c \sum_i |x_i-c|` },
      ],
      symbols: [
        [String.raw`\bar x`, 'sample mean'],
        [String.raw`\tilde x`, 'median'],
        ['x_i', 'the i-th observation'],
        [String.raw`x_{(k)}`, 'the k-th smallest value after sorting'],
        ['n', 'number of observations'],
        ['c', 'a candidate summary value'],
      ],
      notes: 'Salaries 30, 32, 35, 38, 400 → mean 107, median 35.',
    },
    example: 'An online fashion store imputes missing "annual spend" for 8% of customers. Spend is right-skewed (median ₹6,000, mean ₹14,000 due to a few big spenders), so mean imputation would make thousands of ordinary customers look like heavy buyers. Median imputation is the safer choice.',
    code: String.raw`import numpy as np
import pandas as pd
from statistics import mode

salaries = np.array([30, 32, 35, 38, 400])
print("mean:", salaries.mean(), "| median:", np.median(salaries))

cities = ["Pune", "Delhi", "Pune", "Chennai", "Pune"]
print("mode city:", mode(cities))

# Mean minimises squared error, median minimises absolute error
cands = np.linspace(0, 450, 4501)
sq = [np.sum((salaries - c) ** 2) for c in cands]
ab = [np.sum(np.abs(salaries - c)) for c in cands]
print("argmin squared error :", cands[np.argmin(sq)])
print("argmin absolute error:", cands[np.argmin(ab)])

rng = np.random.default_rng(42)
spend = pd.Series(rng.lognormal(mean=8.7, sigma=1.0, size=10000)).round()
print(f"skewed spend: mean Rs {spend.mean():,.0f} vs median Rs {spend.median():,.0f}")`,
    output: 'Prints mean 107 vs median 35, mode city "Pune", shows a grid search confirming the mean (107) minimises squared error and the median (35) minimises absolute error, and that a log-normal spend column has a mean well above its median (≈ ₹9,900 vs ≈ ₹6,000).',
    pitfalls: [
      'Reporting only the mean for skewed business metrics.',
      'Computing imputation values on the full dataset instead of the training split (leakage).',
      'Using the mode for continuous columns.',
    ],
    related: ['median-imputation', 'mean-imputation', 'mode-imputation', 'robust-scaler', 'kmeans', 'mae', 'mse'],
    next: ['variance-std'],
    nextText: 'Knowing the centre is half the story — next measure the spread.',
  },

  'variance-std': {
    summary: 'Variance is the average squared distance from the mean; standard deviation is its square root, in the original units.',
    simple: 'Two stores both sell 100 units a day on average. Store A sells 98–102; store B swings from 40 to 160. Same mean, very different spread. Variance measures that spread: for daily sales 2, 4, 4, 4, 5, 5, 7, 9 the mean is 5, the squared deviations average to 4, so the (population) variance is 4 and the standard deviation is 2 units.',
    why: 'Spread tells you how predictable something is and how to compare features on different scales. Standardising (z-scores) divides by the standard deviation; features with near-zero variance carry no information; PCA keeps directions of maximum variance; and the bias–variance tradeoff borrows the same idea to describe how much a model’s predictions fluctuate.',
    how: [
      'Compute the mean x̄.',
      'Subtract the mean from each value and square the result (so negatives do not cancel positives).',
      'Average the squared deviations: divide by n for the population variance or by n − 1 for the sample variance (Bessel’s correction).',
      'Take the square root to get the standard deviation (same units as the data).',
      'For roughly normal data, ~68% of values lie within ±1 std and ~95% within ±2 std of the mean.',
      'Coefficient of variation = std / mean compares spread across different scales.',
    ],
    whenToUse: [
      'Where you meet it in ML: StandardScaler and z-scores divide by the standard deviation',
      'Z-score outlier detection (|z| > 3)',
      'VarianceThreshold removes near-constant features',
      'PCA maximises variance; R² is "share of target variance explained"',
      'Reporting the std of cross-validation scores to show model stability',
    ],
    whenToAvoid: [
      'Limitation: variance squares deviations, so one outlier inflates it massively — use IQR or MAD for robust spread',
      'Common misreading: numpy’s `np.std` defaults to dividing by n (ddof=0) while pandas `.std()` divides by n − 1 (ddof=1)',
      'Std is not comparable across features with different units — use z-scores or the coefficient of variation',
    ],
    pros: ['Standard, mathematically convenient measure of spread', 'Std is in interpretable units', 'Foundation for scaling, PCA and inference'],
    cons: ['Very sensitive to outliers', 'Says nothing about skew or shape', 'n vs n − 1 confusion across libraries'],
    math: {
      formulas: [
        { label: 'Sample variance', tex: String.raw`s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)^2` },
        { label: 'Standard deviation', tex: String.raw`s = \sqrt{s^2}` },
        { label: 'z-score (standardisation)', tex: String.raw`z_i = \frac{x_i-\bar x}{s}` },
      ],
      symbols: [
        ['s^2', 'sample variance'],
        ['s', 'sample standard deviation'],
        ['x_i', 'i-th observation'],
        [String.raw`\bar x`, 'sample mean'],
        ['n', 'number of observations'],
        ['n - 1', 'degrees of freedom (corrects the small underestimate caused by using x̄ instead of the true mean)'],
        ['z_i', 'how many standard deviations x_i is from the mean'],
      ],
      notes: 'Data 2, 4, 4, 4, 5, 5, 7, 9: mean 5, sum of squared deviations 32 → population variance 32/8 = 4 (std 2); sample variance 32/7 ≈ 4.57 (std ≈ 2.14).',
    },
    example: 'A quick-commerce company compares two dark stores with the same average delivery time of 14 min. Store A has std 2 min, store B std 9 min. B’s customers frequently wait 25+ minutes; the operations team prioritises B even though the averages are identical.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

x = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
print("population var/std (ddof=0):", x.var(), x.std())
print("sample var/std (ddof=1)    :", round(x.var(ddof=1), 4), round(x.std(ddof=1), 4))
print("pandas .std() default      :", round(pd.Series(x).std(), 4))

z = (x - x.mean()) / x.std()
print("z-scores:", np.round(z, 2))
print("matches StandardScaler:", np.allclose(z, StandardScaler().fit_transform(x.reshape(-1, 1)).ravel()))

# One outlier inflates the std
x_out = np.append(x, 90)
print(f"std without/with outlier: {x.std(ddof=1):.2f} -> {x_out.std(ddof=1):.2f}")

# 68-95 rule check on simulated normal data
rng = np.random.default_rng(42)
d = rng.normal(100, 15, 100_000)
for k in (1, 2, 3):
    print(f"within {k} std: {np.mean(np.abs(d - d.mean()) < k * d.std()):.3f}")`,
    output: 'Prints population variance 4 / std 2 and sample variance ≈ 4.57 / std ≈ 2.14 (pandas uses ddof=1), z-scores matching StandardScaler, the std jumping from ≈ 2.1 to ≈ 28 when one outlier is added, and the 68–95–99.7 rule (≈ 0.683, 0.954, 0.997).',
    pitfalls: [
      'Mixing ddof=0 and ddof=1 between numpy and pandas and getting "different" results.',
      'Using std-based outlier rules on heavily skewed data.',
      'Fitting the scaler’s mean/std on all data before splitting (leakage).',
    ],
    related: ['standard-scaler', 'z-score-method', 'variance-threshold', 'pca', 'r2', 'bias-variance-tradeoff', 'cv-scores'],
    next: ['covariance'],
    nextText: 'Variance describes one column; covariance describes how two columns vary together.',
  },

  covariance: {
    summary: 'Covariance measures whether two variables move together (positive), in opposite directions (negative) or independently-ish (≈ 0).',
    simple: 'If ad spend is above its average on the same days that sales are above their average, the products of their deviations are positive and covariance is positive. Example: x = [1, 2, 3], y = [2, 4, 7]; deviations are [−1, 0, 1] and [−2.33, −0.33, 2.67]; products sum to 5, and dividing by n − 1 = 2 gives covariance 2.5. Its size depends on units, which is why we usually standardise it into correlation.',
    why: 'Many algorithms need to know how features vary jointly. The covariance matrix (all pairwise covariances) is the input to PCA, defines the shape of Gaussian clusters in GMM and LDA/QDA, powers Mahalanobis-distance anomaly detection, and reveals redundancy (multicollinearity) between features.',
    how: [
      'Centre each variable by subtracting its mean.',
      'Multiply the paired deviations for each row.',
      'Average the products (divide by n − 1 for a sample).',
      'Sign: positive = move together, negative = move oppositely, ≈ 0 = no linear co-movement.',
      'For p features, collect all pairs into the p × p covariance matrix Σ; the diagonal holds the variances.',
      'Divide by both standard deviations to get the unit-free correlation coefficient.',
    ],
    whenToUse: [
      'Where you meet it in ML: PCA eigen-decomposes the covariance matrix',
      'LDA (shared covariance) and QDA (one covariance per class) build their decision boundaries from it',
      'GMMs model each cluster with a mean and covariance matrix (`covariance_type`)',
      'EllipticEnvelope and Mahalanobis distance flag anomalies relative to the covariance shape',
      'Portfolio risk in finance; covariance analysis in EDA',
    ],
    whenToAvoid: [
      'Limitation: the magnitude depends on units (₹ vs ₹ lakh changes it 10⁵-fold) — compare correlations instead',
      'Only captures linear co-movement; a perfect U-shaped relationship can have covariance 0',
      'Sample covariance matrices are unstable when features ≥ samples — use shrinkage (Ledoit-Wolf)',
    ],
    pros: ['Captures joint variability of all feature pairs', 'Core building block of PCA, LDA, GMM', 'Symmetric positive semi-definite — nice mathematical properties'],
    cons: ['Not unit-free, hard to interpret alone', 'Sensitive to outliers', 'Linear relationships only'],
    math: {
      formulas: [
        { label: 'Sample covariance', tex: String.raw`\operatorname{cov}(x,y) = \frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)(y_i-\bar y)` },
        { label: 'Covariance matrix', tex: String.raw`\Sigma = \frac{1}{n-1}(X-\mathbf 1\bar{\mathbf x}^\top)^\top(X-\mathbf 1\bar{\mathbf x}^\top)` },
      ],
      symbols: [
        ['x_i, y_i', 'paired observations'],
        [String.raw`\bar x, \bar y`, 'their means'],
        ['n', 'number of pairs'],
        [String.raw`\Sigma`, 'p × p covariance matrix (variances on the diagonal)'],
        ['X', 'n × p data matrix'],
        [String.raw`\mathbf 1\bar{\mathbf x}^\top`, 'matrix repeating the mean row, used to centre X'],
      ],
      notes: 'x = [1, 2, 3], y = [2, 4, 7] → cov = 5/2 = 2.5. Measuring y in tens (0.2, 0.4, 0.7) gives cov 0.25: same relationship, different number.',
    },
    example: 'A mutual-fund analytics team computes the covariance matrix of 12 sector returns. PCA on it shows one "market" direction explaining 60% of the variance, and the off-diagonal entries show IT and pharma stocks barely co-move — useful for diversification.',
    code: String.raw`import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

x = np.array([1.0, 2.0, 3.0]); y = np.array([2.0, 4.0, 7.0])
manual = np.sum((x - x.mean()) * (y - y.mean())) / (len(x) - 1)
print("manual cov:", manual, "| np.cov:", np.cov(x, y)[0, 1])
print("y in tens  :", np.cov(x, y / 10)[0, 1], "(unit-dependent)")

# U-shape: strong relationship, zero covariance
u = np.array([-2, -1, 0, 1, 2.0])
print("cov(u, u^2):", np.cov(u, u**2)[0, 1])

# Covariance matrix -> PCA
X = load_iris().data
C = np.cov(X, rowvar=False)
print("covariance matrix shape:", C.shape, "diag = variances:", np.allclose(np.diag(C), X.var(axis=0, ddof=1)))
top = np.linalg.eigh(C)[1][:, -1]
print("top eigenvector == PCA comp 1 (up to sign):", np.allclose(np.abs(top), np.abs(PCA(1).fit(X).components_[0])))`,
    output: 'Prints covariance 2.5 both ways, 0.25 when y is rescaled, 0.0 for the U-shaped pair, confirms the iris covariance matrix is 4 × 4 with variances on the diagonal, and that its top eigenvector equals the first PCA component.',
    pitfalls: [
      'Comparing covariances between differently scaled features.',
      'Concluding "no relationship" from zero covariance.',
      'Estimating a full covariance matrix with fewer samples than features.',
    ],
    related: ['pca', 'lda', 'qda', 'gmm', 'elliptic-envelope', 'correlation', 'covariance-analysis', 'eigen'],
    next: ['correlation'],
    nextText: 'Standardise covariance and you get correlation — comparable across any pair of features.',
  },

  correlation: {
    summary: 'Correlation is unit-free co-movement in [−1, 1]: Pearson measures linear association, Spearman measures monotonic (rank) association.',
    simple: 'Correlation rescales covariance so it always lies between −1 and +1. +1 means a perfect increasing straight line, −1 a perfect decreasing one, 0 no linear relationship. Pearson uses the raw values and looks for straight lines; Spearman first replaces values by their ranks and asks "when one goes up, does the other tend to go up?" — so it handles curves and is robust to outliers. And correlation never proves causation.',
    why: 'You need a quick, comparable way to spot related features in EDA, detect redundancy (multicollinearity), and screen features against a target. Knowing Pearson vs Spearman — and what correlation cannot tell you — prevents classic mistakes such as dropping a useful non-linear feature or claiming that one variable causes another.',
    how: [
      'Pearson r: covariance of x and y divided by (std of x × std of y).',
      'Spearman ρ: convert x and y to ranks, then compute Pearson on the ranks.',
      'Read the sign (direction) and magnitude (|r| ≈ 0.1 weak, 0.3 moderate, 0.5+ strong — context dependent).',
      'Always look at a scatter plot: very different shapes can share the same r (Anscombe’s quartet).',
      'Check significance/uncertainty for small samples (scipy returns a p-value).',
      'Ask "could a third variable cause both?" before any causal story.',
    ],
    whenToUse: [
      'Where you meet it in ML: correlation heatmaps and pair plots in EDA',
      'Correlation-based feature selection (feature vs target) and redundancy removal (feature vs feature)',
      'Detecting multicollinearity before linear models (complemented by VIF)',
      'Spearman for skewed, ordinal or outlier-prone data and for monotonic but non-linear relationships',
      'Ranking metrics and comparing model predictions with targets (rank correlation)',
    ],
    whenToAvoid: [
      'Common misreading: correlation ≠ causation — ice-cream sales and drowning deaths correlate because both rise in summer',
      'r ≈ 0 does not mean independence: Pearson misses U-shapes, and even Spearman misses non-monotonic patterns (use mutual information)',
      'Pearson is distorted by outliers and by heavy skew; a few extreme points can create or hide a correlation',
      'Correlations computed on aggregated groups can reverse at the individual level (Simpson’s paradox)',
    ],
    pros: ['Unit-free and easy to compare', 'Fast to compute for all pairs', 'Spearman is robust and handles monotonic curves'],
    cons: ['Only detects linear (Pearson) or monotonic (Spearman) patterns', 'Says nothing about causation', 'Unstable on small samples'],
    math: {
      formulas: [
        { label: 'Pearson correlation', tex: String.raw`r = \frac{\operatorname{cov}(x,y)}{s_x\,s_y} = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i (x_i-\bar x)^2}\sqrt{\sum_i (y_i-\bar y)^2}}` },
        { label: 'Spearman correlation (no ties)', tex: String.raw`\rho = 1 - \frac{6\sum_i d_i^2}{n(n^2-1)}` },
      ],
      symbols: [
        ['r', 'Pearson correlation coefficient, between −1 and 1'],
        [String.raw`\operatorname{cov}(x,y)`, 'covariance of x and y'],
        ['s_x, s_y', 'standard deviations'],
        [String.raw`\bar x, \bar y`, 'means'],
        [String.raw`\rho`, 'Spearman rank correlation'],
        ['d_i', 'difference between the ranks of x_i and y_i'],
        ['n', 'number of pairs'],
      ],
      notes: 'For y = x³ on x = 1…10, Spearman ρ = 1 (perfectly monotonic) while Pearson r ≈ 0.93 (not a straight line).',
    },
    example: 'A D2C skincare brand finds a 0.6 correlation between Instagram followers and city-level sales. Before shifting budget to Instagram they check: bigger cities have both more followers and more sales (a confounder). Within cities of similar size the correlation drops to 0.1 — the original number was mostly city size, not social media impact.',
    code: String.raw`import numpy as np
from scipy import stats

x = np.arange(1, 11, dtype=float)
y = x ** 3
print(f"y = x^3   Pearson r = {stats.pearsonr(x, y)[0]:.3f}  Spearman rho = {stats.spearmanr(x, y)[0]:.3f}")

# One outlier distorts Pearson, not Spearman
rng = np.random.default_rng(42)
a = rng.normal(size=30); b = a + rng.normal(scale=0.5, size=30)
b_out = b.copy(); b_out[0] = -25
print(f"clean     Pearson {stats.pearsonr(a, b)[0]:.2f}  Spearman {stats.spearmanr(a, b)[0]:.2f}")
print(f"1 outlier Pearson {stats.pearsonr(a, b_out)[0]:.2f}  Spearman {stats.spearmanr(a, b_out)[0]:.2f}")

# U-shape: strong dependence, ~zero correlation
u = np.linspace(-3, 3, 61)
print(f"U-shape   Pearson {stats.pearsonr(u, u**2)[0]:.2f}  Spearman {stats.spearmanr(u, u**2)[0]:.2f}")

# Confounder: city size drives both followers and sales
size = rng.uniform(1, 10, 500)
followers = 2 * size + rng.normal(size=500)
sales = 3 * size + rng.normal(size=500)
print(f"followers vs sales r = {stats.pearsonr(followers, sales)[0]:.2f}")
res_f = followers - np.polyval(np.polyfit(size, followers, 1), size)
res_s = sales - np.polyval(np.polyfit(size, sales, 1), size)
print(f"after removing city size r = {stats.pearsonr(res_f, res_s)[0]:.2f}")`,
    output: 'Shows Spearman = 1.0 but Pearson ≈ 0.93 for y = x³; one outlier sharply reducing Pearson while Spearman barely moves; ≈ 0 correlation for a perfect U-shape; and a strong followers–sales correlation (≈ 0.97) collapsing to ≈ 0 once the confounder (city size) is removed.',
    pitfalls: [
      'Reading a correlation as a causal effect.',
      'Dropping a feature because its Pearson correlation with the target is low — it may matter non-linearly or in interaction.',
      'Not plotting the data behind a correlation coefficient.',
    ],
    related: ['correlation-analysis', 'correlation-selection', 'multicollinearity', 'vif', 'heatmaps', 'mutual-information', 'covariance', 'scatter-plots'],
    next: ['s7-prob'],
    nextText: 'Descriptive statistics summarise the data you have; probability describes the uncertainty about data you have not yet seen.',
  },
};
