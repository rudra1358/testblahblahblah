// Stage 6 — Time series forecasting (partition: algos-ts-paradigms)
export default {
  's6-ts': {
    summary: 'Models that predict future values of a quantity measured over time — sales, demand, traffic — from its own history and calendar effects.',
    simple: 'Always start with a naive or seasonal-naive baseline; every other model must beat it. For one or a few series with clear trend/seasonality, try Exponential Smoothing or SARIMA. Prophet is a quick, business-friendly option for daily data with holidays. With hundreds of related series and rich external features (price, promotions), ML forecasting with lag features and gradient boosting usually wins.',
  },

  'time-series-forecasting': {
    summary: 'Predicting future values of a time-ordered series (daily sales, hourly load) using its past values, trend, seasonality and known future drivers.',
    simple: 'A time series is a sequence of measurements taken at regular time steps, like daily sales of a store. Forecasting means using what happened before to estimate what happens next. Unlike ordinary ML, the order of rows matters: yesterday influences today, Diwali week looks like last Diwali week, and you are never allowed to peek at the future while training.',
    why: 'Businesses plan inventory, staffing, cash and capacity days or months ahead. A retailer that under-forecasts loses sales to empty shelves; one that over-forecasts ties up cash in stock that expires. Forecasting turns history into a number (and ideally a range) that planners can act on.',
    how: [
      'Define the target precisely: what quantity, at what granularity (SKU × store × day?), and the forecast horizon (how many steps ahead) and frequency of re-forecasting.',
      'Plot the series. Look for trend (long-term up/down), seasonality (repeating weekly/yearly pattern), level shifts, outliers and missing dates.',
      'Decompose the series into trend + seasonality + remainder (e.g. `statsmodels.tsa.seasonal.STL`) to understand its structure.',
      'Build a naive / seasonal-naive baseline. This is the bar every model must clear.',
      'Choose a model family: statistical (Exponential Smoothing, ARIMA/SARIMA) for few series with clean structure; Prophet for daily business data with holidays; ML with lag features (LightGBM) for many series and rich covariates.',
      'Evaluate with time-based backtesting (rolling-origin evaluation): train on data up to time t, forecast the next h steps, slide t forward, repeat, and average MAE / RMSE / MAPE across folds.',
      'Refit on all history and forecast the future, ideally with prediction intervals; monitor actuals vs forecast and retrain on a schedule.',
    ],
    whenToUse: [
      'The target is a quantity indexed by time and you need its future values (demand, revenue, footfall, energy load, call volume)',
      'There is enough history to see the patterns you care about — at least 2 full seasonal cycles for seasonal models',
      'Decisions are made ahead of time (ordering stock, scheduling staff)',
    ],
    whenToAvoid: [
      'Rows are independent customers/transactions where time is just a feature — use normal regression/classification with a time-based split',
      'The series is dominated by unpredictable shocks with no history (brand-new product with zero sales history — use analogous products or judgemental forecasts)',
      'You need to predict *when* an event happens to an individual (use survival analysis instead)',
    ],
    pros: [
      'Directly answers the planning question "how much, when?"',
      'Strong, cheap baselines (naive, ETS) are often hard to beat',
      'Statistical models give prediction intervals out of the box',
    ],
    cons: [
      'Easy to leak future information by accident (random splits, rolling means that include today)',
      'Structural breaks (COVID, a new competitor) invalidate history',
      'Error grows with horizon — far-ahead forecasts are inherently uncertain',
    ],
    example: 'A grocery chain in Pune forecasts daily sales of 2,000 SKUs across 40 stores for the next 14 days to drive automatic replenishment. A seasonal-naive baseline ("same as last week") gives MAPE 24%. Holt-Winters on store-level totals gives 17%, and a LightGBM model with lags, rolling means, price and promotion flags across all SKUs gives 12%, cutting stock-outs during Diwali week.',
    code: String.raw`import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

# Synthetic daily demand: trend + weekly seasonality + noise
rng = np.random.default_rng(42)
idx = pd.date_range("2024-01-01", periods=365, freq="D")
t = np.arange(365)
weekly = np.array([0, -5, -8, -6, 2, 15, 20])[idx.dayofweek]
y = pd.Series(200 + 0.2 * t + weekly + rng.normal(0, 4, 365), index=idx)

res = STL(y, period=7).fit()
print("Trend start/end:", round(res.trend.iloc[0], 1), round(res.trend.iloc[-1], 1))
print("Average seasonal effect by weekday:")
print(res.seasonal.groupby(idx.dayofweek).mean().round(1).to_string())

# Rolling-origin backtest of a seasonal-naive forecast (h = 7)
errors = []
for cutoff in range(300, 358, 7):
    train, test = y.iloc[:cutoff], y.iloc[cutoff:cutoff + 7]
    fc = train.iloc[-7:].values            # same as last week
    errors.append(np.mean(np.abs(test.values - fc)))
print("Seasonal-naive backtest MAE:", round(np.mean(errors), 2))`,
    output: 'Shows the trend rising from about 200 to about 270, the weekday seasonal effects (weekends +15 to +20), and the backtest MAE (about 5) of a seasonal-naive forecast over several rolling origins.',
    pitfalls: [
      'Using `train_test_split(shuffle=True)` — the model trains on the future and test scores look unrealistically good.',
      'Computing rolling features with the current value included (`rolling(7).mean()` without `shift(1)`), which leaks the target.',
      'Evaluating only one train/test cut-off; a single week can be unusually easy or hard.',
      'Reporting MAPE when actuals can be zero or tiny (division blows up).',
    ],
    related: ['stationarity', 'naive-forecast', 'exponential-smoothing', 'arima', 'ml-forecasting', 'time-series-split', 'lag-features', 'time-based-split'],
    next: ['naive-forecast', 'stationarity', 'time-series-split'],
    nextText: 'Build a naive baseline first, check stationarity if you plan to use ARIMA, and set up rolling-origin validation with TimeSeriesSplit.',
    advanced: 'Forecasting many related series (hierarchies such as SKU → category → store → region) raises reconciliation: forecasts at lower levels should add up to higher-level forecasts. Methods such as bottom-up, top-down and MinT reconciliation handle this. Probabilistic forecasts (quantiles) are often more useful than point forecasts for inventory, because safety stock depends on the upper quantile, not the mean.',
  },

  stationarity: {
    summary: 'A series is stationary when its mean, variance and autocorrelation do not change over time; differencing is the usual way to make a series stationary for ARIMA.',
    simple: 'Stationary means "the series behaves the same way no matter when you look at it" — no upward drift, no growing swings. Many classical models (ARIMA) assume this. If sales keep growing every month, you can look at the *change* from one day to the next instead (differencing); those changes often are stationary.',
    why: 'ARIMA-type models estimate fixed relationships between a value and its past values. If the mean keeps moving, those relationships are not fixed and the estimates are meaningless (you can even get "spurious regression" — two unrelated trending series look strongly correlated). Checking and fixing stationarity tells you the `d` (and `D`) in ARIMA/SARIMA.',
    how: [
      'Plot the series and its rolling mean / rolling standard deviation. A drifting mean or widening spread suggests non-stationarity.',
      'Run the Augmented Dickey-Fuller (ADF) test. Null hypothesis: the series has a unit root (is non-stationary). A small p-value (< 0.05) lets you reject it and treat the series as stationary.',
      'Optionally run KPSS, whose null is the opposite (series IS stationary); agreement between ADF and KPSS gives more confidence.',
      'If non-stationary because of trend, take a first difference: y′ₜ = yₜ − yₜ₋₁. Re-test. Rarely is a second difference needed.',
      'If there is seasonality, take a seasonal difference: yₜ − yₜ₋ₛ (s = 7 for daily data with a weekly cycle, 12 for monthly data with a yearly cycle).',
      'If the variance grows with the level, apply a log (or Box-Cox) transform before differencing.',
      'The number of ordinary and seasonal differences you needed becomes d and D in SARIMA.',
    ],
    whenToUse: [
      'Before fitting ARIMA / SARIMA to choose d and D',
      'When checking whether two trending series are genuinely related',
      'When diagnosing residuals — good model residuals should be stationary white noise',
    ],
    whenToAvoid: [
      'Tree-based ML forecasting with lag features — trees cannot extrapolate a trend, so you may model differences, but formal ADF testing is less central',
      'Over-differencing a series that is already stationary — it adds noise and harms forecasts',
    ],
    pros: ['Simple, well-understood diagnostics', 'Directly tells you the differencing order for ARIMA', 'Prevents spurious relationships'],
    cons: ['ADF has low power on short series', 'Tests can disagree; judgement is still needed', 'Differenced forecasts must be integrated back, which accumulates uncertainty'],
    math: {
      formulas: [
        { label: 'First difference', tex: String.raw`\nabla y_t = y_t - y_{t-1} = (1-B)\,y_t` },
        { label: 'Seasonal difference', tex: String.raw`\nabla_s y_t = y_t - y_{t-s} = (1-B^s)\,y_t` },
        { label: 'ADF regression', tex: String.raw`\Delta y_t = \alpha + \beta t + \gamma\, y_{t-1} + \sum_{i=1}^{k}\delta_i\,\Delta y_{t-i} + \varepsilon_t` },
      ],
      symbols: [
        ['B', 'backshift operator: B yₜ = yₜ₋₁'],
        [String.raw`\gamma`, 'tested coefficient; H₀: γ = 0 (unit root, non-stationary); H₁: γ < 0 (stationary)'],
        ['s', 'season length (7 for daily-weekly, 12 for monthly-yearly)'],
        [String.raw`\delta_i`, 'coefficients of lagged differences that soak up autocorrelation'],
      ],
      notes: 'If γ = 0, the series has no pull back towards a mean — shocks persist forever (a random walk). ADF tests whether γ is significantly negative.',
    },
    example: 'Monthly revenue of an online electronics store in Bengaluru grows from ₹1.2 crore to ₹3 crore over four years with a peak every October-November. ADF p-value on the raw series is 0.92 (non-stationary). After a log transform, one ordinary difference and one seasonal difference (s = 12), the p-value drops to 0.001, so the analyst uses d = 1, D = 1 in SARIMA.',
    code: String.raw`import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

rng = np.random.default_rng(42)
idx = pd.date_range("2023-01-01", periods=400, freq="D")
# Random walk with drift: non-stationary
y = pd.Series(np.cumsum(rng.normal(0.5, 3, 400)) + 500, index=idx)

def adf_report(series, name):
    stat, p, *_ = adfuller(series.dropna(), autolag="AIC")
    verdict = "stationary" if p < 0.05 else "NON-stationary"
    print(f"{name:<16} ADF stat={stat:7.2f}  p={p:.4f}  -> {verdict}")

adf_report(y, "raw")
adf_report(y.diff(), "1st difference")
print("Rolling-mean drift (first vs last 50 days):",
      round(y.iloc[:50].mean(), 1), "->", round(y.iloc[-50:].mean(), 1))`,
    output: 'The raw random walk has a large ADF p-value (non-stationary); after one difference the p-value is ~0.0000 (stationary). The mean drifts from about 514 to 683, confirming the trend.',
    pitfalls: [
      'Reading the ADF p-value backwards — a LARGE p-value means you could NOT show stationarity.',
      'Differencing twice "to be safe"; over-differencing creates artificial negative autocorrelation.',
      'Forgetting to difference the seasonal pattern; a weekly cycle can survive a first difference.',
    ],
    related: ['arima', 'sarima', 'time-series-forecasting', 'log-transform', 'box-cox', 'hypothesis-testing'],
    next: ['arima', 'sarima'],
    nextText: 'Use the number of differences you needed as d (and D) when fitting ARIMA or SARIMA.',
    advanced: 'Trend-stationary series (deterministic trend + stationary noise) should be detrended, not differenced; difference-stationary series (random walks) should be differenced. The ADF regression with a trend term helps distinguish the two. KPSS complements ADF because its null is stationarity.',
  },

  'naive-forecast': {
    summary: 'The simplest forecasts — "tomorrow equals today" or "next Monday equals last Monday" — used as the mandatory baseline every model must beat.',
    simple: 'A naive forecast just repeats the last observed value. A seasonal-naive forecast repeats the value from one season ago (same weekday last week, same month last year). They need no training, but they are surprisingly hard to beat, so they tell you whether your fancy model is actually adding value.',
    why: 'Without a baseline you cannot tell whether a MAPE of 15% is good. If seasonal-naive already gets 16%, your complex model barely helps; if it gets 30%, you have made real progress. Naive forecasts are also the denominator in scaled metrics such as MASE.',
    how: [
      'Naive: ŷₜ₊ₕ = yₜ for every horizon h — repeat the last value.',
      'Seasonal naive: ŷₜ₊ₕ = yₜ₊ₕ₋ₛ (use the same point one season earlier; s = 7 for daily data with a weekly pattern).',
      'Drift: extend the line between the first and last observation — captures a steady trend.',
      'Mean: forecast the historical average — a baseline for stationary series.',
      'Evaluate all baselines with the same rolling-origin backtest you will use for real models, and record the best one.',
    ],
    whenToUse: [
      'Always — as the first model in any forecasting project',
      'As a fallback when a series is too short or noisy for anything else',
      'As a benchmark in production monitoring (if the model loses to naive, something is wrong)',
    ],
    whenToAvoid: [
      'As the final model when there are known drivers (promotions, price changes, holidays) that strongly move demand',
      'For long horizons on trending series (naive ignores the trend; use drift or a real model)',
    ],
    pros: ['Zero training, zero hyperparameters, instant', 'Fully interpretable', 'Robust: never wildly wrong on stable series', 'Defines a meaningful baseline for MASE'],
    cons: ['Ignores trend (naive) or trend changes (seasonal naive)', 'Copies last period\'s noise and anomalies into the forecast', 'Cannot use external information'],
    math: {
      formulas: [
        { label: 'Naive', tex: String.raw`\hat y_{T+h} = y_T` },
        { label: 'Seasonal naive', tex: String.raw`\hat y_{T+h} = y_{T+h-s\,(\lfloor (h-1)/s \rfloor + 1)}` },
        { label: 'Drift', tex: String.raw`\hat y_{T+h} = y_T + h\,\frac{y_T - y_1}{T-1}` },
      ],
      symbols: [['T', 'last observed time step'], ['h', 'forecast horizon (steps ahead)'], ['s', 'season length']],
      notes: 'MASE divides a model\'s MAE by the in-sample MAE of the (seasonal) naive forecast; MASE < 1 means the model beats naive.',
    },
    example: 'A dairy distributor in Ahmedabad forecasts daily milk-packet demand per outlet. Seasonal-naive (same weekday last week) gives MAE of 38 packets. A new LightGBM model scores 35 — only 8% better, so the team checks whether the extra complexity is worth it before replacing the simple rule.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(42)
idx = pd.date_range("2024-01-01", periods=210, freq="D")
weekly = np.array([0, -10, -12, -8, 5, 25, 30])[idx.dayofweek]
y = pd.Series(300 + 0.3 * np.arange(210) + weekly + rng.normal(0, 6, 210), index=idx)

h, s = 7, 7
scores = {"naive": [], "seasonal_naive": [], "drift": []}
for cutoff in range(140, 210 - h + 1, h):          # rolling origin
    train, test = y.iloc[:cutoff], y.iloc[cutoff:cutoff + h]
    naive = np.repeat(train.iloc[-1], h)
    snaive = train.iloc[-s:].values[:h]
    slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    drift = train.iloc[-1] + slope * np.arange(1, h + 1)
    for k, fc in zip(scores, [naive, snaive, drift]):
        scores[k].append(mean_absolute_error(test, fc))
for k, v in scores.items():
    print(f"{k:<15} backtest MAE = {np.mean(v):6.2f}")`,
    output: 'Prints backtest MAE for each baseline; seasonal-naive is clearly best (about 6) because the weekly pattern dominates, while naive and drift are much worse (about 26).',
    pitfalls: [
      'Skipping the baseline and celebrating a model that is actually worse than "same as last week".',
      'Comparing a model evaluated on one period with a baseline evaluated on another — use identical backtest folds.',
      'Using the wrong season length (s = 7 for daily-weekly, not 365 when there is <2 years of history).',
    ],
    related: ['baseline-model', 'exponential-smoothing', 'time-series-forecasting', 'mae', 'mape', 'time-series-split'],
    next: ['exponential-smoothing', 'ml-forecasting'],
    nextText: 'Once you know the baseline score, try Exponential Smoothing or an ML model and keep it only if it beats the baseline in backtesting.',
    mathConcepts: ['central-tendency', 'loss-functions'],
    algo: {
      tasks: ['forecasting'],
      family: 'time-series',
      principle: 'Repeat the last value (or the value one season ago) as the forecast.',
      dataTypes: 'A single univariate numeric series at regular time steps',
      dataRequirements: 'One season of history for seasonal naive; one point for naive',
      scaling: 'not-needed',
      scalingNote: 'No parameters are learned, so scale is irrelevant.',
      assumptions: ['The near future looks like the recent past (or the last season)', 'No structural break between history and the forecast period'],
      hyperparams: [['s', 'Season length for seasonal naive (7, 12, 52, …)'], ['method', 'naive / seasonal naive / drift / mean']],
      complexity: 'Training O(1); prediction O(h)',
      overfitting: 'None — there is nothing to fit, but it copies noise and one-off anomalies from the reference period.',
      evaluation: 'Rolling-origin backtest with MAE / RMSE / MAPE; used as the MASE denominator',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'pandas shift(); statsforecast Naive / SeasonalNaive',
    },
  },

  'exponential-smoothing': {
    summary: 'Forecasts as weighted averages of past values with exponentially decaying weights; Holt-Winters adds trend and seasonality components (ETS family).',
    simple: 'Exponential smoothing keeps a running "level" of the series and nudges it toward each new observation by a fraction α. Recent data counts more, older data fades away. Holt\'s method adds a running trend (β), and Holt-Winters adds a running seasonal pattern (γ), so it can forecast "growing sales with a weekend peak".',
    why: 'Most business series have a slowly moving level, a trend and a seasonal cycle. Exponential smoothing captures exactly these three ideas with a handful of parameters, adapts quickly to change, needs little data and is extremely fast — which is why it has been the workhorse of retail and supply-chain forecasting for decades.',
    how: [
      'Initialise the level ℓ₀, trend b₀ and seasonal indices s₁…sₘ from the first season(s) of data.',
      'For each new observation yₜ, update the level: blend the deseasonalised observation (yₜ − sₜ₋ₘ) with the previous forecast of the level (ℓₜ₋₁ + bₜ₋₁) using weight α.',
      'Update the trend: blend the newest level change (ℓₜ − ℓₜ₋₁) with the old trend using weight β.',
      'Update the seasonal index for this position in the cycle using weight γ.',
      'Choose α, β, γ (each between 0 and 1) by minimising in-sample squared one-step-ahead errors (maximum likelihood) — `statsmodels` does this automatically.',
      'Forecast h steps ahead: ŷₜ₊ₕ = ℓₜ + h·bₜ + seasonal index for that future position (additive version).',
      'Use additive seasonality when the seasonal swing is constant in units; multiplicative when it grows with the level. Use a damped trend for long horizons so the trend flattens out.',
    ],
    whenToUse: [
      'Single or a moderate number of series with clear level/trend/seasonality',
      'Short-to-medium horizons, fast retraining needed (thousands of series nightly)',
      'Limited history (2–3 seasons) where ML models would overfit',
    ],
    whenToAvoid: [
      'Strong effects from external drivers (price, promotions, weather) — ETS cannot use regressors; use SARIMAX or ML forecasting',
      'Multiple seasonalities (daily + weekly + yearly on hourly data) — use Prophet, TBATS or ML',
      'Intermittent demand with many zeros (use Croston-type methods)',
    ],
    pros: ['Very fast, scales to thousands of series', 'Only 2–4 interpretable parameters', 'Adapts to recent changes automatically', 'Prediction intervals via the state-space (ETS) formulation'],
    cons: ['No external regressors', 'Single seasonal period only', 'Multiplicative versions fail with zeros/negatives', 'Linear trend can over-extrapolate (use damping)'],
    math: {
      formulas: [
        { label: 'Level', tex: String.raw`\ell_t = \alpha\,(y_t - s_{t-m}) + (1-\alpha)\,(\ell_{t-1} + b_{t-1})` },
        { label: 'Trend', tex: String.raw`b_t = \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\,b_{t-1}` },
        { label: 'Season', tex: String.raw`s_t = \gamma\,(y_t - \ell_{t-1} - b_{t-1}) + (1-\gamma)\,s_{t-m}` },
        { label: 'Forecast', tex: String.raw`\hat y_{t+h} = \ell_t + h\,b_t + s_{t+h-m(k+1)},\quad k=\lfloor (h-1)/m \rfloor` },
      ],
      symbols: [
        [String.raw`\ell_t`, 'level (smoothed baseline) at time t'],
        ['b_t', 'trend (slope per step)'],
        ['s_t', 'seasonal index; m = season length'],
        [String.raw`\alpha,\beta,\gamma`, 'smoothing parameters in [0, 1]; larger = react faster to recent data'],
      ],
      notes: 'Simple exponential smoothing is the level equation alone: ŷ = αyₜ + α(1−α)yₜ₋₁ + α(1−α)²yₜ₋₂ + … — weights decay exponentially, hence the name. These are additive Holt-Winters equations.',
    },
    example: 'A pharmacy chain in Chennai forecasts weekly sales of cough syrup per store for 8 weeks to plan replenishment. Sales show a gentle upward trend and a strong monsoon/winter seasonal cycle (m = 52). Additive Holt-Winters with a damped trend fitted on 3 years of history cuts MAE from 41 units (seasonal-naive) to 29 units, and refitting 600 store series takes under a minute.',
    code: String.raw`import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(42)
idx = pd.date_range("2024-01-01", periods=280, freq="D")
weekly = np.array([0, -10, -12, -8, 5, 25, 30])[idx.dayofweek]
y = pd.Series(300 + 0.4 * np.arange(280) + weekly + rng.normal(0, 6, 280), index=idx)

train, test = y.iloc[:-28], y.iloc[-28:]
model = ExponentialSmoothing(train, trend="add", damped_trend=True,
                             seasonal="add", seasonal_periods=7).fit()
fc = model.forecast(28)
p = model.params
print(f"alpha={p['smoothing_level']:.3f} beta={p['smoothing_trend']:.3f} "
      f"gamma={p['smoothing_seasonal']:.3f} phi={p['damping_trend']:.3f}")
print("Holt-Winters MAE   :", round(mean_absolute_error(test, fc), 2))
snaive = np.tile(train.iloc[-7:].values, 4)
print("Seasonal-naive MAE :", round(mean_absolute_error(test, snaive), 2))`,
    output: 'Prints the fitted α, β, γ and damping φ, then the 28-day test MAE of Holt-Winters (about 5) versus seasonal-naive (about 11) — the trend component gives Holt-Winters the edge.',
    pitfalls: [
      'Using multiplicative seasonality on data containing zeros (division by zero / failed fit).',
      'Undamped linear trends producing absurd long-horizon forecasts (sales growing forever).',
      'Setting seasonal_periods wrong (e.g. 12 for daily data).',
      'Judging the model on in-sample fit instead of a rolling-origin backtest.',
    ],
    related: ['naive-forecast', 'arima', 'sarima', 'prophet', 'time-series-forecasting', 'seasonal-features'],
    next: ['sarima', 'mae'],
    nextText: 'If external drivers matter, move to SARIMAX; otherwise evaluate with MAE/MAPE in a backtest against the naive baseline.',
    mathConcepts: ['mle', 'loss-functions', 'central-tendency'],
    algo: {
      tasks: ['forecasting'],
      family: 'time-series',
      principle: 'Recursively update level, trend and seasonal components as exponentially weighted averages of past observations.',
      dataTypes: 'Univariate numeric series at regular intervals (no external regressors)',
      dataRequirements: 'At least 2 full seasonal cycles for Holt-Winters; ~10+ points for simple smoothing',
      scaling: 'not-needed',
      scalingNote: 'Works in the original units; log-transform first if variance grows with the level.',
      assumptions: ['Level, trend and seasonal pattern evolve smoothly', 'Single fixed season length', 'Errors roughly uncorrelated after fitting'],
      hyperparams: [
        ['alpha (smoothing_level)', 'How fast the level reacts to new data (0 = never, 1 = only last value)'],
        ['beta (smoothing_trend)', 'How fast the trend adapts'],
        ['gamma (smoothing_seasonal)', 'How fast seasonal indices adapt'],
        ['trend / seasonal', 'None, additive or multiplicative components'],
        ['damped_trend / phi', 'Flattens the trend over long horizons'],
        ['seasonal_periods', 'Season length m (7, 12, 52, …)'],
      ],
      complexity: 'Training O(n) per optimiser iteration; prediction O(h)',
      overfitting: 'Low — few parameters; risk mainly from choosing too complex components (multiplicative, undamped trend) on short series.',
      evaluation: 'Rolling-origin backtest with MAE / RMSE / MAPE / MASE; compare AIC across ETS variants',
      trainSpeed: 5, predictSpeed: 5, interpretability: 4,
      library: 'statsmodels.tsa.holtwinters.ExponentialSmoothing; statsmodels.tsa.exponential_smoothing.ets.ETSModel',
    },
  },

  arima: {
    summary: 'AutoRegressive Integrated Moving Average: models a (differenced) series as a linear function of its own past values and past forecast errors.',
    simple: 'ARIMA predicts the next value from three ingredients: recent values (AR — "yesterday was high, so today is probably high too"), differencing to remove trend (I), and recent surprises/errors (MA — "we under-forecast yesterday, adjust today"). You pick how many of each with three numbers (p, d, q).',
    why: 'Many series have autocorrelation — values depend on their recent past — that simple averages ignore. ARIMA captures this dependence with a compact, statistically grounded model that gives forecasts and confidence intervals, and it is the foundation for SARIMA and SARIMAX.',
    how: [
      'Make the series stationary: difference d times (usually d = 0 or 1) — check with the ADF test.',
      'Inspect the ACF (autocorrelation) and PACF (partial autocorrelation) plots of the differenced series: a PACF that cuts off after lag p suggests AR(p); an ACF that cuts off after lag q suggests MA(q).',
      'Fit candidate ARIMA(p, d, q) models by maximum likelihood and compare AIC/BIC (lower is better); auto-ARIMA does this search automatically.',
      'Check residuals: they should look like white noise (no autocorrelation — Ljung-Box test p > 0.05, roughly normal).',
      'Forecast recursively: each step uses the previous forecasts as inputs, then the differencing is undone to return to the original scale.',
      'Evaluate with a rolling-origin backtest and compare to the naive baseline.',
    ],
    whenToUse: [
      'A single, reasonably long, non-seasonal (or deseasonalised) series with autocorrelation',
      'Short-term forecasts where recent dynamics matter (next few days/weeks)',
      'When you need statistically principled prediction intervals and interpretable coefficients',
    ],
    whenToAvoid: [
      'Clear seasonality — use SARIMA instead',
      'Thousands of series that need nightly retraining with little supervision (ETS or global ML models are easier)',
      'Strongly non-linear dynamics or many external drivers',
      'Very short series (< 50 observations)',
    ],
    pros: ['Well-founded statistical theory and diagnostics', 'Captures autocorrelation compactly', 'Prediction intervals out of the box', 'Extends naturally to seasonality and regressors (SARIMAX)'],
    cons: ['Requires stationarity and order selection (p, d, q)', 'Linear only', 'Slow to fit for very long series or high orders', 'Long-horizon forecasts quickly revert to the mean/trend'],
    math: {
      formulas: [
        { label: 'ARIMA(p,d,q) with backshift operator', tex: String.raw`\Big(1-\sum_{i=1}^{p}\phi_i B^i\Big)(1-B)^d\,y_t = c + \Big(1+\sum_{j=1}^{q}\theta_j B^j\Big)\varepsilon_t` },
        { label: 'Expanded ARMA form (after differencing)', tex: String.raw`y'_t = c + \phi_1 y'_{t-1} + \dots + \phi_p y'_{t-p} + \theta_1\varepsilon_{t-1} + \dots + \theta_q\varepsilon_{t-q} + \varepsilon_t` },
      ],
      symbols: [
        ['B', 'backshift operator, B yₜ = yₜ₋₁, so Bⁱ yₜ = yₜ₋ᵢ'],
        [String.raw`\phi_i`, 'autoregressive coefficients (p of them)'],
        [String.raw`\theta_j`, 'moving-average coefficients on past errors (q of them)'],
        ['d', 'number of differences applied'],
        [String.raw`\varepsilon_t`, 'white-noise error (unpredictable shock)'],
        [String.raw`y'_t`, 'the d-times differenced series'],
      ],
      notes: 'Coefficients are estimated by maximum likelihood. AIC = 2k − 2 log L trades fit against the number of parameters k.',
    },
    example: 'A cement dealer in Indore forecasts weekly bag sales (after removing the monsoon effect) for the next 4 weeks. The differenced series has a PACF spike at lag 1 and nothing after, so ARIMA(1,1,0) is chosen; it beats the naive forecast by 15% in MAE and gives an 80% interval of ±220 bags used to set safety stock.',
    code: String.raw`import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

rng = np.random.default_rng(42)
n = 300
e = rng.normal(0, 5, n)
dy = np.zeros(n)
for t in range(1, n):                       # AR(1) dynamics in the daily changes
    dy[t] = 0.6 * dy[t - 1] + e[t] + 0.5
y = pd.Series(1000 + np.cumsum(dy), index=pd.date_range("2024-01-01", periods=n, freq="D"))

# 1) Choose the order on the first 240 days by AIC
train = y.iloc[:240]
cands = [(0, 1, 0), (1, 1, 0), (2, 1, 0), (0, 1, 1), (1, 1, 1)]
fits = {o: ARIMA(train, order=o, trend="t").fit() for o in cands}
for o, r in fits.items():
    print(o, "AIC =", round(r.aic, 1))
order = min(fits, key=lambda o: fits[o].aic)
res = fits[order]
print("Chosen order:", order, "| phi_1 =", round(res.params.get("ar.L1", float("nan")), 2))
print("Ljung-Box p (lag 10):", round(acorr_ljungbox(res.resid.iloc[1:], lags=[10])["lb_pvalue"].iloc[0], 3))

# 2) Rolling-origin backtest, horizon 3 days
h, arima_err, naive_err = 3, [], []
for cutoff in range(240, n - h + 1, 3):
    fit = ARIMA(y.iloc[:cutoff], order=order, trend="t").fit()
    fc = fit.forecast(h)
    actual = y.iloc[cutoff:cutoff + h].values
    arima_err.append(np.mean(np.abs(actual - fc.values)))
    naive_err.append(np.mean(np.abs(actual - y.iloc[cutoff - 1])))
print(f"Backtest MAE  ARIMA = {np.mean(arima_err):.2f}   naive = {np.mean(naive_err):.2f}")
print("80% interval for next day:", res.get_forecast(1).conf_int(alpha=0.2).round(1).values[0])`,
    output: 'Prints AIC for five candidate orders (AIC picks a low-order AR model such as (2,1,0), close to the true AR(1) dynamics), a Ljung-Box p-value around 0.4 (residuals look like white noise), a rolling-origin 3-day backtest where ARIMA beats naive (MAE ≈ 6.8 vs 7.8), and an 80% interval for the next day.',
    pitfalls: [
      'Fitting on a non-stationary series with d = 0 (forecasts look sensible but intervals are wrong).',
      'Choosing p and q by test-set error instead of AIC + residual checks — leaks test information.',
      'Ignoring residual autocorrelation — means structure is left unmodelled.',
      'Expecting ARIMA to capture weekly seasonality — use SARIMA.',
    ],
    related: ['stationarity', 'sarima', 'exponential-smoothing', 'naive-forecast', 'time-series-forecasting', 'time-series-split'],
    next: ['sarima', 'mae'],
    nextText: 'Add seasonal terms and external regressors with SARIMA/SARIMAX, then compare models in a backtest using MAE/MAPE.',
    advanced: 'ARIMA is a linear state-space model, estimated with the Kalman filter in statsmodels. Exact likelihood handles missing values naturally. Every stationary ARMA model has an infinite-MA representation, which is how forecast variance (and hence widening intervals) is computed.',
    mathConcepts: ['mle', 'hypothesis-testing', 'correlation', 'loss-functions'],
    algo: {
      tasks: ['forecasting'],
      family: 'time-series',
      principle: 'Linear regression of the differenced series on its own lags (AR) and on lagged forecast errors (MA).',
      dataTypes: 'Univariate numeric series at regular intervals',
      dataRequirements: 'Typically 50–100+ observations; more for higher orders',
      scaling: 'not-needed',
      scalingNote: 'Coefficients adapt to units; log/Box-Cox helps when variance grows with level.',
      assumptions: ['Series is stationary after d differences', 'Linear dependence on past values and errors', 'Residuals are white noise with constant variance', 'Parameters constant over time'],
      hyperparams: [
        ['p', 'Number of autoregressive lags'],
        ['d', 'Number of differences to reach stationarity (usually 0–1, rarely 2)'],
        ['q', 'Number of lagged error (moving-average) terms'],
        ['trend', 'Constant / drift term'],
      ],
      complexity: 'Training O(n·(p+q)²) per likelihood evaluation × optimiser iterations; prediction O(h·(p+q))',
      overfitting: 'Moderate with high p/q — use AIC/BIC and keep orders small (≤ 3).',
      evaluation: 'AIC/BIC for order selection; rolling-origin backtest with MAE / RMSE / MAPE; Ljung-Box on residuals',
      trainSpeed: 3, predictSpeed: 5, interpretability: 4,
      library: 'statsmodels.tsa.arima.model.ARIMA; pmdarima.auto_arima',
    },
  },

  sarima: {
    summary: 'Seasonal ARIMA adds seasonal AR/MA/differencing terms (P,D,Q,s); SARIMAX additionally uses external regressors such as price, promotions or holidays.',
    simple: 'SARIMA is ARIMA with a second, seasonal copy of itself: besides "yesterday", it also looks at "same day last week" (or same month last year). SARIMAX adds an X — known outside factors like "is there a promotion?" or "price this week" — so the model can explain spikes instead of treating them as noise.',
    why: 'Real demand has repeating calendar cycles and is pushed around by business levers. Plain ARIMA misses the cycle; ETS cannot use levers. SARIMAX handles both in one statistically principled model and still gives prediction intervals, making it a strong single-series forecasting tool.',
    how: [
      'Identify the season length s (7 for daily data with a weekly pattern, 12 for monthly data).',
      'Choose differencing: d ordinary and D seasonal differences (usually D = 1 if a strong seasonal pattern persists) — verify with ADF.',
      'Look at ACF/PACF at seasonal lags (s, 2s, …) to suggest P and Q, and at small lags for p and q.',
      'Add exogenous regressors (X): promotions, price, holiday flags. Their FUTURE values must be known (or forecast) at prediction time.',
      'Fit SARIMAX(p,d,q)(P,D,Q,s) by maximum likelihood; compare candidates by AIC.',
      'Check residuals for remaining autocorrelation (Ljung-Box) and inspect regressor coefficients for sense (promotion effect positive?).',
      'Forecast by supplying the future exog values; evaluate with a rolling-origin backtest.',
    ],
    whenToUse: [
      'A single or modest number of seasonal series',
      'Known drivers (planned promotions, holidays, prices) whose effect you want to quantify',
      'Need interpretable effect estimates and prediction intervals',
    ],
    whenToAvoid: [
      'Long seasonal periods such as s = 365 on daily data (very slow and unstable — use Fourier terms as exog, Prophet or ML)',
      'Multiple seasonalities',
      'Hundreds of thousands of series (fitting cost adds up)',
      'Regressors whose future values are unknown at forecast time',
    ],
    pros: ['Handles seasonality and external drivers together', 'Interpretable regressor coefficients (e.g. promotion uplift in units)', 'Prediction intervals', 'Mature implementation in statsmodels'],
    cons: ['Many orders to choose; fitting can be slow and fail to converge', 'Linear effects only', 'One seasonal period', 'Needs future values of regressors'],
    math: {
      formulas: [
        { label: 'SARIMA(p,d,q)(P,D,Q)ₛ', tex: String.raw`\phi_p(B)\,\Phi_P(B^s)\,(1-B)^d(1-B^s)^D\,y_t = \theta_q(B)\,\Theta_Q(B^s)\,\varepsilon_t` },
        { label: 'SARIMAX: regression with SARIMA errors', tex: String.raw`y_t = \beta^\top x_t + \eta_t,\qquad \eta_t \sim \text{SARIMA}(p,d,q)(P,D,Q)_s` },
      ],
      symbols: [
        [String.raw`\phi_p(B)`, 'non-seasonal AR polynomial 1 − φ₁B − … − φₚBᵖ'],
        [String.raw`\Phi_P(B^s)`, 'seasonal AR polynomial in Bˢ (lags s, 2s, …)'],
        [String.raw`\theta_q,\ \Theta_Q`, 'non-seasonal and seasonal MA polynomials'],
        [String.raw`x_t`, 'exogenous regressors at time t (promotion, price, holiday)'],
        [String.raw`\beta`, 'regressor effects'],
      ],
      notes: 'The seasonal polynomials multiply the non-seasonal ones, so e.g. AR(1)×SAR(1) also creates an interaction at lag s+1.',
    },
    example: 'An FMCG brand forecasts daily sales of a 1-litre edible-oil pack at a Delhi hypermarket for the next 2 weeks. Sales peak on weekends and jump ~40% when on promotion. SARIMAX(1,0,1)(1,1,1,7) with a promotion flag as exog estimates the promotion uplift at +58 units/day and reduces MAPE from 21% (seasonal-naive) to 11%; the marketing team uses the uplift estimate to evaluate campaign ROI.',
    code: String.raw`import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_percentage_error

rng = np.random.default_rng(42)
n = 245
idx = pd.date_range("2024-01-01", periods=n, freq="D")
weekly = np.array([0, -10, -12, -8, 5, 25, 30])[idx.dayofweek]
promo = (rng.random(n) < 0.15).astype(int)
y = pd.Series(150 + 0.1 * np.arange(n) + weekly + 60 * promo + rng.normal(0, 6, n), index=idx)
X = pd.DataFrame({"promo": promo}, index=idx)

train_y, test_y = y.iloc[:-14], y.iloc[-14:]
train_X, test_X = X.iloc[:-14], X.iloc[-14:]
res = SARIMAX(train_y, exog=train_X, order=(1, 0, 1),
              seasonal_order=(1, 1, 1, 7), trend="c").fit(disp=False)
print("Estimated promotion uplift:", round(res.params["promo"], 1), "units/day")
fc = res.get_forecast(14, exog=test_X).predicted_mean
print("SARIMAX MAPE        :", round(100 * mean_absolute_percentage_error(test_y, fc), 1), "%")
snaive = np.tile(train_y.iloc[-7:].values, 2)
print("Seasonal-naive MAPE :", round(100 * mean_absolute_percentage_error(test_y, snaive), 1), "%")`,
    output: 'Recovers a promotion uplift close to the true 60 units/day and shows SARIMAX MAPE (about 2%) far below seasonal-naive MAPE (about 18%), because the naive method cannot anticipate promotions.',
    pitfalls: [
      'Using regressors whose future values you will not know at forecast time (e.g. actual footfall) — the backtest looks great but production fails.',
      'Setting s = 365 on daily data — extremely slow; use Fourier terms as exog instead.',
      'Forgetting that statsmodels needs the exog for the forecast horizon (`get_forecast(h, exog=...)`).',
      'Ignoring convergence warnings; try simpler orders or different starting values.',
    ],
    related: ['arima', 'stationarity', 'exponential-smoothing', 'prophet', 'holiday-features', 'ml-forecasting'],
    next: ['mape', 'ml-forecasting'],
    nextText: 'Evaluate with MAPE/MAE in a backtest; if you have many series and rich features, compare against ML forecasting.',
    mathConcepts: ['mle', 'hypothesis-testing', 'correlation', 'loss-functions'],
    algo: {
      tasks: ['forecasting'],
      family: 'time-series',
      principle: 'ARIMA with additional AR/MA/differencing at the seasonal lag, plus linear regression on exogenous drivers.',
      dataTypes: 'Univariate numeric target + optional numeric/binary exogenous regressors known in advance',
      dataRequirements: 'At least 3–4 full seasons (e.g. 4+ weeks for s = 7, 4+ years for monthly s = 12)',
      scaling: 'recommended',
      scalingNote: 'Scaling exogenous regressors helps the optimiser converge; target can stay in original units.',
      assumptions: ['Stationary after ordinary + seasonal differencing', 'Linear effects of regressors', 'Single fixed seasonal period', 'White-noise residuals'],
      hyperparams: [
        ['p, d, q', 'Non-seasonal AR order, differences, MA order'],
        ['P, D, Q', 'Seasonal AR order, seasonal differences, seasonal MA order'],
        ['s', 'Season length (7 for daily-weekly, 12 for monthly-yearly)'],
        ['exog', 'Set of external regressors (promo, price, holidays, Fourier terms)'],
        ['trend', 'Constant / linear trend term'],
      ],
      complexity: 'Training roughly O(n·k²) per likelihood evaluation, k ≈ p + sP + q + sQ state size; grows quickly with s',
      overfitting: 'Moderate — many order combinations; select by AIC and validate out of time.',
      evaluation: 'Rolling-origin backtest with MAE / RMSE / MAPE; AIC for order selection; Ljung-Box on residuals',
      trainSpeed: 2, predictSpeed: 4, interpretability: 4,
      library: 'statsmodels.tsa.statespace.sarimax.SARIMAX',
    },
  },

  prophet: {
    summary: 'Meta\'s additive forecasting model: piecewise-linear trend + Fourier seasonalities + holiday effects, designed for business daily data with minimal tuning.',
    simple: 'Prophet treats a series as "trend + yearly pattern + weekly pattern + holiday bumps + noise" and fits each part like a regression curve. You give it a table with a date column and a value column, optionally a list of holidays like Diwali and Holi, and it returns forecasts with uncertainty bands — no stationarity tests or ACF plots required.',
    why: 'Analysts in business teams need decent forecasts for hundreds of daily metrics without becoming ARIMA experts. Prophet handles multiple seasonalities, holidays, missing dates and trend changes automatically, and its components are easy to plot and explain to managers.',
    how: [
      'Prepare a DataFrame with columns `ds` (date) and `y` (value).',
      'Trend g(t): a piecewise-linear (or logistic, with a capacity cap) line whose slope can change at many candidate changepoints; a sparse prior keeps most changes near zero.',
      'Seasonality s(t): yearly and weekly patterns modelled with Fourier series (sums of sines and cosines); daily seasonality for sub-daily data.',
      'Holidays h(t): a dummy effect for each holiday date (and optional window around it, e.g. 2 days before Diwali).',
      'Extra regressors (price, promo) can be added with `add_regressor`.',
      'Fit all components together as one regression (MAP estimation via Stan).',
      'Forecast with `make_future_dataframe`; uncertainty intervals come from simulating future trend changes plus noise.',
      'Evaluate with the built-in rolling-origin `cross_validation(initial, period, horizon)` and `performance_metrics`.',
    ],
    whenToUse: [
      'Daily (or sub-daily) business metrics with strong weekly + yearly seasonality and holidays',
      'Many series to forecast quickly by analysts with limited time-series expertise',
      'Need to explain forecasts via component plots (trend, weekly, yearly, holiday)',
    ],
    whenToAvoid: [
      'Short series (< 1 year of daily data) where yearly seasonality cannot be learned',
      'Series driven mainly by short-term autocorrelation (ARIMA / ML lags do better)',
      'When accuracy is paramount on many related series — global gradient-boosting models usually beat Prophet',
      'Environments where installing Stan/cmdstan is difficult',
    ],
    pros: ['Very little tuning; robust to missing data and outliers', 'Built-in holiday and multiple seasonality support', 'Interpretable component plots', 'Built-in time-series cross-validation'],
    cons: ['Often less accurate than tuned ETS/ARIMA or ML in benchmarks', 'Ignores autocorrelation in residuals', 'Trend extrapolation can be unrealistic', 'Heavier dependency (Stan backend)'],
    math: {
      formulas: [
        { label: 'Additive model', tex: String.raw`y(t) = g(t) + s(t) + h(t) + \varepsilon_t` },
        { label: 'Fourier seasonality', tex: String.raw`s(t) = \sum_{n=1}^{N}\Big(a_n\cos\frac{2\pi n t}{P} + b_n\sin\frac{2\pi n t}{P}\Big)` },
        { label: 'Piecewise-linear trend', tex: String.raw`g(t) = \big(k + a(t)^\top\delta\big)\,t + \big(m + a(t)^\top\gamma\big)` },
      ],
      symbols: [
        ['P', 'period of the seasonality (7 days weekly, 365.25 yearly)'],
        ['N', 'Fourier order — higher = wigglier seasonal curve'],
        [String.raw`\delta`, 'slope changes at changepoints, with Laplace prior scale = changepoint_prior_scale'],
        ['a(t)', 'indicator vector of which changepoints are before time t'],
        ['h(t)', 'sum of holiday effects active at t'],
      ],
      notes: 'γ adjusts offsets so the trend is continuous at each changepoint.',
    },
    example: 'A food-delivery startup in Hyderabad forecasts daily orders for the next 60 days to plan rider hiring. Orders show weekend peaks, a yearly monsoon bump and large spikes on IPL final days and New Year\'s Eve. Prophet with an Indian holiday table and custom "IPL final" events achieves MAPE of 9% in rolling cross-validation versus 15% for seasonal-naive, and the component plot convinces operations managers.',
    code: String.raw`import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

rng = np.random.default_rng(42)
ds = pd.date_range("2022-01-01", periods=3 * 365, freq="D")
t = np.arange(len(ds))
y = (500 + 0.3 * t + 40 * np.sin(2 * np.pi * t / 365.25)
     + np.array([0, -20, -25, -15, 10, 50, 60])[ds.dayofweek] + rng.normal(0, 15, len(ds)))
df = pd.DataFrame({"ds": ds, "y": y})

holidays = pd.DataFrame({
    "holiday": "diwali",
    "ds": pd.to_datetime(["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20"]),
    "lower_window": -2, "upper_window": 1,
})
m = Prophet(holidays=holidays, changepoint_prior_scale=0.05,
            seasonality_mode="additive", yearly_seasonality=True, weekly_seasonality=True)
m.fit(df)
future = m.make_future_dataframe(periods=30)
forecast = m.predict(future)
print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(3))

cv = cross_validation(m, initial="730 days", period="30 days", horizon="30 days")
print(performance_metrics(cv)[["horizon", "mae", "mape"]].tail(3))`,
    output: 'Prints the last three forecast rows with 80% uncertainty bounds, then rolling-origin cross-validation MAE and MAPE by horizon (requires the `prophet` package; not executed in this site\'s checks).',
    pitfalls: [
      'Leaving changepoint_prior_scale at default when the trend is clearly too flexible (overfits) or too rigid (underfits) — tune it with cross_validation.',
      'Forgetting to add country/festival holidays; Indian demand is heavily festival-driven and dates move each year.',
      'Assuming Prophet is always more accurate — always compare with a seasonal-naive baseline.',
      'Logistic growth without setting a sensible `cap` column.',
    ],
    related: ['exponential-smoothing', 'sarima', 'holiday-features', 'seasonal-features', 'cyclical-encoding', 'time-series-forecasting'],
    next: ['mape', 'hyperparameter-tuning'],
    nextText: 'Tune changepoint_prior_scale and seasonality_prior_scale with Prophet\'s rolling cross-validation, judging by MAPE/MAE.',
    mathConcepts: ['map-estimation', 'functions', 'loss-functions'],
    algo: {
      tasks: ['forecasting'],
      family: 'time-series',
      principle: 'Fit an additive regression of trend (with changepoints) + Fourier seasonalities + holiday dummies on time.',
      dataTypes: 'Dated numeric series (ds, y); optional numeric regressors known in the future',
      dataRequirements: 'Ideally 1–2+ years of daily data to learn yearly seasonality; tolerates gaps',
      scaling: 'not-needed',
      scalingNote: 'Prophet rescales y internally; extra regressors are standardised by default.',
      assumptions: ['Components add (or multiply in multiplicative mode)', 'Seasonal shapes are stable', 'Future trend changes resemble past ones', 'Residuals treated as independent'],
      hyperparams: [
        ['changepoint_prior_scale', 'Trend flexibility (default 0.05; higher = more wiggly trend)'],
        ['seasonality_prior_scale', 'Strength of seasonal components (default 10)'],
        ['holidays_prior_scale', 'Strength of holiday effects'],
        ['seasonality_mode', 'additive or multiplicative'],
        ['yearly/weekly/daily_seasonality, fourier_order', 'Which seasonalities and how flexible'],
        ['growth', 'linear, logistic (with cap) or flat'],
      ],
      complexity: 'Training roughly O(n·k) per optimiser iteration (k = number of features); fast for a few thousand points',
      overfitting: 'Moderate — high changepoint_prior_scale or Fourier order chases noise; tune with cross_validation.',
      evaluation: 'prophet.diagnostics.cross_validation (rolling origin) + performance_metrics: MAE, RMSE, MAPE, coverage',
      trainSpeed: 3, predictSpeed: 4, interpretability: 4,
      library: 'prophet.Prophet',
    },
  },

  'ml-forecasting': {
    summary: 'Turns forecasting into supervised regression: build lag, rolling and calendar features with shift() (no leakage) and train gradient boosting, validated with TimeSeriesSplit.',
    simple: 'Instead of a special time-series model, you build a table where each row is a day and the columns are "sales yesterday", "sales same day last week", "average of the last 7 days", "is it a weekend", "is there a promotion", and the target is today\'s sales. Then any regressor — usually LightGBM — learns from it. The golden rule: features may only use information available before the moment you predict.',
    why: 'Real retail forecasting involves thousands of products, prices, promotions, weather and holidays that interact non-linearly. Classical models fit one series at a time and struggle with many drivers. A single "global" gradient-boosting model trained on all series learns shared patterns, uses any feature you can engineer, and has won most recent forecasting competitions (e.g. M5 Walmart).',
    how: [
      'Sort data by series and date; make sure every date exists (fill missing days with 0 sales if appropriate).',
      'Create lag features with `groupby(series).shift(k)`: e.g. lag 1, 7, 14, 28. Shifting guarantees each row only sees the past.',
      'Create rolling statistics on the SHIFTED series: `shift(1).rolling(7).mean()`, rolling std, rolling max — never include the current value.',
      'Add calendar features (weekday, month, holiday flags, days to Diwali) and known-in-advance drivers (planned price, promotion).',
      'Drop the first rows whose lags are NaN; do not shuffle.',
      'Validate with `TimeSeriesSplit` (expanding window): each fold trains on the past and tests on the next block. Compare with seasonal-naive on the same folds.',
      'For multi-step horizons, either use lags ≥ horizon (direct approach — lag 7+ for a 7-day forecast), train one model per horizon, or forecast recursively feeding predictions back as lags.',
      'Retrain regularly; monitor drift because relationships (price elasticity, trends) change.',
    ],
    whenToUse: [
      'Many related series (SKUs × stores) that can share one global model',
      'Rich external features: price, promotions, weather, events, product attributes',
      'Non-linear effects and interactions (promo × weekend × category)',
      'Enough history to compute lags and still have thousands of training rows',
    ],
    whenToAvoid: [
      'A single short series (a few hundred points) — ETS/ARIMA are simpler and often better',
      'Strong long-term trend that must be extrapolated — trees cannot predict beyond the range seen in training (model differences or detrend first)',
      'You need well-calibrated prediction intervals without extra work (use quantile loss or conformal methods)',
    ],
    pros: ['Uses any feature, captures non-linearities and interactions', 'One global model for thousands of series', 'State-of-the-art accuracy in retail competitions', 'Familiar scikit-learn workflow and tooling (SHAP, Optuna)'],
    cons: ['Feature engineering effort and high leakage risk', 'Trees do not extrapolate trends', 'Multi-step forecasting needs a strategy (direct/recursive)', 'No intervals by default'],
    math: {
      formulas: [
        { label: 'Supervised framing', tex: String.raw`\hat y_{i,t} = f\big(y_{i,t-1},\,y_{i,t-7},\,\overline{y}_{i,t-7:t-1},\,x_{i,t},\,\text{calendar}_t\big)` },
        { label: 'Leak-free rolling mean', tex: String.raw`\overline{y}_{t-7:t-1} = \frac{1}{7}\sum_{k=1}^{7} y_{t-k}` },
      ],
      symbols: [
        ['i', 'series index (SKU × store)'],
        ['f', 'gradient-boosted tree ensemble'],
        [String.raw`x_{i,t}`, 'known-in-advance drivers (price, promotion)'],
      ],
      notes: 'Every input must be computable at prediction time; the window ends at t − 1, which is what shift(1) enforces.',
    },
    example: 'A supermarket chain in Mumbai forecasts next-week daily sales for 500 SKUs in 20 stores (10,000 series). A single LightGBM model with lags 7/14/28, 7- and 28-day rolling means (shifted), price, promo flag, weekday and festival features is trained on 2 years of data. In a 5-fold TimeSeriesSplit backtest it achieves MAE 4.1 units versus 6.3 for seasonal-naive, reducing wastage of perishables by ₹18 lakh per month.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor  # LightGBM works the same way

rng = np.random.default_rng(42)
idx = pd.date_range("2023-01-01", periods=600, freq="D")
weekly = np.array([0, -10, -12, -8, 5, 25, 30])[idx.dayofweek]
promo = (rng.random(600) < 0.1).astype(int)
price = 100 - 10 * promo + rng.normal(0, 2, 600)
sales = 200 + 0.05 * np.arange(600) + weekly + 50 * promo + rng.normal(0, 8, 600)
df = pd.DataFrame({"sales": sales, "promo": promo, "price": price}, index=idx)

# Leak-free features: lags >= 7 so we can forecast a full week ahead (direct approach)
for lag in [7, 14, 28]:
    df[f"lag_{lag}"] = df["sales"].shift(lag)
df["roll_mean_7"] = df["sales"].shift(7).rolling(7).mean()
df["roll_std_28"] = df["sales"].shift(7).rolling(28).std()
df["dow"] = df.index.dayofweek
df["month"] = df.index.month
df = df.dropna()

X, y = df.drop(columns="sales"), df["sales"]
tscv = TimeSeriesSplit(n_splits=5, test_size=28)
model_mae, naive_mae = [], []
for tr, te in tscv.split(X):
    model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)
    model.fit(X.iloc[tr], y.iloc[tr])
    model_mae.append(mean_absolute_error(y.iloc[te], model.predict(X.iloc[te])))
    naive_mae.append(mean_absolute_error(y.iloc[te], X["lag_7"].iloc[te]))
print("Fold MAEs (GBM):", np.round(model_mae, 2))
print(f"Mean MAE  GBM = {np.mean(model_mae):.2f}   seasonal-naive = {np.mean(naive_mae):.2f}")`,
    output: 'Prints per-fold MAE of the gradient-boosting model across 5 TimeSeriesSplit folds and the mean MAE versus seasonal-naive (lag 7); the model is clearly better (about 8 vs 15) because it uses promotions and calendar features.',
    pitfalls: [
      '`df["sales"].rolling(7).mean()` without shift — includes today\'s sales in its own feature (leakage).',
      'Using lag 1 features for a 7-day-ahead forecast — at prediction time yesterday\'s actual is unknown for days 2–7.',
      'Random K-Fold or shuffled splits instead of TimeSeriesSplit.',
      'Computing lags across series without `groupby(series)` — the first rows of a SKU get the previous SKU\'s values.',
      'Expecting trees to extrapolate a growing trend — predict differences or ratios, or detrend.',
    ],
    related: ['lag-features', 'rolling-window-features', 'time-series-split', 'lightgbm', 'hist-gradient-boosting', 'data-leakage', 'naive-forecast'],
    next: ['time-series-split', 'hyperparameter-tuning', 'mae'],
    nextText: 'Tune the booster inside TimeSeriesSplit and report MAE/MAPE against the seasonal-naive baseline.',
    advanced: 'For multi-step forecasting: the direct strategy trains one model per horizon (or restricts lags to ≥ horizon); the recursive strategy feeds predictions back as lags, which accumulates error; DirRec hybrids exist. Intermittent demand benefits from Tweedie or Poisson objectives in LightGBM. Quantile objectives give prediction intervals for safety-stock planning.',
    mathConcepts: ['gradient-descent', 'loss-functions', 'empirical-risk-minimization', 'bias-variance-tradeoff'],
    algo: {
      tasks: ['forecasting', 'regression'],
      family: 'ensemble',
      principle: 'Reframe forecasting as tabular regression on leak-free lag/rolling/calendar features and fit gradient-boosted trees.',
      dataTypes: 'Numeric target plus lags, rolling stats, calendar, categorical IDs, prices, promotions',
      dataRequirements: 'Thousands of rows after dropping lag warm-up; ideally many series or long history',
      scaling: 'not-needed',
      scalingNote: 'Trees split on thresholds; but normalising targets across series of very different size (e.g. dividing by series mean) helps a global model.',
      assumptions: ['Relationships between lags/drivers and target are stable over time', 'Features are available at prediction time', 'Future target stays within the training range (trees do not extrapolate)'],
      hyperparams: [
        ['lags / windows', 'Which lag steps and rolling window lengths to use (must respect the horizon)'],
        ['learning_rate, n_estimators / max_iter', 'Boosting step size and number of trees'],
        ['num_leaves / max_depth', 'Tree complexity'],
        ['min_child_samples / min_samples_leaf', 'Regularises leaves'],
        ['objective', 'L2, L1, Tweedie/Poisson for counts, quantile for intervals'],
      ],
      complexity: 'Training O(n·p·log n) per tree (histogram methods ~O(n·p)); prediction O(trees·depth)',
      overfitting: 'Moderate-high with leaky or too many features; control with early stopping, leaf constraints and out-of-time validation.',
      evaluation: 'TimeSeriesSplit / rolling-origin backtest with MAE, RMSE, MAPE/WAPE; always compare with seasonal-naive',
      trainSpeed: 4, predictSpeed: 4, interpretability: 3,
      library: 'lightgbm.LGBMRegressor; sklearn.ensemble.HistGradientBoostingRegressor; sklearn.model_selection.TimeSeriesSplit',
    },
  },
};
