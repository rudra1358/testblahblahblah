// Stage 3 — C. Datetime data: parsing, calendar features, cyclical encoding, lags and rolling windows.
export default {
  's3-datetime': {
    summary: 'Turn raw timestamps into features a model can learn from: calendar parts, holidays, durations, cyclical encodings, lags and rolling windows.',
    simple: 'A timestamp like "2024-10-31 19:45" is not useful to a model as is — it is just a growing number. But hidden inside it are things that drive behaviour: hour of day, weekday, festival season, how long since the last purchase. This section shows how to parse dates correctly and extract those signals without peeking into the future.',
    why: 'Most business data is time-stamped, and time patterns (weekends, month-end salaries, Diwali, monsoon) are often the strongest predictors. Done badly, datetime features either miss these patterns or leak future information — for example a rolling average that includes the day you are trying to predict.',
    how: [
      'Parse strings into real datetime values with an explicit format.',
      'Extract calendar components (year, month, day, hour, weekday, quarter) and flags (weekend, holiday).',
      'Compute durations between events (tenure, days since last order).',
      'Encode repeating cycles (hour, month) with sin/cos so the end wraps around to the start.',
      'For forecasting, build lag and rolling features using only past values.',
    ],
    example: 'A Delhi cloud-kitchen chain predicting hourly orders turns `order_time` into hour, weekday, is_weekend, is_holiday, sin/cos of hour, orders in the same hour last week (lag) and the 7-day rolling mean — together explaining most of the variation in demand.',
    related: ['datetime-features', 'time-series-forecasting', 'time-based-split', 'data-leakage', 'data-type-conversion'],
    next: ['date-parsing'],
    nextText: 'Everything starts with converting strings into proper datetime values.',
  },

  'date-parsing': {
    summary: 'Convert date strings into real datetime values with an explicit format, timezone and error handling, so every later feature is correct.',
    simple: 'Dates often arrive as text: "05/03/2024", "2024-03-05T14:00:00Z", "5 Mar 24". Date parsing converts that text into a proper datetime type that pandas can do arithmetic on. The key danger is ambiguity — "05/03/2024" is 5 March in India but 3 May in the US.',
    why: 'If dates stay as strings you cannot sort, subtract or extract the weekday. If they are parsed with the wrong day/month order, every feature built from them is silently wrong — and nothing crashes, because 05/03 is a valid date either way. Mixed formats and timezones (UTC from a server, IST from a POS terminal) cause similar silent errors.',
    how: [
      'Inspect a sample of raw values and identify the format(s) used.',
      'Parse with an explicit format: `pd.to_datetime(s, format="%d/%m/%Y")`, or `dayfirst=True` for Indian-style dates.',
      'Use `errors="coerce"` so unparseable values become `NaT` (not-a-time) instead of crashing, then count and investigate them.',
      'For Unix timestamps use `pd.to_datetime(s, unit="s")`.',
      'Standardise timezones: `utc=True` when parsing, then `.dt.tz_convert("Asia/Kolkata")` for local-time features like hour of day.',
      'Sanity-check the result: min/max dates, no dates in the future, no 1970-01-01 placeholders.',
    ],
    whenToUse: [
      'Any column holding dates or times as text or numbers',
      'Before extracting calendar features, durations, lags or doing a time-based split',
      'When combining data from systems in different countries or timezones',
    ],
    whenToAvoid: [
      'The column is already a proper `datetime64` dtype (check `df.dtypes`)',
      'The "date" is really a category like a fiscal-year label ("FY24") — map it explicitly instead',
    ],
    pros: [
      'Unlocks all datetime arithmetic and feature extraction',
      'Explicit formats are fast and catch bad data early',
      'Timezone-aware values prevent off-by-hours bugs',
    ],
    cons: [
      'Ambiguous formats need domain knowledge to resolve',
      'Mixed-format columns may need several parsing passes',
      'Coerced `NaT` values must be handled like missing data',
    ],
    example: 'A Chennai retailer merges POS exports (`05/03/2024`, day-first, IST) with web orders (`2024-03-05T08:30:00Z`, UTC). Parsing the POS file with the default month-first rule shifted 40% of March sales into May and made the festive peak look two months late. Explicit `format="%d/%m/%Y"` plus UTC→IST conversion fixed it.',
    code: String.raw`import pandas as pd

pos = pd.Series(["05/03/2024", "28/02/2024", "31/04/2024", "not a date"])
parsed = pd.to_datetime(pos, format="%d/%m/%Y", errors="coerce")
print(pd.DataFrame({"raw": pos, "parsed": parsed}))
print("Unparseable rows:", parsed.isna().sum())

web = pd.Series(["2024-03-05T08:30:00Z", "2024-03-05T20:15:00Z"])
utc = pd.to_datetime(web, utc=True)
ist = utc.dt.tz_convert("Asia/Kolkata")
print(pd.DataFrame({"utc_hour": utc.dt.hour, "ist_hour": ist.dt.hour}))

unix = pd.to_datetime(pd.Series([1709627400]), unit="s")
print("From Unix seconds:", unix.iloc[0])`,
    output: '"05/03/2024" correctly becomes 5 March 2024; "31/04/2024" (April has 30 days) and "not a date" become NaT, so 2 unparseable rows are reported. The UTC hours 8 and 20 become 14 and 1 in IST (+5:30, the 20:15 order lands after midnight). The Unix timestamp converts to 2024-03-05 08:30:00.',
    pitfalls: [
      'Letting pandas guess the format on Indian dd/mm data — days ≤ 12 get swapped with months silently.',
      'Extracting "hour of day" from UTC timestamps for Indian customers (off by 5.5 hours).',
      'Ignoring `NaT` values produced by `errors="coerce"`.',
      'Placeholder dates like 1900-01-01 or 1970-01-01 left in as real values.',
    ],
    related: ['data-type-conversion', 'datetime-features', 'invalid-records', 'datetime-components', 'time-differences'],
    next: ['datetime-components', 'time-differences'],
    nextText: 'With clean datetime values you can extract calendar parts and compute durations.',
  },

  'datetime-components': {
    summary: 'Extract year, month, day, hour, minute, day-of-year and week number from a timestamp as separate numeric features.',
    simple: 'A model cannot "see" that 2024-12-24 is late December, but it can use `month = 12` and `day = 24`. Extracting components splits a timestamp into simple numbers that line up with real-world patterns: busy hours, month-end salary days, year-on-year growth.',
    why: 'Behaviour follows the calendar: food orders peak at 1 pm and 8 pm, ATM withdrawals spike on the 1st of the month, and sales grow year on year. A raw timestamp (or its integer value) mixes all of these into one ever-increasing number; components let the model learn each pattern separately.',
    how: [
      'Make sure the column is `datetime64` (see date parsing) and in the right timezone.',
      'Use the `.dt` accessor: `.dt.year`, `.dt.month`, `.dt.day`, `.dt.hour`, `.dt.minute`, `.dt.dayofyear`.',
      'Week number: `.dt.isocalendar().week` (ISO weeks, Monday start).',
      'Add business-specific flags like `is_month_start`, `is_month_end` or "days to month end".',
      'Decide how each component should be encoded: as a number (trees), one-hot (linear models with few levels), or sin/cos (cyclical).',
      'Drop components that never vary in your data (e.g. year when you only have one year).',
    ],
    whenToUse: [
      'Any prediction where behaviour depends on time of day, day of month or month of year',
      'Tree models, which can split directly on hour or month',
      'As a first step before cyclical encoding or holiday flags',
    ],
    whenToAvoid: [
      'Using `year` as a feature when the model must predict future years it has never seen (trees cannot extrapolate it)',
      'Very fine components (seconds, minutes) with no plausible relationship to the target — they add noise',
    ],
    pros: ['Simple, fast and interpretable', 'Captures many real business cycles', 'Works well with tree models out of the box'],
    cons: [
      'Treats cyclic values as linear (hour 23 looks far from hour 0) unless encoded cyclically',
      'Can create many weakly useful columns',
      'Year/trend features extrapolate poorly',
    ],
    example: 'A Mumbai bank forecasting ATM cash demand extracts `day` and `is_month_start`. Withdrawals on days 1–3 average ₹18 lakh per ATM versus ₹11 lakh mid-month, a salary-day effect the model could not see from the raw timestamp.',
    code: String.raw`import pandas as pd

ts = pd.to_datetime(pd.Series([
    "2024-01-01 09:15", "2024-03-31 23:50", "2024-07-15 13:05", "2024-12-25 20:30"]))
feat = pd.DataFrame({
    "timestamp": ts,
    "year": ts.dt.year,
    "month": ts.dt.month,
    "day": ts.dt.day,
    "hour": ts.dt.hour,
    "day_of_year": ts.dt.dayofyear,
    "iso_week": ts.dt.isocalendar().week.astype(int),
    "is_month_start": ts.dt.is_month_start,
    "is_month_end": ts.dt.is_month_end,
    "days_to_month_end": (ts.dt.days_in_month - ts.dt.day),
})
print(feat.to_string(index=False))`,
    output: 'One row per timestamp with each component in its own column. For example, 2024-03-31 23:50 has month 3, hour 23, day_of_year 91, is_month_end True and days_to_month_end 0; 2024-01-01 has is_month_start True and ISO week 1.',
    pitfalls: [
      'Extracting components before converting to local time.',
      'Feeding `month` (1–12) to a linear model as a plain number — it assumes December is "12 times" January; one-hot or sin/cos it.',
      'Keeping `year` and expecting a tree model to extrapolate growth into next year.',
    ],
    related: ['date-parsing', 'cyclical-encoding', 'weekday-weekend', 'quarter-features', 'seasonal-features'],
    next: ['weekday-weekend', 'cyclical-encoding'],
    nextText: 'Add day-of-week flags next, and decide whether cyclic components need sin/cos encoding.',
  },

  'weekday-weekend': {
    summary: 'Create day-of-week (0=Monday … 6=Sunday) and is_weekend features to capture weekly behaviour patterns.',
    simple: 'People behave differently on weekdays and weekends: office commutes on Monday, movie bookings on Saturday. The day-of-week feature tells the model which day it is; the weekend flag is a simple yes/no shortcut for the most common pattern.',
    why: 'Weekly cycles are among the strongest patterns in business data — traffic, sales, call-centre volume and fraud all have them. Without a weekday feature, a model has to infer this from noisy timestamps and usually cannot.',
    how: [
      'Get the weekday with `ts.dt.dayofweek` (Monday = 0, Sunday = 6) or the name with `ts.dt.day_name()`.',
      'Create `is_weekend = dayofweek >= 5` (Saturday/Sunday).',
      'Adapt to the business: a 6-day work week, Friday–Saturday weekends in some regions, or store-specific weekly offs.',
      'Encode weekday as categories (one-hot) for linear models or as sin/cos if neighbouring days behave similarly.',
      'Check with a simple group-by that the target really differs by weekday.',
    ],
    whenToUse: [
      'Retail, delivery, travel, energy, call centres — anything with a weekly rhythm',
      'Hourly or daily forecasting',
      'Fraud models (unusual activity at odd days/times)',
    ],
    whenToAvoid: [
      'Data aggregated to monthly or yearly level (weekday is meaningless)',
      'Processes that run identically every day (e.g. automated machine logs with no human schedule)',
    ],
    pros: ['Very cheap and usually highly predictive', 'Easy to explain to business users', 'Works with every model type'],
    cons: [
      'Generic weekend definition may not match the business',
      'Does not capture holidays falling on weekdays (add holiday flags)',
      'Integer weekday implies order for linear models unless encoded',
    ],
    example: 'A Bengaluru bike-taxi service sees 42,000 rides on an average Tuesday but 27,000 on Sunday, while weekend rides are 35% longer. Adding `dayofweek` and `is_weekend` cut daily demand forecast error (MAPE) from 14% to 8%.',
    code: String.raw`import numpy as np
import pandas as pd

dates = pd.date_range("2024-06-03", periods=14, freq="D")   # starts on a Monday
rng = np.random.default_rng(42)
rides = np.where(dates.dayofweek >= 5, 27000, 42000) + rng.normal(0, 1500, len(dates))
df = pd.DataFrame({"date": dates, "rides": rides.round()})

df["dayofweek"] = df["date"].dt.dayofweek
df["day_name"] = df["date"].dt.day_name()
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
print(df.head(7).to_string(index=False))
print("\nAverage rides by is_weekend:")
print(df.groupby("is_weekend")["rides"].mean().round())`,
    output: 'The first week shows Monday→0 … Sunday→6, with is_weekend = 1 only for Saturday and Sunday. The group-by prints about 42,000 rides for weekdays and 27,000 for weekends — confirming the flag carries a strong signal.',
    pitfalls: [
      'Assuming Sunday = 0 (that is the JavaScript / SQL convention in some systems); pandas uses Monday = 0.',
      'Computing weekday on UTC timestamps when late-night local events cross midnight.',
      'Hard-coding Saturday/Sunday when the business has a different weekly off.',
    ],
    related: ['datetime-components', 'holiday-features', 'cyclical-encoding', 'seasonal-features', 'time-series-forecasting'],
    next: ['holiday-features', 'quarter-features'],
    nextText: 'Holidays break the weekly pattern, so flag them next; quarters capture the slower business cycle.',
  },

  'quarter-features': {
    summary: 'Extract the calendar or fiscal quarter (Q1–Q4) to capture quarterly business cycles like targets, results and budgets.',
    simple: 'A quarter groups the year into four three-month blocks. Many business rhythms run quarterly — sales targets, earnings announcements, budget spending — so `quarter` is a coarse but useful time feature. In India the financial year starts in April, so fiscal Q1 is April–June.',
    why: 'Month-level features can be too fine for small datasets, and some effects really are quarterly: B2B deals close at quarter end, companies spend leftover budget in Q4 of the fiscal year (January–March in India). A quarter feature summarises this cleanly with only four levels.',
    how: [
      'Calendar quarter: `ts.dt.quarter` (Jan–Mar = 1).',
      'Fiscal quarter (April start): `ts.dt.to_period("Q-MAR").dt.quarter` — the fiscal year ends in March.',
      'Optionally add `is_quarter_end` / days to quarter end for end-of-quarter pushes.',
      'Encode as category (one-hot) for linear models, or as a number for trees.',
    ],
    whenToUse: [
      'B2B sales, enterprise software, finance and budgeting data',
      'Monthly or weekly data with quarter-end effects',
      'Small datasets where month is too granular',
    ],
    whenToAvoid: [
      'You already include month — quarter adds little for tree models',
      'Daily/hourly patterns dominate and quarter carries no extra signal',
    ],
    pros: ['Only four levels — robust on small data', 'Matches how businesses plan and report', 'Easy to compute for calendar or fiscal years'],
    cons: ['Coarse; hides month-level detail', 'Calendar vs fiscal confusion is common', 'Redundant with month in many models'],
    example: 'A Pune SaaS company selling to Indian enterprises sees 38% of annual deal value close in fiscal Q4 (January–March) as clients use remaining budgets. A `fiscal_quarter` feature lets the pipeline-conversion model learn that a March deal is far more likely to close.',
    code: String.raw`import pandas as pd

ts = pd.to_datetime(pd.Series(["2024-02-15", "2024-04-01", "2024-09-30", "2024-12-31"]))
df = pd.DataFrame({
    "date": ts,
    "calendar_q": ts.dt.quarter,
    "fiscal_q_india": ts.dt.to_period("Q-MAR").dt.quarter,
    "fiscal_year_label": ts.dt.to_period("Q-MAR").dt.qyear,
    "is_quarter_end": ts.dt.is_quarter_end,
})
print(df.to_string(index=False))`,
    output: 'February 15 is calendar Q1 but fiscal Q4 of FY2024; April 1 is calendar Q2 but fiscal Q1 of FY2025; September 30 and December 31 are flagged as quarter ends. `qyear` gives the fiscal year in which each date falls.',
    pitfalls: [
      'Using calendar quarters when the business plans by the Indian April–March fiscal year.',
      'Adding quarter, month and day-of-year all at once to a small linear model — highly redundant columns.',
    ],
    related: ['datetime-components', 'seasonal-features', 'weekday-weekend', 'domain-features'],
    next: ['seasonal-features'],
    nextText: 'Quarters are one kind of seasonality; seasonal features capture the broader yearly cycle.',
  },

  'holiday-features': {
    summary: 'Flag public holidays and festivals, plus distance to the next/previous holiday, to capture spikes and dips that calendars alone miss.',
    simple: 'Holidays change behaviour dramatically — shopping surges before Diwali, office traffic disappears on Republic Day, and bank transactions pause on bank holidays. Holiday features tell the model "today is special" and "a big day is coming in 3 days".',
    why: 'Holidays are rare events, so a model will not learn them from weekday or month alone; Diwali moves between October and November every year. Without holiday features, forecasts under-predict pre-festival peaks and over-predict holiday troughs, which is exactly when errors are most expensive (stock-outs, idle staff).',
    how: [
      'Build or obtain a holiday calendar for your region (national + state + business-specific events like sale days).',
      'Create `is_holiday` by checking whether each date is in the calendar.',
      'Add `days_to_next_holiday` and `days_since_last_holiday` to capture build-up and after-effects.',
      'Optionally add holiday type (national, regional, festival, sale) or a pre-holiday window flag (e.g. 7 days before Diwali).',
      'Make sure future holidays are known in advance — they are, which makes these safe for forecasting.',
      'The `holidays` Python package (`holidays.India(years=2024)`) can supply national dates; add festivals and state holidays yourself.',
    ],
    whenToUse: [
      'Retail, e-commerce, travel, logistics, banking and energy demand',
      'Daily or hourly forecasting',
      'Any domain with festival or sale-driven spikes',
    ],
    whenToAvoid: [
      'Monthly-aggregated data where holidays are averaged away (use "number of holidays in month" instead)',
      'Processes unaffected by human calendars',
    ],
    pros: ['Captures large, predictable spikes and dips', 'Known in advance, so safe for forecasting', 'Very interpretable'],
    cons: [
      'Calendars must be maintained per region and year',
      'Few examples per holiday — effects can be noisy',
      'Moving festivals need lunar-calendar dates',
    ],
    example: 'An online grocery in Kolkata sees orders jump from 12,000/day to 31,000/day in the 5 days before Durga Puja and fall to 7,000 on Dashami. Adding `is_holiday`, `days_to_next_holiday` and a `pre_festival_window` flag reduced festival-week forecast error from 35% to 11%.',
    code: String.raw`import numpy as np
import pandas as pd

holidays = pd.to_datetime(["2024-10-12", "2024-10-31", "2024-11-01", "2024-11-15"])  # Dussehra, Diwali...
dates = pd.Series(pd.date_range("2024-10-25", "2024-11-05", freq="D"))
df = pd.DataFrame({"date": dates})
df["is_holiday"] = df["date"].isin(holidays).astype(int)

hol = holidays.values
pos = np.searchsorted(hol, df["date"].values)          # index of next holiday (>= date)
next_h = pd.to_datetime(hol[np.minimum(pos, len(hol) - 1)])
prev_h = pd.to_datetime(hol[np.maximum(np.searchsorted(hol, df["date"].values, side="right") - 1, 0)])
df["days_to_next_holiday"] = (next_h - df["date"]).dt.days
df["days_since_last_holiday"] = (df["date"] - prev_h).dt.days
df["pre_festival_window"] = df["days_to_next_holiday"].between(1, 5).astype(int)
print(df.to_string(index=False))`,
    output: 'October 31 and November 1 are flagged as holidays (0 days to next). Dates from October 26–30 fall in the pre-festival window (1–5 days before Diwali), and days_since_last_holiday counts up from the previous holiday, giving the model both build-up and after-effect signals.',
    pitfalls: [
      'Using a single national calendar when state holidays (Pongal, Onam, Bihu) drive regional demand.',
      'Forgetting that festivals like Diwali and Eid move each year — never hard-code by month/day.',
      'Only flagging the holiday itself and missing the bigger pre-holiday shopping window.',
    ],
    related: ['weekday-weekend', 'seasonal-features', 'domain-features', 'time-series-forecasting', 'prophet'],
    next: ['time-differences', 'seasonal-features'],
    nextText: 'Next, measure durations between events, and capture longer seasonal cycles.',
  },

  'time-differences': {
    summary: 'Compute durations between dates — customer tenure, days since last purchase, time to resolve — which are often more predictive than the dates themselves.',
    simple: 'A date on its own ("signed up on 2021-04-10") is less useful than a duration ("customer for 3.2 years"). Time-difference features subtract one date from another to measure age, tenure, recency or gaps between events.',
    why: 'Durations directly express how behaviour evolves: new customers churn more, a long gap since the last order signals disengagement, and the time between account creation and first transaction can reveal fraud. Absolute dates also do not generalise to the future, while durations do.',
    how: [
      'Make sure both columns are datetimes in the same timezone.',
      'Subtract: `(df["ref_date"] - df["signup_date"]).dt.days` (or `.dt.total_seconds() / 3600` for hours).',
      'Choose the reference date carefully: for training rows, the date at which the prediction would have been made (the "as-of" date), never today\'s date.',
      'For gaps between consecutive events per customer, sort by time and use `groupby(customer)["ts"].diff()`.',
      'Handle missing end dates (e.g. still-open tickets) explicitly, often with a flag.',
      'Consider log-transforming very skewed durations for linear models.',
    ],
    whenToUse: [
      'Churn, credit risk, customer lifetime value and fraud problems',
      'Any data with two or more date columns per entity',
      'Event logs where the timing between events matters',
    ],
    whenToAvoid: [
      'If the end date is only known after the outcome (e.g. "closure date" when predicting closure) — that is leakage',
      'Differences computed from "now" for historical training rows',
    ],
    pros: ['Generalises to future data better than raw dates', 'Highly interpretable (days, months, years)', 'Often among the most predictive features'],
    cons: [
      'Reference-date mistakes cause subtle leakage',
      'Skewed distributions may need transformation',
      'Needs care with missing or future dates',
    ],
    example: 'A Hyderabad telecom operator predicting churn computes `tenure_days` and `days_since_last_recharge` as of the 1st of each month. Customers with tenure < 90 days churn at 21% versus 6% for 2+ years; those with no recharge in 25+ days churn at 48%.',
    code: String.raw`import pandas as pd

df = pd.DataFrame({
    "customer": ["A", "A", "A", "B", "B"],
    "recharge_date": pd.to_datetime(["2024-01-02", "2024-01-30", "2024-03-10",
                                     "2024-02-05", "2024-02-20"]),
    "signup_date": pd.to_datetime(["2021-04-10"] * 3 + ["2023-12-01"] * 2),
})
as_of = pd.Timestamp("2024-04-01")      # the date the prediction is made

df = df.sort_values(["customer", "recharge_date"])
df["gap_days"] = df.groupby("customer")["recharge_date"].diff().dt.days

summary = df.groupby("customer").agg(
    signup=("signup_date", "first"),
    last_recharge=("recharge_date", "max"),
    mean_gap_days=("gap_days", "mean"),
)
summary["tenure_days"] = (as_of - summary["signup"]).dt.days
summary["days_since_last_recharge"] = (as_of - summary["last_recharge"]).dt.days
print(df.to_string(index=False))
print(summary[["tenure_days", "days_since_last_recharge", "mean_gap_days"]])`,
    output: 'The first table shows gaps between consecutive recharges per customer (NaN for each first recharge). The summary gives customer A about 1,087 days of tenure, 22 days since the last recharge and a mean gap of ~34 days; customer B has 122 days of tenure and 41 days since the last recharge — B looks much more at risk.',
    pitfalls: [
      'Computing "days since last activity" relative to today for historical training rows — use the as-of date of each row.',
      'Using an end date that is only filled after the outcome happens (e.g. account closure date).',
      'Forgetting to sort by time before `diff()`.',
    ],
    related: ['date-parsing', 'aggregation-features', 'data-leakage', 'survival-analysis', 'lag-features'],
    next: ['time-aggregation', 'lag-features'],
    nextText: 'From per-event durations, move on to aggregating events over time windows and building lags.',
  },

  'time-aggregation': {
    summary: 'Resample event-level data to a regular time grid (hourly, daily, weekly) and summarise it with counts, sums and means.',
    simple: 'Raw data is often a list of individual events — every order, every login, every sensor reading at irregular times. Time-based aggregation groups these events into regular buckets, like "total orders per day" or "average temperature per hour", which is the shape most forecasting and monitoring models need.',
    why: 'Models need one row per prediction unit. If you forecast daily sales, you need daily totals, with zero-sales days explicitly present rather than missing. Aggregation also reduces noise and lets you choose the granularity that matches the business decision (hourly staffing vs weekly purchasing).',
    how: [
      'Set the datetime column as the index (or use `pd.Grouper(key=..., freq=...)`).',
      'Choose a frequency: `"h"` hourly, `"D"` daily, `"W"` weekly, `"ME"` month-end.',
      'Choose aggregations per column: count of events, sum of amounts, mean/max of readings.',
      '`df.resample("D").agg({...})`; empty periods appear with 0 counts or NaN means — decide how to fill them.',
      'For several entities (stores, customers), group by entity and time: `df.groupby(["store", pd.Grouper(key="ts", freq="D")])`.',
      'Align the bucket boundaries with the business (e.g. a retail day that ends at 2 am, weeks starting Monday).',
    ],
    whenToUse: [
      'Preparing event logs for time-series forecasting',
      'Building per-customer activity summaries over periods',
      'Reducing high-frequency sensor data to a manageable size',
    ],
    whenToAvoid: [
      'The model predicts per event (e.g. per-transaction fraud) — keep event-level rows and use rolling features instead',
      'Aggregating so coarsely that the pattern you need disappears (weekly data cannot show the Monday peak)',
    ],
    pros: ['Creates the regular grid forecasting models need', 'Reduces noise and data size', 'Makes missing periods explicit'],
    cons: ['Loses within-period detail', 'Granularity choice affects results', 'Timezone and boundary choices can shift totals'],
    example: 'A Surat textile wholesaler has 2.4 million invoice lines over two years. Resampling to daily revenue per product category gives 730 × 18 rows — a clean series for forecasting — and reveals 23 zero-sales days (shop closures) that were invisible in the invoice data.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 500
ts = pd.Timestamp("2024-03-01") + pd.to_timedelta(rng.uniform(0, 14 * 24, n), unit="h")
orders = pd.DataFrame({"ts": ts, "store": rng.choice(["Andheri", "Bandra"], n),
                       "amount": rng.gamma(2, 300, n).round(0)}).sort_values("ts")
orders = orders[~orders["ts"].dt.date.astype(str).eq("2024-03-08")]   # store closed one day

daily = (orders.set_index("ts")
               .resample("D")
               .agg(n_orders=("amount", "size"), revenue=("amount", "sum"), avg_ticket=("amount", "mean")))
print(daily.head(10))

per_store_week = orders.groupby(["store", pd.Grouper(key="ts", freq="W")])["amount"].sum()
print(per_store_week)`,
    output: 'The daily table has one row per day; 2024-03-08 appears with 0 orders, 0 revenue and NaN average ticket, making the closure explicit. The second output shows weekly revenue per store (weeks ending on Sunday), ready for a per-store forecast.',
    pitfalls: [
      'Using `groupby(df.ts.dt.date)`, which silently omits days with no events instead of showing zeros.',
      'Filling NaN means with 0 (a day with no orders has an undefined, not zero, average ticket).',
      'Using deprecated pandas aliases like `"M"` / `"H"` — current pandas uses `"ME"` and `"h"`.',
    ],
    related: ['aggregation-features', 'rolling-window-features', 'time-series-forecasting', 'lag-features', 'time-differences'],
    next: ['lag-features', 'rolling-window-features'],
    nextText: 'Once data is on a regular grid, you can build lag and rolling features from it.',
  },

  'cyclical-encoding': {
    summary: 'Encode repeating values (hour, weekday, month) as sine and cosine so the end of a cycle is close to its start (23:00 next to 00:00).',
    simple: 'Hours run 0 to 23 and then start again. As plain numbers, 23 and 0 look far apart, even though 11 pm and midnight are one hour apart. Cyclical encoding places each value on a circle and uses two coordinates — sine and cosine — so neighbouring times are always close.',
    why: 'Linear models, KNN, SVMs and neural networks use numeric distance. With raw hours they think 23:00 and 00:00 are 23 units apart and cannot learn a smooth "late-night" effect that spans midnight. Using only sine is not enough, because two different hours share the same sine value; sine and cosine together identify each point on the circle uniquely.',
    how: [
      'Identify the period P of the cycle: 24 for hour, 7 for weekday, 12 for month, 365.25 for day of year.',
      String.raw`Map each value x to an angle $\theta = 2\pi x / P$.`,
      String.raw`Create two features: $\sin\theta$ and $\cos\theta$.`,
      'For months (1–12) subtract 1 first so January sits at angle 0 (optional, but tidy).',
      'Keep both columns together; drop the raw value for distance-based/linear models (trees can keep it).',
    ],
    whenToUse: [
      'Hour of day, day of week, month, day of year, wind direction, compass angles',
      'Linear models, SVM, KNN and neural networks',
      'When behaviour changes smoothly across the cycle boundary (late night, year end)',
    ],
    whenToAvoid: [
      'Tree models where raw integers or one-hot already work well (trees split one feature at a time, so a sin/cos pair is awkward for them)',
      'Effects that are sharp and specific (e.g. only Sunday matters) — a flag or one-hot is clearer',
    ],
    pros: ['Respects the wrap-around of cycles', 'Only two columns per cycle', 'Smooth representation helps linear and distance-based models'],
    cons: ['Less interpretable than "hour = 23"', 'Trees need two splits to isolate a period', 'Assumes a smooth cycle; cannot represent sharp one-off effects'],
    math: {
      formulas: [
        { label: 'Sine component', tex: String.raw`x_{\sin} = \sin\!\left(\frac{2\pi x}{P}\right)` },
        { label: 'Cosine component', tex: String.raw`x_{\cos} = \cos\!\left(\frac{2\pi x}{P}\right)` },
      ],
      symbols: [['x', 'the cyclic value (e.g. hour 0–23)'], ['P', 'length of the cycle (24 for hours, 7 for weekdays, 12 for months)']],
      notes: 'Every value lands on the unit circle, so the Euclidean distance between two encoded values depends only on how far apart they are around the cycle.',
    },
    example: 'A Delhi electricity distributor predicts hourly load with a linear model. With raw hour, the model fits a straight line from midnight to 11 pm and misses the evening peak and night trough; with sin/cos of hour, RMSE falls from 410 MW to 180 MW.',
    code: String.raw`import numpy as np
import pandas as pd

hours = pd.Series([0, 6, 12, 18, 23])
enc = pd.DataFrame({
    "hour": hours,
    "hour_sin": np.sin(2 * np.pi * hours / 24).round(3),
    "hour_cos": np.cos(2 * np.pi * hours / 24).round(3),
})
print(enc.to_string(index=False))

def dist(a, b):
    pa = enc.loc[enc.hour == a, ["hour_sin", "hour_cos"]].to_numpy()
    pb = enc.loc[enc.hour == b, ["hour_sin", "hour_cos"]].to_numpy()
    return float(np.linalg.norm(pa - pb))

print("Raw distance 23 vs 0:", 23 - 0)
print(f"Cyclic distance 23 vs 0: {dist(23, 0):.3f}")
print(f"Cyclic distance 12 vs 0: {dist(12, 0):.3f}")`,
    output: 'Hour 0 → (0, 1), 6 → (1, 0), 12 → (0, −1), 18 → (−1, 0), 23 → (−0.259, 0.966). The raw distance between 23 and 0 is 23, but the cyclic distance is only about 0.26, while 12 vs 0 (opposite sides of the clock) is the maximum, 2.0.',
    pitfalls: [
      'Using only the sine — 3 am and 9 am then get the same value (both ≈ 0.707), so the model cannot tell them apart.',
      'Using the wrong period (e.g. 23 instead of 24 for hours), so the cycle does not close exactly.',
      'Expecting cyclical encoding to help a gradient-boosting model a lot; raw values often work as well there.',
    ],
    related: ['datetime-components', 'seasonal-features', 'weekday-weekend', 'scalars-vectors-matrices', 'linear-svm'],
    next: ['seasonal-features', 'lag-features'],
    nextText: 'The same sin/cos idea extends to yearly seasonality; then add lag features for forecasting.',
  },

  'seasonal-features': {
    summary: 'Represent yearly seasons and recurring cycles — season labels (monsoon, winter) or Fourier sin/cos terms of day-of-year — to capture seasonality.',
    simple: 'Seasonality is a pattern that repeats every year (or week, or day): AC sales in May, umbrella sales in July, woollens in December. Seasonal features give the model a way to recognise where in the cycle each date sits — either as a named season or as smooth wave-shaped features.',
    why: 'Month alone splits the year into 12 hard steps and may need many parameters; a season label groups months by real-world drivers like weather, and Fourier terms describe the yearly curve smoothly with just a few columns. Without them, forecasts lag behind seasonal turns or over-react to them.',
    how: [
      'Decide what drives the seasonality: weather, school calendar, harvest cycle, festival season.',
      'Simple option: map months to domain seasons (India: winter Dec–Feb, summer Mar–May, monsoon Jun–Sep, post-monsoon Oct–Nov).',
      String.raw`Smooth option: Fourier terms — for k = 1…K, add $\sin(2\pi k t / P)$ and $\cos(2\pi k t / P)$ with t = day of year and P = 365.25.`,
      'Small K (1–3) gives smooth curves; larger K allows sharper seasonal shapes but risks overfitting.',
      'Check seasonality first with a plot of the target by month or a seasonal decomposition.',
    ],
    whenToUse: [
      'Daily or weekly data covering at least two full seasonal cycles',
      'Weather-sensitive or calendar-sensitive products (beverages, apparel, agriculture, energy)',
      'Linear and ML forecasting models that do not model seasonality themselves',
    ],
    whenToAvoid: [
      'Less than one full cycle of history — the model cannot learn seasonality reliably',
      'Models that handle seasonality internally (SARIMA, Prophet, Holt-Winters) — avoid double counting',
    ],
    pros: ['Captures yearly patterns with few columns', 'Season labels are easy to explain', 'Fourier terms are smooth and work for long periods'],
    cons: ['Season definitions vary by region', 'Choosing K for Fourier terms needs validation', 'Fixed seasonal shape cannot adapt if the pattern changes'],
    math: {
      formulas: [
        { label: 'Fourier seasonal terms (order K)', tex: String.raw`s_k(t) = \sin\!\left(\frac{2\pi k t}{P}\right),\quad c_k(t) = \cos\!\left(\frac{2\pi k t}{P}\right),\quad k = 1,\dots,K` },
      ],
      symbols: [['t', 'position in the cycle (e.g. day of year)'], ['P', 'period length (365.25 days for yearly)'], ['K', 'number of harmonics; higher = more flexible shape']],
      notes: 'With K = 1 you get one smooth wave per year; adding k = 2, 3 lets the curve have two or three peaks, e.g. summer and Diwali.',
    },
    example: 'A Nagpur beverage distributor sells 2.1 lakh cases in May but 70,000 in January. Adding a `season` label plus 2 pairs of Fourier terms to a gradient-boosting model cut weekly forecast error (MAPE) from 22% to 9%.',
    code: String.raw`import numpy as np
import pandas as pd

dates = pd.Series(pd.date_range("2024-01-01", "2024-12-31", freq="MS"))   # first of each month
season_map = {12: "winter", 1: "winter", 2: "winter", 3: "summer", 4: "summer", 5: "summer",
              6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "post-monsoon", 11: "post-monsoon"}
df = pd.DataFrame({"date": dates, "season": dates.dt.month.map(season_map)})

t = dates.dt.dayofyear
P = 365.25
for k in (1, 2):
    df[f"sin_{k}"] = np.sin(2 * np.pi * k * t / P).round(2)
    df[f"cos_{k}"] = np.cos(2 * np.pi * k * t / P).round(2)
print(df.to_string(index=False))`,
    output: 'Twelve rows, one per month, each with an Indian season label and four Fourier columns. sin_1/cos_1 trace one smooth wave over the year (cos_1 ≈ 1 in January, ≈ −1 in July); sin_2/cos_2 complete two waves, allowing a second peak.',
    pitfalls: [
      'Using a Western four-season mapping for Indian demand (no "spring/autumn" rhythm; monsoon matters).',
      'Adding many Fourier harmonics with only one year of data — the model memorises that year.',
      'Including seasonal features and also a seasonal model component, double counting the effect.',
    ],
    related: ['cyclical-encoding', 'datetime-components', 'holiday-features', 'sarima', 'prophet', 'time-series-forecasting'],
    next: ['lag-features', 'time-series-forecasting'],
    nextText: 'Seasonal features describe the calendar; lag features add the recent history of the target itself.',
  },

  'lag-features': {
    summary: 'Use past values of the target or other variables (yesterday\'s sales, last week\'s same day) as features, shifting so only past data is used.',
    simple: 'A lag feature is a previous value of a series: sales 1 day ago (lag 1) or 7 days ago (lag 7). Because the recent past is the best predictor of the near future, lags are the backbone of machine-learning forecasting. In pandas you build them with `shift()`, which moves values down so each row only sees earlier rows.',
    why: 'Ordinary ML models (linear regression, gradient boosting) have no built-in memory of time; each row is independent. Lag features give them that memory explicitly. The critical rule is that a lag must contain only information available at prediction time — if you forecast 7 days ahead, lag 1 is not available yet.',
    how: [
      'Sort by entity and time; make sure there is one row per time step (resample first, with gaps filled).',
      'Create lags with `df.groupby("store")["sales"].shift(k)` so values never cross from one store to another.',
      'Pick lags from domain knowledge and autocorrelation: 1 (recency), 7 (same weekday last week), 365 (last year).',
      'Respect the forecast horizon: to predict h steps ahead, use only lags ≥ h.',
      'The first k rows per entity get NaN — drop them or let the model handle NaN.',
      'Validate with a time-based split (TimeSeriesSplit), never a random split.',
    ],
    whenToUse: [
      'Forecasting with ML models (gradient boosting, linear regression)',
      'Any target with strong autocorrelation (today ≈ yesterday)',
      'Panel data: many stores, products or sensors over time',
    ],
    whenToAvoid: [
      'The forecast horizon is longer than the lags you can compute',
      'No ordering in time (cross-sectional data)',
      'When a dedicated time-series model (ARIMA) already models the autoregression',
    ],
    pros: ['Usually the most predictive features in forecasting', 'Simple to compute and explain', 'Lets any regressor model time dependence'],
    cons: ['Leakage risk if shifted incorrectly', 'Loses the first rows of each series', 'Multi-step forecasting needs recursive or direct strategies'],
    math: {
      formulas: [{ label: 'Lag-k feature', tex: String.raw`\text{lag}_k(t) = y_{t-k}` }],
      symbols: [[String.raw`y_t`, 'value of the series at time t'], ['k', 'lag (number of steps back), must be ≥ the forecast horizon']],
      notes: 'Choosing k = 7 for daily data captures "same weekday last week", which handles weekly seasonality automatically.',
    },
    example: 'A pharmacy chain in Ahmedabad forecasts next-day sales per store. Adding lag_1, lag_7 and lag_14 to LightGBM reduced MAE from ₹9,400 to ₹4,100 per store-day; lag_7 alone accounted for most of the gain because footfall follows the weekly cycle.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2024-01-01", periods=10, freq="D")
df = pd.DataFrame({
    "store": np.repeat(["S1", "S2"], 10),
    "date": np.tile(dates, 2),
    "sales": rng.integers(100, 200, 20),
}).sort_values(["store", "date"])

g = df.groupby("store")["sales"]
df["lag_1"] = g.shift(1)      # yesterday (within the same store)
df["lag_7"] = g.shift(7)      # same weekday last week
print(df[df["store"] == "S1"].to_string(index=False))
print("\nFirst S2 row lag_1 (must be NaN, not S1's last value):",
      df[df["store"] == "S2"]["lag_1"].iloc[0])`,
    output: 'For store S1, each row\'s lag_1 equals the previous row\'s sales and lag_7 equals the sales from 7 rows earlier; the first 1 and 7 rows are NaN. The last line confirms S2\'s first lag_1 is NaN — the grouped shift did not leak S1\'s last value into S2.',
    pitfalls: [
      'Shifting without `groupby`, so one store\'s last value becomes the next store\'s first lag.',
      'Using lag_1 to forecast 7 days ahead — that value will not exist at prediction time.',
      'Missing dates in the series: `shift(7)` then means "7 rows ago", not "7 days ago". Resample first.',
      'Evaluating with a random train/test split, which mixes future and past.',
    ],
    related: ['rolling-window-features', 'time-aggregation', 'ml-forecasting', 'time-series-split', 'data-leakage', 'arima'],
    next: ['rolling-window-features', 'time-based-split'],
    nextText: 'Rolling windows summarise several lags at once; then split the data by time to evaluate honestly.',
  },

  'rolling-window-features': {
    summary: 'Summaries over a moving window of past values (7-day mean, 30-day max); always shift before rolling so the current value is excluded.',
    simple: 'A rolling feature describes the recent past with a statistic: the average of the last 7 days, the maximum of the last 30, the standard deviation of the last 14. It smooths out noise that individual lags carry. The golden rule: shift first, then roll — otherwise the window includes the very value you are trying to predict.',
    why: 'Single lags are noisy (one unusual day distorts lag_1), while rolling means capture the recent level, and rolling standard deviations capture recent volatility. These are among the strongest forecasting features. But `rolling(7).mean()` without a shift includes today, which is a classic leakage bug that makes offline results look excellent and production results poor.',
    how: [
      'Sort by entity and time with a regular grid of dates.',
      'Shift by at least the forecast horizon: `g.shift(1)` for next-day forecasting.',
      'Apply the rolling window to the shifted series: `.rolling(7, min_periods=1).mean()`.',
      'Do it per entity: `df.groupby("store")["sales"].transform(lambda s: s.shift(1).rolling(7).mean())`.',
      'Try several windows (7, 14, 28) and statistics (mean, std, min, max); also expanding means for long-run levels.',
      'Validate with TimeSeriesSplit; compare against a version without rolling features to confirm real gains.',
    ],
    whenToUse: [
      'ML forecasting of noisy series (sales, demand, traffic)',
      'Fraud/risk features like "transactions in the last 24 hours"',
      'Sensor monitoring: recent mean and volatility of readings',
    ],
    whenToAvoid: [
      'Very short series where windows mostly contain NaN',
      'When you cannot guarantee the window ends before prediction time (e.g. data arrives with delays) — shift by the delay too',
    ],
    pros: ['Smooths noise and captures recent level and trend', 'Volatility features (rolling std) come for free', 'Works with any regression model'],
    cons: ['Easy to leak the current value if you forget to shift', 'Window sizes are hyperparameters', 'Early rows have incomplete windows'],
    math: {
      formulas: [{ label: 'Rolling mean of the past w values (forecasting time t)', tex: String.raw`\bar y^{(w)}_t = \frac{1}{w}\sum_{i=1}^{w} y_{t-i}` }],
      symbols: [[String.raw`y_{t-i}`, 'value i steps before time t'], ['w', 'window length']],
      notes: 'The sum starts at i = 1, not i = 0: the value at time t itself is never part of its own feature. In pandas that is shift(1) followed by rolling(w).',
    },
    example: 'A Kochi seafood exporter forecasts daily procurement. Adding `rolling_mean_7`, `rolling_std_7` and `rolling_mean_28` (all shifted by one day) to the lag features improved MAE by 18%. An earlier version without the shift showed a suspicious 60% improvement offline — and failed in production.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=12, freq="D"),
                   "sales": rng.integers(80, 120, 12)})

# WRONG: window includes today's value (leakage)
df["roll3_leaky"] = df["sales"].rolling(3).mean()
# RIGHT: shift first, so the window covers the 3 previous days only
df["roll3_mean"] = df["sales"].shift(1).rolling(3).mean()
df["roll3_std"] = df["sales"].shift(1).rolling(3).std().round(1)
print(df.to_string(index=False))

valid = df.dropna()
corr_leaky = valid["sales"].corr(valid["roll3_leaky"])
corr_ok = valid["sales"].corr(valid["roll3_mean"])
print(f"\nCorrelation with target  leaky: {corr_leaky:.2f}   correct: {corr_ok:.2f}")`,
    output: 'roll3_leaky on row t averages days t−2, t−1 and t, while roll3_mean averages t−3 to t−1 (NaN for the first 3 rows). The final line shows the leaky version correlates noticeably more with the target — not because it is a better feature, but because it contains part of the answer.',
    pitfalls: [
      'Calling `.rolling(w)` without `.shift()` first — the most common forecasting leakage bug.',
      'Rolling across entities (no groupby), mixing one store\'s history into another\'s.',
      'Using a centred window (`center=True`), which includes future values.',
    ],
    related: ['lag-features', 'time-aggregation', 'ml-forecasting', 'data-leakage', 'time-series-split', 'exponential-smoothing'],
    next: ['time-based-split', 'ml-forecasting'],
    nextText: 'With lag and rolling features built, split by time and train an ML forecaster.',
  },
};
