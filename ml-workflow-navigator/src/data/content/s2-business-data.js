// Stage 2 — stage overview and data sources.
export default {
  's2': {
    summary: "Gather the data the problem needs and get to know it — sources, structure, types, quality and the target's distribution — before cleaning.",
    simple: "In this stage you collect data from wherever it lives (files, databases, APIs, streams) and then study it carefully: how big it is, what each column means, which types they are, how the target is distributed and how clean it looks. You also run Exploratory Data Analysis (EDA) — summaries and plots that reveal patterns, problems and ideas for features. Nothing is changed yet; the goal is understanding.",
    why: "Every later decision — how to clean, which features to build, how to split, which model to use — depends on what the data actually looks like. Skipping this leads to models trained on duplicated rows, mislabelled columns or leaked information. Data understanding often also sends you back to Stage 1 when the data cannot support the problem as defined.",
    how: [
      "Decide where the data will come from and collect it (files, databases, APIs, streams, or annotation if labels are missing).",
      "Check whether the data is structured (tables) or unstructured (text, images, audio).",
      "Inspect the shape, data types and build or read the data dictionary.",
      "Check unique values, the target and class distribution, and assess data quality.",
      "Identify the kinds of features you have (numerical, categorical, datetime, text, location).",
      "Run EDA: univariate, bivariate and multivariate analysis with suitable plots.",
      "Run data health checks: balance, missing values, outliers, duplicates and suspicious values.",
    ],
    example: "For a quick-commerce delivery-time project, the team pulls 6 months of orders from PostgreSQL (2.1 million rows), rider GPS pings from a Kafka stream archive and weather from a public API. Understanding reveals that 3% of orders have negative delivery times (clock errors), the target is right-skewed (median 14 minutes, long tail to 90), and store IDs have 480 unique values — all of which shape Stage 3 and Stage 4.",
    pitfalls: [
      "Starting to clean or model before understanding what each column means.",
      "Looking at the whole dataset including the future test period and letting it influence choices (soft leakage).",
      "Collecting data without checking it will also be available in production.",
    ],
    related: ['dec-data-source', 's2-understanding', 'dec-feature-types', 's2-eda', 's2-health'],
    next: ['dec-data-source', 's2-eda', 's3'],
    nextText: "Start by choosing data sources, work through understanding and EDA, then move to Stage 3 to clean and preprocess.",
  },

  'dec-data-source': {
    summary: "Decide where the data will come from — files and public datasets, company databases and storage, external/live sources, or annotation when labels are missing.",
    simple: "Data for an ML project can come from very different places. Small projects and prototypes often use files (CSV, Excel) or public datasets. Most business projects pull from company databases, data warehouses, data lakes or cloud storage. Some need external or live data from APIs, web pages, event streams or sensors. And if the raw data exists but lacks the target labels, you need an annotation step to create them.",
    why: "The source determines how you access the data, how fresh it is, how much there is, what it costs, and — crucially — whether the same data will be available when the model runs in production. Building on a one-off file export when production needs a live database feed is a common reason models never ship.",
    how: [
      "Is this a prototype, learning exercise or one-off analysis, with data handed over as files or available publicly? → Files & public datasets.",
      "Does the organisation already record the events in its own systems (transactions, CRM, ERP, logs)? → Company databases & storage.",
      "Do you need data from outside the company or data that arrives continuously (partner APIs, websites, clickstreams, sensors)? → External / live sources.",
      "Is the raw data present (texts, images, records) but the target column missing? → Data annotation & labelling.",
      "Will the same source be reachable, with the same definitions, at prediction time in production?",
      "Do you have legal permission (licence, consent, terms of service) to use it for this purpose?",
    ],
    example: "A two-wheeler insurer building a claim-severity model: policy and claim history come from the core SQL database and the data warehouse (company storage); garage repair estimates arrive as PDF/Excel files from partners (files); real-time vehicle telematics comes from an IoT stream (live source); and 20,000 damage photos have no severity labels yet, so adjusters annotate a sample (annotation).",
    pitfalls: [
      "Building on a manual export that cannot be refreshed in production.",
      "Ignoring licence or terms-of-service restrictions on external data.",
      "Mixing sources with different definitions of the same field (e.g. 'customer') without reconciling them.",
    ],
    related: ['available-data-understanding', 's2-src-files', 's2-src-storage', 's2-src-live', 'data-annotation-labeling'],
    next: ['s2-src-files', 's2-src-storage', 's2-src-live'],
  },

  's2-src-files': {
    summary: "Flat files (CSV, Excel) and public datasets — the quickest way to start, common for prototypes, learning and partner data.",
    simple: "This group covers data that arrives as files: CSV and Excel exports from colleagues or partners, and public datasets from government portals, research repositories or libraries. Use CSV/Excel topics when someone hands you a file; use public datasets when you need benchmark data, external context (census, weather) or practice data. Files are easy to start with but hard to keep fresh in production.",
  },

  'csv-excel-files': {
    summary: "Load and check tabular data from CSV and Excel files with pandas — fast to start, but watch encodings, types, dates and refreshability.",
    simple: "CSV (comma-separated values) is a plain-text table; Excel files (.xlsx) are spreadsheets that may contain several sheets, formatting and formulas. pandas reads them with `pd.read_csv` and `pd.read_excel`. They are the most common way business teams share data. The catch is that files carry no guarantees: numbers can arrive as text, dates in mixed formats, Indian number formatting like '1,25,000', and hidden total rows at the bottom.",
    why: "Many projects start with 'here is an export'. Loading it correctly — right types, right dates, right missing-value markers — avoids silent errors such as a price column treated as text or dates interpreted day/month the wrong way. Explicit loading options also make the step reproducible.",
    how: [
      "Open the file in a text editor or `head` first to see the delimiter, header row, encoding and footer rows.",
      "Read with explicit options: `sep`, `encoding`, `dtype`, `parse_dates`, `na_values`, `thousands`.",
      "For Excel, choose the `sheet_name` and skip title rows with `skiprows`.",
      "Check `df.shape`, `df.dtypes` and `df.head()` against expectations.",
      "For large CSVs use `usecols` and `chunksize` to limit memory.",
      "Save a cleaned, typed copy (e.g. Parquet) and record the original file name and date for lineage.",
    ],
    whenToUse: [
      "Prototypes, coursework, one-off analyses.",
      "Data shared by partners or business teams who do not have database access for you.",
      "Small to medium data (up to a few GB) that fits in memory.",
    ],
    whenToAvoid: [
      "Production pipelines that need fresh data daily — connect to the source system instead.",
      "Very large data (tens of GB+) — use a database, warehouse or columnar format such as Parquet.",
      "Sensitive personal data emailed around as attachments — use governed storage.",
    ],
    pros: [
      "Universal, simple, human-readable (CSV).",
      "No infrastructure needed; fast to start.",
      "Business users can create and inspect them.",
    ],
    cons: [
      "No enforced types or schema; easy to load wrongly.",
      "Manual exports go stale and are hard to reproduce.",
      "CSV is slow and large compared with columnar formats.",
    ],
    example: "A regional FMCG distributor emails a monthly Excel of 48,000 invoice lines with a title row, Indian-format amounts ('1,25,000.50'), dates as 'dd-mm-yyyy' and 'NA'/'-' for missing. Reading it with default settings makes the amount column text and swaps day and month for dates like 03-04-2024. Explicit `thousands`, `dayfirst` and `na_values` fix all three.",
    code: String.raw`import io
import pandas as pd

raw = io.StringIO("""Monthly invoice export
invoice_id,invoice_date,city,amount_inr
INV-001,03-04-2024,Pune,"1,25,000.50"
INV-002,15-04-2024,Nagpur,-
INV-003,28-04-2024,Pune,"8,400"
TOTAL,,,"1,33,400.50"
""")

df = pd.read_csv(raw, skiprows=1, thousands=",", na_values=["-", "NA"],
                 dtype={"city": "category"})
df = df[df["invoice_id"] != "TOTAL"]                       # drop footer total row
df["invoice_date"] = pd.to_datetime(df["invoice_date"], format="%d-%m-%Y")
print(df)
print(df.dtypes)
print("Sum check:", df["amount_inr"].sum())`,
    output: "Prints three invoice rows with dates parsed day-first (3 April 2024, not 4 March), amounts as floats (125000.5, NaN, 8400.0) and the footer removed. The dtypes show datetime64, category and float64, and the sum check (133400.5) matches the file's own total line.",
    pitfalls: [
      "Letting pandas guess date formats, silently swapping day and month.",
      "Keeping footer 'Total' rows, which double-count values.",
      "Not recording which version of the file was used, so results cannot be reproduced.",
    ],
    related: ['public-datasets', 'data-types-overview', 'date-parsing', 'data-type-conversion', 'sql-databases'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "Once loaded, confirm the data is structured and check its shape and types.",
  },

  'public-datasets': {
    summary: "Open datasets from governments, research repositories and libraries — useful for learning, benchmarking and adding external context.",
    simple: "Public datasets are freely available data published by governments (e.g. India's data.gov.in, census, RBI statistics), research groups (UCI Machine Learning Repository), platforms (Kaggle, Hugging Face) and libraries (scikit-learn's bundled datasets). They are great for practising, benchmarking an approach, or enriching company data with external context like population, holidays or weather. Always check the licence and how the data was collected.",
    why: "Company data rarely contains everything that drives the outcome. Store sales depend on local population and income; crop-loan defaults depend on rainfall. Public data can fill those gaps cheaply. Public benchmark datasets also let you test methods on known problems before applying them to messy internal data.",
    how: [
      "Search official portals, research repositories or curated hubs for the topic and geography you need.",
      "Read the documentation: who collected it, when, how, at what granularity, and with what licence.",
      "Check the update frequency — will it be refreshed while your model is in production?",
      "Load a sample, inspect columns, and check join keys (pin code, district code, date) against your data.",
      "Store the downloaded version with its date and source URL for reproducibility.",
    ],
    whenToUse: [
      "Learning, teaching, and prototyping methods.",
      "Enriching internal data with demographics, geography, weather, holidays or economic indicators.",
      "Benchmarking an algorithm against published results.",
    ],
    whenToAvoid: [
      "The licence forbids commercial use or redistribution.",
      "The data is outdated, has unknown collection methods or does not match your population.",
      "You need the data in real time but it is published yearly.",
    ],
    pros: [
      "Free or low cost; quick to obtain.",
      "Often well documented and widely used.",
      "Adds external signal unavailable internally.",
    ],
    cons: [
      "May not match your population, geography or time period.",
      "Licences vary and can restrict commercial use.",
      "Popular benchmarks are much cleaner than real business data.",
    ],
    example: "A microfinance lender adds district-level rainfall deviation (from the meteorological department) and the share of households with bank accounts (from the census) to its loan data by joining on district code. For agricultural borrowers, the rainfall feature noticeably improves early-default prediction in drought years.",
    code: String.raw`import pandas as pd
from sklearn.datasets import load_diabetes, load_breast_cancer

# scikit-learn ships small public datasets with documentation and no download
for loader in (load_diabetes, load_breast_cancer):
    ds = loader(as_frame=True)
    df = ds.frame
    print(f"{loader.__name__}: shape={df.shape}, target='{ds.target.name}'")
    print("  first lines of description:", ds.DESCR.strip().splitlines()[0:3][-1])

bc = load_breast_cancer(as_frame=True)
print("\nClass balance:")
print(bc.frame["target"].map(dict(enumerate(bc.target_names))).value_counts())`,
    output: "For each bundled dataset prints its shape — diabetes (442, 11) and breast cancer (569, 31) — the target column name and a line from its built-in description, then the class balance of the cancer data (357 benign, 212 malignant). Reading the description is the habit to keep: it tells you how the data was collected.",
    pitfalls: [
      "Ignoring the licence and using restricted data commercially.",
      "Joining on mismatched keys (old vs new district codes) and silently losing rows.",
      "Assuming benchmark results transfer to messy internal data.",
    ],
    related: ['csv-excel-files', 'apis-data-source', 'web-data', 'geographical-features', 'holiday-features'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "Check the structure and shape of the dataset you obtained.",
  },

  's2-src-storage': {
    summary: "Company data systems: operational SQL databases, analytical warehouses, raw data lakes and cloud object storage.",
    simple: "Most business ML data lives in company systems. SQL databases run day-to-day operations; data warehouses hold cleaned, historical data designed for analysis; data lakes store huge volumes of raw files of any type; cloud storage (S3, Azure Blob, GCS) is the underlying file store for lakes and ML artefacts. Prefer the warehouse for analysis-ready tables, the lake for raw or unstructured data, and avoid heavy queries on live operational databases.",
  },

  'sql-databases': {
    summary: "Relational databases (PostgreSQL, MySQL, SQL Server, Oracle) that store operational data in tables queried with SQL.",
    simple: "A relational database stores data in tables with rows and columns, linked by keys (e.g. `orders.customer_id` → `customers.id`). You retrieve data with SQL (Structured Query Language): SELECT columns, JOIN tables, filter with WHERE and summarise with GROUP BY. Operational databases power apps and transactions, so they are up to date but may not keep history and should not be hammered with huge analytical queries.",
    why: "Most business records — orders, payments, customers, tickets — live in SQL databases. Being able to write correct joins and aggregations lets you build training tables yourself, push heavy filtering to the database instead of loading everything into pandas, and reproduce exactly how a feature was computed.",
    how: [
      "Get read-only credentials (ideally to a replica, not the live primary).",
      "Explore the schema: tables, columns, keys; confirm the grain of each table.",
      "Write a query that filters to the needed period and columns, and joins tables on keys.",
      "Aggregate to the modelling grain (e.g. one row per customer) with GROUP BY.",
      "Load into pandas with `pd.read_sql` (via SQLAlchemy or a DB driver) and check row counts.",
      "Use parameterised queries, never string-concatenate user input (SQL injection).",
    ],
    whenToUse: [
      "Source data for transactions, customers, products and events.",
      "Building feature tables with joins and aggregations close to the data.",
      "Small to medium datasets that the database can aggregate efficiently.",
    ],
    whenToAvoid: [
      "Heavy analytical scans on a live production database — use a replica or the warehouse.",
      "Unstructured data (images, audio) — use object storage.",
      "When you need historical values that the database overwrites — use snapshots or the warehouse.",
    ],
    pros: [
      "Reliable, consistent, widely used; SQL is a universal skill.",
      "Efficient filtering, joining and aggregation.",
      "Strong data types and constraints.",
    ],
    cons: [
      "Operational databases often keep only current state, not history.",
      "Large analytical queries can slow down business applications.",
      "Data may be spread across many normalised tables needing complex joins.",
    ],
    example: "A D2C skincare brand builds a repeat-purchase model. A SQL query joins `customers`, `orders` and `order_items`, keeps orders before the snapshot date of 1 June 2024, and aggregates to one row per customer: number of orders, total spend (₹), days since last order and favourite category. The 1.4 million order rows become 210,000 customer rows ready for modelling.",
    code: String.raw`import sqlite3
import pandas as pd

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE customers (id INTEGER PRIMARY KEY, city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, amount REAL);
INSERT INTO customers VALUES (1,'Chennai'),(2,'Kochi'),(3,'Chennai');
INSERT INTO orders VALUES (1,1,'2024-03-02',899),(2,1,'2024-05-20',1299),(3,2,'2024-04-11',499),
                          (4,3,'2024-06-15',2199),(5,2,'2024-05-30',650);
""")

query = """
SELECT c.id AS customer_id, c.city,
       COUNT(o.id)                      AS n_orders,
       COALESCE(SUM(o.amount), 0)       AS total_spend,
       JULIANDAY(?) - JULIANDAY(MAX(o.order_date)) AS days_since_last
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id AND o.order_date < ?
GROUP BY c.id, c.city
"""
snapshot = "2024-06-01"
features = pd.read_sql(query, con, params=(snapshot, snapshot))
print(features)`,
    output: "Prints one row per customer. Customer 3's only order is after the snapshot date, so it gets 0 orders, spend 0 and a missing `days_since_last` — exactly what the model would see on 1 June. Note the parameterised `?` placeholders and the date filter inside the JOIN, which prevents future orders leaking in.",
    pitfalls: [
      "Joining at the wrong grain and duplicating rows (e.g. joining order items onto orders before summing).",
      "Forgetting the snapshot-date filter, leaking future events into features.",
      "Using INNER JOIN where LEFT JOIN is needed, silently dropping entities with no events.",
    ],
    related: ['data-warehouses', 'aggregation-features', 'data-leakage', 'duplicate-removal', 'non-ml-alternatives'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "With the training table extracted, check its structure and shape.",
  },

  'data-warehouses': {
    summary: "Central analytical databases (Snowflake, BigQuery, Redshift, Synapse) holding cleaned, historical, integrated data for reporting and ML.",
    simple: "A data warehouse collects data from many operational systems, cleans and integrates it, keeps history, and organises it for analysis — often as a star schema: a central fact table (e.g. sales, one row per transaction) linked to dimension tables (customer, product, store, date). Warehouses are built for large analytical queries, so they are usually the best place to build ML training tables.",
    why: "Operational databases are scattered, overwrite history and are not designed for heavy queries. A warehouse gives one consistent definition of 'customer' or 'revenue', years of history, and the compute to aggregate billions of rows. Using it means your features match the numbers in company reports.",
    how: [
      "Find the relevant fact tables and dimension tables and read their documentation.",
      "Understand slowly changing dimensions (SCD): how the warehouse keeps old versions of attributes (valid_from/valid_to).",
      "Write SQL joining facts to dimensions as of the correct date, then aggregate.",
      "Filter by partition columns (usually date) to limit scanned data and cost.",
      "Materialise the training table in the warehouse, then export only what you need.",
      "Schedule the same SQL for production scoring so training and serving features match.",
    ],
    whenToUse: [
      "Most tabular business ML projects in mid-size and large organisations.",
      "When you need consistent business definitions and long history.",
      "Large aggregations that would not fit in pandas memory.",
    ],
    whenToAvoid: [
      "Low-latency real-time features — warehouses are built for analytics, not millisecond lookups.",
      "Raw unstructured data such as images or audio — use a data lake/object storage.",
    ],
    pros: [
      "Clean, integrated, historised data with shared definitions.",
      "Scales to very large analytical queries.",
      "Same SQL can produce training and batch scoring tables.",
    ],
    cons: [
      "Data often arrives with a delay (nightly loads).",
      "Query costs can grow quickly on cloud warehouses if partitions are not filtered.",
      "Transformations may hide details present in raw data.",
    ],
    example: "A national pharmacy chain stores 3 billion sales lines in BigQuery in a star schema. To forecast weekly demand per store and product, the team aggregates `fact_sales` joined to `dim_store` and `dim_date` (with festival flags) for the last 3 years, filtering on the `sale_date` partition — scanning 180 GB instead of 4 TB.",
    code: String.raw`import sqlite3
import pandas as pd

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE dim_store (store_key INTEGER, city TEXT, format TEXT);
CREATE TABLE dim_date (date_key TEXT, week TEXT, is_festival INTEGER);
CREATE TABLE fact_sales (date_key TEXT, store_key INTEGER, sku TEXT, qty INTEGER, revenue REAL);
INSERT INTO dim_store VALUES (1,'Jaipur','hyper'),(2,'Indore','express');
INSERT INTO dim_date VALUES ('2024-10-28','2024-W44',0),('2024-10-31','2024-W44',1),('2024-11-04','2024-W45',0);
INSERT INTO fact_sales VALUES ('2024-10-28',1,'ATTA5KG',40,11600),('2024-10-31',1,'ATTA5KG',95,27550),
  ('2024-10-31',2,'ATTA5KG',30,8700),('2024-11-04',2,'ATTA5KG',22,6380);
""")

weekly = pd.read_sql("""
SELECT d.week, s.city, f.sku, SUM(f.qty) AS units, SUM(f.revenue) AS revenue,
       MAX(d.is_festival) AS has_festival
FROM fact_sales f
JOIN dim_store s ON s.store_key = f.store_key
JOIN dim_date d  ON d.date_key  = f.date_key
WHERE f.date_key >= '2024-10-01'          -- partition filter
GROUP BY d.week, s.city, f.sku ORDER BY d.week, s.city
""", con)
print(weekly)`,
    output: "Prints a weekly demand table per city and SKU, with units, revenue and a festival flag joined from the date dimension. Jaipur's week 44 shows 135 units with `has_festival` = 1 — the kind of feature that explains demand spikes.",
    pitfalls: [
      "Joining to the current version of a dimension instead of the version valid at the event date.",
      "Scanning full tables without partition filters, causing high cloud costs.",
      "Assuming warehouse data is real-time when it is loaded nightly.",
    ],
    related: ['sql-databases', 'data-lakes', 'cloud-storage', 'time-aggregation', 'aggregation-features'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "With the training table built, inspect its structure and shape.",
  },

  'data-lakes': {
    summary: "Large, cheap repositories of raw data in many formats (Parquet, JSON, logs, images), organised by folders and read with distributed engines.",
    simple: "A data lake stores data as files — often in cloud storage — in its raw or lightly processed form: event logs as JSON, tables as Parquet, images, PDFs. Unlike a warehouse, it does not force a schema when data is written ('schema-on-read'). Data is usually organised in partition folders such as `events/date=2024-06-01/`. Tools like Spark, Databricks, Athena or DuckDB query it. A 'lakehouse' adds table formats (Delta Lake, Iceberg) that bring warehouse-like reliability.",
    why: "ML often needs data the warehouse does not keep: raw clickstreams, full event logs, images or text. Lakes hold this cheaply at huge scale. Reading only the partitions and columns you need makes even terabyte-scale data workable.",
    how: [
      "Find the dataset's location and partition scheme (e.g. by date, region).",
      "Read only needed partitions (partition pruning) and columns (columnar formats such as Parquet).",
      "Infer or apply a schema; check types, since raw data may vary between files.",
      "Aggregate with a distributed engine (Spark) or DuckDB/pandas for smaller slices.",
      "Write the curated output back as Parquet/Delta in a separate 'curated' zone.",
      "Track which partitions and versions were used for reproducibility.",
    ],
    whenToUse: [
      "Very large or raw data: clickstreams, logs, IoT readings.",
      "Unstructured data (images, audio, documents) for ML.",
      "When you need raw detail that the warehouse aggregated away.",
    ],
    whenToAvoid: [
      "Small, clean tabular data already in a warehouse.",
      "Teams without data engineering support — lakes can become disorganised 'data swamps'.",
      "Low-latency lookups for real-time inference.",
    ],
    pros: [
      "Cheap storage for huge volumes of any format.",
      "Keeps raw detail for future, unforeseen uses.",
      "Integrates with distributed compute for large-scale feature building.",
    ],
    cons: [
      "No enforced schema; quality varies between files.",
      "Easy to become a disorganised 'swamp' without governance and catalogues.",
      "Needs more engineering skill than SQL on a warehouse.",
    ],
    example: "A ride-hailing company keeps 2 years of app events (≈ 40 TB of JSON converted to Parquet) in a lake partitioned by `date` and `city`. To build features on booking abandonment in Hyderabad for June, Spark reads only `city=HYD/date=2024-06-*` and three columns, processing 60 GB instead of the full lake.",
    code: String.raw`import tempfile
from pathlib import Path
import pandas as pd

# Simulate a date-partitioned lake folder (real lakes usually use Parquet)
root = Path(tempfile.mkdtemp()) / "events"
for day, n in [("2024-06-01", 3), ("2024-06-02", 2), ("2024-07-01", 4)]:
    part = root / f"date={day}"
    part.mkdir(parents=True)
    pd.DataFrame({"user_id": range(n), "event": ["search", "book", "cancel", "book"][:n]}
                 ).to_csv(part / "part-000.csv", index=False)

# Partition pruning: read only June folders, and add the partition value as a column
frames = []
for part in sorted(root.glob("date=2024-06-*")):
    df = pd.read_csv(part / "part-000.csv", usecols=["user_id", "event"])
    df["date"] = part.name.split("=")[1]
    frames.append(df)
june = pd.concat(frames, ignore_index=True)
print("Partitions read:", [p.name for p in sorted(root.glob("date=2024-06-*"))])
print(june.groupby(["date", "event"]).size())`,
    output: "Shows that only the two June partitions were read (the July folder is skipped) and prints event counts per date and type. Real engines such as Spark or DuckDB do the same pruning automatically when you filter on the partition column.",
    pitfalls: [
      "Reading the whole lake instead of filtering on partitions.",
      "Assuming all files share the same schema when columns were added over time.",
      "Writing derived datasets back into the raw zone, mixing raw and processed data.",
    ],
    related: ['cloud-storage', 'data-warehouses', 'data-streams', 'unstructured-data', 'data-versioning'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "After extracting a working dataset, check whether it is structured and inspect its shape.",
  },

  'cloud-storage': {
    summary: "Object storage services (Amazon S3, Azure Blob, Google Cloud Storage) that hold files — datasets, images, model artefacts — accessed by path.",
    simple: "Cloud object storage is like an infinitely large, durable hard drive on the internet. Files ('objects') sit in 'buckets' and are addressed by paths such as `s3://company-ml/churn/2024-06/train.parquet`. It is the backbone of data lakes and the usual place to store training data snapshots, images and trained model files. Access is controlled by cloud permissions (IAM roles), and pandas can read from it directly with the right plugins (`s3fs`, `gcsfs`, `adlfs`).",
    why: "ML projects need a shared, durable place for large files that many machines can read: raw data, versioned training sets, model artefacts. Local laptops and email are neither safe nor scalable. Object storage is cheap, highly durable and integrates with every cloud ML service.",
    how: [
      "Get access through an IAM role or service account — never hard-code keys in notebooks.",
      "Agree a folder (prefix) convention, e.g. `project/dataset/version/`.",
      "Read files directly with pandas (`pd.read_parquet('s3://…')`) or download with the cloud SDK (`boto3`, `google-cloud-storage`).",
      "Write outputs with immutable, versioned paths rather than overwriting files.",
      "Enable encryption, lifecycle rules (move old data to cheaper tiers) and access logging.",
      "Keep storage in the same region as compute and as required by data-residency rules.",
    ],
    whenToUse: [
      "Storing large datasets, data lake files, images, audio and documents.",
      "Sharing versioned training snapshots and model artefacts between team members and pipelines.",
      "As the input/output location for cloud training and batch-scoring jobs.",
    ],
    whenToAvoid: [
      "Frequent small updates or record-level lookups — use a database.",
      "Querying with complex joins — use a warehouse or a query engine on top.",
    ],
    pros: [
      "Very cheap, durable and scalable.",
      "Accessible from any compute in the cloud; works with most ML tools.",
      "Fine-grained permissions and versioning features.",
    ],
    cons: [
      "Not a database: no indexes or transactions on individual records.",
      "Egress (download) and request costs can surprise you.",
      "Misconfigured public buckets are a classic cause of data leaks.",
    ],
    example: "A health-tech startup stores 1.2 million de-identified X-ray images in a GCS bucket in the Mumbai region (to keep patient data in India), with a manifest CSV listing image paths and labels. Training jobs read the manifest and stream images; each training run writes its model to `gs://…/models/pneumonia/v12/` so earlier versions remain available for rollback.",
    code: String.raw`import tempfile
from pathlib import Path
import pandas as pd

# Local stand-in for a bucket; in the cloud the base would be "s3://company-ml"
# and pandas would read it directly when s3fs is installed and an IAM role is attached.
bucket = Path(tempfile.mkdtemp()) / "company-ml"

def versioned_path(project, dataset, version, filename):
    return bucket / project / dataset / f"v{version:03d}" / filename

train = pd.DataFrame({"customer_id": [1, 2, 3], "churn": [0, 1, 0]})
p = versioned_path("churn", "train", 7, "train.csv")
p.parent.mkdir(parents=True, exist_ok=True)
train.to_csv(p, index=False)                       # write once, never overwrite a version

print("Written to:", p.relative_to(bucket.parent))
print("Read back shape:", pd.read_csv(p).shape)
print("Versions available:", sorted(x.name for x in p.parent.parent.iterdir()))`,
    output: "Prints the versioned path (`company-ml/churn/train/v007/train.csv`), confirms the file reads back with shape (3, 2), and lists the available versions. The same path convention works unchanged with `s3://` or `gs://` URLs.",
    pitfalls: [
      "Hard-coding access keys in code or notebooks.",
      "Overwriting the same file path, making past experiments irreproducible.",
      "Leaving buckets publicly readable.",
    ],
    related: ['data-lakes', 'data-warehouses', 'data-versioning', 'artifact-management', 'cloud-deployment'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "Load the stored dataset and check its structure and shape.",
  },

  's2-src-live': {
    summary: "External and continuously arriving data: APIs, web pages, event streams and sensor/IoT feeds.",
    simple: "This group covers data that comes from outside your database or arrives continuously. APIs deliver structured data from partners and services on request; web data is extracted from websites; data streams deliver events (clicks, payments) in real time; sensors and IoT devices send measurements from machines and vehicles. Pick APIs when a provider offers one, scraping only when allowed and no API exists, and streams/IoT when freshness matters.",
  },

  'apis-data-source': {
    summary: "Fetch structured data (usually JSON) from internal or external services over HTTP — handling authentication, pagination and rate limits.",
    simple: "An API (Application Programming Interface) lets one program request data from another. Web APIs are called over HTTP — for example `GET https://api.example.com/v1/weather?city=Pune` — and usually return JSON. Many providers (weather, maps, payment gateways, CRM tools, government services) offer APIs. In Python you typically use the `requests` library, send an API key in a header, loop through pages of results and convert the JSON to a DataFrame.",
    why: "APIs are the official, stable way to get data from other systems — cleaner and more reliable than scraping, and often the only way to obtain fresh external data such as exchange rates, weather or delivery statuses. They also define the data contract the model will rely on in production.",
    how: [
      "Read the API documentation: endpoints, parameters, authentication, rate limits, pagination, terms of use.",
      "Store credentials in environment variables or a secrets manager, never in code.",
      "Make requests with a timeout; check status codes and handle errors with retries and backoff.",
      "Follow pagination (page numbers, cursors or 'next' links) until all records are fetched.",
      "Flatten nested JSON with `pd.json_normalize` and save the raw responses for reproducibility.",
      "Respect rate limits and cache results to avoid repeated calls.",
    ],
    whenToUse: [
      "External context: weather, holidays, exchange rates, maps/geocoding.",
      "Data held in SaaS tools (CRM, ticketing, ad platforms).",
      "Fresh data needed at prediction time from another internal service.",
    ],
    whenToAvoid: [
      "Bulk historical data — ask for a database export or bulk download instead of millions of API calls.",
      "When the API's terms prohibit your use or storage of the data.",
      "Ultra-low-latency inference paths where an external call would exceed the budget (cache instead).",
    ],
    pros: [
      "Official, structured and documented data access.",
      "Fresh data on demand.",
      "Stable contracts (versioned endpoints).",
    ],
    cons: [
      "Rate limits and costs per call.",
      "External outages or changes can break pipelines.",
      "Nested JSON needs flattening; historical data may be limited.",
    ],
    example: "A cold-chain logistics company adds hourly temperature forecasts from a weather API for 85 delivery cities to its spoilage-risk model. The API allows 1,000 calls/day and returns 7 days per call, so a nightly job fetches each city once (85 calls), caches results and joins them to shipments by city and hour.",
    code: String.raw`import pandas as pd

# A paginated API, simulated locally so the example runs offline.
# With a real service you would call, inside the loop:
#   resp = requests.get(URL, params={"page": page}, headers={"Authorization": f"Bearer {token}"}, timeout=10)
#   resp.raise_for_status(); payload = resp.json()
FAKE_PAGES = {
    1: {"data": [{"id": 1, "city": "Pune", "temp": {"max": 33, "min": 22}},
                 {"id": 2, "city": "Surat", "temp": {"max": 35, "min": 27}}], "next_page": 2},
    2: {"data": [{"id": 3, "city": "Patna", "temp": {"max": 38, "min": 28}}], "next_page": None},
}

def get_page(page):
    return FAKE_PAGES[page]

records, page = [], 1
while page is not None:
    payload = get_page(page)
    records.extend(payload["data"])
    page = payload["next_page"]

df = pd.json_normalize(records)
print(df)
print("Fetched", len(df), "records from", len(FAKE_PAGES), "pages")`,
    output: "Prints a flat table with columns `id`, `city`, `temp.max`, `temp.min` — `json_normalize` turned the nested `temp` object into separate columns — and confirms 3 records were fetched across 2 pages by following the `next_page` pointer.",
    pitfalls: [
      "Committing API keys to code repositories.",
      "Ignoring pagination and silently getting only the first page.",
      "No timeout or retry, so one slow call hangs the whole pipeline.",
    ],
    related: ['web-data', 'data-streams', 'public-datasets', 'rest-api', 'holiday-features'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "With API data collected into a table, check its structure and shape.",
  },

  'web-data': {
    summary: "Extract data from websites (prices, reviews, listings) by parsing HTML — only when allowed and no API exists.",
    simple: "Web scraping means downloading web pages and extracting the useful parts from their HTML, such as product names and prices. Tools include `requests` plus `BeautifulSoup` for static pages, and browser automation (Playwright, Selenium) for pages built with JavaScript. Scraping is fragile — a website redesign breaks it — and must respect the site's terms of service, robots.txt, rate limits and privacy law.",
    why: "Some valuable signals exist only on the web: competitor prices, public reviews, job postings, property listings. When there is no API or dataset, scraping can collect them. It must be done responsibly to avoid legal problems and harming the website.",
    how: [
      "Check for an official API or dataset first; read the terms of service and robots.txt.",
      "Inspect the page HTML to find stable elements (ids, classes, data attributes) holding the data.",
      "Fetch pages politely: identify your client, add delays, limit concurrency, cache responses.",
      "Parse HTML and extract fields; validate types (prices as numbers) and handle missing elements.",
      "Store raw HTML snapshots with timestamps so you can re-parse when the parser changes.",
      "Monitor for breakage (sudden drops in extracted rows) and avoid collecting personal data.",
    ],
    whenToUse: [
      "Competitive pricing, product catalogues or public reviews when no API exists and terms allow it.",
      "Research using public information with permission.",
      "One-off collection to test whether a signal is useful before buying a data feed.",
    ],
    whenToAvoid: [
      "The site's terms forbid scraping, or data sits behind a login.",
      "The data includes personal information you have no lawful basis to process.",
      "An official API or licensed data feed exists.",
    ],
    pros: [
      "Access to signals unavailable elsewhere.",
      "Low direct cost for public pages.",
      "Can be targeted exactly to what you need.",
    ],
    cons: [
      "Fragile: breaks when page structure changes.",
      "Legal, ethical and reputational risks.",
      "Data is noisy and needs heavy cleaning.",
    ],
    example: "An electronics retailer, with permission from a price-comparison partner, collects daily prices for 3,000 SKUs from the partner's public listing pages to feed a price-elasticity model. A weekly check alerts when extracted rows drop by more than 20%, which caught a site redesign within a day.",
    code: String.raw`from html.parser import HTMLParser
import pandas as pd

# Static HTML stands in for a downloaded page (no network access needed)
html = """
<div class="product" data-sku="TV-43"><span class="name">43in LED TV</span><span class="price">₹24,990</span></div>
<div class="product" data-sku="TV-55"><span class="name">55in 4K TV</span><span class="price">₹41,500</span></div>
<div class="product" data-sku="SB-01"><span class="name">Soundbar</span></div>
"""

class ProductParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows, self.field = [], None
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("class") == "product": self.rows.append({"sku": a["data-sku"]})
        elif a.get("class") in ("name", "price"): self.field = a["class"]
    def handle_data(self, data):
        if self.field: self.rows[-1][self.field] = data.strip(); self.field = None

p = ProductParser(); p.feed(html)
df = pd.DataFrame(p.rows)
df["price_inr"] = pd.to_numeric(df["price"].str.replace("[₹,]", "", regex=True), errors="coerce")
print(df[["sku", "name", "price_inr"]])
print("Rows missing a price:", df["price_inr"].isna().sum())`,
    output: "Prints three products with numeric prices 24990 and 41500, and NaN for the soundbar whose price element is missing; the final line counts 1 missing price. Validating extracted values like this is how you notice broken selectors early.",
    pitfalls: [
      "Ignoring terms of service and robots.txt.",
      "Sending too many requests too fast and getting blocked (or harming the site).",
      "Not validating extracted data, so a layout change silently produces empty or wrong values.",
    ],
    related: ['apis-data-source', 'public-datasets', 'text-features', 'data-quality-assessment', 'inconsistent-values'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "Scraped data is often semi-structured; decide whether it is structured and check its shape.",
  },

  'data-streams': {
    summary: "Continuous flows of events (clicks, payments, GPS pings) delivered through platforms like Kafka or Kinesis, processed in near real time.",
    simple: "A data stream is an unending sequence of events, each with a timestamp: a card swipe, a page view, a ride request. Streaming platforms such as Apache Kafka, Amazon Kinesis or Google Pub/Sub carry these events from producers to consumers within milliseconds to seconds. For ML, streams feed real-time features (e.g. 'number of transactions in the last 10 minutes') and real-time predictions, and they are archived to a lake for training.",
    why: "Some decisions depend on what happened seconds ago: fraud bursts, surge pricing, live ETAs. Batch data loaded nightly is too stale. Streams make fresh signals available, but training data must be built from archived events in exactly the same way the live features are computed, or the model will behave differently in production.",
    how: [
      "Identify the topics/streams holding the events and their schemas.",
      "For training, read the archived events (usually in the data lake) for the needed period.",
      "Define windowed features: counts, sums or averages over sliding/tumbling time windows.",
      "Compute features using only events with timestamps before each prediction time (point-in-time correctness).",
      "In production, compute the same windows with a stream processor (Flink, Spark Structured Streaming) or a feature store.",
      "Handle late or out-of-order events and monitor stream lag.",
    ],
    whenToUse: [
      "Real-time fraud detection, recommendations and dynamic pricing.",
      "Monitoring systems where alerts must fire within seconds.",
      "Any feature that depends on very recent behaviour.",
    ],
    whenToAvoid: [
      "Decisions made daily or weekly — batch tables are simpler.",
      "Teams without the engineering capacity to run streaming infrastructure reliably.",
    ],
    pros: [
      "Freshest possible information.",
      "Enables real-time features and decisions.",
      "Event history can be replayed to rebuild datasets.",
    ],
    cons: [
      "Complex infrastructure and operations.",
      "Late, duplicated or out-of-order events complicate correctness.",
      "Risk of training–serving skew if offline and online feature code differ.",
    ],
    example: "A UPI payments app computes, for every payment, the number of payments from the same device in the last 5 minutes and the amount sent to new payees in the last hour. These stream features, computed in Flink and stored in a feature store, raise the fraud model's recall at the same alert rate compared with nightly features alone.",
    code: String.raw`import pandas as pd

# Archived events from a stream; compute a point-in-time 10-minute rolling count per device
events = pd.DataFrame({
    "ts": pd.to_datetime(["2024-06-01 10:00", "2024-06-01 10:03", "2024-06-01 10:04",
                          "2024-06-01 10:20", "2024-06-01 10:05", "2024-06-01 10:06"]),
    "device": ["A", "A", "A", "A", "B", "B"],
    "amount": [500, 1200, 900, 300, 2000, 50],
}).sort_values("ts")

parts = []
for device, g in events.groupby("device"):
    g = g.set_index("ts")
    # closed='left' -> only events strictly BEFORE the current one are counted (no leakage)
    g["tx_last_10min"] = g["amount"].rolling("10min", closed="left").count().fillna(0)
    g["amt_last_10min"] = g["amount"].rolling("10min", closed="left").sum().fillna(0)
    parts.append(g.reset_index())

feat = pd.concat(parts)
print(feat.to_string(index=False))`,
    output: "For each event, prints the device, amount and two features: how many transactions and how much money the same device sent in the previous 10 minutes. Device A's third payment at 10:04 sees 2 earlier transactions worth 1,700; the 10:20 payment sees 0 because the window has passed. Using `closed='left'` excludes the current event, mimicking what a live system knows.",
    pitfalls: [
      "Including the current or future events in window features (leakage).",
      "Computing features differently offline (pandas) and online (stream processor).",
      "Ignoring late-arriving events, which makes online counts lower than offline ones.",
    ],
    related: ['sensors-iot', 'realtime-inference', 'streaming-inference', 'rolling-window-features', 'online-learning'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "Archived stream events become a table; check its structure and shape.",
  },

  'sensors-iot': {
    summary: "Measurements from machines, vehicles, meters and wearables — high-frequency, timestamped, noisy, and often irregular or missing.",
    simple: "IoT (Internet of Things) devices — temperature sensors, vibration sensors on motors, smart electricity meters, vehicle telematics, wearables — send readings over time. This data is a set of time series: one value per sensor per timestamp, often many times per second. It is typically noisy, has gaps when devices go offline, and arrives at irregular intervals, so it must be resampled to a regular frequency and summarised into features before most ML models can use it.",
    why: "Sensor data powers predictive maintenance, energy forecasting, fleet optimisation and remote patient monitoring. The raw volume is huge and the signal is often in patterns over time (rising vibration, temperature drift), so understanding how to align, resample and summarise readings is essential.",
    how: [
      "Learn the devices: what each sensor measures, units, sampling rate, known failure modes.",
      "Align timestamps (time zones, clock drift) and sort by time per device.",
      "Resample to a regular interval (e.g. 1 minute) with suitable aggregations (mean, max).",
      "Mark and handle gaps; distinguish 'device offline' from 'value is zero'.",
      "Filter obvious sensor errors (physically impossible values).",
      "Build window features (rolling mean, std, slope) aligned to the prediction time.",
    ],
    whenToUse: [
      "Predictive maintenance and anomaly detection on equipment.",
      "Energy and utility demand forecasting from smart meters.",
      "Fleet, logistics and cold-chain monitoring; health monitoring from wearables.",
    ],
    whenToAvoid: [
      "When sensor coverage is too sparse or unreliable to represent the process.",
      "When failures are so rare that labels are insufficient — use anomaly detection rather than supervised failure prediction.",
    ],
    pros: [
      "Objective, high-frequency measurements of physical processes.",
      "Enables early warnings before failures.",
      "Continuous data supports real-time monitoring.",
    ],
    cons: [
      "Huge volume; storage and processing costs.",
      "Noise, drift, gaps and calibration changes.",
      "Labels (actual failures) are rare and poorly recorded.",
    ],
    example: "A textile mill fits vibration and temperature sensors to 120 spinning motors, sampling every 10 seconds. Readings are resampled to 1-minute averages, gaps over 5 minutes are flagged, and rolling 1-hour vibration standard deviation is computed. A rising standard deviation preceded 9 of the 11 bearing failures in the past year, giving roughly 2 days of warning.",
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
# Irregular readings from one motor sensor, with an offline gap
ts = pd.to_datetime("2024-06-01 08:00") + pd.to_timedelta(np.sort(rng.uniform(0, 3600, 300)), unit="s")
vib = pd.Series(rng.normal(2.0, 0.2, 300), index=ts)
vib = vib[(vib.index < "2024-06-01 08:20") | (vib.index > "2024-06-01 08:32")]   # device offline
vib.iloc[5] = 999.0                                                               # sensor glitch

clean = vib.where(vib < 50)                       # physically impossible values -> NaN
per_min = clean.resample("1min").mean()
features = pd.DataFrame({
    "vib_mean": per_min,
    "offline": per_min.isna(),
    "vib_std_15min": per_min.rolling("15min").std(),
})
print("Raw readings:", len(vib), "| minutes:", len(per_min), "| offline minutes:", int(features["offline"].sum()))
print(features.iloc[18:24].round(3))`,
    output: "Reports about 245 raw readings, 60 one-minute buckets and about 13 offline minutes. The table slice shows per-minute mean vibration, an `offline` flag set to True during the gap (rather than a misleading 0), and a 15-minute rolling standard deviation — a typical early-warning feature.",
    pitfalls: [
      "Filling gaps with zeros, which the model reads as real measurements.",
      "Mixing time zones or ignoring clock drift between devices.",
      "Using future readings in window features.",
    ],
    related: ['data-streams', 'time-aggregation', 'rolling-window-features', 'anomaly-detection', 'time-series-forecasting'],
    next: ['dec-structured', 'dataset-dimensions'],
    nextText: "Once resampled into a regular table, check structure and shape.",
  },

  'data-annotation-labeling': {
    summary: "Create target labels by having people (or rules) tag raw data — with clear guidelines, quality checks and agreement measurement.",
    simple: "Data annotation (labelling) is the process of attaching the correct answer to each example: marking an email as spam or not, tagging a support ticket's topic, drawing a box around a damaged area in a photo. It is done by internal experts, trained annotators or crowd workers using labelling tools (e.g. Label Studio, CVAT), guided by a written instruction document. Quality is controlled with overlapping labels, agreement metrics and expert review.",
    why: "Supervised models learn whatever the labels say — including their mistakes. Inconsistent or biased annotation is one of the most common reasons a model underperforms, and more labels of poor quality rarely help. A well-run annotation process produces reliable training data and a trustworthy test set.",
    how: [
      "Write annotation guidelines with definitions, positive/negative examples and edge-case rules.",
      "Choose a tool and annotator pool (experts for medical/legal, trained staff or crowd for simpler tasks).",
      "Run a pilot: have at least two people label the same items and measure agreement (Cohen's or Fleiss' kappa).",
      "Resolve disagreements, refine the guidelines and train annotators.",
      "Scale up with a share of items double-labelled for ongoing quality control; resolve conflicts by majority vote or expert adjudication.",
      "Keep an expert-verified gold set for evaluation and record who labelled what and when.",
    ],
    whenToUse: [
      "Raw data exists but has no target (texts, images, audio, documents).",
      "Existing labels are unreliable and need verification.",
      "Building a high-quality test set to evaluate models fairly.",
    ],
    whenToAvoid: [
      "Reliable labels can be derived automatically from business outcomes (e.g. 'paid' / 'defaulted').",
      "The labelling cost exceeds the project's value; consider weak supervision or unsupervised methods.",
    ],
    pros: [
      "Makes supervised learning possible on new data types.",
      "Quality can be measured and improved.",
      "Gold sets give trustworthy evaluation.",
    ],
    cons: [
      "Expensive and slow, especially with domain experts.",
      "Subjective tasks have inherently low agreement.",
      "Annotator bias can encode unfairness into the model.",
    ],
    example: "A bank's customer-care team wants to route 30,000 daily emails automatically into 10 intents. Three agents label 600 emails each, with 20% overlap; initial Fleiss' kappa is 0.58, mostly because 'card blocked' and 'card lost' are confused. After guideline updates, kappa reaches 0.79. Labelling 8,000 emails costs about ₹2 lakh of agent time — far less than the ₹40 lakh a year spent on manual routing.",
    code: String.raw`import pandas as pd
from sklearn.metrics import cohen_kappa_score

labels = pd.DataFrame({
    "email_id": range(1, 11),
    "agent_1": ["lost", "blocked", "refund", "lost", "kyc", "refund", "blocked", "kyc", "lost", "refund"],
    "agent_2": ["lost", "lost",    "refund", "lost", "kyc", "refund", "blocked", "kyc", "blocked", "refund"],
    "agent_3": ["lost", "blocked", "refund", "blocked", "kyc", "refund", "blocked", "kyc", "lost", "refund"],
})
votes = labels[["agent_1", "agent_2", "agent_3"]]
labels["final"] = votes.mode(axis=1)[0]                     # majority vote
labels["unanimous"] = votes.nunique(axis=1) == 1
print(labels[["email_id", "final", "unanimous"]].to_string(index=False))
print("Kappa agent_1 vs agent_2:", round(cohen_kappa_score(labels["agent_1"], labels["agent_2"]), 2))
print("Items needing review:", labels.loc[~labels["unanimous"], "email_id"].tolist())`,
    output: "Prints the majority-vote label for each email and whether all three agents agreed, the pairwise Cohen's kappa between agents 1 and 2 (about 0.73) and the ids of non-unanimous emails (2, 4, 9) — all confusions between 'lost' and 'blocked', pointing to the guideline section to fix.",
    pitfalls: [
      "Starting large-scale labelling without a pilot and agreement check.",
      "Vague guidelines that let each annotator invent their own rules.",
      "Using the same noisy labels for both training and final evaluation.",
    ],
    related: ['labeling-strategy', 'active-learning', 'cohens-kappa', 'semi-supervised-learning', 'unstructured-data'],
    next: ['dec-structured'],
    nextText: "With labels in place, check whether the dataset is structured or unstructured.",
  },
};
