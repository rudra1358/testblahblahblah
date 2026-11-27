// Stage 12 — MLOps: stage overview, tracking & reproducibility, pipeline orchestration
export default {
  s12: {
    summary: 'Keep a deployed model trustworthy: track experiments, version data and models, automate pipelines, monitor drift and release changes safely.',
    simple: 'Deploying a model is not the finish line — it is the start of its working life. The world keeps changing: customers behave differently, upstream systems change formats, and the model slowly gets worse. MLOps (Machine Learning Operations) is the set of habits and tools that keep a model healthy after launch. You record every experiment, version your data and models, automate retraining pipelines, watch the model with monitoring and alerts, and ship new versions carefully so you can always roll back.',
    why: 'Most ML failures in industry are not bad algorithms but silent decay: a model that scored 0.90 AUC in the notebook quietly drops to 0.70 six months later and nobody notices until the business does. Without tracking you cannot reproduce last quarter\'s model; without monitoring you cannot see decay; without safe releases a bad model can hurt every user at once. MLOps turns a one-off notebook into a system that can be audited, repeated and improved.',
    how: [
      'Track every experiment (parameters, metrics, code version, data version) so any model can be reproduced and compared.',
      'Version the data and register trained models in a model registry with clear stages (staging, production, archived).',
      'Automate the train → evaluate → register → deploy steps with a pipeline orchestrator so they run the same way every time.',
      'Release new models safely: shadow or canary first, A/B test against the current model, keep a one-click rollback.',
      'Log every prediction with its inputs, model version and timestamp; join real outcomes (labels) when they arrive.',
      'Monitor data drift, prediction drift and live performance; fire alerts when agreed thresholds are crossed.',
      'When an alert fires, diagnose the cause and loop back to the right earlier stage (data, preprocessing, features or problem definition), or retrain.',
      'Apply governance throughout: model cards, approvals, audit trails, fairness checks and privacy compliance.',
    ],
    whenToUse: [
      'Any model that will be used repeatedly in production, not just a one-time analysis',
      'Teams where more than one person trains or deploys models',
      'Regulated or high-impact domains (credit, insurance, healthcare, hiring)',
    ],
    whenToAvoid: [
      'One-off exploratory analyses that will never be re-run — a clean notebook and a README are enough',
      'Do not adopt a heavy platform (Kubeflow, full feature store) before you have a single model in production; start with MLflow + a cron job',
    ],
    example: 'A Bengaluru fintech deploys a loan-default model. With MLOps in place, every training run is logged in MLflow, the training data snapshot is versioned with DVC, a weekly Prefect flow retrains a challenger, and a dashboard tracks PSI on income and loan amount. When a new government subsidy scheme changes applicant profiles, the PSI alert fires within days instead of months of hidden losses.',
    pitfalls: [
      'Treating deployment as "done" and only noticing decay when business KPIs fall.',
      'Over-engineering: buying a big platform before the basics (logging, versioning, a drift check) exist.',
      'Monitoring only system health (latency, CPU) and never model quality.',
    ],
    related: ['experiment-tracking', 'model-monitoring', 'retraining', 'model-governance', 'deployed-model', 'cicd'],
    next: ['experiment-tracking', 'model-monitoring', 'dec-feedback-loop'],
    nextText: 'Start with tracking and reproducibility, then set up monitoring; when monitoring raises an alert, use the feedback-loop decision to find where to go back to.',
  },

  's12-tracking': {
    summary: 'Record experiments, version data and models, and make any result reproducible months later.',
    simple: 'This group covers the "lab notebook" of ML. Experiment tracking records what you tried and how it scored; data versioning and DVC record exactly which data was used; the model registry stores which model is live; reproducibility ties it all together so anyone can rebuild the same model from scratch.',
  },

  'experiment-tracking': {
    summary: 'Systematically log the parameters, metrics, code version, data version and artefacts of every training run so runs can be compared and reproduced.',
    simple: 'Experiment tracking is a searchable diary of every model you train. Each "run" stores the hyperparameters you used, the scores you got, the git commit of your code, which dataset version you trained on, and the saved model file. Instead of file names like `model_final_v3_REAL.pkl`, you get a table of runs you can sort by validation score. Tools like MLflow and Weights & Biases do this for you, but even a CSV of runs is better than nothing.',
    why: 'After a few weeks of tuning you will have hundreds of runs and no memory of which settings produced the best model. Without tracking you cannot answer basic questions from a reviewer or manager: "Which data was this model trained on? Why did you pick these hyperparameters? Can you rebuild it?" Tracking makes results comparable, reproducible and auditable.',
    how: [
      'Decide what to log for every run: parameters, metrics (train and validation), code version (git commit), data version (hash or DVC tag), environment (library versions).',
      'Start a run at the beginning of training and give it a meaningful experiment name (e.g. "churn-v2-lightgbm").',
      'Log parameters once, and metrics per epoch or per CV fold so you can plot curves.',
      'Save artefacts: the fitted model, the preprocessing pipeline, plots like the confusion matrix, and the feature list.',
      'Compare runs in a table or UI, sorted by the validation metric you agreed on in stage 1.',
      'Promote the chosen run\'s model to the model registry; keep the run ID in the model\'s metadata for traceability.',
    ],
    whenToUse: [
      'Any project with more than a handful of training runs (hyperparameter tuning, feature experiments)',
      'Team projects where colleagues need to see and reproduce each other\'s results',
      'Projects that will need an audit trail (finance, healthcare, regulated industries)',
      'Comparing a new challenger model against the current production champion',
    ],
    whenToAvoid: [
      'Tiny throwaway prototypes — a notebook with clear cells may be enough',
      'Do not log huge raw datasets as run artefacts; log a hash or DVC reference instead',
    ],
    pros: [
      'Every result is traceable to code, data and settings',
      'Easy comparison and visualisation across hundreds of runs',
      'Makes collaboration and hand-over much smoother',
      'Free, open-source options exist (MLflow self-hosted)',
    ],
    cons: [
      'Requires discipline: unlogged runs defeat the purpose',
      'A shared tracking server needs hosting and maintenance (or a paid SaaS tier)',
      'Logging too much (every artefact of every run) can eat storage quickly',
    ],
    example: 'A Pune e-commerce team tunes a LightGBM model that predicts which customers will redeem a ₹200 coupon. Over two weeks, three engineers run 400 experiments. With MLflow tracking they filter runs by "feature_set=v3", sort by validation PR-AUC, and discover that the best run used last month\'s data snapshot — which they can rebuild exactly because the DVC data tag and git commit were logged with it.',
    code: String.raw`# A minimal, library-free experiment tracker: the idea behind MLflow / W&B
import json, hashlib, platform, time
import pandas as pd
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
data_hash = hashlib.md5(X.tobytes() + y.tobytes()).hexdigest()[:10]

runs = []
for n_estimators in [50, 100]:
    for max_depth in [3, 6]:
        params = {"n_estimators": n_estimators, "max_depth": max_depth}
        model = RandomForestClassifier(random_state=42, **params)
        scores = cross_val_score(model, X, y, cv=5, scoring="roc_auc")
        runs.append({
            "run_id": f"run-{len(runs):03d}",
            **params,
            "cv_auc_mean": round(scores.mean(), 4),
            "cv_auc_std": round(scores.std(), 4),
            "data_hash": data_hash,
            "sklearn": sklearn.__version__,
            "python": platform.python_version(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        })

table = pd.DataFrame(runs).sort_values("cv_auc_mean", ascending=False)
print(table[["run_id", "n_estimators", "max_depth", "cv_auc_mean", "cv_auc_std", "data_hash"]].to_string(index=False))
with open("runs.json", "w") as f:
    json.dump(runs, f, indent=2)
print("Best run:", table.iloc[0]["run_id"])`,
    output: 'A table of 4 runs sorted by mean cross-validated ROC-AUC (roughly 0.93–0.97), each tagged with the same data hash and library versions, and the ID of the best run. The runs are also saved to runs.json.',
    pitfalls: [
      'Logging the test-set score for every run and picking the best — that turns the test set into a validation set and inflates results.',
      'Not logging the data version, so the "best run" cannot be reproduced after the data is refreshed.',
      'Inconsistent metric names across runs ("auc", "val_auc", "AUC") that make comparison impossible.',
    ],
    related: ['mlflow', 'wandb', 'reproducibility', 'model-registry', 'data-versioning', 'hyperparameter-tuning'],
    next: ['mlflow', 'data-versioning', 'model-registry'],
    nextText: 'Pick a tracking tool (MLflow is free and open-source), then make sure the data each run used is versioned too.',
  },

  mlflow: {
    summary: 'Free, open-source platform for experiment tracking, model packaging and a model registry; the most common self-hosted MLOps starting point.',
    simple: 'MLflow is a Python library plus a small web UI. You wrap your training code with `mlflow.start_run()`, call `log_param`, `log_metric` and `log_model`, and every run appears in a dashboard where you can compare them. It also has a Model Registry where you give a model a name, versions, and aliases such as "champion", and it can serve a registered model as a REST API. It is Apache-2.0 licensed and runs on your laptop with no account; managed versions also exist on cloud platforms such as Databricks.',
    why: 'Hand-rolled tracking (CSV files, spreadsheets) breaks down as soon as several people or hundreds of runs are involved. MLflow gives a standard, framework-agnostic way to log runs, store models in a consistent format, and move a model from experiment to production without rewriting code.',
    how: [
      'Install with `pip install mlflow` and start the UI with `mlflow ui` (defaults to a local `mlruns` folder or a SQLite backend).',
      'Set an experiment name with `mlflow.set_experiment(...)`.',
      'Inside `with mlflow.start_run():` log parameters, metrics and the model; or call `mlflow.sklearn.autolog()` to log most things automatically.',
      'Compare runs in the UI (sort, filter, plot metric vs parameter).',
      'Register the best model (`registered_model_name=...`) and set an alias such as "champion" for the version you serve.',
      'Load it elsewhere with `mlflow.pyfunc.load_model("models:/name@champion")` or serve it with `mlflow models serve`.',
    ],
    whenToUse: [
      'You want a free, open-source, self-hostable tracker and registry',
      'scikit-learn, XGBoost, LightGBM or PyTorch projects (built-in "flavours" and autologging)',
      'A small team that needs a shared tracking server on one VM or in Docker',
    ],
    whenToAvoid: [
      'You need rich collaborative dashboards and reports with zero hosting effort — a SaaS tool like W&B may suit better',
      'Heavy deep-learning work where you want live system metrics and media logging out of the box',
    ],
    pros: [
      'Free and open-source (Apache 2.0); runs fully offline',
      'Framework-agnostic with autologging for popular libraries',
      'Tracking, registry and serving in one tool',
      'Large community; supported by many cloud ML platforms',
    ],
    cons: [
      'You host, secure and back up the tracking server yourself (unless you use a managed offering)',
      'UI is functional but less polished for team reports than paid SaaS tools',
      'Access control and multi-tenant features are limited in the basic open-source server',
    ],
    example: 'A Chennai insurance start-up runs MLflow in a Docker container on a single cloud VM with a PostgreSQL backend and object storage for artefacts. Data scientists log every claim-fraud experiment there, and the deployment pipeline always loads `models:/claim-fraud@champion`, so promoting a new model is just moving the alias after approval.',
    code: String.raw`import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

mlflow.set_experiment("cancer-screening")
for C in [0.1, 1.0, 10.0]:
    with mlflow.start_run(run_name=f"logreg-C{C}"):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        model.fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        mlflow.log_param("C", C)
        mlflow.log_metric("val_auc", auc)
        mlflow.set_tag("data_version", "v2024-06")
        mlflow.sklearn.log_model(model, "model", registered_model_name="cancer-screening")
        print(f"C={C}: val_auc={auc:.4f}")

# Later: load whichever version you aliased as champion in the UI or via MlflowClient
# champion = mlflow.pyfunc.load_model("models:/cancer-screening@champion")`,
    output: 'Prints the validation AUC for each value of C (all around 0.99) and creates three runs plus three registered model versions, visible with `mlflow ui` at http://127.0.0.1:5000.',
    pitfalls: [
      'Using the default local `mlruns` folder for a team — runs live on one laptop; use a shared backend store and artefact store.',
      'Relying only on autolog and forgetting to tag the data version.',
      'Leaving the tracking server open to the internet without authentication.',
    ],
    related: ['experiment-tracking', 'model-registry', 'wandb', 'dvc', 'model-serving', 'artifact-management'],
    next: ['model-registry', 'dvc'],
    nextText: 'Use the MLflow Model Registry to manage which version is live, and DVC to version the data behind each run.',
  },

  wandb: {
    summary: 'Weights & Biases: a hosted (SaaS) experiment-tracking and collaboration platform with rich dashboards, sweeps and artefact versioning.',
    simple: 'Weights & Biases (W&B, "wandb") is a cloud service for tracking experiments. You call `wandb.init()` and `wandb.log()` in your script, and live charts appear in your browser — loss curves, GPU usage, images, confusion matrices. It shines for deep learning and team collaboration. It is a commercial product: it has a free tier for individuals/academic use and paid team/enterprise plans; the Python client library is open-source, but the main server is not (a self-hosted option exists under licence).',
    why: 'Deep-learning experiments run for hours and produce many curves, images and system metrics. W&B gives polished live dashboards, shareable reports and built-in hyperparameter sweeps without you hosting anything, which saves time for teams that would rather not run their own tracking server.',
    how: [
      'Install with `pip install wandb` and run `wandb login` with your API key.',
      'Call `wandb.init(project=..., config={...})` — the config dict is your hyperparameters.',
      'Call `wandb.log({...})` each epoch or step to stream metrics.',
      'Optionally log artefacts (datasets, models) with `wandb.Artifact` for lineage.',
      'Use Sweeps (grid/random/Bayesian search) to run tuning jobs across machines.',
      'Share results via W&B Reports with teammates or reviewers.',
    ],
    whenToUse: [
      'Deep-learning projects with long training runs and many curves to watch live',
      'Teams that want polished collaboration and reports with no server to maintain',
      'Students and researchers who qualify for the free tier',
    ],
    whenToAvoid: [
      'Data cannot leave your network for privacy or compliance reasons and self-hosting is not licensed',
      'You need a fully free/open-source stack — use MLflow instead',
      'Very simple scikit-learn projects where a local tracker is enough',
    ],
    pros: [
      'Excellent live dashboards and visualisations',
      'Zero hosting effort; built-in sweeps and reports',
      'Strong for deep learning (system metrics, media logging)',
    ],
    cons: [
      'Commercial SaaS: team features need a paid plan',
      'Metrics and metadata are sent to a third-party cloud by default',
      'Vendor lock-in risk for long-term audit records',
    ],
    example: 'A Hyderabad computer-vision team trains defect-detection CNNs for a textile factory. They log loss curves and sample predictions to W&B, run a Bayesian sweep over learning rate and augmentation strength, and share a W&B Report with the plant manager showing which model catches the most torn-fabric defects.',
    code: String.raw`import wandb
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

config = {"alpha": 1e-4, "epochs": 10}
run = wandb.init(project="digits-demo", config=config)   # mode="offline" works without internet

clf = SGDClassifier(alpha=config["alpha"], random_state=42)
for epoch in range(config["epochs"]):
    clf.partial_fit(X_tr, y_tr, classes=np.unique(y))
    wandb.log({"epoch": epoch, "train_acc": clf.score(X_tr, y_tr), "val_acc": clf.score(X_val, y_val)})

run.finish()`,
    output: 'Streams train and validation accuracy for 10 epochs to a W&B project page (validation accuracy typically climbs to about 0.93–0.96), where they appear as live line charts.',
    pitfalls: [
      'Accidentally logging personal data (customer names, phone numbers) to a third-party cloud.',
      'Committing the W&B API key to git — use an environment variable.',
      'Forgetting `run.finish()` in notebooks, leaving runs marked as "running".',
    ],
    related: ['experiment-tracking', 'mlflow', 'hyperparameter-tuning', 'bayesian-optimization', 'model-registry'],
    next: ['model-registry', 'reproducibility'],
    nextText: 'Once the best run is chosen, register the model and make sure the run can be reproduced.',
  },

  dvc: {
    summary: 'DVC (Data Version Control): free, open-source, git-like versioning for datasets and models, plus reproducible pipelines defined in dvc.yaml.',
    simple: 'Git is great for code but terrible for a 5 GB CSV. DVC solves this: it stores a tiny pointer file (`data.csv.dvc`, containing a hash) in git and pushes the real data to remote storage such as S3, Google Drive, Azure Blob or a shared folder. Checking out an old git commit + `dvc pull` gives you the exact data of that time. DVC can also describe your pipeline (prepare → train → evaluate) so `dvc repro` re-runs only the steps whose inputs changed. It is Apache-2.0 open-source and free.',
    why: 'A model is a function of code AND data. If the data is overwritten every night, you can never reproduce last month\'s model or explain why its predictions differed. DVC ties a data version to each git commit so code and data travel together.',
    how: [
      'Inside a git repo run `dvc init`.',
      'Track a data file or folder with `dvc add data/raw.csv`; commit the generated `.dvc` file and `.gitignore` to git.',
      'Configure a remote (`dvc remote add -d storage s3://bucket/path`) and run `dvc push` to upload the data.',
      'Define pipeline stages (cmd, deps, outs, params, metrics) in `dvc.yaml`, or with `dvc stage add`.',
      'Run `dvc repro` to execute only stages whose dependencies changed; `dvc metrics diff` compares metrics between commits.',
      'Teammates run `git pull && dvc pull` to get the matching data and models.',
    ],
    whenToUse: [
      'Datasets or models too large for git (more than a few MB)',
      'You need to reproduce exactly which data trained which model',
      'You want a lightweight, git-native pipeline without running a server',
    ],
    whenToAvoid: [
      'Data lives in a database/warehouse that already supports time travel or snapshots — use those instead',
      'Streaming or constantly changing tables where file snapshots make little sense',
      'Team members are not comfortable with git — adoption will be painful',
    ],
    pros: [
      'Free and open-source; works with any storage (S3, GCS, Azure, SSH, local)',
      'Git-native workflow: data versions follow branches and commits',
      'Pipeline caching avoids re-running unchanged steps',
    ],
    cons: [
      'Another tool and command set to learn on top of git',
      'Not ideal for database tables or streaming data',
      'Large binary files still cost storage on the remote',
    ],
    example: 'An agritech start-up in Nashik retrains a crop-price model every month from mandi price files. Each monthly snapshot is `dvc add`-ed and tagged in git (e.g. `data-2024-06`). When a farmer cooperative questions a forecast from March, the team checks out the March tag, runs `dvc pull`, and reproduces that exact model and forecast.',
    codeLang: 'bash',
    code: String.raw`# one-time setup inside a git repository
pip install dvc dvc-s3
dvc init
dvc remote add -d storage s3://my-ml-bucket/dvc-store

# version a dataset
dvc add data/loans.csv
git add data/loans.csv.dvc data/.gitignore
git commit -m "Track loans data v1"
dvc push

# define a reproducible pipeline stage
dvc stage add -n train \
  -d src/train.py -d data/loans.csv -p train.max_depth \
  -o models/model.joblib -M metrics.json \
  python src/train.py
dvc repro              # runs only stages whose inputs changed
dvc metrics diff main  # compare metrics with the main branch

# later / on another machine: get matching code + data
git checkout v1.0 && dvc pull`,
    output: 'Creates small `.dvc` pointer files tracked by git, uploads the real data to the S3 remote, writes a `dvc.yaml` with a `train` stage, and `dvc metrics diff` prints a table comparing metrics.json values between the current workspace and the main branch.',
    pitfalls: [
      'Committing the raw data to git as well as DVC — check `.gitignore`.',
      'Forgetting `dvc push`, so teammates get pointer files but no data.',
      'Storing remote credentials in the repo config instead of `.dvc/config.local` or environment variables.',
    ],
    related: ['data-versioning', 'reproducibility', 'experiment-tracking', 'mlflow', 'cloud-storage', 'pipeline-orchestration'],
    next: ['reproducibility', 'model-registry'],
    nextText: 'With code and data versioned, make the whole training run reproducible and register its output model.',
  },

  'data-versioning': {
    summary: 'Keep immutable, identifiable snapshots of the data used for training and evaluation so any model can be traced to — and rebuilt from — its exact data.',
    simple: 'Data versioning means you never just "overwrite the training file". Each dataset version gets an identifier — a hash of its content, a date-stamped snapshot, or a DVC/git tag — and every model records which version it was trained on. Then, when someone asks "why did the model change?", you can diff the two data versions. Tools include DVC, lakeFS, Delta Lake/Iceberg time travel, or simply immutable date-partitioned folders in cloud storage.',
    why: 'Data changes far more often than code: new rows arrive, a bug fix changes a column, labels get corrected. If you cannot tell which data produced a model, you cannot reproduce it, debug it or pass an audit. Versioning also lets you compare old vs new data to detect drift.',
    how: [
      'Treat raw data as immutable: new data is written to a new dated location, never over the old one.',
      'Compute a content fingerprint (hash) of each training dataset, or let a tool like DVC do it.',
      'Store a small "data card" with each version: row count, date range, schema, source query.',
      'Log the data version ID with every experiment run and every registered model.',
      'When data changes, diff versions: schema changes, row counts, and per-column distribution changes.',
      'Apply retention rules — and deletion rules required by privacy law — to old versions.',
    ],
    whenToUse: [
      'Any model that is retrained on refreshed data',
      'Regulated settings where you must show exactly what data a decision model used',
      'Debugging a sudden change in model behaviour between versions',
    ],
    whenToAvoid: [
      'Do not copy full datasets on every tiny change when storage is costly — use tools that store deltas or rely on warehouse time travel',
      'Personal data that must be deleted on request — versioning must respect erasure rules rather than keep copies forever',
    ],
    pros: [
      'Reproducibility and auditability of every model',
      'Makes data diffs and drift analysis easy',
      'Protects against accidental overwrites',
    ],
    cons: [
      'Storage cost grows with every snapshot',
      'Conflicts with "right to erasure" if not designed carefully',
      'Needs team discipline and tooling',
    ],
    example: 'A Mumbai NBFC (non-banking finance company) retrains its collections model quarterly. Each quarter\'s training table is saved as `s3://ml-data/collections/2024-Q2/` with a SHA-256 fingerprint logged in MLflow. When the RBI auditor asks what data the Q2 model saw, the team produces the exact snapshot and its data card in minutes.',
    code: String.raw`import hashlib
import numpy as np
import pandas as pd

def fingerprint(df: pd.DataFrame) -> str:
    """Order-independent content hash of a DataFrame (columns sorted, rows sorted)."""
    canon = df.sort_index(axis=1)
    canon = canon.sort_values(list(canon.columns)).reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(canon, index=False).values
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:12]

def data_card(df: pd.DataFrame, version: str) -> dict:
    return {"version": version, "rows": len(df), "cols": df.shape[1],
            "fingerprint": fingerprint(df), "null_pct": round(df.isna().mean().mean() * 100, 2)}

rng = np.random.default_rng(42)
v1 = pd.DataFrame({"income": rng.normal(50000, 12000, 500).round(),
                   "loan_amt": rng.normal(200000, 50000, 500).round(),
                   "defaulted": rng.integers(0, 2, 500)})
v2 = v1.copy()
v2.loc[10, "income"] = 51000          # one corrected value

print(data_card(v1, "2024-05"))
print(data_card(v2, "2024-06"))
print("Same data?", fingerprint(v1) == fingerprint(v2))
print("Shuffled v1 same fingerprint?", fingerprint(v1.sample(frac=1, random_state=1)) == fingerprint(v1))`,
    output: 'Two data cards with 500 rows and different 12-character fingerprints (a single changed value changes the hash), "Same data? False", and "Shuffled v1 same fingerprint? True" showing the hash ignores row order.',
    pitfalls: [
      'Versioning the model but not the exact query or snapshot used to build its training data.',
      'Keeping personal data in old snapshots after a deletion request (violates privacy law such as GDPR or India\'s DPDP Act).',
      'Hashes that change when rows are merely reordered, causing false "data changed" alarms.',
    ],
    related: ['dvc', 'reproducibility', 'experiment-tracking', 'data-drift', 'data-lakes', 'model-versioning'],
    next: ['reproducibility', 'model-registry'],
    nextText: 'Combine data versions with code and environment versions to make training fully reproducible.',
  },

  'model-registry': {
    summary: 'A central catalogue of trained models with versions, metadata, lineage and lifecycle stages/aliases (e.g. staging, champion) that deployment reads from.',
    simple: 'A model registry is like an app store for your organisation\'s models. Each model has a name ("loan-default") and numbered versions (1, 2, 3…). Every version stores the model file, the run that produced it, metrics, the data version, and who approved it. A label or alias such as "champion" or "production" points to the version that should be served, so deploying or rolling back is just moving that pointer. MLflow\'s registry is free/open-source; cloud platforms (SageMaker, Vertex AI, Azure ML) offer managed registries billed with their services.',
    why: 'Without a registry, "which model is in production?" is answered by checking a server\'s disk. Teams accidentally deploy the wrong file, cannot roll back, and cannot show auditors the approval history. A registry gives one source of truth connecting experiments to deployments.',
    how: [
      'After choosing a run, register its model under a stable name; the registry assigns a new version number.',
      'Attach metadata: training run ID, data version, metrics, feature list, intended use, owner.',
      'Move the version through review: validation checks, fairness checks, human approval.',
      'Set an alias/stage (e.g. "challenger", then "champion") — serving code loads by alias, not by file path.',
      'To roll back, point the alias back to the previous version; archive versions that should never be used again.',
      'Keep the history: every alias change is an audit record (who, when, why).',
    ],
    whenToUse: [
      'More than one model or more than one version in production over time',
      'You need fast, safe rollbacks',
      'Audits or approvals are required before deployment',
    ],
    whenToAvoid: [
      'A single hobby model deployed once — a versioned file in object storage may suffice',
      'Do not use the registry as your only backup; artefact storage still needs its own backup policy',
    ],
    pros: [
      'Single source of truth for "what is live"',
      'One-step promotion and rollback',
      'Lineage from deployment back to run, code and data',
      'Natural place to enforce approvals',
    ],
    cons: [
      'Another service to run and secure',
      'Only valuable if every deployment actually goes through it',
      'Metadata quality depends on what people bother to log',
    ],
    example: 'A Delhi food-delivery platform keeps an "eta-predictor" model in the MLflow registry. Version 14 is the champion. A retrained version 15 is registered as "challenger", passes shadow testing for a week, gets sign-off from the ops lead, and the alias "champion" is moved to 15. When a festival-week bug appears, the on-call engineer moves the alias back to 14 in under a minute.',
    code: String.raw`from mlflow import MlflowClient

client = MlflowClient()
name = "eta-predictor"

# Inspect registered versions and their metadata
for mv in client.search_model_versions(f"name='{name}'"):
    print(mv.version, mv.run_id, mv.tags.get("data_version"))

# Promote version 15 after approval, keeping an audit tag
client.set_registered_model_alias(name, "champion", "15")
client.set_model_version_tag(name, "15", "approved_by", "ops-lead")

# Roll back: point the alias back to the previous version
client.set_registered_model_alias(name, "champion", "14")

# Serving code always loads by alias, never by file path:
# model = mlflow.pyfunc.load_model(f"models:/{name}@champion")`,
    output: 'Prints each registered version with its run ID and data-version tag, moves the "champion" alias to version 15 with an approval tag, then moves it back to 14 to demonstrate a rollback.',
    pitfalls: [
      'Serving code that loads a hard-coded file path, bypassing the registry.',
      'Registering models without the preprocessing pipeline, so the served model receives raw features.',
      'No record of who promoted a version and why.',
    ],
    related: ['mlflow', 'model-versioning', 'rollback-strategies', 'model-governance', 'experiment-tracking', 'artifact-management'],
    next: ['reproducibility', 'pipeline-orchestration'],
    nextText: 'Ensure every registered model can be rebuilt, then automate the train → register flow with an orchestrator.',
  },

  reproducibility: {
    summary: 'Being able to rebuild the same model and get the same results from the same code, data, configuration and environment.',
    simple: 'A result is reproducible if a colleague — or you in six months — can re-run training and get the same model and metrics. That needs four things pinned down: the code (git commit), the data (version/hash), the configuration (hyperparameters, random seeds), and the environment (Python and library versions, ideally a Docker image). Miss any one of them and "it worked on my laptop" becomes the answer.',
    why: 'Reproducibility is what lets you debug a production model, prove to an auditor how a decision was made, and know that an improvement came from your change rather than from a lucky random seed or a library upgrade. It is also the foundation for automated retraining.',
    how: [
      'Commit all code to git; never train from uncommitted notebook state.',
      'Version the data (DVC, snapshots, hashes) and log the version with the run.',
      'Put every setting in a config file (YAML/JSON) and fix random seeds (`random_state=42`, numpy seed).',
      'Pin the environment: `requirements.txt` with exact versions or a lock file, and ideally a Docker image.',
      'Log all four (code, data, config, environment) with each experiment run.',
      'Test it: periodically rebuild a registered model from scratch in CI and compare metrics.',
    ],
    whenToUse: [
      'Always for models that go to production',
      'Research results that others will build on',
      'Regulated decisions (credit, insurance, medical) that may be challenged later',
    ],
    whenToAvoid: [
      'Do not chase bit-for-bit identical results on GPUs at the cost of huge slowdowns — small floating-point differences are acceptable if metrics match within tolerance',
      'Quick throwaway explorations need only light-weight seeding',
    ],
    pros: [
      'Makes debugging and audits possible',
      'Builds trust in reported improvements',
      'Enables automated retraining pipelines',
    ],
    cons: [
      'Up-front effort to pin environments and version data',
      'Perfect determinism is hard with GPUs and multi-threading',
      'Old environments can become hard to rebuild as dependencies age',
    ],
    example: 'A health-tech team in Ahmedabad must show a hospital ethics committee how a diabetic-retinopathy triage model was trained. Because they logged the git commit, DVC data tag, config file and Docker image digest for the run, an independent engineer rebuilt the model and matched the reported sensitivity to three decimal places.',
    code: String.raw`import json, platform, random
import numpy as np
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

CONFIG = {"seed": 42, "n_estimators": 100, "max_depth": 5}

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)

def train_and_score(cfg):
    set_seeds(cfg["seed"])
    X, y = make_classification(n_samples=800, n_features=12, random_state=cfg["seed"])
    model = RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                   random_state=cfg["seed"])
    return cross_val_score(model, X, y, cv=5).mean()

run1, run2 = train_and_score(CONFIG), train_and_score(CONFIG)
print(f"Run 1 accuracy: {run1:.6f}")
print(f"Run 2 accuracy: {run2:.6f}")
print("Reproducible:", run1 == run2)

environment = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}
print(json.dumps({"config": CONFIG, "environment": environment}, indent=2))`,
    output: 'Two identical accuracy values (around 0.9), "Reproducible: True", and a JSON block with the config and exact Python/numpy/scikit-learn versions to store alongside the run.',
    pitfalls: [
      'Seeding numpy but not the model\'s own `random_state` (or vice versa).',
      'Unpinned dependencies: `pip install scikit-learn` six months later gives a different version with different defaults.',
      'Training from a notebook whose cells were run out of order.',
    ],
    related: ['experiment-tracking', 'data-versioning', 'dvc', 'docker', 'model-registry', 'cicd'],
    next: ['pipeline-orchestration', 'model-monitoring'],
    nextText: 'Turn the reproducible training script into an automated pipeline, then monitor the deployed model.',
  },

  's12-orchestration': {
    summary: 'Automate the ML workflow as a scheduled, retry-able pipeline (DAG) with tools such as Airflow, Prefect or Kubeflow.',
    simple: 'Instead of someone manually running "extract data, then clean, then train, then evaluate" every week, an orchestrator runs these steps in the right order, on a schedule or trigger, retries failures and alerts you. This group explains the idea and compares three popular tools.',
  },

  'pipeline-orchestration': {
    summary: 'Define ML steps (ingest, validate, train, evaluate, register, deploy) as a dependency graph that a scheduler runs automatically with retries, logging and alerts.',
    simple: 'An ML pipeline is a chain of steps where each step needs the previous one\'s output. Orchestration means describing that chain as a DAG — a Directed Acyclic Graph, i.e. boxes connected by arrows with no loops — and letting a tool run it: on a schedule ("every Monday 2 AM"), on an event ("new data landed"), with automatic retries, logs and failure alerts. Cron plus a Python script is the simplest orchestrator; Airflow, Prefect, Dagster and Kubeflow add dashboards, retries, backfills and scaling.',
    why: 'Manual pipelines get skipped, run out of order, or depend on one person\'s laptop. Retraining and batch scoring must happen reliably, repeatably and visibly. An orchestrator makes the pipeline a piece of infrastructure rather than a ritual.',
    how: [
      'Break the workflow into small, idempotent steps (re-running a step gives the same result): ingest → validate → features → train → evaluate → register → deploy/score.',
      'Declare dependencies between steps to form a DAG.',
      'Add quality gates: stop the pipeline if data validation fails or the new model does not beat the champion.',
      'Choose a trigger: schedule (cron), new data arrival, or a drift alert.',
      'Configure retries, timeouts and failure notifications (email, Slack).',
      'Run in a reproducible environment (Docker image) and log artefacts to the tracker/registry.',
    ],
    whenToUse: [
      'Recurring jobs: daily batch scoring, weekly retraining, nightly feature computation',
      'Multi-step workflows where failures must be retried and visible',
      'Several teams or models sharing the same infrastructure',
    ],
    whenToAvoid: [
      'A single script run monthly by hand — cron or a CI scheduled job is enough at first',
      'Low-latency online inference — that is a serving problem, not an orchestration one',
    ],
    pros: [
      'Reliable, repeatable, scheduled execution',
      'Retries, alerting and run history out of the box',
      'Easy backfills (re-run for past dates)',
    ],
    cons: [
      'Another system to deploy and maintain',
      'Learning curve and boilerplate',
      'Over-engineering risk for tiny projects',
    ],
    example: 'A Kolkata retail chain scores next-week demand for 2,000 SKUs every Sunday night. The orchestrated DAG pulls sales from the warehouse, validates row counts, builds lag features, scores with the champion model, writes forecasts back to the database for store managers, and retrains the model on the first Sunday of each month — emailing the team if any step fails.',
    code: String.raw`# The core idea of an orchestrator, using only the standard library:
# declare steps + dependencies, then run them in topological order with retries.
from graphlib import TopologicalSorter
import time

def ingest():   print("  ingest: 10,000 rows loaded")
def validate(): print("  validate: schema OK, 0.2% nulls")
def features(): print("  features: 25 features built")
def train():    print("  train: model fitted")
def evaluate(): print("  evaluate: AUC 0.87 vs champion 0.85 -> promote")
def register(): print("  register: version 7 registered as challenger")

STEPS = {"ingest": ingest, "validate": validate, "features": features,
         "train": train, "evaluate": evaluate, "register": register}
DAG = {"validate": {"ingest"}, "features": {"validate"}, "train": {"features"},
       "evaluate": {"train"}, "register": {"evaluate"}}

def run_with_retries(name, fn, retries=2):
    for attempt in range(1, retries + 2):
        try:
            fn()
            return
        except Exception as exc:
            print(f"  {name} failed (attempt {attempt}): {exc}")
            time.sleep(0.1)
    raise RuntimeError(f"{name} failed after retries")

order = list(TopologicalSorter(DAG).static_order())
print("Execution order:", " -> ".join(order))
for step in order:
    run_with_retries(step, STEPS[step])
print("Pipeline finished")`,
    output: 'Prints the execution order "ingest -> validate -> features -> train -> evaluate -> register", then a log line for each step and "Pipeline finished".',
    pitfalls: [
      'Non-idempotent steps (e.g. appending rows) that duplicate data when retried.',
      'No quality gate — a pipeline that happily deploys a worse model.',
      'Putting heavy computation inside the scheduler process instead of separate workers/containers.',
    ],
    related: ['airflow', 'prefect', 'kubeflow', 'retraining', 'cicd', 'batch-inference'],
    next: ['airflow', 'prefect', 'model-monitoring'],
    nextText: 'Pick a concrete orchestrator (Airflow or Prefect are common starting points), then wire monitoring into the pipeline.',
  },

  airflow: {
    summary: 'Apache Airflow: a free, open-source, widely used scheduler for Python-defined DAGs of batch tasks, with a web UI, retries and backfills.',
    simple: 'Airflow lets you write a pipeline as a Python file that defines a DAG of tasks and a schedule. The Airflow scheduler runs tasks in order, retries failures, and shows every run in a web UI with logs. It is the industry veteran for batch data and ML pipelines, open-source under the Apache licence; managed versions exist on AWS (MWAA), Google Cloud (Cloud Composer) and Astronomer as paid services.',
    why: 'Data and ML teams need batch jobs to run reliably every day with dependencies between them. Airflow provides a battle-tested way to schedule, monitor and backfill those jobs, with a huge library of connectors (databases, cloud storage, Spark, Kubernetes).',
    how: [
      'Install Airflow (Docker Compose is the easiest local route) and start the scheduler and web server.',
      'Write a DAG file: define tasks (e.g. with the TaskFlow `@task` decorator) and set the schedule.',
      'Pass small values between tasks via return values (XComs); pass large data via files/tables, not XComs.',
      'Set `retries`, `retry_delay` and failure callbacks in `default_args`.',
      'Drop the file in the `dags/` folder; trigger or wait for the schedule; watch runs in the UI.',
      'Use backfills to re-run the pipeline for past dates.',
    ],
    whenToUse: [
      'Scheduled batch pipelines (daily scoring, nightly feature builds, periodic retraining)',
      'Organisations that already run Airflow for data engineering',
      'You need many integrations and a mature, free, open-source tool',
    ],
    whenToAvoid: [
      'Event-driven or highly dynamic workflows where Prefect/Dagster feel more natural',
      'Streaming / real-time processing',
      'A tiny project where running and maintaining Airflow costs more than the job itself',
    ],
    pros: [
      'Free, open-source, very mature, huge community',
      'Rich UI with logs, retries, backfills',
      'Hundreds of provider integrations',
    ],
    cons: [
      'Heavy to self-host (scheduler, web server, metadata DB, workers)',
      'Not designed for passing large data between tasks',
      'Local testing and development can feel clunky',
    ],
    example: 'A Jaipur travel-booking company uses Airflow to run a nightly DAG: extract yesterday\'s bookings from PostgreSQL, compute cancellation-risk features, batch-score all upcoming bookings, and push high-risk ones to the customer-care dashboard by 6 AM.',
    code: String.raw`from datetime import datetime, timedelta
from airflow.decorators import dag, task

default_args = {"retries": 2, "retry_delay": timedelta(minutes=5)}

@dag(schedule="0 2 * * 1", start_date=datetime(2024, 1, 1), catchup=False,
     default_args=default_args, tags=["ml", "churn"])
def weekly_churn_retrain():

    @task
    def extract() -> str:
        # query the warehouse and save a snapshot; return its path
        return "s3://ml-data/churn/2024-06-03.parquet"

    @task
    def validate(path: str) -> str:
        # raise an exception here to stop the DAG if checks fail
        return path

    @task
    def train(path: str) -> dict:
        return {"run_id": "abc123", "val_auc": 0.86}

    @task
    def compare_and_register(result: dict) -> None:
        champion_auc = 0.85
        if result["val_auc"] > champion_auc:
            print("Registering challenger", result["run_id"])

    compare_and_register(train(validate(extract())))

weekly_churn_retrain()`,
    output: 'When placed in the Airflow `dags/` folder, this registers a DAG "weekly_churn_retrain" that runs every Monday at 02:00 with four chained tasks, each retried twice on failure; the UI shows each run\'s task status and logs.',
    pitfalls: [
      'Passing whole DataFrames through XComs — they are stored in the metadata database.',
      'Top-level code in DAG files that runs heavy queries every time the scheduler parses the file.',
      'Leaving `catchup=True` by accident and triggering hundreds of historical runs.',
    ],
    related: ['pipeline-orchestration', 'prefect', 'kubeflow', 'retraining', 'batch-inference', 'docker'],
    next: ['model-monitoring', 'retraining'],
    nextText: 'With the pipeline scheduled, monitor the model it produces and define when retraining should be triggered.',
  },

  kubeflow: {
    summary: 'Kubeflow: a free, open-source ML platform on Kubernetes; Kubeflow Pipelines runs each step as a container for scalable, portable ML workflows.',
    simple: 'Kubeflow is a collection of ML tools that run on Kubernetes (a system for running many containers across a cluster of machines). Its best-known part, Kubeflow Pipelines (KFP), lets you write pipeline steps as Python functions, compiles them into a pipeline where each step runs in its own container, and shows runs in a UI. It also includes notebooks, distributed training operators and hyperparameter tuning (Katib). It is open-source and free, but needs a Kubernetes cluster (which costs money to run); Google Vertex AI Pipelines runs KFP pipelines as a paid managed service.',
    why: 'Large organisations train many models, often on GPUs, and want every step isolated in containers, scaled across a cluster and portable between clouds. Kubeflow brings ML pipelines to the same Kubernetes platform the rest of their infrastructure uses.',
    how: [
      'Set up a Kubernetes cluster and install Kubeflow (or use a managed KFP service).',
      'Write components with the KFP SDK: Python functions decorated with `@dsl.component`, each with its own base image and packages.',
      'Compose components into a `@dsl.pipeline` function; outputs of one step become inputs of the next.',
      'Compile the pipeline to a YAML spec and upload/run it via the UI or client.',
      'Each step runs as a pod (container); artefacts are stored in object storage and tracked in the UI.',
      'Schedule recurring runs or trigger them from CI.',
    ],
    whenToUse: [
      'Your company already runs Kubernetes and has a platform team',
      'Large-scale or GPU-heavy training that needs cluster scheduling',
      'Many teams sharing a standard ML platform',
    ],
    whenToAvoid: [
      'Small teams without Kubernetes expertise — operational overhead is large',
      'A handful of scikit-learn models: Airflow/Prefect or even cron is far simpler',
      'Learning MLOps for the first time — start lighter and come back later',
    ],
    pros: [
      'Free, open-source and cloud-portable',
      'Each step isolated in its own container — reproducible and scalable',
      'Integrates training operators, tuning and serving on one platform',
    ],
    cons: [
      'Steep learning curve; requires Kubernetes skills',
      'Heavy installation and maintenance',
      'Cluster costs even when idle unless autoscaled',
    ],
    example: 'A large Indian telecom operator trains hundreds of regional churn and network-fault models on a shared GPU Kubernetes cluster. A Kubeflow pipeline per region runs preprocessing, distributed training and evaluation in containers, so a new region is onboarded by changing pipeline parameters, not code.',
    code: String.raw`from kfp import dsl, compiler

@dsl.component(base_image="python:3.11", packages_to_install=["scikit-learn", "pandas"])
def train(n_estimators: int) -> float:
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    X, y = make_classification(n_samples=1000, random_state=42)
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    return float(cross_val_score(model, X, y, cv=3).mean())

@dsl.component(base_image="python:3.11")
def gate(score: float, threshold: float) -> str:
    return "promote" if score >= threshold else "reject"

@dsl.pipeline(name="train-and-gate")
def pipeline(n_estimators: int = 200, threshold: float = 0.85):
    t = train(n_estimators=n_estimators)
    gate(score=t.output, threshold=threshold)

compiler.Compiler().compile(pipeline, "train_and_gate.yaml")`,
    output: 'Compiles a two-step pipeline to train_and_gate.yaml; when uploaded to Kubeflow Pipelines, each step runs in its own container and the UI shows the CV score and the "promote"/"reject" decision.',
    pitfalls: [
      'Adopting Kubeflow before you have a Kubernetes platform team.',
      'Huge container images per step that make every run slow to start.',
      'Importing libraries at module level instead of inside lightweight components (they must be importable inside the container).',
    ],
    related: ['pipeline-orchestration', 'airflow', 'prefect', 'docker', 'production-infrastructure', 'cloud-deployment'],
    next: ['model-monitoring', 'retraining'],
    nextText: 'Once the pipeline runs in the cluster, monitor its models and decide your retraining triggers.',
  },

  prefect: {
    summary: 'Prefect: a Python-native workflow orchestrator — turn functions into tasks/flows with decorators; open-source core plus an optional paid Prefect Cloud.',
    simple: 'Prefect feels like writing normal Python. You add `@task` to functions and `@flow` to the function that calls them, and you instantly get retries, logging, caching and a run dashboard. Flows can be scheduled or triggered by events. The core library and self-hosted server are open-source (Apache 2.0) and free; Prefect Cloud is a hosted service with a free tier and paid plans.',
    why: 'Airflow can feel heavy for small teams and dynamic Python workflows. Prefect lowers the barrier: the same script runs locally for testing and in production on a schedule, with minimal boilerplate.',
    how: [
      'Install with `pip install prefect`.',
      'Decorate step functions with `@task(retries=...)` and the main pipeline with `@flow`.',
      'Run the flow like a normal Python function to test it locally.',
      'Start a local server (`prefect server start`) or log in to Prefect Cloud to see runs in a UI.',
      'Create a deployment with a schedule (e.g. `flow.serve(cron=...)`) or an event trigger.',
      'Use workers / work pools to run flows on VMs, Docker or Kubernetes.',
    ],
    whenToUse: [
      'Python-first teams who want orchestration with little boilerplate',
      'Dynamic workflows (number of tasks decided at runtime)',
      'Small to medium teams wanting a free self-hosted option or a managed SaaS',
    ],
    whenToAvoid: [
      'Your organisation has standardised on Airflow and its ecosystem',
      'You need Kubernetes-native per-step containers and GPU scheduling at scale (consider Kubeflow)',
    ],
    pros: [
      'Very little boilerplate; plain Python',
      'Easy local testing — flows are just functions',
      'Open-source core with optional hosted UI',
    ],
    cons: [
      'Smaller ecosystem of integrations than Airflow',
      'API has changed significantly between major versions — check tutorials match your version',
      'Some team features are part of the paid cloud tiers',
    ],
    example: 'A Kochi seafood exporter\'s two-person data team uses Prefect to run a daily flow that pulls port and weather data, re-scores shipment-delay risk, and retries the flaky weather API up to three times before alerting the team on Slack.',
    code: String.raw`from prefect import flow, task
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

@task(retries=3, retry_delay_seconds=10)
def load_data():
    X, y = make_classification(n_samples=500, random_state=42)
    return X, y

@task
def check_data(X):
    assert not np.isnan(X).any(), "NaNs in input"
    return X

@task
def train_and_score(X, y) -> float:
    return cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5).mean()

@flow(name="daily-retrain", log_prints=True)
def daily_retrain(threshold: float = 0.8):
    X, y = load_data()
    X = check_data(X)
    score = train_and_score(X, y)
    print(f"CV accuracy = {score:.3f}")
    if score < threshold:
        raise ValueError("Model below quality gate")

if __name__ == "__main__":
    daily_retrain()
    # daily_retrain.serve(name="daily", cron="15 2 * * *")  # schedule it`,
    output: 'Runs the flow locally, logging each task\'s state and "CV accuracy = 0.8x"; with a Prefect server running, the run also appears in the Prefect UI.',
    pitfalls: [
      'Copying examples written for an older major version of Prefect.',
      'Returning huge objects from tasks when result persistence is on, filling disk.',
      'Forgetting that retries only help with transient failures, not bugs.',
    ],
    related: ['pipeline-orchestration', 'airflow', 'kubeflow', 'retraining', 'alerts', 'batch-inference'],
    next: ['model-monitoring', 'retraining'],
    nextText: 'With the flow scheduled, add monitoring and connect drift alerts to retraining.',
  },
};
