// Stage 11 — Model Deployment (part 1: stage, saving the model, inference mode, API basics)
export default {
  s11: {
    summary: "Turn a trained, evaluated model into something other people and systems can actually use: saved, served, packaged and released.",
    simple: "Until now your model has lived inside a notebook. Deployment is the work of getting it out of the notebook and into a place where an app, a nightly job or a colleague can ask it for predictions. That means saving the whole trained pipeline to a file, choosing how predictions will be consumed (batch, real-time or streaming), wrapping the model in a service such as a FastAPI endpoint, packaging it with Docker, and shipping it to a server or cloud platform with automated tests. A model only creates business value once it is deployed.",
    why: "Most ML projects that fail do so between “great notebook” and “used in production”. A notebook depends on your laptop, your library versions and you pressing Run. Deployment removes those dependencies: the model becomes a versioned artifact with a stable interface, reproducible environment, tests and a release process, so it can serve predictions reliably while you sleep.",
    how: [
      "Re-train the final model on the agreed training data and save the WHOLE preprocessing + model Pipeline with joblib, together with the library versions and a version tag.",
      "Decide how predictions will be consumed: batch (scheduled scoring of many rows), real-time (an API answering each request) or streaming (events scored as they arrive).",
      "Write the serving code: a batch scoring script or a FastAPI/Flask service with input validation (Pydantic), authentication (an API key) and clear error messages.",
      "Write automated tests (pytest + TestClient) that check the API contract and a few known predictions.",
      "Package the code, model file and pinned requirements into a Docker image so it runs the same everywhere.",
      "Deploy the image to a platform that fits your budget and traffic (Render / Railway / Hugging Face Spaces for demos; Cloud Run, AWS, Azure ML or Vertex AI for production).",
      "Automate it with CI/CD: every push runs the tests and builds the image; releases are tagged with a model version so you can roll back.",
      "Hand over to monitoring (stage 12): log inputs, predictions and latency from day one."
    ],
    example: "A clinic chain wants a diabetes-risk score shown to nurses during patient intake. The team saves the scikit-learn Pipeline as `diabetes_pipeline_v1.joblib`, wraps it in a FastAPI `/predict` endpoint with a Pydantic schema and an API-key header, tests it with pytest, builds a Docker image in GitHub Actions and deploys it to Google Cloud Run. The intake app calls the endpoint and gets a risk score in about 50 ms.",
    pitfalls: [
      "Saving only the model and re-writing preprocessing by hand in the API — training/serving skew silently breaks predictions.",
      "Not pinning library versions, so the pickled model fails to load (or behaves differently) on the server.",
      "Shipping without tests, logging or a rollback plan."
    ],
    related: ["model-serialization", "dec-inference-mode", "fastapi", "docker", "cicd", "sklearn-pipeline"],
    next: ["model-serialization", "dec-inference-mode", "s12"],
    nextText: "Start by saving the full pipeline correctly; then choose an inference mode. Once deployed, stage 12 (MLOps & monitoring) keeps it healthy.",
  },

  's11-serialization': {
    summary: "How to save a trained model (ideally the whole pipeline) to a file and load it again elsewhere: pickle, joblib and ONNX.",
    simple: "Training can take minutes or hours, but predicting should not require re-training. Serialization means writing the trained object to disk so another program can load it and predict. For scikit-learn, joblib is the standard choice; pickle is the underlying Python mechanism; ONNX is a cross-language format for when the serving system is not Python. Whatever you pick, save the full Pipeline, not just the estimator.",
  },

  'model-serialization': {
    summary: "Saving a trained model — preferably the entire preprocessing + model Pipeline — to a file so it can be loaded later for predictions.",
    simple: "Serialization turns an in-memory Python object (your fitted Pipeline with its learned scaler means, encoder categories and model weights) into bytes in a file. Deserialization is the reverse: load the file and you get the exact same fitted object back, ready to call `.predict()`. The golden rule: serialize the WHOLE Pipeline so the API receives raw input and does the same preprocessing the model saw in training. Also record the scikit-learn version, because a model saved with one version is only guaranteed to load with the same version.",
    why: "Without serialization you would re-train on every server start, which is slow and non-reproducible. Saving only the final estimator is the most common deployment bug: the API then has to re-implement scaling and encoding by hand, and any tiny difference (different category order, a forgotten log transform) produces wrong predictions without any error. One saved Pipeline is one source of truth.",
    how: [
      "Build preprocessing and model as a single `Pipeline` (use `ColumnTransformer` for mixed column types).",
      "Fit it on the training data and evaluate it on the test set as usual.",
      "Save it with `joblib.dump(pipeline, 'diabetes_pipeline_v1.joblib')`.",
      "Save a small metadata file next to it: model version, training date, feature names, metrics, and the exact `sklearn` version.",
      "Pin the same versions in `requirements.txt` (e.g. `scikit-learn==1.5.2`) for the serving environment.",
      "In the service, load the file ONCE at start-up and verify a known input gives the expected prediction (a smoke test)."
    ],
    whenToUse: [
      "Every time a model leaves the notebook — API, batch job, sharing with a teammate",
      "Checkpointing a slow training run so you do not repeat it",
      "Storing each released version so you can roll back"
    ],
    whenToAvoid: [
      "Long-term archival across many library upgrades — keep the training code + data version so you can re-train instead",
      "Serving from a non-Python runtime (Java, C#, browser) — export to ONNX instead"
    ],
    pros: [
      "Fast start-up: load in milliseconds instead of re-training",
      "Exact same fitted object in training and serving",
      "Saving the full Pipeline removes training/serving skew",
      "Simple: one line to save, one line to load"
    ],
    cons: [
      "Pickle-based files are tied to Python and to library versions",
      "Loading a pickle/joblib file can execute arbitrary code — only load files you trust",
      "Files of large ensembles can be hundreds of MB"
    ],
    example: "A junior engineer saved only the `RandomForestClassifier` from the diabetes notebook and re-wrote the `StandardScaler` step inside the Flask app using hard-coded means. After a re-train the means changed, but the app was not updated, and predictions drifted for two weeks. Switching to saving the whole Pipeline as one joblib file removed the hand-written preprocessing entirely.",
    code: String.raw`import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Small synthetic "diabetes risk" dataset
rng = np.random.default_rng(42)
n = 600
df = pd.DataFrame({
    "glucose": rng.normal(120, 30, n).round(),
    "bmi": rng.normal(29, 6, n).round(1),
    "age": rng.integers(21, 80, n),
    "activity": rng.choice(["low", "medium", "high"], n),
})
risk = 0.03 * (df.glucose - 120) + 0.1 * (df.bmi - 29) + 0.02 * (df.age - 45)
df["diabetic"] = (risk + rng.normal(0, 1, n) > 0.5).astype(int)
df.loc[rng.choice(n, 20, replace=False), "bmi"] = np.nan  # some missing values

X, y = df.drop(columns="diabetic"), df["diabetic"]
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), ["glucose", "bmi", "age"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["activity"]),
])
pipeline = Pipeline([("prep", preprocess),
                     ("model", RandomForestClassifier(n_estimators=200, random_state=42))])
pipeline.fit(X_train, y_train)
acc = pipeline.score(X_test, y_test)

# Save the WHOLE pipeline + metadata
joblib.dump(pipeline, "diabetes_pipeline_v1.joblib")
meta = {"model_version": "1.0.0", "sklearn_version": sklearn.__version__,
        "features": list(X.columns), "test_accuracy": round(acc, 3)}
with open("diabetes_pipeline_v1.json", "w") as f:
    json.dump(meta, f, indent=2)

# Later / elsewhere: load and predict on RAW input (no manual preprocessing!)
loaded = joblib.load("diabetes_pipeline_v1.joblib")
new_patient = pd.DataFrame([{"glucose": 165, "bmi": 33.5, "age": 52, "activity": "low"}])
print("Metadata:", meta)
print("Risk probability:", round(loaded.predict_proba(new_patient)[0, 1], 3))
print("Same predictions after reload:", (loaded.predict(X_test) == pipeline.predict(X_test)).all())`,
    output: "Prints the metadata dictionary (version, scikit-learn version, feature list, test accuracy), a risk probability for the new patient, and `Same predictions after reload: True`. Two files are written: the .joblib pipeline and the .json metadata.",
    pitfalls: [
      "Saving `pipeline.named_steps['model']` instead of `pipeline` — the preprocessing is lost.",
      "Training with scikit-learn 1.5 and serving with 1.3 — you get `InconsistentVersionWarning` or a crash; pin versions.",
      "Saving lambda functions or notebook-defined classes inside the pipeline — they must be importable by the same module path at load time.",
      "Committing large model files directly to Git — use artifact storage (see Artifact management)."
    ],
    related: ["joblib", "pickle", "onnx", "sklearn-pipeline", "column-transformer", "model-versioning", "artifact-management"],
    next: ["joblib", "dec-inference-mode"],
    nextText: "Learn the joblib details (compression, security), then decide how predictions will be consumed.",
  },

  pickle: {
    summary: "Python’s built-in way to turn almost any object into bytes and back — the foundation joblib builds on, with a serious security caveat.",
    simple: "`pickle` is part of the Python standard library. `pickle.dump(obj, file)` writes an object to a file and `pickle.load(file)` recreates it. It works for scikit-learn models, dictionaries, lists and most custom classes. The big warning: loading a pickle file can run arbitrary code, so NEVER unpickle a file from an untrusted source (an email attachment, a random download, a user upload).",
    why: "Models are complex Python objects full of NumPy arrays and nested estimators. Pickle gives a zero-dependency way to save that whole object graph exactly. It is why `joblib`, many ML tools and model registries can store Python models at all.",
    how: [
      "Open a file in binary write mode: `open('model.pkl', 'wb')`.",
      "Call `pickle.dump(pipeline, f)` — Python walks the object and writes instructions to rebuild it.",
      "To load, open in binary read mode and call `pickle.load(f)`; Python executes those rebuild instructions.",
      "Because rebuilding can call any importable function, a malicious file can execute commands on your machine during `load`.",
      "Protect yourself: load only files you created or got from trusted storage, and check a SHA-256 hash before loading."
    ],
    whenToUse: [
      "Small models or plain Python objects (dicts, vocabularies) saved and loaded by your own code",
      "Quick experiments where adding a dependency is not worth it",
      "Situations where joblib is unavailable but you are in Python"
    ],
    whenToAvoid: [
      "Any file that comes from users or the internet — never unpickle untrusted data",
      "Large NumPy-heavy models — joblib is faster and compresses better",
      "Cross-language serving — use ONNX",
      "Long-term storage across Python/library upgrades"
    ],
    pros: [
      "Built into Python, no installation",
      "Handles almost any Python object",
      "Exact round-trip of fitted state"
    ],
    cons: [
      "Unsafe with untrusted input (arbitrary code execution)",
      "Tied to Python and to the library versions used when saving",
      "Less efficient than joblib for large NumPy arrays"
    ],
    example: "A data-science team runs an internal “upload your model” portal. An attacker uploads a .pkl file crafted to run a shell command when loaded; the portal’s worker unpickles it and leaks environment secrets. The fix: the portal now accepts only ONNX files, and pickles are loaded only from the team’s own artifact store after a hash check.",
    code: String.raw`import hashlib
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(pipe, f)

# Record a hash when YOU create the file ...
with open("model.pkl", "rb") as f:
    expected_hash = hashlib.sha256(f.read()).hexdigest()

# ... and verify it before loading. Never unpickle files you did not create!
with open("model.pkl", "rb") as f:
    data = f.read()
if hashlib.sha256(data).hexdigest() != expected_hash:
    raise ValueError("Model file was modified - refusing to load")
model = pickle.loads(data)

print("Loaded:", model)
print("First 5 predictions:", model.predict(X[:5]))
print("SHA-256 starts with:", expected_hash[:12])`,
    output: "Prints the loaded pipeline (StandardScaler → LogisticRegression), the first five predictions such as `[0 0 0 0 0]`, and the beginning of the file’s SHA-256 hash.",
    pitfalls: [
      "Unpickling user-supplied files — a classic remote-code-execution hole.",
      "Opening the file in text mode (`'w'`/`'r'`) instead of binary (`'wb'`/`'rb'`).",
      "Expecting a pickle saved on Python 3.12 / sklearn 1.5 to load on an older stack."
    ],
    related: ["joblib", "model-serialization", "onnx", "artifact-management"],
    next: ["joblib"],
    nextText: "For scikit-learn models prefer joblib — same idea, better with big NumPy arrays.",
  },

  joblib: {
    summary: "The recommended way to save scikit-learn models and pipelines: pickle-compatible, efficient with large NumPy arrays, with optional compression.",
    simple: "`joblib.dump(obj, 'file.joblib')` and `joblib.load('file.joblib')` work like pickle but are optimised for objects holding big NumPy arrays, which is exactly what trained models are. You can add `compress=3` to shrink files. It is what the scikit-learn documentation uses. Because it is built on pickle, the same security rule applies: only load files you trust.",
    why: "Random forests and gradient-boosting models contain many large arrays. Plain pickle copies them inefficiently; joblib stores them efficiently and can compress them, giving smaller files and faster loads. It also ships as a scikit-learn dependency, so it is already installed.",
    how: [
      "Fit the full Pipeline.",
      "Save: `joblib.dump(pipeline, 'diabetes_pipeline_v1.joblib', compress=3)` (compression 0–9; 3 is a good balance).",
      "Write the training environment versions (`sklearn.__version__`, `joblib.__version__`) to a metadata file and pin them in `requirements.txt`.",
      "Load once at application start-up: `model = joblib.load(path)` — not inside every request.",
      "Run a smoke test after loading: predict a known sample and compare to the expected output."
    ],
    whenToUse: [
      "Any scikit-learn, XGBoost-sklearn-API or LightGBM-sklearn-API model served from Python",
      "Large ensemble models where file size matters",
      "Saving fitted preprocessing objects (scalers, encoders) together with the model"
    ],
    whenToAvoid: [
      "Untrusted files — joblib.load is as unsafe as pickle.load",
      "Serving from Java/C#/JavaScript or edge devices — use ONNX",
      "Deep-learning frameworks with their own formats (PyTorch, TensorFlow) — use theirs"
    ],
    pros: [
      "Standard and documented for scikit-learn",
      "Efficient with large NumPy arrays; optional compression",
      "Already installed with scikit-learn",
      "Saves the whole Pipeline in one file"
    ],
    cons: [
      "Same code-execution risk as pickle",
      "Python-only and version-sensitive",
      "Higher compression levels slow down save/load"
    ],
    example: "The diabetes Flask app previously re-trained the model each time the server started (40 s cold start). Saving the pipeline with `joblib.dump(..., compress=3)` produced a 3 MB file that loads in under a second, and the Docker image now starts almost instantly.",
    code: String.raw`import os
import time
import joblib
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=3000, n_features=8, random_state=42)
pipe = make_pipeline(StandardScaler(),
                     RandomForestClassifier(n_estimators=200, random_state=42)).fit(X, y)

for level in (0, 3):
    path = f"pipe_c{level}.joblib"
    t0 = time.perf_counter()
    joblib.dump(pipe, path, compress=level)
    t1 = time.perf_counter()
    joblib.load(path)
    t2 = time.perf_counter()
    print(f"compress={level}: {os.path.getsize(path)/1e6:.1f} MB, "
          f"save {t1-t0:.2f}s, load {t2-t1:.2f}s")

# Write this into requirements.txt for the serving environment
print(f"scikit-learn=={sklearn.__version__}")
print(f"joblib=={joblib.__version__}")`,
    output: "Prints file size and save/load times for compress=0 and compress=3 (the compressed file is several times smaller), then the exact `scikit-learn==…` and `joblib==…` lines to pin in requirements.txt.",
    pitfalls: [
      "Loading the model inside the request handler — every request pays the load time.",
      "Forgetting to pin `scikit-learn` — a newer version on the server may refuse or mis-load the file.",
      "Using a `.pkl` extension for joblib files and later loading with `pickle` — keep the tool and extension consistent."
    ],
    related: ["pickle", "model-serialization", "onnx", "sklearn-pipeline", "model-versioning"],
    next: ["dec-inference-mode", "fastapi"],
    nextText: "With a saved pipeline in hand, decide how predictions will be delivered.",
  },

  onnx: {
    summary: "Open Neural Network Exchange: a language-neutral model format so a model trained in Python can run in C#, Java, JavaScript, mobile or fast C++ runtimes.",
    simple: "ONNX stores a model as a graph of standard math operations instead of Python objects. You convert a scikit-learn pipeline with the `skl2onnx` package, and then any ONNX runtime (for example `onnxruntime` in Python, C#, Java or the browser) can execute it — no scikit-learn needed at serving time. Because the file contains only operations, not Python code, loading it does not execute arbitrary code like pickle can.",
    why: "Many companies run their back-end in Java or .NET, or need predictions on phones and edge devices. Re-implementing a model by hand is error-prone. ONNX gives one portable, version-stable file, and ONNX Runtime is often faster than calling scikit-learn for single predictions.",
    how: [
      "Train your scikit-learn Pipeline as usual (ONNX supports most common transformers and estimators, but not every one).",
      "Describe the input: its name, type and shape (e.g. a float tensor with `n_features` columns).",
      "Convert with `skl2onnx.to_onnx(...)` and save the `.onnx` file.",
      "Load it with `onnxruntime.InferenceSession` and run predictions.",
      "Compare ONNX predictions with scikit-learn predictions on a test set — they should match to rounding error."
    ],
    whenToUse: [
      "The serving system is not Python (Java, C#, JavaScript, C++)",
      "Edge / mobile deployment or very low latency needs",
      "You want a format that does not break on scikit-learn upgrades",
      "You must accept model files from other teams safely"
    ],
    whenToAvoid: [
      "Your pipeline uses custom Python transformers or unsupported steps (conversion fails or needs custom converters)",
      "A simple Python FastAPI service already meets the requirements — joblib is simpler",
      "Mixed string/categorical inputs make conversion fiddly and you are short on time"
    ],
    pros: [
      "Language- and platform-independent",
      "Fast inference with ONNX Runtime",
      "Safer to load than pickle",
      "Stable across scikit-learn versions"
    ],
    cons: [
      "Not every estimator/transformer is supported",
      "Extra conversion step and input-type bookkeeping",
      "Debugging conversion mismatches can be tricky for beginners"
    ],
    example: "A bank’s transaction system is written in Java. The fraud team trains a gradient-boosting pipeline in Python, converts it to ONNX, and the Java service loads it with ONNX Runtime for Java — no Python process in the payment path and no hand-written model code.",
    code: String.raw`# pip install skl2onnx onnxruntime
import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X = X.astype(np.float32)          # ONNX models expect explicit dtypes
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)

onnx_model = to_onnx(pipe, X[:1])  # infers the input signature from a sample row
with open("cancer_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

sess = ort.InferenceSession("cancer_model.onnx", providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
onnx_labels = sess.run(None, {input_name: X[:10]})[0]

print("sklearn:", pipe.predict(X[:10]))
print("onnx:   ", onnx_labels)
print("Match:", np.array_equal(pipe.predict(X[:10]), onnx_labels))`,
    output: "Prints the first ten predictions from scikit-learn and from ONNX Runtime, followed by `Match: True`. A file `cancer_model.onnx` is created.",
    pitfalls: [
      "Feeding float64 data to a model converted for float32 — ONNX Runtime raises a type error.",
      "Assuming every custom transformer converts — check support before committing to ONNX.",
      "Not verifying predictions match after conversion."
    ],
    related: ["model-serialization", "joblib", "pickle", "model-serving", "production-infrastructure"],
    next: ["dec-inference-mode"],
    nextText: "Whatever the file format, the next question is how predictions will be consumed.",
    advanced: "ONNX Runtime supports execution providers (CPU, CUDA, TensorRT, DirectML), graph optimisations and quantisation. For tree ensembles, the converted graph uses TreeEnsemble operators; probabilities may differ in the last decimal places from scikit-learn due to float32 arithmetic.",
  },

  'dec-inference-mode': {
    summary: "Choose batch, real-time or streaming inference based on who needs the prediction, how fast, and how many at once.",
    simple: "Before writing any serving code, ask: who uses the prediction and how quickly do they need it? If a report or CRM needs scores for many customers once a night, use batch inference. If a person or app waits for each answer (a web form, a checkout), use a real-time API. If events flow continuously (clicks, card transactions) and must be scored as they happen, use streaming inference.",
    why: "The inference mode drives everything downstream: the code you write, the infrastructure, the cost and the failure modes. Building a real-time API for something that is only needed once a day wastes money and adds on-call burden; running a nightly batch for something users wait on makes the product useless.",
    how: [
      "Who consumes the prediction — a person/app waiting, a downstream table, or an event pipeline?",
      "What latency is acceptable — milliseconds, minutes, or hours? If hours/overnight is fine → batch.",
      "Are the inputs available ahead of time (all customers in a table) → batch; only at request time (a form just submitted) → real-time.",
      "Do inputs arrive as a continuous high-volume stream that must be scored within seconds, often with features computed over recent events → streaming.",
      "Consider cost and complexity: batch is cheapest and simplest, real-time needs an always-on service, streaming needs a message broker (Kafka, Kinesis, Pub/Sub) and is the most complex.",
      "When unsure, start with batch; move to real-time only when a concrete use case needs it."
    ],
    example: "A telecom has three models. Churn risk is used by the retention team each Monday → batch job writing scores to a table. A credit-limit check runs while a customer fills out an online form → real-time FastAPI endpoint. A SIM-swap fraud detector must flag suspicious activity within seconds across millions of events → streaming consumer reading from Kafka.",
    pitfalls: [
      "Defaulting to a real-time API because it feels modern, when batch would do.",
      "Ignoring that real-time features (e.g. “purchases in last hour”) must be computable at request time.",
      "Choosing streaming without the team skills to operate a message broker."
    ],
    related: ["batch-vs-realtime-prediction", "batch-inference", "realtime-inference", "streaming-inference", "model-serving"],
    next: ["batch-inference", "realtime-inference", "streaming-inference"],
  },

  'batch-inference': {
    summary: "Score many rows at once on a schedule (nightly, hourly) and store the predictions in a file or table for later use.",
    simple: "Batch inference is like running the model as a scheduled job: load yesterday’s customers from a database or CSV, predict for all of them, and write the scores back to a table. Nobody waits on a single prediction; downstream reports, emails or dashboards read the stored results. It is the simplest and cheapest way to deploy most models.",
    why: "Many business decisions are not instant: which customers to call this week, which invoices to audit, which stores to restock. Batch scoring uses vectorised predictions (fast and cheap), needs no always-on server, is easy to re-run if something fails, and leaves a permanent record of every score.",
    how: [
      "Schedule a job (cron, Windows Task Scheduler, GitHub Actions schedule, Airflow, or a cloud scheduler).",
      "Read the new input data (CSV, Parquet, SQL query), in chunks if it is large.",
      "Validate the input: required columns present, types correct, no unexpected nulls.",
      "Load the saved Pipeline once and call `predict_proba` on the whole chunk.",
      "Attach the scores, model version and timestamp to each row.",
      "Write results to a table or file (often partitioned by date) and log row counts and score summaries for monitoring."
    ],
    whenToUse: [
      "Predictions are needed on a schedule, not instantly",
      "Inputs for all entities are available in advance",
      "Large volumes where per-request overhead would be wasteful",
      "You want the simplest, cheapest deployment"
    ],
    whenToAvoid: [
      "The prediction depends on information only available at request time",
      "Users or apps wait for the answer",
      "Scores go stale too quickly between runs (e.g. fraud on live transactions)"
    ],
    pros: [
      "Simple, cheap, no always-on service",
      "Fast vectorised scoring of millions of rows",
      "Easy to retry and audit; results are stored",
      "Fits naturally with data warehouses and BI tools"
    ],
    cons: [
      "Predictions can be stale between runs",
      "Wasted compute on entities that never use their score",
      "Needs a scheduler and storage for results"
    ],
    example: "An insurance company scores all 2 million policyholders every Sunday night for lapse risk. A Python job reads the week’s snapshot from the warehouse, scores it in chunks of 100,000 rows, and writes `policy_id, lapse_prob, model_version, scored_at` to a table that the retention team’s dashboard reads on Monday morning.",
    code: String.raw`import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["tenure", "monthly_fee", "support_calls", "usage_gb"]
MODEL_VERSION = "churn-1.2.0"

# --- setup for this demo: train + save a pipeline, create an "incoming" CSV ---
X, y = make_classification(n_samples=5000, n_features=4, random_state=42)
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(pd.DataFrame(X, columns=FEATURES), y)
joblib.dump(pipe, "churn_pipeline.joblib")
new = pd.DataFrame(np.random.default_rng(42).normal(size=(25_000, 4)), columns=FEATURES)
new.insert(0, "customer_id", range(100_000, 125_000))
new.to_csv("customers_today.csv", index=False)

# --- the batch scoring script ---
def score_file(in_path, out_path, model_path, chunksize=10_000):
    model = joblib.load(model_path)                 # load ONCE
    scored_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    parts = []
    for chunk in pd.read_csv(in_path, chunksize=chunksize):
        missing = set(FEATURES) - set(chunk.columns)
        if missing:
            raise ValueError(f"Input is missing columns: {missing}")
        chunk = chunk.dropna(subset=FEATURES)
        out = chunk[["customer_id"]].copy()
        out["churn_prob"] = model.predict_proba(chunk[FEATURES])[:, 1].round(4)
        out["model_version"] = MODEL_VERSION
        out["scored_at"] = scored_at
        parts.append(out)
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(out_path, index=False)
    return result

scores = score_file("customers_today.csv", "churn_scores.csv", "churn_pipeline.joblib")
print(f"Scored {len(scores):,} rows")
print(scores.head(3).to_string(index=False))
print("High-risk customers (p > 0.8):", int((scores.churn_prob > 0.8).sum()))`,
    output: "Prints `Scored 25,000 rows`, the first three scored rows (customer_id, churn_prob, model_version, scored_at), and the number of high-risk customers. A `churn_scores.csv` file is written.",
    pitfalls: [
      "Loading the whole input into memory when it is too large — use chunks or a distributed engine.",
      "Not stamping each score with the model version and timestamp — you cannot audit later.",
      "Silent failures: the scheduled job crashes and nobody notices stale scores — add alerts."
    ],
    related: ["dec-inference-mode", "batch-vs-realtime-prediction", "joblib", "model-versioning", "realtime-inference"],
    next: ["docker", "cicd", "s12"],
    nextText: "Package the script with Docker, run it on a schedule via CI/CD or an orchestrator, and monitor it in stage 12.",
  },

  'realtime-inference': {
    summary: "Serve predictions on demand through an always-on service (usually a REST API) that answers each request within milliseconds.",
    simple: "In real-time (online) inference, the model sits behind an API. An app sends one record — for example a patient’s glucose, BMI and age — and gets the prediction back immediately. The model is loaded once when the service starts and stays in memory. This is what your Flask diabetes app does; production versions add validation, authentication, tests and monitoring.",
    why: "Some predictions only make sense at the moment of interaction: a loan decision while the customer waits, a product recommendation on page load, a risk score as a nurse fills in a form. The inputs often do not exist until that moment, so they cannot be pre-computed in a batch.",
    how: [
      "Load the saved Pipeline once at service start-up.",
      "Expose an endpoint such as `POST /predict` that accepts JSON.",
      "Validate the input against a schema (Pydantic in FastAPI) and reject bad requests with a clear 422/400 error.",
      "Convert the input into a one-row DataFrame with the training column names and call `predict_proba`.",
      "Return the prediction plus the model version; log input, output and latency.",
      "Set a latency budget (e.g. p95 under 100 ms) and measure it; scale out with more replicas if traffic grows."
    ],
    whenToUse: [
      "A user or system waits for the answer",
      "Inputs are only known at request time",
      "Low-to-moderate request volumes that a few replicas can handle",
      "Interactive products (forms, apps, chatbots)"
    ],
    whenToAvoid: [
      "Scores are only needed periodically — batch is cheaper",
      "Very heavy models that cannot meet the latency budget without special hardware",
      "Extremely high event volumes better handled by streaming"
    ],
    pros: [
      "Fresh predictions using up-to-the-second inputs",
      "Natural fit for apps and websites",
      "Only computes what is requested"
    ],
    cons: [
      "Always-on service costs money even when idle (unless scale-to-zero)",
      "Needs uptime, scaling, security and on-call attention",
      "Latency constraints limit model complexity and feature lookups"
    ],
    example: "An e-commerce checkout calls a fraud API for each order. The API receives order amount, country and account age, returns a fraud probability in about 30 ms, and the checkout blocks orders above 0.9. Average traffic is 20 requests/second with peaks of 200 during sales, handled by auto-scaling replicas.",
    code: String.raw`import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["glucose", "bmi", "age", "blood_pressure"]
X, y = make_classification(n_samples=2000, n_features=4, n_informative=3,
                           n_redundant=0, random_state=42)
MODEL = make_pipeline(StandardScaler(), LogisticRegression()).fit(
    pd.DataFrame(X, columns=FEATURES), y)   # in a real API: load the saved pipeline once at start-up

def predict_one(payload: dict) -> dict:
    """What a /predict endpoint does for ONE request."""
    row = pd.DataFrame([payload], columns=FEATURES)
    prob = float(MODEL.predict_proba(row)[0, 1])
    return {"risk": round(prob, 3), "label": int(prob >= 0.5), "model_version": "1.0.0"}

# Measure latency the way you would for an API (many single requests)
latencies = []
for i in range(300):
    payload = dict(zip(FEATURES, X[i]))
    t0 = time.perf_counter()
    predict_one(payload)
    latencies.append((time.perf_counter() - t0) * 1000)

print("Example response:", predict_one(dict(zip(FEATURES, X[0]))))
print(f"p50 latency: {np.percentile(latencies, 50):.2f} ms")
print(f"p95 latency: {np.percentile(latencies, 95):.2f} ms")`,
    output: "Prints an example JSON-like response such as `{'risk': 0.873, 'label': 1, 'model_version': '1.0.0'}` and the median and 95th-percentile model latency (typically around a millisecond on a laptop, excluding network time).",
    pitfalls: [
      "Loading the model or opening DB connections inside every request.",
      "Measuring only average latency — users feel the slow tail (p95/p99).",
      "Feature mismatch: building the request row with columns in a different order or with different names than in training."
    ],
    related: ["dec-inference-mode", "rest-api", "fastapi", "model-serving", "input-validation", "batch-inference"],
    next: ["rest-api", "fastapi"],
    nextText: "Real-time inference is almost always delivered through a REST API — learn the basics, then build it with FastAPI.",
  },

  'streaming-inference': {
    summary: "Score events continuously as they flow through a message stream (Kafka, Kinesis, Pub/Sub), typically within seconds and at high volume.",
    simple: "In streaming inference there is no request/response from a user. Instead, events — card transactions, clicks, sensor readings — are published to a message broker such as Apache Kafka. A consumer service reads each event (or small micro-batch), often enriches it with features like “transactions in the last 10 minutes”, scores it with the model, and publishes the result to another stream or triggers an alert.",
    why: "Some problems need near-instant reaction to a never-ending flow of data at a volume where calling an API per event would be wasteful: fraud detection, real-time bidding, IoT anomaly alerts. Streaming systems handle buffering, ordering and replay, so a temporary outage does not lose events.",
    how: [
      "Producers publish events to a topic on a broker (Kafka, AWS Kinesis, Google Pub/Sub, Azure Event Hubs).",
      "A consumer service with the model loaded reads events from the topic.",
      "It computes streaming features (rolling counts, sums over time windows) — often kept in a fast store like Redis.",
      "It scores each event or a small micro-batch with the model.",
      "Results go to an output topic, a database, or an alerting system.",
      "Offsets/checkpoints record progress so the consumer can resume after a crash without losing or double-processing events."
    ],
    whenToUse: [
      "Continuous high-volume event data that must be acted on within seconds",
      "Features depend on recent event history (windows)",
      "The organisation already runs Kafka/Kinesis/Pub/Sub"
    ],
    whenToAvoid: [
      "A daily or hourly batch would meet the business need",
      "Low volume where a simple REST API is enough",
      "The team has no experience operating streaming infrastructure"
    ],
    pros: [
      "Lowest end-to-end delay for event data",
      "Scales to very high throughput",
      "Built-in buffering and replay improve resilience"
    ],
    cons: [
      "Most complex mode to build, test and operate",
      "Stateful window features are hard to keep consistent with training",
      "Debugging out-of-order or duplicated events is tricky"
    ],
    example: "A payments company streams 5,000 card transactions per second through Kafka. A consumer computes “amount vs. customer’s 30-day average” and “transactions in the last 5 minutes”, scores each transaction with a gradient-boosting model, and publishes high-risk ones to an `alerts` topic that freezes the card within two seconds.",
    code: String.raw`from collections import defaultdict, deque
import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(42)
# Train an anomaly model on "normal" transaction features: [amount, tx_in_last_5]
normal = np.column_stack([rng.gamma(2, 30, 3000), rng.poisson(1, 3000)])
model = IsolationForest(contamination=0.01, random_state=42).fit(normal)

def event_stream(n=2000):
    """Stand-in for a Kafka consumer loop: yields events one by one."""
    for t in range(n):
        card = int(rng.integers(0, 200))
        amount = float(rng.gamma(2, 30))
        if t in (500, 1500):                 # inject two fraud bursts
            for k in range(6):
                yield {"t": t + k * 0.01, "card": 7, "amount": 900.0}
        yield {"t": float(t), "card": card, "amount": amount}

recent = defaultdict(deque)                  # per-card timestamps (streaming state)
alerts = 0
for event in event_stream():
    q = recent[event["card"]]
    q.append(event["t"])
    while q and event["t"] - q[0] > 5:       # keep a 5-second window
        q.popleft()
    features = [[event["amount"], len(q)]]
    if model.predict(features)[0] == -1:     # -1 = anomaly
        alerts += 1
        if alerts <= 3:
            print("ALERT:", event, "tx_in_window:", len(q))
print("Total alerts:", alerts)`,
    output: "Prints the first few `ALERT` lines (mostly the injected card-7 bursts with large amounts and many transactions in the window) and the total number of alerts raised.",
    pitfalls: [
      "Computing window features differently in training (batch SQL) and in the stream — training/serving skew.",
      "Ignoring late or duplicate events.",
      "No back-pressure handling: the consumer falls behind and latency grows without anyone noticing."
    ],
    related: ["dec-inference-mode", "data-streams", "realtime-inference", "production-infrastructure", "model-monitoring"],
    next: ["production-infrastructure", "s12"],
    nextText: "Streaming needs solid infrastructure and close monitoring — see production infrastructure and stage 12.",
    advanced: "Frameworks such as Kafka Streams, Apache Flink and Spark Structured Streaming handle windowing, exactly-once semantics and state. Feature stores (e.g. Feast) help keep online (streaming) and offline (training) feature definitions identical.",
  },

  's11-api': {
    summary: "Expose the model as a web API: REST basics, FastAPI or Flask, input validation, authentication and automated API tests.",
    simple: "Most real-time models are served through a small web API: an app sends JSON to a URL and gets a prediction back. This group covers what REST means, how to build the service with FastAPI (recommended) or Flask, how to reject bad inputs, how to keep strangers out with an API key, and how to test it all automatically.",
  },

  'rest-api': {
    summary: "A web interface where clients use standard HTTP methods (GET, POST) on URLs and exchange JSON — the usual way apps call ML models.",
    simple: "REST is a set of conventions for web APIs. Each thing the API offers lives at a URL (an endpoint) like `/predict` or `/health`. Clients use HTTP methods: `GET` to read (e.g. health check, model info) and `POST` to send data (e.g. patient features for prediction). The server answers with JSON and a status code: 200 OK, 400/422 for bad input, 401 for missing credentials, 500 for a server error. Any language — JavaScript, Java, Excel macros — can call a REST API.",
    why: "A model inside Python is only usable by Python code on the same machine. A REST API turns it into a network service that a web front-end, mobile app or another back-end can call without knowing anything about scikit-learn. The HTTP contract (URL, method, JSON shape, status codes) decouples the model team from the app team.",
    how: [
      "Design endpoints: `POST /predict` (main work), `GET /health` (is the service alive?), optionally `GET /model-info` (version, features).",
      "Define the JSON request body, e.g. `{\"glucose\": 148, \"bmi\": 33.6, \"age\": 50}`.",
      "Define the JSON response, e.g. `{\"risk\": 0.81, \"label\": 1, \"model_version\": \"1.0.0\"}`.",
      "Return meaningful status codes: 200 success, 422 invalid input, 401 unauthorised, 500 unexpected error.",
      "Version the API in the path (`/v1/predict`) so you can change the contract later without breaking clients.",
      "Document it — FastAPI generates interactive docs automatically at `/docs`."
    ],
    whenToUse: [
      "Real-time predictions for web/mobile apps or other services",
      "Different teams or languages need to call the model",
      "You want a clear, testable contract around the model"
    ],
    whenToAvoid: [
      "Bulk scoring of millions of rows — batch jobs are more efficient",
      "Extremely low-latency internal calls where gRPC or in-process models fit better",
      "Event streams — use streaming consumers"
    ],
    pros: [
      "Universal: every language and tool can call HTTP/JSON",
      "Clear separation between model and application",
      "Easy to test, document, cache and load-balance"
    ],
    cons: [
      "Network and JSON overhead per call",
      "Needs security, scaling and uptime management",
      "Contract changes must be coordinated with clients"
    ],
    example: "The hospital’s patient-intake web app (written in React) sends `POST /v1/predict` with the patient’s measurements and receives a risk score. The ML team can retrain and redeploy the model without the web team changing a line, as long as the JSON contract stays the same.",
    code: String.raw`# Calling a deployed prediction API from Python (any language works the same way)
import requests

URL = "http://localhost:8000/v1/predict"
payload = {"glucose": 148, "bmi": 33.6, "age": 50, "blood_pressure": 72}
headers = {"X-API-Key": "my-secret-key"}

response = requests.post(URL, json=payload, headers=headers, timeout=5)
print(response.status_code)   # 200 if OK, 422 if invalid input, 401 if bad key
print(response.json())        # e.g. {"risk": 0.81, "label": 1, "model_version": "1.0.0"}`,
    output: "Against a running service it prints `200` and a JSON body like `{'risk': 0.81, 'label': 1, 'model_version': '1.0.0'}`. Without a running server, `requests` raises a connection error.",
    pitfalls: [
      "Using GET with a request body for predictions — use POST.",
      "Returning 200 with an error message inside the JSON — use proper status codes.",
      "Changing field names without versioning the endpoint, breaking existing clients."
    ],
    related: ["fastapi", "flask", "model-serving", "input-validation", "authentication", "realtime-inference"],
    next: ["fastapi"],
    nextText: "Build the API with FastAPI — it gives validation and docs for free.",
  },

  fastapi: {
    summary: "A modern Python web framework that uses type hints and Pydantic models for automatic input validation, JSON handling and interactive API docs.",
    simple: "FastAPI lets you declare an endpoint as a normal Python function. You describe the request body as a Pydantic class (field names, types, allowed ranges), and FastAPI automatically parses the JSON, validates it, returns a helpful 422 error if it is wrong, and generates interactive documentation at `/docs` where you can try the API in the browser. It runs on an ASGI server called Uvicorn and is fast enough for most ML workloads.",
    why: "Flask apps usually need hand-written checks like `if 'glucose' not in request.json`. FastAPI replaces that with declarative schemas, so invalid input never reaches the model, the docs are always in sync with the code, and tests are straightforward with `TestClient`. It has become the default choice for new Python ML APIs.",
    how: [
      "Install: `pip install fastapi uvicorn` (pin versions in requirements.txt).",
      "Load the saved Pipeline once at module level or in a lifespan/start-up handler.",
      "Define Pydantic `BaseModel` classes for the request and response, with `Field` limits (e.g. `ge=0`).",
      "Write `@app.post('/v1/predict')` taking the request model; convert it to a one-row DataFrame and predict.",
      "Add `GET /health` for load balancers and container platforms.",
      "Protect endpoints with a dependency that checks an API-key header.",
      "Run locally with `uvicorn main:app --reload` and open `http://127.0.0.1:8000/docs`."
    ],
    whenToUse: [
      "New ML prediction APIs in Python",
      "You want automatic validation and OpenAPI docs",
      "Async-friendly services or higher throughput needs"
    ],
    whenToAvoid: [
      "You already have a large, stable Flask codebase — migrating may not be worth it",
      "You need a full website with templates, admin and ORM — Django may fit better",
      "Pure batch jobs — no web framework needed"
    ],
    pros: [
      "Automatic request validation with Pydantic",
      "Interactive docs (`/docs`) generated from code",
      "Good performance and easy testing with TestClient",
      "Type hints make code self-documenting"
    ],
    cons: [
      "Async concepts can confuse beginners",
      "Pydantic v1 vs v2 differences in older tutorials",
      "Smaller ecosystem of extensions than Flask"
    ],
    example: "The Flask diabetes app is ported to FastAPI. The 25 lines of manual `if` checks are replaced by a `PatientIn` Pydantic model; nurses’ app developers explore the API at `/docs`; bad inputs like `\"age\": -5` now return a clear 422 error listing the problem field.",
    code: String.raw`# main.py  —  run with:  uvicorn main:app --reload
import os
import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

MODEL_VERSION = "1.0.0"
model = joblib.load("diabetes_pipeline_v1.joblib")   # loaded ONCE at start-up
API_KEY = os.environ.get("API_KEY", "change-me")      # set the real key as an env var

app = FastAPI(title="Diabetes Risk API", version=MODEL_VERSION)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_api_key(key: str = Security(api_key_header)) -> None:
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class PatientIn(BaseModel):
    glucose: float = Field(..., ge=0, le=400, description="Plasma glucose, mg/dL")
    bmi: float = Field(..., gt=10, lt=80)
    age: int = Field(..., ge=18, le=110)
    activity: str = Field("medium", pattern="^(low|medium|high)$")


class PredictionOut(BaseModel):
    risk: float
    label: int
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/v1/predict", response_model=PredictionOut, dependencies=[Depends(check_api_key)])
def predict(patient: PatientIn):
    row = pd.DataFrame([patient.model_dump()])        # same columns as training
    risk = float(model.predict_proba(row)[0, 1])
    return PredictionOut(risk=round(risk, 3), label=int(risk >= 0.5),
                         model_version=MODEL_VERSION)`,
    output: "Running `uvicorn main:app --reload` starts the server on http://127.0.0.1:8000. `GET /health` returns `{\"status\": \"ok\", \"model_version\": \"1.0.0\"}`; a valid POST to `/v1/predict` with the right `X-API-Key` returns e.g. `{\"risk\": 0.812, \"label\": 1, \"model_version\": \"1.0.0\"}`; an invalid age returns HTTP 422; a wrong key returns 401.",
    pitfalls: [
      "Defining the endpoint as `async def` and then doing slow blocking work inside — use plain `def` for scikit-learn calls so FastAPI runs them in a thread pool.",
      "Hard-coding the API key in source code — read it from an environment variable / secret manager.",
      "Pydantic v1 tutorials use `.dict()`; in v2 it is `.model_dump()`.",
      "Forgetting `--reload` is for development only; do not use it in production."
    ],
    related: ["rest-api", "flask", "input-validation", "authentication", "api-testing", "model-serving", "docker"],
    next: ["input-validation", "api-testing", "docker"],
    nextText: "Tighten input validation, add automated tests, then containerise the service.",
  },

  flask: {
    summary: "A lightweight, flexible Python web framework — a fine choice for small model APIs and demos, but validation and docs are manual.",
    simple: "Flask is the classic minimal Python web framework you already used for the diabetes app: `@app.route('/predict', methods=['POST'])`, read `request.get_json()`, return `jsonify(...)`. It is simple and has a huge ecosystem. Unlike FastAPI, it does not validate input or generate API docs by itself, so you add those yourself (or with extensions/Pydantic). For production, run it with a WSGI server such as Gunicorn instead of `app.run()`.",
    why: "Flask has been the go-to framework for small Python web services for over a decade. Many existing ML services, tutorials and company codebases use it, so knowing how to make a Flask model API production-ready is still very useful, even if new projects often choose FastAPI.",
    how: [
      "Create `app = Flask(__name__)` and load the saved Pipeline once at module level.",
      "Add `@app.get('/health')` and `@app.post('/predict')` routes.",
      "In `/predict`, read `request.get_json(silent=True)` and validate every field (presence, type, range) — return 400 with a message if invalid.",
      "Check an `X-API-Key` header before predicting; return 401 if wrong.",
      "Build a one-row DataFrame with training column names, predict, and return `jsonify(...)`.",
      "In production run with Gunicorn (Linux/containers) or Waitress (works on Windows), not the development server."
    ],
    whenToUse: [
      "Extending an existing Flask application",
      "Very small demos and prototypes",
      "When you also serve HTML pages (Jinja templates) alongside the API"
    ],
    whenToAvoid: [
      "New pure-JSON ML APIs where automatic validation and docs are valuable — FastAPI is easier",
      "Large APIs with many input schemas to validate by hand"
    ],
    pros: [
      "Very simple, minimal and well documented",
      "Huge ecosystem and community",
      "Easy to mix HTML pages and API endpoints"
    ],
    cons: [
      "No built-in input validation or OpenAPI docs",
      "Development server (`app.run`) is not for production",
      "More boilerplate for typed JSON APIs"
    ],
    example: "A student’s diabetes-prediction Flask app worked locally but crashed in a demo when a user typed “fifty” in the age field (a 500 error with a stack trace). Adding explicit validation returning a 400 message, an API-key check, and running under Gunicorn in Docker made it robust enough for a hospital pilot.",
    code: String.raw`# app.py  —  dev: python app.py   prod: gunicorn -w 2 -b 0.0.0.0:8000 app:app
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load("diabetes_pipeline_v1.joblib")
API_KEY = os.environ.get("API_KEY", "change-me")
RANGES = {"glucose": (0, 400), "bmi": (10, 80), "age": (18, 110)}


def validate(data):
    if not isinstance(data, dict):
        return "Body must be a JSON object"
    for field, (lo, hi) in RANGES.items():
        value = data.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return f"'{field}' must be a number"
        if not lo <= value <= hi:
            return f"'{field}' must be between {lo} and {hi}"
    return None


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    if request.headers.get("X-API-Key") != API_KEY:
        return jsonify(error="Invalid or missing API key"), 401
    data = request.get_json(silent=True)
    error = validate(data)
    if error:
        return jsonify(error=error), 400
    row = pd.DataFrame([{**{k: data[k] for k in RANGES},
                         "activity": data.get("activity", "medium")}])
    risk = float(model.predict_proba(row)[0, 1])
    return jsonify(risk=round(risk, 3), label=int(risk >= 0.5))


if __name__ == "__main__":
    app.run(debug=False, port=8000)`,
    output: "`POST /predict` with a valid body and key returns e.g. `{\"label\": 1, \"risk\": 0.812}`; `\"age\": \"fifty\"` returns HTTP 400 `{\"error\": \"'age' must be a number\"}`; a wrong key returns 401.",
    pitfalls: [
      "Leaving `debug=True` on a public server — the debugger allows code execution.",
      "Using `app.run()` in production instead of Gunicorn/Waitress.",
      "Trusting `request.json` blindly — missing fields cause 500 errors and leak stack traces."
    ],
    related: ["fastapi", "rest-api", "input-validation", "authentication", "model-serving"],
    next: ["input-validation", "api-testing"],
    nextText: "Whichever framework you use, strengthen validation and add automated API tests.",
  },
};
