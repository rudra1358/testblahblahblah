// Stage 11 — Model Deployment (part 2: serving, validation, auth, tests, infrastructure & release)
export default {
  'model-serving': {
    summary: "The running system that keeps a model loaded in memory and answers prediction requests reliably, quickly and at scale.",
    simple: "Model serving is everything around the `.predict()` call that makes it production-ready: loading the model once at start-up, warming it up, answering many requests in parallel, reporting health, logging, and swapping in a new model version safely. You can build it yourself (FastAPI + Uvicorn in Docker) or use a dedicated serving platform such as SageMaker endpoints, Vertex AI endpoints, Azure ML online endpoints, BentoML, or NVIDIA Triton.",
    why: "A model in a notebook handles one call at a time from one person. A served model must handle hundreds of concurrent users, survive crashes, report whether it is healthy, and be upgraded without downtime. Serving is the layer that provides those guarantees.",
    how: [
      "Load the model artifact once when the process starts; fail fast if it cannot be loaded.",
      "Run a warm-up prediction so the first real user is not slow.",
      "Expose `/health` (liveness) and optionally `/ready` (model loaded and ready) for the platform’s health checks.",
      "Run several worker processes or replicas to handle concurrent requests (e.g. Uvicorn/Gunicorn workers, or more containers).",
      "Log every request’s inputs, prediction, model version and latency.",
      "Roll out new model versions gradually and keep the previous one ready for rollback."
    ],
    whenToUse: [
      "Any real-time or near-real-time model used by applications",
      "Several models or versions must run side by side",
      "You need predictable latency and uptime"
    ],
    whenToAvoid: [
      "Predictions are only needed periodically — a batch job is simpler",
      "One-off analyses or internal notebooks"
    ],
    pros: [
      "Fresh predictions on demand",
      "Scales horizontally with replicas",
      "Managed platforms add autoscaling, logging and versioned endpoints"
    ],
    cons: [
      "Always-on infrastructure has ongoing cost",
      "More moving parts to monitor",
      "Managed platforms add vendor lock-in and their own learning curve"
    ],
    example: "A retailer serves a demand-forecast model and a recommendation model from the same FastAPI service in two containers on Cloud Run. Each container loads both models at start-up, warms them up, and reports `/ready` only after that, so the load balancer never sends traffic to a half-started replica.",
    code: String.raw`import time
import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=1000, n_features=5, random_state=42)
joblib.dump(LogisticRegression().fit(X, y), "model_v1.joblib")
joblib.dump(LogisticRegression(C=0.1).fit(X, y), "model_v2.joblib")


class ModelService:
    """Minimal serving wrapper: load once, warm up, health, predict, hot-swap."""

    def __init__(self, path, version):
        self.ready = False
        self.load(path, version)

    def load(self, path, version):
        new_model = joblib.load(path)
        new_model.predict(np.zeros((1, X.shape[1])))   # warm-up / smoke test
        self.model, self.version, self.ready = new_model, version, True

    def health(self):
        return {"ready": self.ready, "model_version": self.version}

    def predict(self, features):
        t0 = time.perf_counter()
        prob = float(self.model.predict_proba([features])[0, 1])
        ms = (time.perf_counter() - t0) * 1000
        return {"prob": round(prob, 3), "version": self.version, "latency_ms": round(ms, 2)}


service = ModelService("model_v1.joblib", "1.0.0")
print(service.health())
print(service.predict(X[0].tolist()))
service.load("model_v2.joblib", "1.1.0")      # swap only after the new model loads OK
print(service.health())
print(service.predict(X[0].tolist()))`,
    output: "Prints health `{'ready': True, 'model_version': '1.0.0'}`, a prediction tagged with version 1.0.0 and its latency, then the same after hot-swapping to version 1.1.0 (probability changes slightly because of the different regularisation).",
    pitfalls: [
      "Reporting healthy before the model has loaded — traffic hits a broken replica.",
      "Using many worker processes with a large model — each worker loads its own copy and memory explodes.",
      "No version in responses or logs, so you cannot tell which model produced a bad prediction."
    ],
    related: ["fastapi", "realtime-inference", "docker", "production-infrastructure", "model-versioning", "aws", "gcp"],
    next: ["input-validation", "docker"],
    nextText: "Protect the service from bad input, then package it in a container.",
  },

  'input-validation': {
    summary: "Checking every incoming request (fields, types, ranges, allowed categories) before it reaches the model, and rejecting bad data with a clear error.",
    simple: "Your model will happily return a number for garbage input like an age of -5 or a BMI of 900, and that number will look believable. Input validation stops this at the door: each field must exist, have the right type, lie in a sensible range, and use an allowed category. In FastAPI you declare these rules in a Pydantic model, and invalid requests automatically get an HTTP 422 response explaining what is wrong.",
    why: "Models fail silently: they do not raise errors on nonsense, they just predict nonsense. Validation protects prediction quality, prevents crashes (a string where a number is expected), blocks some attacks (huge payloads), and gives client developers precise error messages, which saves hours of debugging between teams.",
    how: [
      "List every input feature with its type, unit and realistic range (use the training data and domain knowledge).",
      "Write a Pydantic `BaseModel` with `Field(ge=..., le=...)` for numeric ranges.",
      "Use `Literal[...]` (or an Enum) for categorical fields so only known categories are accepted.",
      "Add cross-field checks with `@model_validator` (e.g. diastolic < systolic blood pressure).",
      "Forbid unexpected fields with `model_config = ConfigDict(extra='forbid')` so typos are caught.",
      "Log rejected requests — a spike in 422s often signals a broken client or data drift."
    ],
    whenToUse: [
      "Every public or internal prediction API",
      "Batch jobs reading data from other teams’ tables",
      "Anywhere a wrong but plausible prediction would be costly"
    ],
    whenToAvoid: [
      "Do not skip it — but avoid ranges so tight that legitimate rare cases (e.g. very high glucose) are rejected; flag them instead"
    ],
    pros: [
      "Prevents silent garbage-in/garbage-out predictions",
      "Clear 422 messages speed up integration",
      "Pydantic schemas double as API documentation",
      "Reduces crashes and some security risks"
    ],
    cons: [
      "Ranges and categories must be maintained when the model changes",
      "Over-strict rules can block valid edge cases",
      "Slight per-request overhead (usually negligible)"
    ],
    example: "A mobile app sent BMI in pounds-per-square-inch by mistake after an update, producing values around 4,000. Without validation the diabetes API returned high-risk scores for everyone. With `bmi: float = Field(gt=10, lt=80)` the API returned 422 errors instead, the alert on rejected requests fired within minutes, and the app was patched the same day.",
    code: String.raw`# pip install pydantic   (installed automatically with FastAPI)
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class PatientIn(BaseModel):
    model_config = ConfigDict(extra="forbid")          # reject unknown fields (typos)

    glucose: float = Field(..., ge=0, le=400, description="mg/dL")
    bmi: float = Field(..., gt=10, lt=80)
    age: int = Field(..., ge=18, le=110)
    systolic_bp: int = Field(..., ge=60, le=250)
    diastolic_bp: int = Field(..., ge=30, le=150)
    activity: Literal["low", "medium", "high"] = "medium"

    @model_validator(mode="after")
    def check_blood_pressure(self):
        if self.diastolic_bp >= self.systolic_bp:
            raise ValueError("diastolic_bp must be lower than systolic_bp")
        return self


good = {"glucose": 148, "bmi": 33.6, "age": 50, "systolic_bp": 130, "diastolic_bp": 85}
print(PatientIn.model_validate(good))

bad = {"glucose": 148, "bmi": 4000, "age": "fifty", "systolic_bp": 80,
       "diastolic_bp": 90, "activty": "low"}
try:
    PatientIn.model_validate(bad)
except ValidationError as e:
    for err in e.errors():
        print(err["loc"], "->", err["msg"])`,
    output: "Prints the parsed valid patient, then one line per problem in the bad request, e.g. `('bmi',) -> Input should be less than 80`, `('age',) -> Input should be a valid integer…`, `('activty',) -> Extra inputs are not permitted`. In FastAPI the same errors are returned automatically as an HTTP 422 JSON response.",
    pitfalls: [
      "Validating types but not ranges — `age: int` still accepts -5.",
      "Silently clipping or fixing bad values instead of rejecting/flagging them.",
      "Forgetting that the cross-field validator only runs after individual fields pass."
    ],
    related: ["fastapi", "rest-api", "authentication", "invalid-records", "data-quality-assessment", "data-drift"],
    next: ["authentication", "api-testing"],
    nextText: "With inputs checked, control who may call the API, then test the whole contract.",
  },

  authentication: {
    summary: "Making sure only allowed clients can call your model API — from a simple API-key header to OAuth2/JWT tokens or cloud IAM.",
    simple: "Authentication answers “who is calling?”. Without it, anyone who finds your URL can use (and abuse) your model and run up your cloud bill. The simplest approach for a model API is an API key: each client sends a secret string in a header like `X-API-Key`, and the server rejects requests without the right key with HTTP 401. Larger systems use OAuth2/JWT tokens or the cloud platform’s identity system (IAM). Authorization is the related question “what is this caller allowed to do?”.",
    why: "Model APIs often expose sensitive logic (credit, health) and cost money per call. Authentication prevents unauthorised use, enables per-client rate limits and usage tracking, and is usually required by security and privacy reviews before a model can go live.",
    how: [
      "Generate a long random key per client (e.g. `python -c \"import secrets; print(secrets.token_urlsafe(32))\"`).",
      "Store keys outside the code: environment variables locally, a secret manager in the cloud.",
      "In FastAPI, declare `APIKeyHeader(name='X-API-Key')` and a dependency that checks it.",
      "Compare keys with `secrets.compare_digest` (constant-time, avoids timing attacks).",
      "Return 401 for missing/invalid keys; never reveal which part was wrong.",
      "Always serve over HTTPS so keys are not sent in plain text; rotate keys periodically."
    ],
    whenToUse: [
      "Any API reachable from the internet",
      "Internal APIs with cost or privacy implications",
      "When you need to know which client made which request"
    ],
    whenToAvoid: [
      "A purely public demo with no sensitive data — but still add rate limits",
      "Do not invent your own crypto or password scheme — use API keys, OAuth2 or platform IAM"
    ],
    pros: [
      "Blocks anonymous abuse and surprise bills",
      "Per-client tracking and rate limiting",
      "API keys are simple to implement and test"
    ],
    cons: [
      "Keys can leak (Git commits, logs, front-end code) and must be rotated",
      "API keys identify an app, not an individual user",
      "OAuth2/JWT adds complexity"
    ],
    example: "A startup published its churn API on Render without auth. A scraper found it and sent millions of requests in a weekend. After adding an `X-API-Key` check (keys stored as Render environment variables) plus rate limiting, unauthorised calls received 401 and the bill returned to normal.",
    code: String.raw`# security.py — reusable API-key dependency for FastAPI
import os
import secrets
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader

# e.g. API_KEYS="mobile-app:Kd8...,crm:x9P..."  (set in env vars / secret manager)
_raw = os.environ.get("API_KEYS", "")
VALID_KEYS = dict(item.split(":", 1)[::-1] for item in _raw.split(",") if ":" in item)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_client(api_key: str = Security(api_key_header)) -> str:
    """Return the client name for a valid key, otherwise raise 401."""
    if api_key:
        for key, client in VALID_KEYS.items():
            if secrets.compare_digest(api_key, key):
                return client
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Invalid or missing API key")


app = FastAPI()


@app.post("/v1/predict")
def predict(payload: dict, client: str = Depends(get_client)):
    # ... validate + predict ...
    return {"client": client, "risk": 0.42}`,
    output: "With `API_KEYS=\"crm:abc123\"`, a request carrying header `X-API-Key: abc123` returns `{\"client\": \"crm\", \"risk\": 0.42}`; a missing or wrong key returns HTTP 401 `{\"detail\": \"Invalid or missing API key\"}`.",
    pitfalls: [
      "Committing keys to Git or embedding them in browser/mobile code where anyone can read them.",
      "Comparing keys with `==` (timing side-channel) — use `secrets.compare_digest`.",
      "Serving over plain HTTP, exposing keys on the network."
    ],
    related: ["fastapi", "rest-api", "input-validation", "api-testing", "cloud-deployment"],
    next: ["api-testing"],
    nextText: "Write automated tests proving that valid keys work and invalid ones are rejected.",
  },

  'api-testing': {
    summary: "Automated tests (pytest + FastAPI’s TestClient) that check your API’s endpoints, status codes, validation, authentication and a few known predictions.",
    simple: "API tests call your endpoints in code, exactly like a client would, and assert the answers: `/health` returns 200, a valid patient returns a risk between 0 and 1, an invalid age returns 422, a missing key returns 401. FastAPI’s `TestClient` lets you do this without starting a server. Run them with `pytest` on every change, locally and in CI, so you find breakages before users do.",
    why: "Deployments break in boring ways: a renamed field, a new scikit-learn version, a missing file in the Docker image. Manual clicking in `/docs` does not scale and is easy to forget. Automated tests make every release check the same contract and give you confidence to retrain and redeploy often.",
    how: [
      "Install test tools: `pip install pytest httpx` (TestClient needs httpx).",
      "Create `tests/test_api.py`; set the API key via environment variable before importing the app.",
      "Test the happy path: valid input → 200, response fields present, probability in [0, 1].",
      "Test failures: invalid values → 422, missing key → 401, unknown fields → 422.",
      "Add a regression test: a fixed reference patient should get roughly the same risk as the released model (catches accidental model or preprocessing changes).",
      "Run `pytest -q` locally and in the CI pipeline before building the Docker image."
    ],
    whenToUse: [
      "Every API you deploy, from the very first version",
      "Before and after retraining or upgrading libraries",
      "As the gate in a CI/CD pipeline"
    ],
    whenToAvoid: [
      "Do not rely only on tests against the live production URL — they are slow, flaky and can hit real data",
      "Do not test exact probabilities to many decimals — use tolerances"
    ],
    pros: [
      "Catches contract and packaging bugs automatically",
      "Fast: TestClient needs no running server",
      "Documents expected behaviour for teammates",
      "Enables safe, frequent redeploys"
    ],
    cons: [
      "Tests must be maintained when the API changes",
      "Unit tests do not prove performance under load (use a load-testing tool for that)",
      "Requires the model artifact to be available in the test environment"
    ],
    example: "After upgrading pandas, the diabetes API began returning 500 errors because a column became the wrong dtype. The CI pipeline’s `test_valid_patient_returns_risk` failed on the pull request, so the broken image was never deployed.",
    code: String.raw`# tests/test_api.py  —  run with:  pytest -q
import os

os.environ["API_KEY"] = "test-key"        # must be set BEFORE importing the app

from fastapi.testclient import TestClient  # noqa: E402
from main import app                       # noqa: E402

client = TestClient(app)
HEADERS = {"X-API-Key": "test-key"}
PATIENT = {"glucose": 148, "bmi": 33.6, "age": 50, "activity": "low"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_valid_patient_returns_risk():
    r = client.post("/v1/predict", json=PATIENT, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk"] <= 1.0
    assert body["label"] in (0, 1)
    assert body["model_version"]


def test_invalid_age_is_rejected():
    r = client.post("/v1/predict", json={**PATIENT, "age": -5}, headers=HEADERS)
    assert r.status_code == 422


def test_missing_api_key_is_rejected():
    r = client.post("/v1/predict", json=PATIENT)
    assert r.status_code == 401


def test_reference_patient_is_stable():
    # value recorded when model 1.0.0 was released; tolerance allows tiny float noise
    r = client.post("/v1/predict", json=PATIENT, headers=HEADERS)
    assert abs(r.json()["risk"] - 0.81) < 0.05`,
    output: "`pytest -q` prints something like `5 passed in 1.2s`. If a field is renamed or validation is removed, the corresponding test fails with a clear assertion message.",
    pitfalls: [
      "Setting the API-key env var after the app module has already read it.",
      "Asserting exact float equality on probabilities.",
      "Tests that pass locally but fail in CI because the model file is not available there — generate or download it in the pipeline."
    ],
    related: ["fastapi", "input-validation", "authentication", "cicd", "docker"],
    next: ["docker", "cicd"],
    nextText: "With tests passing, package the service in Docker and run the tests automatically in CI/CD.",
  },

  's11-infra': {
    summary: "Packaging and releasing the model service: Docker, cloud platforms (AWS, Azure, GCP and free tiers), CI/CD, versioning and artifact storage.",
    simple: "Once the API works on your laptop, it has to run somewhere else, reliably and repeatably. This group covers putting the service in a Docker container, choosing a cloud or free hosting platform, automating tests and builds with CI/CD, and keeping track of model versions and the files (artifacts) that make up each release.",
  },

  docker: {
    summary: "Package your code, model file, Python version and pinned dependencies into a container image that runs identically on any machine or cloud.",
    simple: "Docker solves “it works on my machine”. A Dockerfile is a recipe: start from a base image (e.g. `python:3.11-slim`), install the exact packages from `requirements.txt`, copy your code and model, and say which command starts the app. `docker build` turns the recipe into an image; `docker run` starts a container from it. The same image runs on your Windows laptop (via Docker Desktop with WSL 2), a CI server and Cloud Run or AWS.",
    why: "A pickled scikit-learn model only loads reliably with the same library versions, and servers rarely match your laptop. Containers freeze the whole environment, make deployments reproducible, and are the common input format for almost every cloud platform (Cloud Run, ECS, Azure Container Apps, SageMaker, Render, Hugging Face Spaces).",
    how: [
      "Pin dependencies in `requirements.txt` (e.g. `scikit-learn==1.5.2`, `fastapi==…`, `uvicorn==…`) using the versions you trained with.",
      "Write a `Dockerfile`: base image, working directory, install requirements first (for layer caching), copy code and model, expose a port, set the start command.",
      "Add a `.dockerignore` (exclude `.venv`, `data/`, notebooks, `.git`) to keep the image small.",
      "Build: `docker build -t diabetes-api:1.0.0 .`",
      "Run locally: `docker run -p 8000:8000 -e API_KEY=dev-key diabetes-api:1.0.0` and open http://localhost:8000/docs.",
      "Push the image to a registry (Docker Hub, GitHub Container Registry, AWS ECR, Google Artifact Registry, Azure Container Registry) for deployment."
    ],
    whenToUse: [
      "Deploying any model service or batch job to a server or cloud",
      "Sharing a reproducible environment with teammates or CI",
      "Running several services with different dependency versions on one machine"
    ],
    whenToAvoid: [
      "Pure serverless function platforms that take a zip of code (though many also accept containers)",
      "Quick local experiments where a virtual environment is enough"
    ],
    pros: [
      "Same environment everywhere — no version surprises",
      "Accepted by almost all hosting and cloud platforms",
      "Images are versioned and easy to roll back",
      "Isolates dependencies between projects"
    ],
    cons: [
      "Learning curve (images, layers, ports, volumes)",
      "Images can become large (ML libraries are big)",
      "On Windows needs Docker Desktop with WSL 2, which uses noticeable RAM"
    ],
    example: "The diabetes API ran on the developer’s laptop but crashed on the hospital’s server with a scikit-learn version error. Packaging it with a Dockerfile pinned to the training versions produced an image that started cleanly on the server, in CI and on Cloud Run without changes.",
    codeLang: 'dockerfile',
    code: String.raw`# Dockerfile — FastAPI model service
FROM python:3.11-slim

# Don't write .pyc files; flush logs straight to the console
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# 1) Install dependencies first so this layer is cached between code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Copy the application code and the saved pipeline
COPY main.py .
COPY models/diabetes_pipeline_v1.joblib ./diabetes_pipeline_v1.joblib

# 3) Run as a non-root user (safer)
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# 4) Start the API. Platforms like Cloud Run and Render override $PORT; locally it is 8000.
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port $PORT --workers 2"]`,
    output: "`docker build -t diabetes-api:1.0.0 .` produces an image; `docker run -p 8000:8000 -e API_KEY=dev-key diabetes-api:1.0.0` starts Uvicorn and the API is available at http://localhost:8000 (docs at /docs).",
    pitfalls: [
      "Binding Uvicorn to `127.0.0.1` inside the container — it must listen on `0.0.0.0` to be reachable.",
      "Copying the whole project (including `.venv` and data) — use `.dockerignore`.",
      "Baking secrets (API keys) into the image — pass them as environment variables at run time.",
      "Unpinned `requirements.txt` — the image changes every time you rebuild."
    ],
    related: ["fastapi", "cloud-deployment", "cicd", "model-serving", "artifact-management", "production-infrastructure"],
    next: ["cloud-deployment", "cicd"],
    nextText: "Push the image to a platform, and automate the build with CI/CD.",
  },

  'cloud-deployment': {
    summary: "Running your containerised model on someone else’s servers — from free hobby tiers (Render, Railway, Hugging Face Spaces) to AWS, Azure and Google Cloud.",
    simple: "Cloud deployment means renting computing instead of running the model on your own machine. Options range from simple platforms where you connect a GitHub repo or a Docker image and get a public URL (Render, Railway, Hugging Face Spaces), to serverless containers that scale to zero (Google Cloud Run, AWS App Runner/Lambda, Azure Container Apps), to full ML platforms (SageMaker, Vertex AI, Azure ML) with model registries, managed endpoints and monitoring. Pick the simplest option that meets your traffic, latency, security and budget needs.",
    why: "Your laptop is not always on, not reachable from the internet, and not secure enough for production. Cloud platforms give you uptime, HTTPS, autoscaling, logging and managed security — and for small projects, free or very cheap tiers let you deploy a portfolio project without a credit-card surprise if you set limits.",
    how: [
      "Clarify needs: expected requests per day, latency target, data sensitivity (health data may require specific regions/compliance), and budget.",
      "For a portfolio demo: try Hugging Face Spaces (Docker or Gradio/Streamlit), Render or Railway — check their current free-tier limits; free services often sleep when idle (slow first request).",
      "For production on a small budget: deploy the Docker image to a serverless container service (Cloud Run, AWS App Runner, Azure Container Apps) that scales to zero when unused.",
      "For teams needing managed MLOps (registries, pipelines, monitored endpoints): use SageMaker, Vertex AI or Azure ML.",
      "Store secrets (API keys) in the platform’s secret manager or environment variables, never in the image.",
      "Set budget alerts and max-instance limits before going live; check the provider’s pricing page and free-tier terms, which change over time."
    ],
    whenToUse: [
      "Any model that must be reachable by other people or systems",
      "Variable traffic that benefits from autoscaling",
      "When you need managed HTTPS, logging and uptime"
    ],
    whenToAvoid: [
      "Strict data-residency rules that forbid external hosting — use on-premise servers",
      "Constant heavy load where owned hardware is cheaper long-term",
      "Offline/edge use cases (factory floor without internet)"
    ],
    pros: [
      "No hardware to manage; global availability",
      "Free/low-cost tiers for learning and demos",
      "Autoscaling and scale-to-zero save money for spiky traffic",
      "Managed security, HTTPS and logging"
    ],
    cons: [
      "Costs can grow unexpectedly without budgets and limits",
      "Vendor lock-in with platform-specific services",
      "Cold starts on scale-to-zero and free tiers",
      "Learning each provider’s IAM and networking takes time"
    ],
    example: "A student deploys the diabetes API Docker image to Hugging Face Spaces for a portfolio demo (free, sleeps when idle). Later, a clinic pilot needs a private, always-reachable service with logs, so the same image is deployed to Google Cloud Run with authentication required, min-instances 0 and a monthly budget alert.",
    codeLang: 'bash',
    code: String.raw`# Example: deploy the container to Google Cloud Run from the project folder
# (one-time) log in and choose your project
gcloud auth login
gcloud config set project my-ml-project

# Build from source (uses the Dockerfile) and deploy as a service
gcloud run deploy diabetes-api \
  --source . \
  --region europe-west1 \
  --set-env-vars API_KEY=replace-with-secret \
  --max-instances 3

# Test the public URL printed by the deploy command
curl -X POST "https://<your-service-url>/v1/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-with-secret" \
  -d '{"glucose": 148, "bmi": 33.6, "age": 50, "activity": "low"}'`,
    output: "The deploy command builds the image, creates the Cloud Run service and prints its HTTPS URL. The curl call returns a JSON prediction such as `{\"risk\":0.812,\"label\":1,\"model_version\":\"1.0.0\"}`.",
    pitfalls: [
      "No budget alert or max-instance limit — a bug or traffic spike becomes a large bill.",
      "Putting real secrets on the command line or in the image; use the platform’s secret manager for production.",
      "Forgetting free tiers sleep when idle, then being surprised by a 30-second first request in a demo.",
      "Deploying health data to a region or service not approved by your compliance team."
    ],
    related: ["docker", "aws", "azure", "gcp", "cicd", "production-infrastructure", "authentication"],
    next: ["cicd", "aws", "gcp"],
    nextText: "Automate deployments with CI/CD, and look at the major providers’ ML services.",
  },

  aws: {
    summary: "Amazon Web Services options for ML deployment: SageMaker for managed ML endpoints, Lambda for serverless functions, ECS/App Runner for containers.",
    simple: "AWS offers several ways to run a model. **SageMaker** is the full ML platform: training jobs, a model registry, and managed real-time, serverless or batch-transform endpoints. **Lambda** runs a function on each request and charges only for execution time — good for small, infrequent models (container images are supported, within size and timeout limits). **ECS (with Fargate)** and **App Runner** run your own Docker container as a service without managing servers. AWS has a free tier for new accounts with limited usage of many services; check current terms before relying on it.",
    why: "AWS is the most widely used cloud, so many companies’ data already lives there (S3, Redshift). Deploying next to the data reduces latency and security reviews, and SageMaker adds MLOps features that would otherwise take weeks to build.",
    how: [
      "Small, infrequent predictions with a light model → Lambda (behind API Gateway or a function URL).",
      "Your own FastAPI container, steady traffic, minimal ML extras → App Runner or ECS on Fargate, with the image in ECR.",
      "Managed ML lifecycle (registry, autoscaling endpoints, monitoring, A/B variants) → SageMaker endpoints; SageMaker Batch Transform for batch scoring.",
      "Store models and data in S3; control access with IAM roles rather than access keys in code.",
      "Use CloudWatch for logs, metrics and alarms; set AWS Budgets alerts."
    ],
    whenToUse: [
      "Your organisation already uses AWS or stores data in S3",
      "You need a managed ML platform with registry and endpoint monitoring (SageMaker)",
      "Spiky, low-volume workloads suited to Lambda"
    ],
    whenToAvoid: [
      "A student demo — simpler free platforms are quicker to set up",
      "Large models that exceed Lambda’s package size/memory/timeout limits",
      "Teams unwilling to learn IAM — misconfigured permissions are a common blocker"
    ],
    pros: [
      "Broadest set of services and regions",
      "SageMaker covers training → registry → endpoints → monitoring",
      "Lambda’s pay-per-request pricing is cheap for low traffic",
      "Deep integration with S3 and other AWS data services"
    ],
    cons: [
      "Steep learning curve (IAM, VPCs, many overlapping services)",
      "Always-on SageMaker real-time endpoints bill per instance-hour even when idle",
      "Easy to leave resources running and get billed"
    ],
    example: "An e-commerce company stores clickstream data in S3. Its recommendation model is registered in the SageMaker Model Registry and served on an autoscaling SageMaker endpoint, while a light “is this a bulk order?” model runs on Lambda because it is called only a few hundred times a day.",
    code: String.raw`# Calling a deployed SageMaker endpoint from Python (pip install boto3)
import json
import boto3

runtime = boto3.client("sagemaker-runtime", region_name="eu-west-1")
payload = {"glucose": 148, "bmi": 33.6, "age": 50, "activity": "low"}

response = runtime.invoke_endpoint(
    EndpointName="diabetes-risk-v1",          # the name you gave the endpoint
    ContentType="application/json",
    Body=json.dumps(payload),
)
print(json.loads(response["Body"].read()))`,
    output: "Prints the JSON prediction returned by the endpoint’s inference code, e.g. `{'risk': 0.81, 'label': 1}`. Requires AWS credentials with permission to invoke that endpoint.",
    pitfalls: [
      "Leaving a SageMaker real-time endpoint running after a demo — it bills continuously; delete it or use serverless inference.",
      "Hard-coding AWS access keys in code; use IAM roles.",
      "Choosing Lambda for a large model and hitting cold-start or size limits."
    ],
    related: ["cloud-deployment", "gcp", "azure", "docker", "model-registry", "production-infrastructure"],
    next: ["cicd"],
    nextText: "Whichever cloud you choose, automate the release with CI/CD.",
  },

  azure: {
    summary: "Microsoft Azure’s ML deployment options: Azure Machine Learning managed online/batch endpoints, plus Azure Container Apps and Functions for your own containers.",
    simple: "**Azure Machine Learning** (Azure ML) is Microsoft’s ML platform: workspaces, experiment tracking with MLflow, a model registry, and managed online endpoints (real-time) and batch endpoints. For a simple containerised FastAPI service, **Azure Container Apps** or **App Service** run your Docker image; **Azure Functions** fits small serverless models. Azure offers a free account with limited credits and free services for new users, and student offers exist — check the current terms.",
    why: "Many enterprises standardise on Microsoft (Office 365, Active Directory/Entra ID, SQL Server). Azure ML integrates with that identity and security setup, which often makes it the approved route to production inside such companies. As a Windows + VS Code user you also get good tooling via VS Code extensions.",
    how: [
      "Your own container, simple needs → Azure Container Apps (can scale to zero) or App Service, with the image in Azure Container Registry.",
      "Small event-driven or infrequent predictions → Azure Functions.",
      "Managed ML lifecycle (registry, blue/green traffic splitting between deployments, monitoring) → Azure ML managed online endpoints.",
      "Scoring large datasets on a schedule → Azure ML batch endpoints or pipelines.",
      "Use managed identities and Key Vault for secrets; Azure Monitor / Application Insights for logs and alerts; set cost budgets."
    ],
    whenToUse: [
      "Your company runs on Microsoft/Azure and Entra ID",
      "You want MLflow-compatible tracking and a registry tied to managed endpoints",
      "You need built-in traffic splitting between model versions"
    ],
    whenToAvoid: [
      "Quick personal demos — free hobby platforms are faster",
      "Your data and team are already on AWS or GCP"
    ],
    pros: [
      "Strong enterprise identity and compliance integration",
      "Managed endpoints with traffic splitting for safe rollouts",
      "MLflow integration for tracking and registry",
      "Good VS Code tooling"
    ],
    cons: [
      "Many concepts (workspace, environment, compute, endpoint, deployment) to learn",
      "Managed online endpoints run on instances that cost money while deployed",
      "Portal and SDK versions change; older tutorials may be outdated"
    ],
    example: "A bank on Microsoft 365 deploys its credit-risk model to an Azure ML managed online endpoint. The new model version gets 10% of traffic via the endpoint’s traffic split while the old one handles 90%, and access is restricted to the bank’s internal network and Entra ID identities.",
    pitfalls: [
      "Leaving managed endpoints or compute instances running after experiments.",
      "Mixing up the Azure ML SDK v1 and v2 examples — they are not compatible.",
      "Not registering the environment (pinned dependencies) with the model, leading to version mismatches."
    ],
    related: ["cloud-deployment", "aws", "gcp", "docker", "model-registry", "mlflow"],
    next: ["cicd"],
    nextText: "Automate deployments to Azure with a CI/CD pipeline.",
  },

  gcp: {
    summary: "Google Cloud options: Cloud Run for serverless containers (scale to zero), Vertex AI for managed ML endpoints, pipelines and batch prediction.",
    simple: "**Cloud Run** runs any Docker container behind an HTTPS URL and scales down to zero instances when there is no traffic, so you pay mainly for actual request time — a great fit for a FastAPI model service. **Vertex AI** is Google’s ML platform: model registry, managed online endpoints, batch prediction jobs, pipelines and model monitoring. Google Cloud has a free tier (Cloud Run includes a monthly free usage allowance) and trial credits for new accounts; check the current details on Google’s pricing pages.",
    why: "Cloud Run is one of the simplest ways to put a Docker image into production with HTTPS, autoscaling and logging, without learning Kubernetes. Vertex AI adds managed ML lifecycle features and integrates with BigQuery, which is convenient when your data already lives there.",
    how: [
      "FastAPI container with variable traffic → Cloud Run (deploy with `gcloud run deploy --source .` or from Artifact Registry).",
      "Need a managed model registry, monitored endpoints or GPUs → Vertex AI endpoints.",
      "Score a BigQuery table or files in Cloud Storage → Vertex AI batch prediction, or a Cloud Run job running your batch script.",
      "Store secrets in Secret Manager; restrict access with IAM (Cloud Run can require authenticated callers).",
      "Use Cloud Logging and Monitoring for logs and alerts; set budget alerts in Billing."
    ],
    whenToUse: [
      "You want the easiest serverless container hosting with scale-to-zero",
      "Your data is in BigQuery or Cloud Storage",
      "You need managed ML endpoints and pipelines (Vertex AI)"
    ],
    whenToAvoid: [
      "Your organisation is committed to AWS or Azure",
      "Workloads needing long-running in-memory state across requests on scale-to-zero instances"
    ],
    pros: [
      "Cloud Run: simple, HTTPS by default, scales to zero, free monthly allowance",
      "Vertex AI integrates with BigQuery and has managed monitoring",
      "`gcloud` CLI and Cloud Build make source-to-deploy easy"
    ],
    cons: [
      "Cold starts after scaling to zero (set min-instances to 1 if latency matters, which costs more)",
      "Vertex AI online endpoints bill for provisioned nodes while deployed",
      "IAM and service-account setup can confuse beginners"
    ],
    example: "A logistics startup deploys its delivery-time model as a FastAPI container on Cloud Run. Traffic is near zero at night, so the service scales to zero and costs almost nothing; during the day it scales to several instances. A nightly Cloud Run job re-scores all open orders from BigQuery.",
    codeLang: 'bash',
    code: String.raw`# Build the image with Cloud Build and store it in Artifact Registry
gcloud builds submit --tag europe-west1-docker.pkg.dev/my-ml-project/ml/diabetes-api:1.0.0

# Deploy that exact image version to Cloud Run, requiring authenticated callers
gcloud run deploy diabetes-api \
  --image europe-west1-docker.pkg.dev/my-ml-project/ml/diabetes-api:1.0.0 \
  --region europe-west1 \
  --no-allow-unauthenticated \
  --min-instances 0 \
  --max-instances 3`,
    output: "Cloud Build builds and pushes the image; Cloud Run creates a new revision of `diabetes-api` serving image version 1.0.0 and prints its HTTPS URL. Callers need a Google identity token because unauthenticated access is disabled.",
    pitfalls: [
      "Deploying with public unauthenticated access by accident for sensitive models.",
      "Using the `latest` image tag — you cannot tell which model version is live; tag with versions.",
      "Ignoring cold starts in latency-sensitive apps."
    ],
    related: ["cloud-deployment", "aws", "azure", "docker", "cicd", "model-registry"],
    next: ["cicd"],
    nextText: "Automate building and deploying the Cloud Run image with CI/CD.",
  },

  cicd: {
    summary: "Continuous Integration / Continuous Delivery: automatically test, build and (optionally) deploy your model service on every change.",
    simple: "CI/CD is a robot that runs your checklist every time you push code. **Continuous Integration** (CI): install dependencies, run linting and pytest, maybe check that the model meets a minimum metric. **Continuous Delivery/Deployment** (CD): build the Docker image, tag it with a version, push it to a registry and deploy it — automatically or after a human approval. GitHub Actions (free for public repos, with free minutes for private ones) is a common, beginner-friendly choice.",
    why: "Manual deployments are slow and error-prone: someone forgets to run tests or deploys the wrong model file. For ML, CI/CD also guards model quality — a retrained model that is worse than the current one can be blocked automatically. It makes releases boring, repeatable and auditable.",
    how: [
      "Store code, `requirements.txt`, Dockerfile and tests in Git; keep large models in artifact storage, not Git.",
      "Create a workflow file, e.g. `.github/workflows/ci.yml`, triggered on push and pull requests.",
      "CI job: check out code, set up Python, install pinned dependencies, get the model artifact (train a small one or download it), run `pytest`.",
      "Optional ML gate: evaluate the candidate model on a fixed test set and fail if it is worse than the production model.",
      "CD job (only on main/tags, after tests pass): build the Docker image, tag it with the commit SHA / model version, push to a registry, deploy.",
      "Protect production with required reviews or manual approval, and keep the previous image for rollback."
    ],
    whenToUse: [
      "Any project that will be deployed more than once",
      "Teams where several people change the code",
      "Regular retraining that should be validated automatically"
    ],
    whenToAvoid: [
      "One-off throwaway experiments",
      "Do not fully auto-deploy high-risk models without an approval step and monitoring"
    ],
    pros: [
      "Tests always run; broken builds never reach production",
      "Repeatable, documented release process",
      "Fast, frequent and low-stress deployments",
      "Free tiers available for small projects"
    ],
    cons: [
      "Initial setup and YAML debugging take time",
      "Pipelines need maintenance as tools change",
      "Large ML artifacts and long training jobs complicate pipelines"
    ],
    example: "Every pull request to the diabetes-api repo runs pytest in GitHub Actions. Merges to main also build the Docker image. Last month a contributor changed a Pydantic field name; the API tests failed in CI, the PR was blocked, and production was never affected.",
    codeLang: 'yaml',
    code: String.raw`# .github/workflows/ci.yml
name: ci

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test-and-build:
    runs-on: ubuntu-latest
    env:
      API_KEY: test-key
    steps:
      - name: Check out code
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip

      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest httpx

      - name: Create model artifact
        run: python train.py          # or download the released model from storage

      - name: Run API tests
        run: pytest -q

      - name: Build Docker image
        run: docker build -t diabetes-api:ci .

      - name: Smoke-test the container
        run: |
          docker run -d -p 8000:8000 -e API_KEY=test-key --name api diabetes-api:ci
          sleep 5
          curl --fail http://localhost:8000/health`,
    output: "On each push or pull request GitHub runs the job: installs dependencies, creates the model, runs pytest, builds the Docker image and checks `/health` inside the container. The PR shows a green check when all steps pass or a red cross pointing at the failing step.",
    pitfalls: [
      "Committing secrets into the workflow file — use the repository’s encrypted secrets.",
      "Tests that need a model file that only exists on your laptop.",
      "Auto-deploying every retrained model without a quality gate or rollback plan.",
      "Unpinned dependencies making CI pass today and fail tomorrow."
    ],
    related: ["api-testing", "docker", "model-versioning", "artifact-management", "cloud-deployment", "pipeline-orchestration"],
    next: ["model-versioning", "s12"],
    nextText: "Tag every release with a model version, then continue to stage 12 for registries, monitoring and safe rollouts.",
  },

  'model-versioning': {
    summary: "Giving every released model a unique version and recording exactly which code, data, parameters and metrics produced it, so you can compare and roll back.",
    simple: "Model versioning means you never just have “the model”. You have `diabetes-risk 1.0.0`, `1.1.0`, and so on, each with a record of which training data, code commit, hyperparameters, library versions and test metrics it came from. The API returns the version with every prediction, and logs store it too. When something goes wrong you know which model caused it and can redeploy the previous version in minutes.",
    why: "Models change for many reasons — new data, new features, retraining — and a later version is not always better. Without versioning you cannot answer “which model made this decision last March?” (often a legal or audit question), cannot reproduce results, and cannot roll back quickly after a bad release.",
    how: [
      "Choose a scheme, e.g. semantic versions: MAJOR for input/output contract changes, MINOR for retrains/new features, PATCH for fixes.",
      "When training, record: version, Git commit, data snapshot/version, hyperparameters, library versions, metrics and training date.",
      "Save the artifact with the version in its name or path (`models/diabetes/1.1.0/pipeline.joblib`) and compute a content hash.",
      "Tag the Docker image and Git commit with the same version.",
      "Return `model_version` in API responses and write it to prediction logs.",
      "Use a model registry (MLflow, SageMaker, Vertex AI, Azure ML) to manage stages like Staging/Production as you grow."
    ],
    whenToUse: [
      "From the first deployed model onward",
      "Regulated domains (health, finance) needing audit trails",
      "Regular retraining or several models in production"
    ],
    whenToAvoid: [
      "Pure exploration notebooks — use experiment tracking there instead of formal versions"
    ],
    pros: [
      "Fast, confident rollbacks",
      "Reproducibility and auditability",
      "Clear comparison between versions",
      "Links every prediction to the model that made it"
    ],
    cons: [
      "Requires discipline to record metadata every time",
      "Storage grows with every saved version",
      "Needs agreement on the versioning scheme across the team"
    ],
    example: "A week after releasing diabetes-risk 1.2.0, nurses report too many high-risk alerts. Logs show all suspicious predictions came from 1.2.0; its metadata reveals it was trained on a data snapshot with a glucose unit error. The team redeploys the 1.1.0 image within ten minutes and fixes the data pipeline.",
    code: String.raw`import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def save_versioned(model, name, version, metrics, params, root="models"):
    folder = Path(root) / name / version
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "pipeline.joblib"
    joblib.dump(model, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    meta = {
        "name": name, "version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha, "metrics": metrics, "params": params,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "git_commit": "abc1234",          # in practice: output of 'git rev-parse HEAD'
        "data_version": "patients_2026-11-01",
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
for version, C in [("1.0.0", 1.0), ("1.1.0", 0.1)]:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    meta = save_versioned(model, "cancer-clf", version, {"roc_auc": round(auc, 4)}, {"C": C})
    print(version, meta["metrics"], meta["sha256"][:10])

print(sorted(p.name for p in Path("models/cancer-clf").iterdir()))`,
    output: "Prints each version with its ROC-AUC and the first characters of its file hash, then `['1.0.0', '1.1.0']` — one folder per version, each containing `pipeline.joblib` and `metadata.json`.",
    pitfalls: [
      "Overwriting `model.joblib` in place — the previous version is gone.",
      "Versioning the model but not the data and code that produced it.",
      "Not returning or logging the version, so incidents cannot be traced."
    ],
    related: ["model-registry", "artifact-management", "experiment-tracking", "data-versioning", "reproducibility", "rollback-strategies"],
    next: ["artifact-management", "model-registry"],
    nextText: "Store versioned files safely in artifact storage; later, manage them in a model registry.",
  },

  'artifact-management': {
    summary: "Storing and tracking all files a release depends on — model files, metadata, Docker images, data snapshots — in durable, access-controlled storage with checksums.",
    simple: "An artifact is any file produced by your pipeline that you need later: the joblib pipeline, its metadata JSON, evaluation reports, the Docker image. Artifact management means keeping these in a proper store (cloud object storage like S3/GCS/Azure Blob, a container registry, an MLflow artifact store, or DVC) rather than on someone’s laptop or in Git. Each artifact gets a version, a checksum and access control so the deployment always fetches exactly the right, untampered file.",
    why: "Git is designed for code, not 300 MB model files. Laptops get wiped. And because joblib/pickle files can execute code when loaded, you must be sure the file you deploy is the one you created. A managed artifact store gives durability, versioning, permissions and integrity checks.",
    how: [
      "Choose storage: object storage bucket for models/data, a container registry for Docker images, or MLflow/DVC to manage both with metadata.",
      "Use a clear, immutable layout: `models/<name>/<version>/pipeline.joblib` + `metadata.json`; never overwrite a released version.",
      "Compute and store a SHA-256 checksum for each file in a manifest.",
      "At deploy time, download the specific version, verify the checksum, and only then load it.",
      "Restrict write access to the CI pipeline and a few people; give the serving service read-only access.",
      "Set retention rules for old experimental artifacts to control storage costs, but keep all released versions."
    ],
    whenToUse: [
      "As soon as more than one person or machine needs the model file",
      "Any automated (CI/CD) deployment",
      "Regulated settings where you must keep released models"
    ],
    whenToAvoid: [
      "Tiny personal projects where a single versioned file is enough — but still avoid committing large binaries to Git"
    ],
    pros: [
      "Durable, versioned, access-controlled storage",
      "Checksums protect against corrupted or tampered files",
      "Decouples big binaries from the Git repo",
      "Enables reproducible deployments and rollbacks"
    ],
    cons: [
      "Another system to configure and pay for",
      "Credentials and permissions need care",
      "Storage costs grow without retention policies"
    ],
    example: "The diabetes team keeps every released pipeline in a private cloud bucket under `models/diabetes-risk/<version>/`. The CI pipeline uploads new versions with a manifest of SHA-256 hashes; the container’s start-up script downloads the pinned version and refuses to start if the hash does not match, protecting against a tampered pickle.",
    code: String.raw`import hashlib
import json
import shutil
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


# --- CI side: create artifacts and a manifest, "upload" to the store ---
X, y = load_iris(return_X_y=True)
build = Path("build")
build.mkdir(exist_ok=True)
joblib.dump(DecisionTreeClassifier(random_state=42).fit(X, y), build / "pipeline.joblib")
(build / "metadata.json").write_text(json.dumps({"version": "2.0.0"}))
manifest = {p.name: sha256(p) for p in build.iterdir()}
(build / "manifest.json").write_text(json.dumps(manifest, indent=2))

store = Path("artifact_store/iris-clf/2.0.0")      # stand-in for s3:// or gs://
shutil.copytree(build, store, dirs_exist_ok=True)

# --- Serving side: download, verify, then load ---
def load_verified(folder):
    folder = Path(folder)
    expected = json.loads((folder / "manifest.json").read_text())
    for name, digest in expected.items():
        if sha256(folder / name) != digest:
            raise RuntimeError(f"Checksum mismatch for {name} - refusing to load")
    return joblib.load(folder / "pipeline.joblib")

model = load_verified(store)
print("Manifest:", {k: v[:10] for k, v in manifest.items()})
print("Verified and loaded:", model, "->", model.predict(X[:3]))

# Simulate tampering
with open(store / "pipeline.joblib", "ab") as f:
    f.write(b"evil")
try:
    load_verified(store)
except RuntimeError as e:
    print("Blocked:", e)`,
    output: "Prints the manifest (file names with shortened hashes), `Verified and loaded: DecisionTreeClassifier(random_state=42) -> [0 0 0]`, and after the simulated tampering `Blocked: Checksum mismatch for pipeline.joblib - refusing to load`.",
    pitfalls: [
      "Committing large model files to Git (bloats the repo forever).",
      "Mutable paths like `models/latest.joblib` — deployments become non-reproducible.",
      "Giving the serving service write access to the artifact store.",
      "Skipping checksum verification before loading pickle-based files."
    ],
    related: ["model-versioning", "model-registry", "dvc", "mlflow", "docker", "pickle"],
    next: ["production-infrastructure", "model-registry"],
    nextText: "With artifacts stored safely, look at how the production infrastructure ties everything together.",
  },

  'production-infrastructure': {
    summary: "The full set of systems around a deployed model: compute, load balancing, autoscaling, networking, secrets, logging, monitoring and on-call practices.",
    simple: "Production infrastructure is everything that keeps your model service running for real users: where containers run (Cloud Run, ECS, Kubernetes), a load balancer spreading requests across replicas, autoscaling rules, HTTPS and network rules, a secret manager, centralised logs and metrics, alerts, and a plan for who responds when it breaks. Small projects get most of this from a managed platform; large ones often use Kubernetes with tools such as KServe or Seldon.",
    why: "A single container on one machine fails when that machine fails, when traffic spikes, or when a deployment goes wrong. Production infrastructure provides redundancy, scaling, observability and security so the model meets its reliability and latency targets (often written as an SLO, e.g. “99.9% of requests succeed in under 200 ms”).",
    how: [
      "Define requirements: traffic (requests/second, peaks), latency SLO, availability target, data sensitivity, budget.",
      "Pick the runtime level: managed serverless containers (simplest) → container services (ECS, Container Apps) → Kubernetes (most control, most work).",
      "Run at least two replicas behind a load balancer for availability; configure autoscaling on CPU or request count.",
      "Use health/readiness checks so traffic only reaches ready replicas; use rolling or canary deployments.",
      "Centralise logs and metrics (latency, error rate, prediction distribution) and set alerts.",
      "Manage secrets in a secret manager, restrict network access, and document a runbook and rollback procedure.",
      "Describe infrastructure as code (Terraform, Pulumi or the cloud’s templates) so environments are reproducible."
    ],
    whenToUse: [
      "Models that real users or business processes depend on",
      "Services with uptime or latency commitments",
      "Several models/teams sharing a platform"
    ],
    whenToAvoid: [
      "Prototypes and demos — a free hosted platform is enough",
      "Do not start with Kubernetes for a single small model; managed serverless is usually sufficient"
    ],
    pros: [
      "Reliability through redundancy and health checks",
      "Handles traffic spikes with autoscaling",
      "Observability makes failures visible and debuggable",
      "Infrastructure as code makes environments reproducible"
    ],
    cons: [
      "Complexity and specialised skills (networking, Kubernetes)",
      "Higher baseline cost (multiple replicas, monitoring tools)",
      "More components that can themselves fail"
    ],
    example: "A food-delivery company serves its ETA model to 10 million users. It runs on Kubernetes with 6–40 autoscaled replicas across two zones, a load balancer, readiness probes, canary releases, Prometheus/Grafana dashboards for latency and prediction drift, and an on-call rotation with a documented rollback runbook.",
    codeLang: 'bash',
    code: String.raw`# Production-style start command inside the container (Linux):
# Gunicorn manages several Uvicorn worker processes and restarts crashed ones.
gunicorn main:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers 2 \
  --bind 0.0.0.0:8000 \
  --timeout 30

# Quick load test from another terminal with ApacheBench (100 requests, 10 concurrent)
ab -n 100 -c 10 http://localhost:8000/health`,
    output: "Gunicorn starts two Uvicorn workers listening on port 8000. ApacheBench prints a report including requests per second, mean time per request and the latency percentiles (50%, 95%, 99%).",
    pitfalls: [
      "Single replica in a single zone — any failure is an outage.",
      "Too many workers per container for a large model — memory runs out (each worker holds a model copy).",
      "Monitoring only CPU/memory, not prediction quality or input distributions.",
      "Manual click-ops configuration that nobody can reproduce."
    ],
    related: ["model-serving", "docker", "cloud-deployment", "model-monitoring", "canary-deployment", "rollback-strategies", "streaming-inference"],
    next: ["deployed-model", "s12"],
    nextText: "Your model is now live — monitoring and MLOps in stage 12 keep it that way.",
    advanced: "At scale, teams adopt Kubernetes with model-serving layers (KServe, Seldon Core, BentoML, NVIDIA Triton) that add request batching, multi-model serving, GPU sharing and canary routing, plus a feature store for consistent online/offline features and a service mesh for traffic control and mutual TLS.",
  },

  'deployed-model': {
    summary: "Milestone: your model is saved, served behind a tested and secured interface, packaged, versioned and running in production.",
    simple: "Congratulations — the model now produces predictions for real users or processes. You should have: a versioned pipeline artifact with metadata, a batch job or API with validation and authentication, automated tests in CI/CD, a Docker image tagged with the version, and a deployment on a platform you can roll back. Deployment is not the end, though: data changes, and the model’s performance will drift. Next comes MLOps and monitoring.",
    next: ["s12", "model-monitoring", "model-registry"],
  },
};
