# Customer Retention ML Service Pipeline

## Production-oriented machine learning pipeline

An end-to-end reference implementation for training, registering, deploying, and observing a telecom customer churn model. The pipeline combines scikit-learn preprocessing, XGBoost and LightGBM, Optuna, FastAPI, and MLflow 3.

> **Scope:** This repository demonstrates production-oriented ML lifecycle patterns. The local SQLite/MLflow setup and example Docker image are for development and demonstration, not a fully hardened production deployment. See [Production deployment considerations](#production-deployment-considerations) before exposing the service to users or real customer data.

## At a glance

| Area | Implementation |
|---|---|
| Training data | IBM Telco Customer Churn CSV |
| Training | Stratified holdout split; Optuna tuning with five-fold stratified CV |
| Estimator | Soft-voting XGBoost, LightGBM, and Logistic Regression |
| Preprocessing | Feature engineering and `ColumnTransformer` packaged with the estimator |
| Threshold | F1-optimized from out-of-fold training predictions |
| Registry | MLflow registered model `customer-churn-xgb`, served via `champion` alias |
| Inference | FastAPI `POST /predict`; model and threshold loaded at service startup |
| Observability | MLflow request and model-inference traces, with model and risk metadata |

## System lifecycle

```text
Telco CSV
   │
   ▼
Feature engineering + preprocessing + Optuna tuning
   │
   ▼
Soft-voting model ── holdout evaluation + OOF threshold selection
   │
   ▼
MLflow experiment ── registered model: customer-churn-xgb
                            │
                       @champion alias
                            │
                            ▼
                    FastAPI inference service
                            │
                 MLflow traces for requests
```

Training and serving use the same fitted scikit-learn pipeline, including the `TelcoFeatureEngineer` and `ColumnTransformer`. This keeps feature transformations packaged with the model and helps prevent training-serving skew.

## Repository layout

```text
.
├── api/
│   └── main.py                 # FastAPI endpoints and MLflow model loading
├── artifacts/
│   ├── churn_pipeline.joblib   # Local serialized pipeline
│   └── model_metadata.json     # Local run ID, threshold, and metrics
├── data/
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── docs/
│   └── images/                 # MLflow screenshots used below
├── src/
│   ├── config.py               # Paths and MLflow model/experiment settings
│   ├── preprocessing.py        # Feature engineering and preprocessing
│   └── train.py                # Training, evaluation, and registration
├── Dockerfile
├── requirements.txt
└── README.md
```

## Model evaluation

Reported results on a stratified 20% holdout test set (1,409 customers). The threshold was selected on out-of-fold predictions from the training split, not tuned against the holdout labels.

| Metric | Score |
|---|---:|
| Test ROC-AUC | 0.8491 |
| Test PR-AUC | 0.6680 |
| Ensemble CV PR-AUC (5-fold) | 0.6684 |
| Accuracy | 0.77 |
| Churn precision (class 1) | 0.56 |
| Churn recall (class 1) | 0.74 |
| Churn F1-score (class 1) | 0.63 |
| Optimal F1 threshold | 0.3409 |

These are a recorded evaluation snapshot, not a guarantee of performance on new data. Re-evaluate the model on representative, current data before deployment.

## Run locally

### 1. Install dependencies

Python 3.10+ is recommended. Dependencies are pinned in `requirements.txt`.

```bash
python -m venv venv
source venv/bin/activate
# Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare the dataset

Training expects the dataset at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Download it if it is not already present:

```bash
mkdir -p data/raw
curl -fL \
  -o data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

### 3. Start MLflow

In a terminal from the project root, start the local tracking server and leave it running:

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --host 127.0.0.1 \
  --port 5000
```

Open the UI at [http://127.0.0.1:5000](http://127.0.0.1:5000). The default tracking URI in `src/config.py` is `http://127.0.0.1:5000`; override it with `MLFLOW_TRACKING_URI` when needed.

### 4. Train, evaluate, and register

In another terminal with the environment activated:

```bash
python -m src.train
```

The training run:

1. Creates a stratified 80/20 train/test split.
2. Tunes XGBoost for 30 Optuna trials using five-fold stratified CV and PR-AUC.
3. Builds the soft-voting ensemble and calculates an F1 threshold from out-of-fold predictions on the training data.
4. Evaluates on the untouched holdout split and logs parameters and metrics to the `customer-churn-prediction` MLflow experiment.
5. Registers the pipeline as `customer-churn-xgb`, assigns the `champion` alias, and writes local backup artifacts under `artifacts/`.

### 5. Start the inference API

Start the service from the project root after a model has been registered:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

The service resolves `customer-churn-xgb@champion` and its `optimal_threshold` at startup. The model is loaded into the process and serves requests until the service is restarted.

## Test inference with Swagger UI

1. Keep the MLflow server and FastAPI service running.
2. Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
3. Expand **POST `/predict`**, click **Try it out**, and submit the example request below.
4. Click **Execute**. Swagger displays the HTTP status, curl command, and JSON response. Each prediction request is traced in MLflow; inference errors are recorded on the trace.

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 3,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 94.5,
  "TotalCharges": 283.5
}
```

All fields are required. `SeniorCitizen` must be `0` or `1`; `tenure` and `MonthlyCharges` must be non-negative. `TotalCharges` accepts a number or string.

Example response (probability, threshold, version, and run ID depend on the registered model):

```json
{
  "churn_probability": 0.7842,
  "churn_prediction": true,
  "risk_tier": "HIGH",
  "threshold_used": 0.3409,
  "model_version": "1",
  "mlflow_run_id": "ffa3dc56f20a4cf2af17d976a5c78604"
}
```

## Inference API

### `GET /health`

Returns service status and the model version and MLflow run ID loaded by the process.

### `POST /predict`

Accepts the customer feature object shown above and returns:

| Field | Description |
|---|---|
| `churn_probability` | Estimated probability of churn |
| `churn_prediction` | `true` when the probability is at least the model's selected threshold |
| `risk_tier` | Operational tier derived from probability and threshold |
| `threshold_used` | F1-optimized threshold associated with the loaded model run |
| `model_version` | MLflow registered model version loaded by this process |
| `mlflow_run_id` | MLflow run that produced the loaded model |

Risk tiers use a fixed high-risk cutoff of `0.70` and the model's selected threshold:

| Tier | Condition |
|---|---|
| `HIGH` | `churn_probability >= 0.70` |
| `MEDIUM` | `threshold_used <= churn_probability < 0.70` |
| `LOW` | `churn_probability < threshold_used` |

## Model observability and rollback

Each prediction is captured in MLflow under the `customer-churn-prediction` experiment. The parent span is `churn_prediction_request`; its child span, `model_inference`, covers DataFrame construction and model scoring. Trace tags include `model_name`, `model_version`, `mlflow_run_id`, and `environment`; a successful request also adds `risk_tier`.

Find request traces in the experiment's **Traces** view:

![MLflow inference trace showing the request and nested model inference span](docs/images/mlflow_traces.png)

The registered model and logged evaluation metrics are visible in MLflow:

![MLflow registered model and training metrics](docs/images/mlflow_model_metrics.png)

### Promote or roll back a model version

Assign the `champion` alias to a previously registered version using the MLflow client:

```python
from mlflow import MlflowClient

client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
client.set_registered_model_alias("customer-churn-xgb", "champion", "1")
```

Restart each API process to load the newly assigned version and its associated threshold. Confirm the active version using `GET /health`, then send a test prediction and review its MLflow trace.

## Container image

Build and run the included image:

```bash
docker build -t customer-churn-api .
docker run --rm -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  customer-churn-api
```

The API is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). The MLflow URI must be reachable from inside the container; configure an appropriate host name for your Docker environment.

**Important:** The Dockerfile copies `artifacts/`, but the API currently loads the model from the MLflow registry alias at startup. The local joblib artifact is not an automatic serving fallback. The registry and its artifact store must be reachable for the container to start.

## Production deployment considerations

Before using this service with real customers or production traffic:

- **Use durable MLflow storage.** Replace the local SQLite backend and `./mlruns` artifact directory with a managed database and durable, access-controlled artifact storage. Back up both and validate model/artifact access from every API instance.
- **Secure network access.** Put the API and MLflow behind authenticated, TLS-protected network boundaries. The example service has no API authentication, authorization, rate limiting, or ingress configuration.
- **Protect trace data.** MLflow traces record prediction inputs and outputs. Customer feature values may be sensitive; apply data minimization, access controls, retention limits, and your organization's privacy requirements before enabling production tracing.
- **Manage configuration and secrets.** Supply tracking credentials and other sensitive settings through an approved secret manager or deployment platform, not source control or image layers.
- **Deploy immutable releases.** Pin the runtime image and dependencies, record the model version/run ID for each deployment, and roll out alias changes with a controlled restart and smoke test.
- **Add operational controls.** Define resource limits, availability checks, centralized logs, alerting, backup/restore procedures, and a rollback runbook. `/health` is a basic status endpoint, not a full readiness or dependency check.
- **Monitor model quality.** The repository logs training/holdout metrics and inference traces; it does not implement production data-drift detection, outcome monitoring, or automated retraining.

The local MLflow and Docker commands above are for demonstration. Adapt networking, persistence, authentication, and observability to the target production platform.
