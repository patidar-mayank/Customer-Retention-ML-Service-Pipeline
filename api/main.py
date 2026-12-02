from contextlib import asynccontextmanager
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    PROD_ALIAS,
    REGISTERED_MODEL_NAME,
)

artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    client = MlflowClient()

    mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, PROD_ALIAS)
    run = client.get_run(mv.run_id)

    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{PROD_ALIAS}"
    artifacts["pipeline"] = mlflow.sklearn.load_model(model_uri)
    artifacts["threshold"] = float(run.data.metrics["optimal_threshold"])
    artifacts["model_version"] = mv.version
    artifacts["run_id"] = mv.run_id
    yield
    artifacts.clear()


app = FastAPI(title="Customer Churn Prediction API", version="2.1.0", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    gender: str = Field(..., examples=["Female"])
    SeniorCitizen: int = Field(..., ge=0, le=1, examples=[0])
    Partner: str = Field(..., examples=["Yes"])
    Dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, examples=[12])
    PhoneService: str = Field(..., examples=["Yes"])
    MultipleLines: str = Field(..., examples=["No"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    OnlineBackup: str = Field(..., examples=["No"])
    DeviceProtection: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    StreamingTV: str = Field(..., examples=["Yes"])
    StreamingMovies: str = Field(..., examples=["Yes"])
    Contract: str = Field(..., examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0.0, examples=[85.5])
    TotalCharges: float | str = Field(..., examples=[1026.0])


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    risk_tier: str
    threshold_used: float
    model_version: str
    mlflow_run_id: str


@mlflow.trace(name="model_inference")
def _score_customer(payload: dict) -> float:
    input_df = pd.DataFrame([payload])
    return float(artifacts["pipeline"].predict_proba(input_df)[0, 1])


@mlflow.trace(name="churn_prediction_request")
def run_traced_prediction(payload: dict) -> dict:
    # Tag before inference so failed requests still carry model version metadata
    mlflow.update_current_trace(
        tags={
            "model_name": REGISTERED_MODEL_NAME,
            "model_version": str(artifacts["model_version"]),
            "mlflow_run_id": artifacts["run_id"],
            "environment": "production",
        }
    )

    prob = _score_customer(payload)
    threshold = artifacts["threshold"]
    risk_tier = "HIGH" if prob >= 0.70 else ("MEDIUM" if prob >= threshold else "LOW")

    mlflow.update_current_trace(tags={"risk_tier": risk_tier})

    return {
        "churn_probability": round(prob, 4),
        "churn_prediction": prob >= threshold,
        "risk_tier": risk_tier,
        "threshold_used": round(threshold, 4),
        "model_version": artifacts["model_version"],
        "mlflow_run_id": artifacts["run_id"],
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": artifacts.get("model_version"),
        "mlflow_run_id": artifacts.get("run_id"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures):
    if "pipeline" not in artifacts:
        raise HTTPException(status_code=503, detail="Model not loaded")

    result = run_traced_prediction(customer.model_dump())
    return PredictionResponse(**result)