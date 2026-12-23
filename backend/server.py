from contextlib import asynccontextmanager
import io
import logging
import math
import os
from pathlib import Path
from typing import Literal
import urllib.request

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from starlette.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)
DATASET_TIMEOUT_SECONDS = 30
FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
COLUMN_NAMES = [*FEATURE_COLUMNS, TARGET_COLUMN]

# ML Model storage
models: dict = {}
scaler: StandardScaler | None = None
metrics: dict = {}


def parse_cors_origins(raw_value: str | None = None) -> list[str]:
    """Parse comma-separated CORS origins with a safe localhost default."""
    value = (
        os.environ.get("CORS_ORIGINS", "http://localhost:3000")
        if raw_value is None
        else raw_value
    )
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    if not origins:
        return ["http://localhost:3000"]
    if "*" in origins:
        return ["*"]
    return origins


# Define Pydantic models
class PredictionInput(BaseModel):
    pregnancies: float = Field(ge=0, le=20, allow_inf_nan=False)
    glucose: float = Field(ge=0, le=300, allow_inf_nan=False)
    blood_pressure: float = Field(ge=0, le=200, allow_inf_nan=False)
    skin_thickness: float = Field(ge=0, le=100, allow_inf_nan=False)
    insulin: float = Field(ge=0, le=1000, allow_inf_nan=False)
    bmi: float = Field(ge=0, le=80, allow_inf_nan=False)
    diabetes_pedigree_function: float = Field(ge=0, le=5, allow_inf_nan=False)
    age: float = Field(ge=0, le=120, allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def reject_booleans(cls, value):
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric fields")
        return value


class ModelEvaluation(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float


class ModelPrediction(BaseModel):
    prediction: Literal[0, 1]
    probability_no_diabetes: float
    probability_diabetes: float
    result: Literal["Diabetic", "Not Diabetic"]


class PredictionOutput(BaseModel):
    logistic_regression: ModelPrediction
    random_forest: ModelPrediction


class ModelMetrics(BaseModel):
    logistic_regression: ModelEvaluation
    random_forest: ModelEvaluation


def _compute_metrics(y_true, y_pred, y_pred_proba) -> dict[str, float]:
    return {
        "accuracy": float(round(accuracy_score(y_true, y_pred), 4)),
        "precision": float(round(precision_score(y_true, y_pred, zero_division=0), 4)),
        "recall": float(round(recall_score(y_true, y_pred, zero_division=0), 4)),
        "f1_score": float(round(f1_score(y_true, y_pred, zero_division=0), 4)),
        "roc_auc": float(round(roc_auc_score(y_true, y_pred_proba), 4)),
    }


def _format_prediction(pred, proba) -> dict:
    prob_no = float(proba[0])
    prob_yes = float(proba[1])
    if not (math.isfinite(prob_no) and math.isfinite(prob_yes)):
        raise ValueError("Model returned non-finite probabilities")
    pred_int = int(pred)
    return {
        "prediction": pred_int,
        "probability_no_diabetes": round(prob_no, 4),
        "probability_diabetes": round(prob_yes, 4),
        "result": "Diabetic" if pred_int == 1 else "Not Diabetic",
    }


def load_and_train_models() -> None:
    """Download the dataset, validate it, train both models, and swap atomically."""
    global models, scaler, metrics

    try:
        if not DATASET_URL.startswith("https://"):
            raise ValueError("Dataset URL must use HTTPS")

        with urllib.request.urlopen(
            DATASET_URL, timeout=DATASET_TIMEOUT_SECONDS
        ) as response:
            raw_data = response.read()

        df = pd.read_csv(io.BytesIO(raw_data), names=COLUMN_NAMES, header=None)
        if df.empty or list(df.columns) != COLUMN_NAMES or df.isna().any().any():
            raise ValueError(
                "Dataset is empty, malformed, or contains missing values"
            )

        for col in COLUMN_NAMES:
            df[col] = pd.to_numeric(df[col], errors="raise")

        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COLUMN]

        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("Dataset features contain non-finite values")
        unique_classes = set(y.unique().tolist())
        if unique_classes != {0, 1}:
            raise ValueError("Dataset target must contain both binary classes 0 and 1")

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale the features
        new_scaler = StandardScaler()
        X_train_scaled = new_scaler.fit_transform(X_train)
        X_test_scaled = new_scaler.transform(X_test)

        # Train Logistic Regression
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train_scaled, y_train)
        lr_pred = lr_model.predict(X_test_scaled)
        lr_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

        # Train Random Forest
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        rf_pred = rf_model.predict(X_test_scaled)
        rf_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

        new_models = {
            "logistic_regression": lr_model,
            "random_forest": rf_model,
        }
        new_metrics = {
            "logistic_regression": _compute_metrics(y_test, lr_pred, lr_pred_proba),
            "random_forest": _compute_metrics(y_test, rf_pred, rf_pred_proba),
        }

        scaler = new_scaler
        models = new_models
        metrics = new_metrics

        logger.info("Models trained successfully")
        logger.info(
            "Logistic Regression Metrics: %s", metrics["logistic_regression"]
        )
        logger.info("Random Forest Metrics: %s", metrics["random_forest"])

    except Exception:
        logger.exception("Error loading/training models")
        raise


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_and_train_models()
    yield


# Create the main app without a prefix
app = FastAPI(title="Diabetes Prediction API", lifespan=lifespan)

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


@api_router.get("/")
async def root():
    return {"message": "Diabetes Prediction API"}


@api_router.get("/models/metrics", response_model=ModelMetrics)
async def get_model_metrics():
    """Get performance metrics for both models"""
    if not metrics:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return metrics


@api_router.post("/predict", response_model=PredictionOutput)
async def predict_diabetes(input_data: PredictionInput):
    """Make predictions using both models"""
    if not models or scaler is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        # Preserve feature names matching the fitted StandardScaler
        input_df = pd.DataFrame(
            [
                [
                    input_data.pregnancies,
                    input_data.glucose,
                    input_data.blood_pressure,
                    input_data.skin_thickness,
                    input_data.insulin,
                    input_data.bmi,
                    input_data.diabetes_pedigree_function,
                    input_data.age,
                ]
            ],
            columns=FEATURE_COLUMNS,
        )

        # Scale the input
        input_scaled = scaler.transform(input_df)

        # Get predictions from both models
        lr_pred = models["logistic_regression"].predict(input_scaled)[0]
        lr_proba = models["logistic_regression"].predict_proba(input_scaled)[0]

        rf_pred = models["random_forest"].predict(input_scaled)[0]
        rf_proba = models["random_forest"].predict_proba(input_scaled)[0]

        return {
            "logistic_regression": _format_prediction(lr_pred, lr_proba),
            "random_forest": _format_prediction(rf_pred, rf_proba),
        }

    except Exception:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail="Prediction failed.")


# Include the router in the main app
app.include_router(api_router)

# Stateless API without cookies/auth headers, so credentials are disabled
app.add_middleware(
    CORSMiddleware,
    allow_credentials=False,
    allow_origins=parse_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
