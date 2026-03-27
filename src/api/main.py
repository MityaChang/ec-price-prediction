import os
import json
import joblib
import logging
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features.engineering import FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")

# loaded once at startup, reused for every request
model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):

    model_path = os.path.join(MODEL_DIR, "xgboost_model.joblib")
    metadata_path = os.path.join(MODEL_DIR, "model_metadata.joblib")

    if os.path.exists(model_path):
        model_store["model"] = joblib.load(model_path)
        logger.info("XGBoost model loaded successfully.")
    else:
        logger.warning("Model file not found. Run: python -m src.models.train")

    if os.path.exists(metadata_path):
        model_store["metadata"] = joblib.load(metadata_path)
        logger.info("Model metadata loaded.")

    yield

    # Cleanup on shutdown
    model_store.clear()
    logger.info("API shutting down. Model unloaded.")


app = FastAPI(
    title="EC Price Prediction API",
    description=(
        "Predicts Executive Condominium (EC) transaction prices in Singapore. "
        "Supports predictions at MOP (5 years) and Privatisation (10 years)."
    ),
    version="1.0.0",
    lifespan=lifespan
)

class PredictionInput(BaseModel):
    area: float = Field(
        ..., gt=0,
        description="Floor area in square metres",
        examples=[100.0]
    )
    floor_mid: float = Field(
        ..., ge=0,
        description="Midpoint of floor range (e.g. floor 06-10 → 8)",
        examples=[8.0]
    )
    district_num: int = Field(
        ..., ge=1, le=28,
        description="Postal district number (1-28)",
        examples=[19]
    )
    market_segment_code: int = Field(
        ..., ge=1, le=3,
        description="Market segment: 1=CCR (Core Central), 2=RCR (Rest Central), 3=OCR (Outside Central)",
        examples=[3]
    )
    type_of_sale_num: int = Field(
        ..., ge=1, le=3,
        description="Type of sale: 1=New Sale, 2=Sub Sale, 3=Resale",
        examples=[3]
    )
    tenure_years: int = Field(
        ..., gt=0,
        description="Lease duration in years (e.g. 99 or 999 for freehold)",
        examples=[99]
    )
    property_age: int = Field(
        ..., ge=0,
        description="Years since lease commencement",
        examples=[5]
    )
    contract_year: int = Field(
        ..., ge=2000, le=2030,
        description="Year of transaction",
        examples=[2024]
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "area": 100.0,
                "floor_mid": 8.0,
                "district_num": 19,
                "market_segment_code": 3,
                "type_of_sale_num": 3,
                "tenure_years": 99,
                "property_age": 5,
                "contract_year": 2024
            }
        }
    }


class PredictionOutput(BaseModel):
    prediction_type: str
    predicted_price: float
    predicted_price_formatted: str
    input_features: dict
    model_name: str


def run_prediction(features: dict) -> float:
    if "model" not in model_store:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train first: python -m src.models.train"
        )
    df = pd.DataFrame([features])[FEATURE_COLUMNS]
    prediction = model_store["model"].predict(df)
    return float(prediction[0])


@app.get("/health", tags=["Status"])
def health_check():
    model_loaded = "model" in model_store
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "message": "EC Price Prediction API is running"
    }


@app.get("/model/info", tags=["Model"])
def model_info():
    metadata = model_store.get("metadata")
    if not metadata:
        raise HTTPException(
            status_code=503,
            detail="Model metadata not available. Train the model first."
        )
    return {
        "model_name": metadata.get("model_name"),
        "model_version": metadata.get("model_version"),
        "features_used": metadata.get("features"),
        "target": metadata.get("target"),
        "train_size": metadata.get("train_size"),
        "test_size": metadata.get("test_size"),
        "metrics": metadata.get("metrics"),
        "improvement_vs_linear_regression_pct": metadata.get("improvement_vs_baseline_pct"),
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
def predict(input_data: PredictionInput):
    features = input_data.model_dump()
    predicted_price = run_prediction(features)

    return PredictionOutput(
        prediction_type="Custom",
        predicted_price=round(predicted_price, 2),
        predicted_price_formatted=f"SGD ${predicted_price:,.0f}",
        input_features=features,
        model_name=model_store.get("metadata", {}).get("model_name", "XGBoost")
    )


@app.post("/predict/mop", response_model=PredictionOutput, tags=["Prediction"])
def predict_at_mop(input_data: PredictionInput):
    features = input_data.model_dump()
    features["property_age"] = 5

    predicted_price = run_prediction(features)

    return PredictionOutput(
        prediction_type="MOP — 5 Years After Lease Start",
        predicted_price=round(predicted_price, 2),
        predicted_price_formatted=f"SGD ${predicted_price:,.0f}",
        input_features=features,
        model_name=model_store.get("metadata", {}).get("model_name", "XGBoost")
    )


@app.post("/predict/privatisation", response_model=PredictionOutput, tags=["Prediction"])
def predict_at_privatisation(input_data: PredictionInput):

    features = input_data.model_dump()
    features["property_age"] = 10

    predicted_price = run_prediction(features)

    return PredictionOutput(
        prediction_type="Privatisation — 10 Years After Lease Start",
        predicted_price=round(predicted_price, 2),
        predicted_price_formatted=f"SGD ${predicted_price:,.0f}",
        input_features=features,
        model_name=model_store.get("metadata", {}).get("model_name", "XGBoost")
    )
