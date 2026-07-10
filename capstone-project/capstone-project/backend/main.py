"""
Real Estate Price Prediction API
----------------------------------
FastAPI backend serving the trained scikit-learn/XGBoost pipeline.
Includes structured logging and Prometheus-compatible metrics
instrumentation (see monitoring/README.md for how this plugs into a
full Prometheus + Grafana stack in a real deployment).
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("real_estate_api")

MODEL_PATH = Path(__file__).parent / "model.pkl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    logger.info("API startup complete.")
    yield


app = FastAPI(
    title="Real Estate Price Predictor",
    description="Predicts residential property prices from property features.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

PREDICTION_COUNTER = Counter("predictions_total", "Total predictions served")
PREDICTION_ERRORS = Counter("prediction_errors_total", "Total failed prediction requests")
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency in seconds")

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Model file not found. Run ml_pipeline/train.py first.")
        _model = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    return _model


class PropertyRequest(BaseModel):
    area_sqft: float = Field(..., gt=0, description="Built-up area in square feet")
    bedrooms: int = Field(..., ge=1, le=10)
    bathrooms: int = Field(..., ge=1, le=10)
    age_years: int = Field(..., ge=0, le=100)
    floor: int = Field(0, ge=0, le=100)
    location: str
    property_type: str
    facing: str = "East"
    amenities_score: int = Field(5, ge=1, le=10)


class PredictionResponse(BaseModel):
    prediction_id: str
    timestamp: str
    predicted_price_inr: float
    confidence_interval: dict
    model_version: str


@app.get("/api/v1/health")
def health_check():
    return {"status": "ok", "model_loaded": _model is not None, "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/metrics")
def metrics():
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_price(request: PropertyRequest):
    start = time.time()
    try:
        model = get_model()
        input_df = pd.DataFrame([request.model_dump()])
        prediction = float(model.predict(input_df)[0])
        margin = prediction * 0.08  # empirical MAPE from training ~7.6%, rounded up for safety

        PREDICTION_COUNTER.inc()
        PREDICTION_LATENCY.observe(time.time() - start)

        response = PredictionResponse(
            prediction_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            predicted_price_inr=round(prediction, 2),
            confidence_interval={
                "lower_bound": round(prediction - margin, 2),
                "upper_bound": round(prediction + margin, 2),
            },
            model_version="1.0.0",
        )
        logger.info("Prediction served: id=%s price=%.0f", response.prediction_id, prediction)
        return response

    except Exception as exc:
        PREDICTION_ERRORS.inc()
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
