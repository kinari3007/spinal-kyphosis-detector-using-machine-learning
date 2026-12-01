#!/usr/bin/env python3
"""
FastAPI backend for the Kyphosis Prediction web application.

Endpoints:
  GET  /          - API info
  GET  /health    - health check
  POST /predict   - run inference with the trained Decision Tree
  GET  /metrics   - real model performance metrics (from metrics.json)
  GET  /docs      - auto-generated Swagger UI
"""

import json
import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Kyphosis Prediction API",
    description="Predicts post-surgical spinal kyphosis risk using a Decision Tree classifier.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # lock down to specific origins in production
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Resolve paths relative to this file so the server can be started from any cwd
BACKEND_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BACKEND_DIR, "model.pkl")
METRICS_PATH = os.path.join(BACKEND_DIR, "metrics.json")

# ── Global state ───────────────────────────────────────────────────────────────
model         = None
model_metrics = None


# ── Pydantic models ────────────────────────────────────────────────────────────
class PredictionRequest(BaseModel):
    age:    int = Field(..., gt=0, le=250,  description="Patient age in months (1–250)")
    number: int = Field(..., gt=0, le=20,   description="Number of vertebrae involved (1–20)")
    start:  int = Field(..., gt=0, le=20,   description="Topmost vertebra level operated on (1–20)")

    model_config = {"json_schema_extra": {"example": {"age": 71, "number": 3, "start": 5}}}


class PredictionResponse(BaseModel):
    prediction: str   = Field(..., description="'present' or 'absent'")
    confidence: float = Field(..., description="Probability of the predicted class (0–1)")


class HealthResponse(BaseModel):
    status:  str
    message: str


class MetricsResponse(BaseModel):
    accuracy:  float
    precision: float
    recall:    float
    f1_score:  float


# ── Startup ────────────────────────────────────────────────────────────────────
def load_artifacts() -> None:
    """Load model.pkl and metrics.json once at startup."""
    global model, model_metrics

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"model.pkl not found at {MODEL_PATH}. "
            "Run train_model.ipynb first to generate it."
        )
    model = joblib.load(MODEL_PATH)
    print(f"✓ Model loaded from {MODEL_PATH}")

    if not os.path.exists(METRICS_PATH):
        raise FileNotFoundError(
            f"metrics.json not found at {METRICS_PATH}. "
            "Run train_model.ipynb first to generate it."
        )
    with open(METRICS_PATH) as f:
        model_metrics = json.load(f)
    print(f"✓ Metrics loaded from {METRICS_PATH}: {model_metrics}")


@app.on_event("startup")
async def startup_event() -> None:
    load_artifacts()
    print("FastAPI server ready.")


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
async def root():
    return {
        "message": "Kyphosis Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health":  "/health",
            "predict": "/predict  (POST)",
            "metrics": "/metrics",
            "docs":    "/docs",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
async def health_check():
    return HealthResponse(status="ok", message="Kyphosis Prediction API is running")


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_kyphosis(request: PredictionRequest):
    """
    Predict kyphosis risk from surgical parameters.

    Returns `prediction` ("present" / "absent") and `confidence` (0–1).
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check server logs.")

    try:
        features = np.array([[request.age, request.number, request.start]])
        pred_class = int(model.predict(features)[0])
        pred_proba = model.predict_proba(features)[0]

        prediction = "present" if pred_class == 1 else "absent"
        confidence = float(max(pred_proba))

        return PredictionResponse(prediction=prediction, confidence=confidence)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.get("/metrics", response_model=MetricsResponse, tags=["Info"])
async def get_model_metrics():
    """Return real model performance metrics loaded from metrics.json."""
    if model_metrics is None:
        raise HTTPException(status_code=503, detail="Metrics not loaded. Check server logs.")
    return MetricsResponse(**model_metrics)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import multiprocessing
    import uvicorn

    multiprocessing.freeze_support()   # required for Windows cx_Freeze / PyInstaller
    uvicorn.run(app, host="127.0.0.1", port=8000)
