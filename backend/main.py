import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    FEATURE_ORDER,
    CustomerInput,
    HealthResponse,
    PredictionResponse,
)

logger = logging.getLogger("customer_segmentation.api")
logging.basicConfig(level=logging.INFO)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "kmeans_model.lib"
SCALER_PATH = PROJECT_ROOT / "scaler.pkl"

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _get_allowed_origins() -> list[str]:
    configured = os.getenv("CORS_ORIGINS", "")
    if configured.strip():
        return [origin.strip() for origin in configured.split(",") if origin.strip()]
    return DEFAULT_CORS_ORIGINS


def _load_artifacts() -> tuple[Any, Any]:
    """Load the pre-trained scaler and K-Means model once from disk."""
    if not SCALER_PATH.is_file():
        raise FileNotFoundError("Scaler artifact was not found on the server.")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Model artifact was not found on the server.")

    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    if hasattr(scaler, "feature_names_in_"):
        scaler_features = list(scaler.feature_names_in_)
        if scaler_features != FEATURE_ORDER:
            raise ValueError(
                f"Scaler feature order mismatch: expected {FEATURE_ORDER}, got {scaler_features}."
            )
    elif getattr(scaler, "n_features_in_", None) != len(FEATURE_ORDER):
        raise ValueError(
            f"Scaler feature count mismatch: expected {len(FEATURE_ORDER)}, "
            f"got {getattr(scaler, 'n_features_in_', None)}."
        )

    if getattr(model, "n_features_in_", None) != len(FEATURE_ORDER):
        raise ValueError(
            f"Model feature count mismatch: expected {len(FEATURE_ORDER)}, "
            f"got {getattr(model, 'n_features_in_', None)}."
        )

    return scaler, model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scaler = None
    app.state.model = None
    app.state.startup_error = None

    try:
        scaler, model = _load_artifacts()
        app.state.scaler = scaler
        app.state.model = model
        logger.info(
            "Loaded scaler and K-Means model successfully (n_clusters=%s, features=%s).",
            getattr(model, "n_clusters", "unknown"),
            FEATURE_ORDER,
        )
    except Exception as exc:
        app.state.startup_error = str(exc)
        logger.exception("Failed to load ML artifacts during startup.")

    yield

    app.state.scaler = None
    app.state.model = None


app = FastAPI(
    title="Customer Segmentation API",
    description=(
        "Prediction API wrapping the pre-trained StandardScaler and K-Means "
        "clustering model for customer segmentation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def _sanitize_for_json(value: Any) -> Any:
    """Replace non-finite floats so FastAPI validation errors serialize cleanly."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    safe_errors = _sanitize_for_json(jsonable_encoder(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check(request: Request) -> HealthResponse:
    """Report whether the prediction service and ML artifacts are ready."""
    model = getattr(request.app.state, "model", None)
    scaler = getattr(request.app.state, "scaler", None)
    model_loaded = model is not None
    scaler_loaded = scaler is not None
    is_ready = model_loaded and scaler_loaded

    return HealthResponse(
        status="ok" if is_ready else "degraded",
        model_loaded=model_loaded,
        scaler_loaded=scaler_loaded,
        n_clusters=int(model.n_clusters) if model_loaded and hasattr(model, "n_clusters") else None,
        feature_names=list(FEATURE_ORDER),
        message=(
            "Prediction service is ready."
            if is_ready
            else "Prediction service is unavailable because model artifacts failed to load."
        ),
    )


@app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_cluster(payload: CustomerInput, request: Request) -> PredictionResponse:
    """Scale incoming customer features and assign the nearest K-Means cluster."""
    model = getattr(request.app.state, "model", None)
    scaler = getattr(request.app.state, "scaler", None)

    if model is None or scaler is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is currently unavailable because model artifacts are not loaded.",
        )

    try:
        input_values = payload.model_dump()
        # Preserve the exact DataFrame column names and order used when fitting scaler.pkl
        feature_df = pd.DataFrame(
            [[input_values[name] for name in FEATURE_ORDER]],
            columns=FEATURE_ORDER,
        )
        scaled_array = scaler.transform(feature_df)

        if not np.all(np.isfinite(scaled_array)):
            raise HTTPException(
                status_code=422,
                detail="Scaled feature values were not finite. Please check the numeric inputs.",
            )

        # K-Means was trained on the NumPy array returned by StandardScaler.transform()
        predicted_labels = model.predict(scaled_array)
        cluster_id = int(predicted_labels[0])
        n_clusters = int(getattr(model, "n_clusters", 0))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error while running customer segment prediction.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while generating the prediction.",
        )

    cluster_label = f"Cluster {cluster_id}"
    explanation = (
        f"This prediction assigns the customer to {cluster_label} "
        f"(out of {n_clusters} clusters learned by the K-Means model) by "
        "standardizing the 7 input features with the saved scaler and selecting "
        "the nearest cluster centroid."
    )

    return PredictionResponse(
        cluster_id=cluster_id,
        cluster_label=cluster_label,
        inputs=payload,
        explanation=explanation,
    )
