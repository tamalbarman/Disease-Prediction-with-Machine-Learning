"""FastAPI REST service for Multi-Disease Prediction."""

from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from collections import Counter
from dataclasses import asdict
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from disease_prediction import __version__
from disease_prediction.config import (
    ARTIFACTS_DIR,
    DISEASE_CONFIGS,
    MODELS_DIR,
    PROJECT_ROOT,
    get_disease_config,
)
from disease_prediction.inference.predictor import get_predictor
from disease_prediction.logging_utils import configure_logging
from disease_prediction.monitoring.audit import get_audit_summary, log_prediction_event

configure_logging()

_PREDICTION_COUNTS: Counter[str] = Counter()
_ERROR_COUNTS: Counter[str] = Counter()


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce ``X-API-Key`` when ``MEDDETECTIVES_API_KEY`` is configured."""
    expected = os.environ.get("MEDDETECTIVES_API_KEY")
    if expected and (not x_api_key or not secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

app = FastAPI(
    title="MedDetectives — Multi-Disease Prediction API",
    description=(
        "Production ML inference service for Diabetes, Heart Disease, "
        "Parkinson's Disease, Breast Cancer, and Lung Cancer."
    ),
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"
FRONTEND_DIR = WEB_DIST_DIR if (WEB_DIST_DIR / "index.html").exists() else PROJECT_ROOT / "frontend"
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> Response:
    """Serve the ClinicalML diagnostic web UI."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend UI not found.")
    return FileResponse(index_file)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Return 204 No Content for browser favicon probes."""
    return Response(status_code=204)


@app.middleware("http")
async def add_observability_headers(request: Request, call_next: Any) -> Response:
    """Attach request ID and processing latency headers for production tracing."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


class SinglePredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="Mapping of feature names to clinical values.",
    )


class BatchPredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of patient feature dictionaries.",
    )


class PredictionResponse(BaseModel):
    disease_key: str
    display_name: str
    prediction: int
    label: str
    probability: float
    threshold: float
    risk_level: str
    model_name: str
    drift_warnings: list[str]
    top_features: list[dict[str, Any]]


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Service health and model readiness check."""
    available = {
        key: (MODELS_DIR / key / "model.joblib").exists()
        for key in DISEASE_CONFIGS
    }
    return {
        "status": "ok",
        "version": __version__,
        "models_ready": available,
    }


@app.get("/diseases")
def list_diseases() -> list[dict[str, Any]]:
    """List all supported disease prediction tasks."""
    items = []
    for key, cfg in DISEASE_CONFIGS.items():
        items.append(
            {
                "key": key,
                "display_name": cfg.display_name,
                "description": cfg.description,
                "num_features": len(cfg.features),
                "model_ready": (MODELS_DIR / key / "model.joblib").exists(),
            }
        )
    return items


@app.get("/diseases/{disease_key}/schema")
def get_disease_schema(disease_key: str) -> dict[str, Any]:
    """Return input feature schema and clinical bounds for a disease."""
    try:
        cfg = get_disease_config(disease_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "key": cfg.key,
        "display_name": cfg.display_name,
        "description": cfg.description,
        "positive_label": cfg.positive_label,
        "negative_label": cfg.negative_label,
        "features": [asdict(f) for f in cfg.features],
    }


@app.get("/diseases/{disease_key}/model-card")
def get_model_card(disease_key: str) -> dict[str, Any]:
    """Return model card, benchmark metrics, and artifact integrity metadata."""
    try:
        predictor = get_predictor(disease_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    meta = predictor.metadata
    return {
        "disease_key": meta.get("disease_key"),
        "display_name": meta.get("display_name"),
        "best_model_name": meta.get("best_model_name"),
        "calibration_method": meta.get("calibration_method"),
        "optimal_threshold": meta.get("optimal_threshold"),
        "model_format": meta.get("model_format", "joblib"),
        "model_size_bytes": meta.get("model_size_bytes"),
        "model_sha256": meta.get("model_sha256"),
        "sklearn_version": meta.get("sklearn_version"),
        "trained_at_utc": meta.get("trained_at_utc"),
        "git_commit": meta.get("git_commit"),
        "train_metrics": meta.get("train_metrics"),
        "test_metrics": meta.get("test_metrics"),
        "generalization_gap": meta.get("generalization_gap"),
        "top_features": meta.get("feature_importance", [])[:10],
    }


@app.get("/registry")
def get_registry() -> dict[str, Any]:
    """Return the active model registry manifest or dynamically summarize loaded models."""
    registry_path = ARTIFACTS_DIR / "registry.json"
    if registry_path.exists():
        return json.loads(registry_path.read_text(encoding="utf-8"))

    models: dict[str, Any] = {}
    for key in DISEASE_CONFIGS:
        meta_path = MODELS_DIR / key / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            models[key] = {
                "best_model_name": meta.get("best_model_name"),
                "optimal_threshold": meta.get("optimal_threshold"),
                "roc_auc": (meta.get("test_metrics") or {}).get("roc_auc"),
                "trained_at_utc": meta.get("trained_at_utc"),
            }
    return {"models": models}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    """Expose lightweight Prometheus-compatible inference counters."""
    lines = [
        "# HELP disease_predictions_total Total number of predictions served by disease.",
        "# TYPE disease_predictions_total counter",
    ]
    for key in DISEASE_CONFIGS:
        lines.append(f'disease_predictions_total{{disease="{key}"}} {_PREDICTION_COUNTS[key]}')

    lines.extend(
        [
            "# HELP disease_prediction_errors_total Total number of prediction errors by disease.",
            "# TYPE disease_prediction_errors_total counter",
        ]
    )
    for key in DISEASE_CONFIGS:
        lines.append(
            f'disease_prediction_errors_total{{disease="{key}"}} {_ERROR_COUNTS[key]}'
        )
    return "\n".join(lines) + "\n"


@app.get("/monitoring/audit", dependencies=[Depends(verify_api_key)])
def audit_summary(disease_key: str | None = None) -> dict[str, Any]:
    """Return aggregated SQLite audit log statistics for served predictions."""
    return get_audit_summary(disease_key=disease_key)


@app.post(
    "/predict/{disease_key}",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict_single(
    disease_key: str,
    payload: SinglePredictionRequest,
) -> dict[str, Any]:
    """Run calibrated, drift-monitored prediction for a single patient."""
    try:
        predictor = get_predictor(disease_key)
        result = predictor.predict_one(payload.features)
        _PREDICTION_COUNTS[disease_key] += 1
        log_prediction_event(
            disease_key=disease_key,
            model_name=result.model_name,
            prediction=result.prediction,
            probability=result.probability,
            risk_level=result.risk_level,
            drift_warnings=result.drift_warnings,
            features=payload.features,
        )
        return result.to_dict()
    except KeyError as exc:
        _ERROR_COUNTS[disease_key] += 1
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        _ERROR_COUNTS[disease_key] += 1
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        _ERROR_COUNTS[disease_key] += 1
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/predict/{disease_key}/batch",
    response_model=list[PredictionResponse],
    dependencies=[Depends(verify_api_key)],
)
def predict_batch(
    disease_key: str,
    payload: BatchPredictionRequest,
) -> list[dict[str, Any]]:
    """Run batch prediction for up to 500 patient records."""
    try:
        predictor = get_predictor(disease_key)
        results = predictor.predict_batch(payload.records)
        _PREDICTION_COUNTS[disease_key] += len(results)
        return [r.to_dict() for r in results]
    except KeyError as exc:
        _ERROR_COUNTS[disease_key] += 1
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        _ERROR_COUNTS[disease_key] += 1
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        _ERROR_COUNTS[disease_key] += 1
        raise HTTPException(status_code=422, detail=str(exc)) from exc
