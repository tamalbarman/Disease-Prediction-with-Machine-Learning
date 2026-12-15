"""MLflow experiment tracking and model registry helpers for training."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from disease_prediction.config import ARTIFACTS_DIR, CV_FOLDS, TEST_SIZE

logger = logging.getLogger(__name__)


def is_mlflow_enabled(enable_mlflow: bool = True) -> bool:
    """Return True if MLflow tracking is enabled via argument and environment."""
    if not enable_mlflow:
        return False
    env_flag = os.environ.get("DISEASE_ML_ENABLE_MLFLOW", "true").strip().lower()
    return env_flag not in {"0", "false", "no", "off"}


def resolve_tracking_uri(tracking_uri: str | None = None, artifacts_dir: Path = ARTIFACTS_DIR) -> str:
    """Resolve the MLflow tracking URI from argument, env var, or local SQLite DB."""
    if tracking_uri:
        return tracking_uri
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    db_path = (artifacts_dir / "mlflow.db").resolve()
    return f"sqlite:///{db_path}"


def _scalar_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, float]:
    """Extract numeric scalar metrics with a key prefix for MLflow logging."""
    return {
        f"{prefix}_{key}": float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _stringify_params(params: dict[str, Any]) -> dict[str, str]:
    """Convert parameter values to strings so MLflow accepts any type cleanly."""
    return {str(key): str(value) for key, value in params.items()}


def _log_evaluation_plots(
    mlflow_mod: Any,
    *,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    disease_key: str,
) -> None:
    """Generate and log ROC, calibration, and confusion matrix plots to MLflow."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.calibration import CalibrationDisplay
        from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
    except ImportError:
        logger.warning(
            "matplotlib is not installed; skipping evaluation plots for %s.",
            disease_key,
        )
        return

    y_pred = (y_prob >= threshold).astype(int)
    plot_specs = [
        (
            "plots/roc_curve.png",
            f"{disease_key} — ROC Curve",
            lambda ax: RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax),
        ),
        (
            "plots/calibration_curve.png",
            f"{disease_key} — Calibration Curve",
            lambda ax: CalibrationDisplay.from_predictions(y_true, y_prob, n_bins=10, ax=ax),
        ),
        (
            "plots/confusion_matrix.png",
            f"{disease_key} — Confusion Matrix (t={threshold})",
            lambda ax: ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax),
        ),
    ]

    for artifact_name, title, draw_fn in plot_specs:
        fig, ax = plt.subplots(figsize=(6, 5))
        try:
            draw_fn(ax)
            ax.set_title(title)
            fig.tight_layout()
            mlflow_mod.log_figure(fig, artifact_name)
        finally:
            plt.close(fig)


def log_training_run(
    *,
    disease_key: str,
    display_name: str,
    best_model_name: str,
    calibration_method: str,
    optimal_threshold: float,
    git_commit: str,
    dataset_summary: dict[str, Any],
    candidate_results: list[dict[str, Any]],
    train_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    generalization_gap: dict[str, float],
    calibrated_model: Any,
    input_example: pd.DataFrame,
    metadata_path: Path,
    report_path: Path,
    y_test: np.ndarray | None = None,
    test_probs: np.ndarray | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    tracking_uri: str | None = None,
    enable_mlflow: bool = True,
) -> str | None:
    """Log candidate runs, final calibrated model, metrics, and artifacts to MLflow.

    Returns the parent MLflow ``run_id`` when tracking succeeds, or ``None`` if
    MLflow is disabled or unavailable.
    """
    if not is_mlflow_enabled(enable_mlflow):
        logger.debug("MLflow tracking disabled for %s.", disease_key)
        return None

    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        logger.warning(
            "mlflow package is not installed; skipping MLflow tracking for %s.",
            disease_key,
        )
        return None

    resolved_uri = resolve_tracking_uri(tracking_uri=tracking_uri, artifacts_dir=artifacts_dir)
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(f"disease-prediction-{disease_key}")

    with mlflow.start_run(run_name=f"{disease_key}-train") as parent_run:
        mlflow.set_tags(
            {
                "disease_key": disease_key,
                "display_name": display_name,
                "git_commit": git_commit,
            }
        )

        # Log each candidate model family as a nested run for side-by-side comparison.
        for candidate in candidate_results:
            model_name = str(candidate["model_name"])
            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.set_tag("disease_key", disease_key)
                mlflow.set_tag("model_name", model_name)
                mlflow.log_params(_stringify_params(candidate.get("best_params", {})))
                mlflow.log_metrics(
                    {
                        "cv_roc_auc_mean": float(candidate["cv_roc_auc_mean"]),
                        "cv_roc_auc_std": float(candidate["cv_roc_auc_std"]),
                        "test_accuracy": float(candidate["test_accuracy"]),
                        "test_precision": float(candidate["test_precision"]),
                        "test_recall": float(candidate["test_recall"]),
                        "test_f1": float(candidate["test_f1"]),
                        "test_roc_auc": float(candidate["test_roc_auc"]),
                        "test_pr_auc": float(candidate["test_pr_auc"]),
                    }
                )

        mlflow.log_params(
            {
                "best_model_name": best_model_name,
                "calibration_method": calibration_method,
                "optimal_threshold": optimal_threshold,
                "cv_folds": CV_FOLDS,
                "test_size": TEST_SIZE,
                "n_rows": dataset_summary.get("n_rows"),
                "n_features": dataset_summary.get("n_features"),
            }
        )

        final_metrics: dict[str, float] = {
            **_scalar_metrics("train", train_metrics),
            **_scalar_metrics("test", test_metrics),
            "roc_auc_gap": float(generalization_gap["roc_auc_gap"]),
            "f1_gap": float(generalization_gap["f1_gap"]),
        }
        mlflow.log_metrics(final_metrics)

        if metadata_path.exists():
            mlflow.log_artifact(str(metadata_path), artifact_path="reports")
        if report_path.exists():
            mlflow.log_artifact(str(report_path), artifact_path="reports")

        if y_test is not None and test_probs is not None:
            _log_evaluation_plots(
                mlflow,
                y_true=y_test,
                y_prob=test_probs,
                threshold=optimal_threshold,
                disease_key=disease_key,
            )

        mlflow.sklearn.log_model(
            sk_model=calibrated_model,
            artifact_path="model",
            serialization_format="cloudpickle",
            input_example=input_example,
            registered_model_name=f"disease_{disease_key}",
        )

        run_id = parent_run.info.run_id
        logger.info("[%s] Logged MLflow run_id=%s (uri=%s)", disease_key, run_id, resolved_uri)
        return run_id
