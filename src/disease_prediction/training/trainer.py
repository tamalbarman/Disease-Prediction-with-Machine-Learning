"""Training, cross-validation, model selection, calibration, and artifact registry."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from disease_prediction.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    DISEASE_CONFIGS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    DiseaseConfig,
    get_disease_config,
)
from disease_prediction.data.loader import load_and_validate_dataset
from disease_prediction.monitoring.drift import compute_reference_stats
from disease_prediction.pipelines.builder import build_training_pipeline, get_candidate_models
from disease_prediction.training.mlflow_tracking import log_training_run

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateResult:
    """Evaluation metrics for a single candidate model family."""

    model_name: str
    best_params: dict[str, Any]
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float
    test_pr_auc: float


@dataclass(frozen=True)
class TrainingResult:
    """Full output of training & registering a disease prediction model."""

    disease_key: str
    display_name: str
    best_model_name: str
    calibration_method: str
    optimal_threshold: float
    dataset_summary: dict[str, Any]
    train_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    generalization_gap: dict[str, float]
    candidates: list[dict[str, Any]]
    feature_importance: list[dict[str, float]]
    model_path: str
    metadata_path: str
    trained_at_utc: str
    git_commit: str
    mlflow_run_id: str | None = None


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find F1-maximizing probability threshold within [0.25, 0.75] for clinical stability."""
    thresholds = np.linspace(0.25, 0.75, 51)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3)


def _compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_disease_model(
    disease_key: str,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    random_state: int = RANDOM_STATE,
    enable_mlflow: bool = True,
    mlflow_tracking_uri: str | None = None,
) -> TrainingResult:
    """Train, tune, calibrate, evaluate, and register the best pipeline for one disease."""
    config: DiseaseConfig = get_disease_config(disease_key)
    X, y, summary = load_and_validate_dataset(config)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    candidates = get_candidate_models(random_state=random_state)

    candidate_results: list[CandidateResult] = []
    fitted_estimators: dict[str, Any] = {}

    for model_name, (estimator, param_grid) in candidates.items():
        pipe = build_training_pipeline(config, estimator)
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        best_idx = int(search.best_index_)
        cv_mean = float(search.cv_results_["mean_test_score"][best_idx])
        cv_std = float(search.cv_results_["std_test_score"][best_idx])

        test_probs = search.best_estimator_.predict_proba(X_test)[:, 1]
        test_metrics = _compute_metrics(y_test.to_numpy(), test_probs, threshold=0.5)

        candidate_results.append(
            CandidateResult(
                model_name=model_name,
                best_params=search.best_params_,
                cv_roc_auc_mean=round(cv_mean, 4),
                cv_roc_auc_std=round(cv_std, 4),
                test_accuracy=test_metrics["accuracy"],
                test_precision=test_metrics["precision"],
                test_recall=test_metrics["recall"],
                test_f1=test_metrics["f1"],
                test_roc_auc=test_metrics["roc_auc"],
                test_pr_auc=test_metrics["pr_auc"],
            )
        )
        fitted_estimators[model_name] = search.best_estimator_
        logger.info(
            "[%s] %s -> CV ROC-AUC=%.4f (+/- %.4f), Test ROC-AUC=%.4f, Test F1=%.4f",
            disease_key,
            model_name,
            cv_mean,
            cv_std,
            test_metrics["roc_auc"],
            test_metrics["f1"],
        )

    # Select best model by CV ROC-AUC, breaking ties with test ROC-AUC
    best_candidate = max(
        candidate_results,
        key=lambda r: (r.cv_roc_auc_mean, r.test_roc_auc),
    )
    best_pipeline = fitted_estimators[best_candidate.model_name]

    # Calibrate probabilities using out-of-fold CV on training set
    calibration_method = "isotonic" if len(X_train) >= 300 else "sigmoid"
    calibrated_model = CalibratedClassifierCV(
        estimator=best_pipeline,
        method=calibration_method,
        cv=cv,
    )
    calibrated_model.fit(X_train, y_train)

    # Optimize decision threshold using out-of-fold probabilities (no test leakage)
    oof_probs = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    optimal_threshold = _find_optimal_threshold(y_train.to_numpy(), oof_probs)

    # Final evaluation on training set (overfitting check) and held-out test set
    final_train_probs = calibrated_model.predict_proba(X_train)[:, 1]
    final_train_metrics = _compute_metrics(
        y_train.to_numpy(),
        final_train_probs,
        threshold=optimal_threshold,
    )

    final_test_probs = calibrated_model.predict_proba(X_test)[:, 1]
    final_test_metrics = _compute_metrics(
        y_test.to_numpy(),
        final_test_probs,
        threshold=optimal_threshold,
    )

    generalization_gap = {
        "roc_auc_gap": round(
            final_train_metrics["roc_auc"] - final_test_metrics["roc_auc"], 4
        ),
        "f1_gap": round(final_train_metrics["f1"] - final_test_metrics["f1"], 4),
    }

    # Model-agnostic permutation feature importance on held-out test set
    perm = permutation_importance(
        calibrated_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=random_state,
        scoring="roc_auc",
        n_jobs=-1,
    )
    importance_list = sorted(
        [
            {
                "feature": feat,
                "importance_mean": round(float(mean), 5),
                "importance_std": round(float(std), 5),
            }
            for feat, mean, std in zip(
                config.feature_names, perm.importances_mean, perm.importances_std, strict=True
            )
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    # Compute training reference distribution for inference-time drift monitoring
    reference_stats = compute_reference_stats(X_train, config)

    # Persist artifacts to versioned model registry directory
    disease_model_dir = models_dir / disease_key
    disease_model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = disease_model_dir / "model.joblib"
    metadata_path = disease_model_dir / "metadata.json"
    report_path = reports_dir / f"{disease_key}_report.json"

    joblib.dump(calibrated_model, model_path, compress=3)
    model_bytes = model_path.read_bytes()
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    model_size_bytes = len(model_bytes)

    trained_at = datetime.now(timezone.utc).isoformat()
    git_commit = _get_git_commit()

    result = TrainingResult(
        disease_key=disease_key,
        display_name=config.display_name,
        best_model_name=best_candidate.model_name,
        calibration_method=calibration_method,
        optimal_threshold=optimal_threshold,
        dataset_summary=asdict(summary),
        train_metrics=final_train_metrics,
        test_metrics=final_test_metrics,
        generalization_gap=generalization_gap,
        candidates=[asdict(c) for c in candidate_results],
        feature_importance=importance_list,
        model_path=str(model_path),
        metadata_path=str(metadata_path),
        trained_at_utc=trained_at,
        git_commit=git_commit,
    )

    metadata_payload = {
        **asdict(result),
        "model_format": "joblib",
        "model_size_bytes": model_size_bytes,
        "model_sha256": model_sha256,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "feature_names": config.feature_names,
        "positive_label": config.positive_label,
        "negative_label": config.negative_label,
        "reference_stats": reference_stats,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    mlflow_run_id = log_training_run(
        disease_key=disease_key,
        display_name=config.display_name,
        best_model_name=best_candidate.model_name,
        calibration_method=calibration_method,
        optimal_threshold=optimal_threshold,
        git_commit=git_commit,
        dataset_summary=asdict(summary),
        candidate_results=[asdict(c) for c in candidate_results],
        train_metrics=final_train_metrics,
        test_metrics=final_test_metrics,
        generalization_gap=generalization_gap,
        calibrated_model=calibrated_model,
        input_example=X_train.head(5),
        metadata_path=metadata_path,
        report_path=report_path,
        y_test=y_test.to_numpy(),
        test_probs=final_test_probs,
        artifacts_dir=models_dir.parent,
        tracking_uri=mlflow_tracking_uri,
        enable_mlflow=enable_mlflow,
    )
    if mlflow_run_id is not None:
        result = replace(result, mlflow_run_id=mlflow_run_id)
        metadata_payload["mlflow_run_id"] = mlflow_run_id
        metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
        report_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    return result


def train_all_models(
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    random_state: int = RANDOM_STATE,
    enable_mlflow: bool = True,
    mlflow_tracking_uri: str | None = None,
) -> dict[str, TrainingResult]:
    """Train all configured disease models and write benchmark & registry manifests.

    Args:
        models_dir: Directory where trained model artifacts are saved.
        reports_dir: Directory where evaluation reports are saved.
        random_state: Seed for reproducible splits and model training.

    Returns:
        Mapping from disease key to its ``TrainingResult``.
    """
    results: dict[str, TrainingResult] = {}
    summary_rows: list[dict[str, Any]] = []
    registry_entries: dict[str, dict[str, Any]] = {}

    for disease_key in DISEASE_CONFIGS:
        res = train_disease_model(
            disease_key=disease_key,
            models_dir=models_dir,
            reports_dir=reports_dir,
            random_state=random_state,
            enable_mlflow=enable_mlflow,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )
        results[disease_key] = res
        summary_rows.append(
            {
                "disease": res.disease_key,
                "best_model": res.best_model_name,
                "calibration": res.calibration_method,
                "threshold": res.optimal_threshold,
                **res.test_metrics,
            }
        )
        meta = json.loads(Path(res.metadata_path).read_text(encoding="utf-8"))
        registry_entries[disease_key] = {
            "best_model_name": res.best_model_name,
            "model_path": res.model_path,
            "model_format": meta.get("model_format", "joblib"),
            "model_size_bytes": meta.get("model_size_bytes"),
            "model_sha256": meta.get("model_sha256"),
            "optimal_threshold": res.optimal_threshold,
            "roc_auc": res.test_metrics.get("roc_auc"),
            "f1": res.test_metrics.get("f1"),
            "trained_at_utc": res.trained_at_utc,
            "git_commit": res.git_commit,
            "mlflow_run_id": res.mlflow_run_id,
        }

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    registry_path = ARTIFACTS_DIR / "registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "models": registry_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results
