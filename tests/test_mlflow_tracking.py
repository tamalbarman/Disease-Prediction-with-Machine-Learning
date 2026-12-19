"""Unit tests for MLflow experiment tracking integration."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from disease_prediction.inference.predictor import DiseasePredictor
from disease_prediction.training.mlflow_tracking import (
    is_mlflow_enabled,
    log_training_run,
    resolve_tracking_uri,
)


def test_is_mlflow_enabled_respects_flag_and_env(monkeypatch) -> None:
    monkeypatch.delenv("DISEASE_ML_ENABLE_MLFLOW", raising=False)
    assert is_mlflow_enabled(True) is True
    assert is_mlflow_enabled(False) is False

    monkeypatch.setenv("DISEASE_ML_ENABLE_MLFLOW", "false")
    assert is_mlflow_enabled(True) is False


def test_resolve_tracking_uri_precedence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    default_uri = resolve_tracking_uri(artifacts_dir=tmp_path)
    assert default_uri == f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    assert resolve_tracking_uri(artifacts_dir=tmp_path) == "http://localhost:5000"
    assert (
        resolve_tracking_uri(tracking_uri="sqlite:///custom.db", artifacts_dir=tmp_path)
        == "sqlite:///custom.db"
    )


def test_log_training_run_disabled_returns_none(tmp_path: Path) -> None:
    run_id = log_training_run(
        disease_key="diabetes",
        display_name="Diabetes Prediction",
        best_model_name="xgboost",
        calibration_method="isotonic",
        optimal_threshold=0.45,
        git_commit="abc1234",
        dataset_summary={"n_rows": 100, "n_features": 8},
        candidate_results=[],
        train_metrics={"roc_auc": 0.9},
        test_metrics={"roc_auc": 0.85},
        generalization_gap={"roc_auc_gap": 0.05, "f1_gap": 0.03},
        calibrated_model=object(),
        input_example=pd.DataFrame([{"Glucose": 110.0}]),
        metadata_path=tmp_path / "metadata.json",
        report_path=tmp_path / "report.json",
        artifacts_dir=tmp_path,
        enable_mlflow=False,
    )
    assert run_id is None


def test_log_training_run_logs_nested_runs_and_model(tmp_path: Path, monkeypatch) -> None:
    metadata_path = tmp_path / "metadata.json"
    report_path = tmp_path / "report.json"
    metadata_path.write_text("{}", encoding="utf-8")
    report_path.write_text("{}", encoding="utf-8")

    run_counter = {"n": 0}

    @contextmanager
    def fake_start_run(run_name: str = "", nested: bool = False):
        run_counter["n"] += 1
        yield SimpleNamespace(info=SimpleNamespace(run_id=f"run-{run_counter['n']}"))

    fake_sklearn = MagicMock()
    fake_mlflow = MagicMock()
    fake_mlflow.start_run.side_effect = fake_start_run
    fake_mlflow.sklearn = fake_sklearn

    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.sklearn", fake_sklearn)

    run_id = log_training_run(
        disease_key="diabetes",
        display_name="Diabetes Prediction",
        best_model_name="random_forest",
        calibration_method="isotonic",
        optimal_threshold=0.48,
        git_commit="abc1234",
        dataset_summary={"n_rows": 500, "n_features": 8},
        candidate_results=[
            {
                "model_name": "random_forest",
                "best_params": {"clf__n_estimators": 200},
                "cv_roc_auc_mean": 0.84,
                "cv_roc_auc_std": 0.02,
                "test_accuracy": 0.78,
                "test_precision": 0.75,
                "test_recall": 0.72,
                "test_f1": 0.73,
                "test_roc_auc": 0.83,
                "test_pr_auc": 0.79,
            }
        ],
        train_metrics={"roc_auc": 0.91, "confusion_matrix": [[50, 5], [4, 41]]},
        test_metrics={"roc_auc": 0.83, "confusion_matrix": [[20, 3], [2, 15]]},
        generalization_gap={"roc_auc_gap": 0.08, "f1_gap": 0.05},
        calibrated_model=object(),
        input_example=pd.DataFrame([{"Glucose": 110.0}]),
        metadata_path=metadata_path,
        report_path=report_path,
        artifacts_dir=tmp_path,
        tracking_uri="sqlite:///test_mlflow.db",
        enable_mlflow=True,
    )

    assert run_id == "run-1"
    fake_mlflow.set_tracking_uri.assert_called_once_with("sqlite:///test_mlflow.db")
    fake_mlflow.set_experiment.assert_called_once_with("disease-prediction-diabetes")
    assert fake_mlflow.start_run.call_count == 2
    assert fake_mlflow.log_artifact.call_count == 2
    fake_sklearn.log_model.assert_called_once()


def test_log_training_run_logs_evaluation_plots(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("matplotlib")
    metadata_path = tmp_path / "metadata.json"
    report_path = tmp_path / "report.json"
    metadata_path.write_text("{}", encoding="utf-8")
    report_path.write_text("{}", encoding="utf-8")

    @contextmanager
    def fake_start_run(run_name: str = "", nested: bool = False):
        yield SimpleNamespace(info=SimpleNamespace(run_id="run-plots"))

    fake_sklearn = MagicMock()
    fake_mlflow = MagicMock()
    fake_mlflow.start_run.side_effect = fake_start_run
    fake_mlflow.sklearn = fake_sklearn

    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.sklearn", fake_sklearn)

    log_training_run(
        disease_key="diabetes",
        display_name="Diabetes Prediction",
        best_model_name="random_forest",
        calibration_method="isotonic",
        optimal_threshold=0.5,
        git_commit="abc1234",
        dataset_summary={"n_rows": 500, "n_features": 8},
        candidate_results=[],
        train_metrics={"roc_auc": 0.9},
        test_metrics={"roc_auc": 0.85},
        generalization_gap={"roc_auc_gap": 0.05, "f1_gap": 0.02},
        calibrated_model=object(),
        input_example=pd.DataFrame([{"Glucose": 110.0}]),
        metadata_path=metadata_path,
        report_path=report_path,
        y_test=np.array([0, 0, 1, 1, 0, 1]),
        test_probs=np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.7]),
        artifacts_dir=tmp_path,
        tracking_uri="sqlite:///test_mlflow.db",
        enable_mlflow=True,
    )

    logged_plot_names = [call.args[1] for call in fake_mlflow.log_figure.call_args_list]
    assert logged_plot_names == [
        "plots/roc_curve.png",
        "plots/calibration_curve.png",
        "plots/confusion_matrix.png",
    ]


def test_predictor_loads_from_mlflow_registry_when_enabled(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "models" / "diabetes"
    model_dir.mkdir(parents=True)
    (model_dir / "metadata.json").write_text(
        json.dumps({"optimal_threshold": 0.5, "best_model_name": "xgboost"}),
        encoding="utf-8",
    )

    sentinel_model = object()
    fake_sklearn = MagicMock()
    fake_sklearn.load_model.return_value = sentinel_model
    fake_mlflow = MagicMock()
    fake_mlflow.sklearn = fake_sklearn

    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.sklearn", fake_sklearn)

    predictor = DiseasePredictor(
        "diabetes",
        models_dir=tmp_path / "models",
        use_mlflow_registry=True,
        mlflow_alias="champion",
        mlflow_tracking_uri="sqlite:///test_mlflow.db",
    )

    assert predictor.model is sentinel_model
    assert predictor.model_source == "mlflow:models:/disease_diabetes@champion"
    fake_mlflow.set_tracking_uri.assert_called_once_with("sqlite:///test_mlflow.db")
    fake_sklearn.load_model.assert_called_once_with("models:/disease_diabetes@champion")
