"""End-to-end tests for training, artifact registration, and inference validation."""

from pathlib import Path

import pandas as pd
import pytest

from disease_prediction.config import DISEASE_CONFIGS
from disease_prediction.inference.predictor import DiseasePredictor
from disease_prediction.training.trainer import train_disease_model


def test_train_and_predict_lung_cancer(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    res = train_disease_model(
        "lung_cancer",
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    assert Path(res.model_path).exists()
    assert Path(res.metadata_path).exists()
    assert 0.5 <= res.test_metrics["roc_auc"] <= 1.0
    assert 0.5 <= res.train_metrics["roc_auc"] <= 1.0
    assert "roc_auc_gap" in res.generalization_gap
    assert "log_loss" in res.test_metrics
    assert "mcc" in res.test_metrics
    assert 0.25 <= res.optimal_threshold <= 0.75

    predictor = DiseasePredictor("lung_cancer", models_dir=models_dir)
    sample = {f.name: f.default for f in DISEASE_CONFIGS["lung_cancer"].features}
    out = predictor.predict_one(sample)

    assert out.disease_key == "lung_cancer"
    assert out.prediction in (0, 1)
    assert 0.0 <= out.probability <= 1.0
    assert out.risk_level in ("Low", "Moderate", "High")
    assert len(out.top_features) == 5

    df_out = predictor.predict_dataframe(pd.DataFrame([sample, sample]))
    assert len(df_out) == 2
    assert df_out[0].probability == out.probability


def test_predictor_rejects_missing_or_invalid_features(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    train_disease_model("diabetes", models_dir=models_dir, reports_dir=reports_dir)

    predictor = DiseasePredictor("diabetes", models_dir=models_dir)
    sample = {f.name: f.default for f in DISEASE_CONFIGS["diabetes"].features}

    incomplete = dict(sample)
    incomplete.pop("Glucose")
    with pytest.raises(ValueError, match="missing required features"):
        predictor.predict_one(incomplete)

    bad_type = {**sample, "Glucose": "not-a-number"}
    with pytest.raises(ValueError, match="must be numeric"):
        predictor.predict_one(bad_type)


def test_predictor_detects_corrupted_artifact(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    train_disease_model("diabetes", models_dir=models_dir, reports_dir=reports_dir)

    model_file = models_dir / "diabetes" / "model.joblib"
    model_file.write_bytes(b"corrupted-bytes")
    with pytest.raises(RuntimeError, match="integrity check failed"):
        DiseasePredictor("diabetes", models_dir=models_dir)
