"""Golden deterministic inference, latency, local explainability, and audit tests."""

import time
from pathlib import Path

from disease_prediction.config import DISEASE_CONFIGS
from disease_prediction.inference.predictor import DiseasePredictor
from disease_prediction.monitoring.audit import get_audit_summary, log_prediction_event


def test_golden_inference_latency_and_local_impact() -> None:
    predictor = DiseasePredictor("diabetes")
    sample = {f.name: f.default for f in DISEASE_CONFIGS["diabetes"].features}

    start = time.perf_counter()
    out1 = predictor.predict_one(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000
    out2 = predictor.predict_one(sample)

    assert out1.probability == out2.probability
    assert out1.prediction == out2.prediction
    assert elapsed_ms < 500.0
    assert all("local_impact" in f for f in out1.top_features)


def test_audit_log_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.sqlite3"
    log_prediction_event(
        disease_key="diabetes",
        model_name="logistic_regression",
        prediction=1,
        probability=0.72,
        risk_level="High",
        drift_warnings=["Feature 'Glucose'=350 is outside training range."],
        features={"Glucose": 350},
        db_path=db_path,
    )
    summary = get_audit_summary("diabetes", db_path=db_path)
    assert summary["total_predictions"] == 1
    assert summary["positive_rate"] == 1.0
    assert summary["drift_flagged_count"] == 1
