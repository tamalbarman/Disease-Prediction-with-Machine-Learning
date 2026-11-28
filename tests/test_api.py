"""Integration tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

from disease_prediction.api.app import app
from disease_prediction.config import DISEASE_CONFIGS

client = TestClient(app)


def test_health_and_diseases_endpoints() -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert "MedDetectives" in ui.text

    resp = client.get("/health")
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    assert "X-Process-Time-Ms" in resp.headers
    body = resp.json()
    assert body["status"] == "ok"
    assert set(body["models_ready"].keys()) == set(DISEASE_CONFIGS.keys())

    list_resp = client.get("/diseases")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == len(DISEASE_CONFIGS)


def test_schema_and_model_card_endpoints() -> None:
    resp = client.get("/diseases/diabetes/schema")
    assert resp.status_code == 200
    assert len(resp.json()["features"]) == 8

    card = client.get("/diseases/diabetes/model-card")
    assert card.status_code == 200
    assert card.json()["disease_key"] == "diabetes"
    assert card.json()["model_format"] == "joblib"

    missing = client.get("/diseases/unknown_disease/schema")
    assert missing.status_code == 404


def test_predict_endpoint_with_trained_models() -> None:
    sample = {f.name: f.default for f in DISEASE_CONFIGS["diabetes"].features}
    resp = client.post("/predict/diabetes", json={"features": sample})
    assert resp.status_code == 200
    data = resp.json()
    assert data["disease_key"] == "diabetes"
    assert data["prediction"] in (0, 1)
    assert 0.0 <= data["probability"] <= 1.0

    batch_resp = client.post("/predict/diabetes/batch", json={"records": [sample, sample]})
    assert batch_resp.status_code == 200
    assert len(batch_resp.json()) == 2


def test_predict_validation_error() -> None:
    resp = client.post("/predict/diabetes", json={"features": {"Glucose": 120}})
    assert resp.status_code == 422


def test_registry_and_metrics_endpoints() -> None:
    reg = client.get("/registry")
    assert reg.status_code == 200
    assert "models" in reg.json()

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "disease_predictions_total" in metrics.text
    assert "disease_prediction_errors_total" in metrics.text


def test_optional_api_key_enforcement(monkeypatch: object) -> None:
    monkeypatch.setenv("MEDDETECTIVES_API_KEY", "secret-token")  # type: ignore[attr-defined]
    sample = {f.name: f.default for f in DISEASE_CONFIGS["diabetes"].features}

    unauth = client.post("/predict/diabetes", json={"features": sample})
    assert unauth.status_code == 401

    auth = client.post(
        "/predict/diabetes",
        json={"features": sample},
        headers={"X-API-Key": "secret-token"},
    )
    assert auth.status_code == 200
