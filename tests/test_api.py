"""API endpoint tests — mock all ML and RAG layers."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.data.constants import N_FEATURES

# Normal fault: severity must be 0.0 (Normal always has severity=0 per DATA_CONTRACT)
_MOCK_PREDICT = {"fault_type": "Normal", "confidence": 0.95, "severity": 0.0}
_MOCK_DIAGNOSE = {
    "fault_type": "Normal",
    "confidence": 0.95,
    "severity": 0.0,
    "urgency": "NONE",
    "repair_summary": "No fault detected. Engine operating normally.",
    "sources": [],
}
_GOOD_PAYLOAD = {"features": [0.0] * N_FEATURES}


@pytest.fixture()
def client():
    mock_artifacts = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main.predict_fault", return_value=_MOCK_PREDICT),
        patch("src.api.main.run_diagnosis", return_value=_MOCK_DIAGNOSE),
    ):
        with TestClient(api_main.app) as c:
            yield c


def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_valid_schema(client):
    r = client.post("/predict", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert "fault_type" in body
    assert "confidence" in body
    assert "severity" in body


def test_diagnose_returns_valid_schema(client):
    r = client.post("/diagnose", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert "fault_type" in body
    assert "urgency" in body
    assert "repair_summary" in body
    assert "sources" in body


def test_predict_rejects_wrong_feature_count(client):
    r = client.post("/predict", json={"features": [0.0] * 10})
    assert r.status_code == 422


def test_feature_vector_rejects_inf():
    """Validator must catch inf before it reaches ML code (tested at Pydantic level —
    JSON cannot carry inf, so the boundary check lives in the schema itself)."""
    from pydantic import ValidationError

    from src.api.schemas import FeatureVector

    with pytest.raises(ValidationError, match="finite"):
        FeatureVector(features=[float("inf")] + [0.0] * (N_FEATURES - 1))


def test_feature_vector_rejects_nan():
    from pydantic import ValidationError

    from src.api.schemas import FeatureVector

    with pytest.raises(ValidationError, match="finite"):
        FeatureVector(features=[float("nan")] + [0.0] * (N_FEATURES - 1))


def test_readiness_returns_ready_when_artifacts_loaded(client):
    r = client.get("/health/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["ml_loaded"] is True


def test_readiness_returns_503_when_no_artifacts(client):
    """When _artifacts is empty the readiness probe must return 503."""
    with patch("src.api.main._artifacts", {}):
        r = client.get("/health/ready")
    assert r.status_code == 503


def test_latency_header_present(client):
    """Middleware must inject X-Response-Time-Ms on every response."""
    r = client.get("/health")
    assert "x-response-time-ms" in r.headers


def test_predict_returns_non_negative_severity(client):
    r = client.post("/predict", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["severity"] >= 0.0


def test_diagnose_returns_503_on_llm_config_error():
    """EnvironmentError from LLM (missing API key) must map to 503."""
    mock_artifacts = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main.predict_fault", return_value=_MOCK_PREDICT),
        patch("src.api.main.run_diagnosis", side_effect=EnvironmentError("ANTHROPIC_API_KEY not set")),
    ):
        with TestClient(api_main.app) as c:
            r = c.post("/diagnose", json=_GOOD_PAYLOAD)
    assert r.status_code == 503
    assert "LLM configuration error" in r.json()["detail"]


def test_diagnose_returns_502_on_llm_service_error():
    """RuntimeError from Anthropic API must map to 502."""
    mock_artifacts = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main.predict_fault", return_value=_MOCK_PREDICT),
        patch("src.api.main.run_diagnosis", side_effect=RuntimeError("rate limit")),
    ):
        with TestClient(api_main.app) as c:
            r = c.post("/diagnose", json=_GOOD_PAYLOAD)
    assert r.status_code == 502
    assert "LLM service error" in r.json()["detail"]
