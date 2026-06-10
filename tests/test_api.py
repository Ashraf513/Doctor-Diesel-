"""API endpoint tests — mock all ML and RAG layers."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.data.constants import N_FEATURES

_MOCK_PREDICT = {"fault_type": "Normal", "confidence": 0.95, "severity": 5.0}
_MOCK_DIAGNOSE = {
    "fault_type": "Normal",
    "confidence": 0.95,
    "severity": 5.0,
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
        patch("src.api.main.diagnose", return_value=_MOCK_DIAGNOSE),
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
