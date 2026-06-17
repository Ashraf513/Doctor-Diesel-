"""API endpoint tests — mock all ML and RAG layers."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.auth import get_current_user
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
    "retrieved_chunks": [],
}
_GOOD_PAYLOAD = {"features": [0.0] * N_FEATURES}


_MOCK_USER = {"user_id": 1, "username": "testuser", "role": "engineer"}


@pytest.fixture()
def client():
    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "test", "clf_hash": "abc123ef", "reg_hash": "def456ab"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_USER
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main.predict_fault", return_value=_MOCK_PREDICT),
        patch("src.api.main.run_diagnosis", return_value=_MOCK_DIAGNOSE),
    ):
        with TestClient(api_main.app) as c:
            yield c
    api_main.app.dependency_overrides.clear()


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
    assert "figures" in body  # diagram field always present (empty when none/disabled)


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


def test_response_has_request_id_header(client):
    r = client.get("/health")
    import uuid as _uuid

    _uuid.UUID(r.headers["x-request-id"])  # raises ValueError if not a valid UUID


def test_client_supplied_request_id_is_echoed(client):
    r = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
    assert r.headers["x-request-id"] == "trace-abc-123"


def test_predict_sets_low_confidence_flag_when_below_threshold(client):
    with patch("src.api.main._CONFIDENCE_THRESHOLD", 0.99):
        r = client.post("/predict", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["low_confidence"] is True


def test_predict_no_low_confidence_flag_when_above_threshold(client):
    with patch("src.api.main._CONFIDENCE_THRESHOLD", 0.50):
        r = client.post("/predict", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["low_confidence"] is False


def test_predict_response_includes_model_version(client):
    r = client.post("/predict", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["model_version"] == "test:abc123ef"


def test_readiness_includes_model_version(client):
    r = client.get("/health/ready")
    assert r.status_code == 200
    body = r.json()
    assert "model_version" in body
    assert body["model_version"]["model_name"] == "test"


def test_metrics_endpoint_is_accessible(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "http_requests_total" in r.text


def test_diagnose_returns_503_on_llm_config_error():
    """EnvironmentError from LLM (missing API key) must map to 503."""
    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "test", "clf_hash": "abc123ef", "reg_hash": "def456ab"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_USER
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main.predict_fault", return_value=_MOCK_PREDICT),
        patch(
            "src.api.main.run_diagnosis", side_effect=EnvironmentError("ANTHROPIC_API_KEY not set")
        ),
    ):
        with TestClient(api_main.app) as c:
            r = c.post("/diagnose", json=_GOOD_PAYLOAD)
    api_main.app.dependency_overrides.clear()
    assert r.status_code == 503
    # Detail is generic (audit M-1): internal exception text must not leak to clients.
    detail = r.json()["detail"]
    assert "not configured" in detail
    assert "ANTHROPIC_API_KEY" not in detail


def test_diagnose_returns_502_on_llm_service_error():
    """RuntimeError from Anthropic API must map to 502."""
    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "test", "clf_hash": "abc123ef", "reg_hash": "def456ab"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_USER
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main.predict_fault", return_value=_MOCK_PREDICT),
        patch("src.api.main.run_diagnosis", side_effect=RuntimeError("rate limit")),
    ):
        with TestClient(api_main.app) as c:
            r = c.post("/diagnose", json=_GOOD_PAYLOAD)
    api_main.app.dependency_overrides.clear()
    assert r.status_code == 502
    # Detail is generic (audit M-1): the raw "rate limit" text must not leak.
    detail = r.json()["detail"]
    assert "temporarily unavailable" in detail
    assert "rate limit" not in detail


# ── Batch predict tests ───────────────────────────────────────────────────────

_BATCH_PAYLOAD = {"features": [[0.0] * N_FEATURES] * 3}


def test_batch_predict_returns_valid_schema(client):
    r = client.post("/predict/batch", json=_BATCH_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3
    assert "latency_ms" in body
    for pred in body["predictions"]:
        assert "fault_type" in pred
        assert "confidence" in pred
        assert "severity" in pred


def test_batch_predict_rejects_empty_list(client):
    r = client.post("/predict/batch", json={"features": []})
    assert r.status_code == 422


def test_batch_predict_rejects_too_many_rows(client):
    r = client.post("/predict/batch", json={"features": [[0.0] * N_FEATURES] * 101})
    assert r.status_code == 422


def test_batch_predict_rejects_wrong_inner_length(client):
    r = client.post("/predict/batch", json={"features": [[0.0] * 10]})
    assert r.status_code == 422


def test_batch_predict_rejects_nan_in_row(client):
    from pydantic import ValidationError

    from src.api.schemas import BatchFeatureVector

    bad_row = [float("nan")] + [0.0] * (N_FEATURES - 1)
    with pytest.raises(ValidationError, match="non-finite"):
        BatchFeatureVector(features=[bad_row])


# ── Feedback endpoint tests ───────────────────────────────────────────────────


def test_feedback_submit_accepted(client):
    r = client.post("/diagnose/some-req-id/feedback", json={"rating": 1, "comment": "helpful"})
    assert r.status_code == 200
    body = r.json()
    assert body["rating"] == 1
    assert body["request_id"] == "some-req-id"


def test_feedback_negative_rating_accepted(client):
    r = client.post("/diagnose/req-xyz/feedback", json={"rating": -1})
    assert r.status_code == 200
    assert r.json()["rating"] == -1


def test_feedback_invalid_rating_rejected(client):
    r = client.post("/diagnose/req-xyz/feedback", json={"rating": 0})
    assert r.status_code == 422


# ── Uncertain queue write tests ───────────────────────────────────────────────


def test_low_confidence_predict_writes_to_uncertain_queue(client, tmp_path):
    uncertain_path = tmp_path / "uncertain_queue.jsonl"
    import src.api.main as m

    with (
        patch("src.api.main._CONFIDENCE_THRESHOLD", 0.99),
        patch.object(m, "_UNCERTAIN_PATH", uncertain_path),
    ):
        r = client.post("/predict", json=_GOOD_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["low_confidence"] is True
    assert uncertain_path.exists()
    import json as _json

    with open(uncertain_path) as f:
        entry = _json.loads(f.readline())
    assert entry["predicted_fault"] == "Normal"
    assert entry["corrected_label"] is None


# ── Async task queue tests ────────────────────────────────────────────────────


def test_diagnose_async_returns_202_with_job_id(client):
    r = client.post("/diagnose/async", json=_GOOD_PAYLOAD)
    assert r.status_code == 202
    body = r.json()
    assert "job_id" in body
    assert body["status"] == "pending"


def test_diagnose_jobs_poll_returns_result(client):
    import src.api.main as m

    job_id = "test-job-123"
    m._job_store[job_id] = {
        "status": "done",
        "result": {**_MOCK_DIAGNOSE, "model_version": "test:abc", "low_confidence": False},
        "error": None,
    }
    r = client.get(f"/diagnose/jobs/{job_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done"
    assert body["result"]["fault_type"] == "Normal"


def test_diagnose_jobs_unknown_id_returns_404(client):
    r = client.get("/diagnose/jobs/no-such-job")
    assert r.status_code == 404


def test_diagnose_jobs_pending_returns_null_result(client):
    import src.api.main as m

    job_id = "pending-job-456"
    m._job_store[job_id] = {"status": "pending", "result": None, "error": None}
    r = client.get(f"/diagnose/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["status"] == "pending"
    assert r.json()["result"] is None


# ── Explain endpoint tests ────────────────────────────────────────────────────


def test_explain_returns_404_for_unknown_request_id(client):
    r = client.get("/predict/nonexistent-rid/explain")
    assert r.status_code == 404


def test_explain_returns_contributions_when_shap_available(client):
    import sys

    import numpy as np

    import src.api.main as m

    rid = "explain-test-rid"
    m._explain_cache[rid] = np.zeros(N_FEATURES, dtype=np.float32)

    mock_shap_values = [np.random.rand(1, 60) for _ in range(4)]
    mock_explainer = MagicMock()
    mock_explainer.shap_values.return_value = mock_shap_values
    mock_shap_mod = MagicMock()
    mock_shap_mod.TreeExplainer.return_value = mock_explainer

    with patch.dict(sys.modules, {"shap": mock_shap_mod}):
        r = client.get(f"/predict/{rid}/explain?top_k=5")

    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == rid
    assert len(body["contributions"]) == 5
    for c in body["contributions"]:
        assert "feature_name" in c
        assert "shap_value" in c
        assert c["direction"] in ("increases", "decreases")
