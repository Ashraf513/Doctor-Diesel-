"""API endpoint tests — mock all ML and RAG layers."""

import json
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
def client(tmp_path):
    # Isolate the shared SQLite store (users / jobs / explain cache) to a temp file
    # so tests never touch the dev DB and start from a clean, empty store each run.
    import src.api.db as db_mod

    db_mod._DB_PATH = tmp_path / "api_test.db"
    db_mod.init_db(db_mod._DB_PATH)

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
            "src.api.main.predict_fault_batch",
            side_effect=lambda rows, *a, **k: [dict(_MOCK_PREDICT) for _ in rows],
        ),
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


def test_assistant_returns_routed_answer(client):
    """The /assistant endpoint returns whatever the router produced."""
    canned = {
        "path": "question",
        "answer": "Check the fuel supply.\n\n**Sources Used:**\n- Low Power",
        "sources": ["Low Power"],
        "fault_type": None,
        "severity": None,
        "severity_band": None,
        "used_web_search": False,
    }
    with patch("src.integration.router.run_assistant", return_value=canned):
        r = client.post("/assistant", json={"input": "why is the engine low on power?"})
    assert r.status_code == 200
    body = r.json()
    assert body["path"] == "question"
    assert "Sources Used:" in body["answer"]


def test_assistant_maps_parse_error_to_422(client):
    from src.integration.feature_parse import FeatureParseError

    with patch(
        "src.integration.router.run_assistant",
        side_effect=FeatureParseError("Expected 84 sensor values but got 3."),
    ):
        r = client.post("/assistant", json={"input": "1, 2, 3"})
    assert r.status_code == 422


def test_assistant_high_urgency_fires_alert(client):
    """A HIGH-urgency sensor result must schedule the same alert /diagnose does."""
    high = {
        "path": "sensor_data",
        "answer": "**Severity Status:** High ...\n\n**Sources Used:**\n- ...",
        "sources": ["Low Power"],
        "fault_type": "Fuel",
        "severity": 35.0,
        "severity_band": "high",
        "urgency": "HIGH",
        "confidence": 0.95,
        "raw_row": [0.0] * N_FEATURES,
        "repair_summary": "Fix it.",
        "used_web_search": False,
    }
    with (
        patch("src.integration.router.run_assistant", return_value=high),
        patch("src.api.main.send_high_urgency_alert") as alert,
    ):
        r = client.post("/assistant", json={"input": "...84 values..."})
    assert r.status_code == 200
    assert r.json()["urgency"] == "HIGH"
    alert.assert_called_once()  # background task ran after the response


def test_assistant_question_does_not_fire_alert(client):
    """The question path has no fault, so it must never page anyone."""
    q = {
        "path": "question",
        "answer": "Answer.\n\n**Sources Used:**\n- Low Power",
        "sources": ["Low Power"],
        "fault_type": None,
        "severity": None,
        "severity_band": None,
        "urgency": None,
        "used_web_search": False,
    }
    with (
        patch("src.integration.router.run_assistant", return_value=q),
        patch("src.api.main.send_high_urgency_alert") as alert,
    ):
        r = client.post("/assistant", json={"input": "how do I fix low power?"})
    assert r.status_code == 200
    alert.assert_not_called()


def test_predict_accepts_string_of_values(client):
    """Loose input: a comma-separated string is normalized into the feature array."""
    r = client.post("/predict", json={"features": ", ".join(["0"] * N_FEATURES)})
    assert r.status_code == 200
    assert r.json()["fault_type"] == "Normal"


def test_diagnose_accepts_string_of_values(client):
    r = client.post("/diagnose", json={"features": " ".join(["0"] * N_FEATURES)})
    assert r.status_code == 200


def test_predict_rejects_unparseable_string(client):
    """Non-numeric input that the LLM fallback can't help with → 422 (fallback off)."""
    with patch.dict("os.environ", {"FEATURE_PARSE_LLM_ENABLED": "false"}):
        r = client.post("/predict", json={"features": "not numbers at all"})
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
    m.create_job(job_id)
    m.set_job_result(
        job_id, {**_MOCK_DIAGNOSE, "model_version": "test:abc", "low_confidence": False}
    )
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
    m.create_job(job_id)
    r = client.get(f"/diagnose/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["status"] == "pending"
    assert r.json()["result"] is None


# ── Explain endpoint tests ────────────────────────────────────────────────────


def test_explain_returns_404_for_unknown_request_id(client):
    r = client.get("/predict/nonexistent-rid/explain")
    assert r.status_code == 404


# ── Streaming diagnose: guardrail verdict in the final event ──────────────────


class _FakeStream:
    """Minimal stand-in for anthropic's streaming context manager."""

    def __init__(self, chunks):
        self._chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        return iter(self._chunks)


def _parse_sse(text):
    """Parse 'data: {json}' SSE lines into a list of dicts."""
    return [json.loads(line[len("data: ") :]) for line in text.splitlines() if line.startswith("data: ")]


def test_diagnose_stream_surfaces_failed_guardrail_in_final_event(client, monkeypatch):
    """The streamed summary is validated against the same guardrails as /diagnose,
    and a failed verdict is reported in the terminal event (it is not a blind spot)."""
    import src.api.main as m
    import src.rag.retrieve as retrieve_mod

    chunks = [{"section_title": "Low Power", "text": "Check the fuel filter.", "score": 0.9}]
    m._artifacts["store"] = MagicMock()
    m._artifacts["fault_map"] = {"Fuel": ["Low Power"]}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    # A fabricated, manual-attributed spec — must fail grounded-specs.
    bad_summary_chunks = ["Torque the pump to 999 Nm ", "[Low Power]."]

    fake_client = MagicMock()
    fake_client.messages.stream.return_value = _FakeStream(bad_summary_chunks)

    with (
        patch.object(m, "predict_fault", return_value={"fault_type": "Fuel", "confidence": 0.9, "severity": 40.0}),
        patch.object(retrieve_mod, "retrieve_for_fault", return_value=chunks),
        patch("anthropic.Anthropic", return_value=fake_client),
    ):
        r = client.post("/diagnose/stream", json=_GOOD_PAYLOAD)

    assert r.status_code == 200
    events = _parse_sse(r.text)
    final = events[-1]
    assert final["done"] is True
    assert "guardrail" in final
    assert final["guardrail"]["passed"] is False
    assert any("999" in issue for issue in final["guardrail"]["issues"])


def test_explain_returns_contributions_when_shap_available(client):
    import sys

    import numpy as np

    import src.api.main as m

    rid = "explain-test-rid"
    m.cache_explain_row(rid, [0.0] * N_FEATURES)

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

    # The feature names must come from the 60-name REDUCED set (the transformed
    # space SHAP runs on), not the raw 84-name list. This guards against the
    # FEATURE_NAMES[:60] mislabeling bug, which would surface dropped F_k names.
    from src.data.constants import FEATURE_NAMES_REDUCED

    assert len(FEATURE_NAMES_REDUCED) == 60
    for c in body["contributions"]:
        assert "feature_name" in c
        assert c["feature_name"] in FEATURE_NAMES_REDUCED
        assert not c["feature_name"].startswith("F_k")  # constant block is dropped
        assert "shap_value" in c
        assert c["direction"] in ("increases", "decreases")


# ── SHAP shape handling (regression for the multi-class IndexError) ───────────


def test_winning_class_shap_modern_3d_layout():
    """Modern SHAP multiclass: (n_samples, n_features, n_classes) — the layout that
    previously raised IndexError because the class index hit the size-1 sample axis."""
    import numpy as np

    from src.api.main import _winning_class_shap

    arr = np.arange(1 * 3 * 4).reshape(1, 3, 4)  # 1 sample, 3 features, 4 classes
    out = _winning_class_shap(arr, pred_class=2, n_features=3)
    assert list(out) == [2, 6, 10]  # arr[0, :, 2]


def test_winning_class_shap_list_layout():
    import numpy as np

    from src.api.main import _winning_class_shap

    sv = [np.array([[1.0, 2.0, 3.0]]) for _ in range(4)]  # per-class arrays
    assert list(_winning_class_shap(sv, pred_class=1, n_features=3)) == [1.0, 2.0, 3.0]


def test_winning_class_shap_2d_binary_layout():
    import numpy as np

    from src.api.main import _winning_class_shap

    arr = np.array([[0.5, -0.5, 0.1]])  # (n_samples, n_features)
    assert list(_winning_class_shap(arr, pred_class=0, n_features=3)) == [0.5, -0.5, 0.1]
