"""Tests for admin endpoints: trends, feedback, uncertain queue, model versioning."""

import json
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import src.api.admin as admin_module
import src.api.main as api_main
from src.api.auth import get_current_user

# Yesterday (UTC): the admin endpoints only count recent entries.
_DAY = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

_MOCK_MANAGER = {"user_id": 1, "username": "manager", "role": "manager"}
_MOCK_ENGINEER = {"user_id": 2, "username": "eng1", "role": "engineer"}

_AUDIT_ENTRIES = [
    {
        "timestamp": f"{_DAY}T10:00:00Z",
        "endpoint": "/predict",
        "user_id": 1,
        "username": "eng1",
        "role": "engineer",
        "fault_type": "Compression",
        "confidence": 0.95,
        "severity": 12.5,
        "latency_ms": 45.0,
    },
    {
        "timestamp": f"{_DAY}T11:00:00Z",
        "endpoint": "/predict",
        "user_id": 1,
        "username": "eng1",
        "role": "engineer",
        "fault_type": "Compression",
        "confidence": 0.88,
        "severity": 22.0,
        "latency_ms": 50.0,
    },
    {
        "timestamp": f"{_DAY}T12:00:00Z",
        "endpoint": "/diagnose",
        "user_id": 1,
        "username": "eng1",
        "role": "engineer",
        "fault_type": "Fuel",
        "confidence": 0.92,
        "severity": 8.0,
        "latency_ms": 310.0,
    },
]


@pytest.fixture()
def client_manager(tmp_path):
    mock_artifacts = (
        None,
        None,
        None,
        None,
        {"model_name": "test", "clf_hash": "aabbccdd", "reg_hash": "eeff0011"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_MANAGER
    with patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts):
        with TestClient(api_main.app) as c:
            yield c
    api_main.app.dependency_overrides.clear()


@pytest.fixture()
def audit_file(tmp_path):
    p = tmp_path / "audit.jsonl"
    with open(p, "w") as f:
        for entry in _AUDIT_ENTRIES:
            f.write(json.dumps(entry) + "\n")
    return p


# ── Trend endpoint ────────────────────────────────────────────────────────────


def test_trends_returns_data_points(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/trends?fault_type=Compression&window=30")
    assert r.status_code == 200
    body = r.json()
    assert body["fault_type"] == "Compression"
    assert len(body["data_points"]) == 2
    # Must be time-sorted ascending
    timestamps = [dp["timestamp"] for dp in body["data_points"]]
    assert timestamps == sorted(timestamps)


def test_trends_filters_by_fault_type(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/trends?fault_type=Fuel&window=30")
    assert r.status_code == 200
    body = r.json()
    assert len(body["data_points"]) == 1
    assert body["data_points"][0]["severity"] == 8.0


def test_trends_unknown_fault_type_returns_empty(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/trends?fault_type=Unknown&window=30")
    assert r.status_code == 200
    assert r.json()["data_points"] == []


def test_trends_missing_audit_returns_empty(client_manager, tmp_path):
    missing = tmp_path / "missing.jsonl"
    with patch.object(admin_module, "_AUDIT_PATH", missing):
        r = client_manager.get("/admin/trends?fault_type=Compression")
    assert r.status_code == 200
    assert r.json()["data_points"] == []


def test_trends_requires_manager_role():
    mock_artifacts = (
        None,
        None,
        None,
        None,
        {"model_name": "test", "clf_hash": "aa", "reg_hash": "bb"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_ENGINEER
    with patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts):
        with TestClient(api_main.app) as c:
            r = c.get("/admin/trends?fault_type=Compression")
    api_main.app.dependency_overrides.clear()
    assert r.status_code == 403


# ── Feedback endpoint ─────────────────────────────────────────────────────────

_FEEDBACK_ENTRIES = [
    {
        "request_id": "req-1",
        "user_id": 1,
        "username": "eng1",
        "rating": 1,
        "comment": "great",
        "timestamp": f"{_DAY}T10:00:00Z",
    },
    {
        "request_id": "req-2",
        "user_id": 1,
        "username": "eng1",
        "rating": -1,
        "comment": "wrong",
        "timestamp": f"{_DAY}T11:00:00Z",
    },
    {
        "request_id": "req-3",
        "user_id": 1,
        "username": "eng1",
        "rating": 1,
        "comment": "",
        "timestamp": f"{_DAY}T12:00:00Z",
    },
]


@pytest.fixture()
def feedback_file(tmp_path):
    p = tmp_path / "feedback.jsonl"
    with open(p, "w") as f:
        for entry in _FEEDBACK_ENTRIES:
            f.write(json.dumps(entry) + "\n")
    return p


def test_feedback_returns_nps(client_manager, feedback_file):
    with patch.object(admin_module, "_FEEDBACK_PATH", feedback_file):
        r = client_manager.get("/admin/feedback")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert body["promoters"] == 2
    assert body["detractors"] == 1
    # NPS = (2-1)/3 * 100 = 33.3
    assert body["nps"] == pytest.approx(33.3, abs=0.1)


def test_feedback_empty_file_returns_null_nps(client_manager, tmp_path):
    missing = tmp_path / "feedback.jsonl"
    with patch.object(admin_module, "_FEEDBACK_PATH", missing):
        r = client_manager.get("/admin/feedback")
    assert r.status_code == 200
    assert r.json()["nps"] is None


# ── Uncertain queue endpoint ──────────────────────────────────────────────────

_UNCERTAIN_ENTRIES = [
    {
        "id": "unc-1",
        "timestamp": f"{_DAY}T10:00:00Z",
        "request_id": "req-1",
        "predicted_fault": "Fuel",
        "confidence": 0.55,
        "severity": 5.0,
        "corrected_label": None,
    },
    {
        "id": "unc-2",
        "timestamp": f"{_DAY}T11:00:00Z",
        "request_id": "req-2",
        "predicted_fault": "Intake",
        "confidence": 0.60,
        "severity": 3.0,
        "corrected_label": "Compression",
    },
]


@pytest.fixture()
def uncertain_file(tmp_path):
    p = tmp_path / "uncertain_queue.jsonl"
    with open(p, "w") as f:
        for entry in _UNCERTAIN_ENTRIES:
            f.write(json.dumps(entry) + "\n")
    return p


def test_uncertain_returns_unlabelled_only(client_manager, uncertain_file):
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        r = client_manager.get("/admin/uncertain?unlabelled_only=true")
    assert r.status_code == 200
    items = r.json()
    assert len(items) == 1
    assert items[0]["id"] == "unc-1"


def test_uncertain_returns_all_when_flag_false(client_manager, uncertain_file):
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        r = client_manager.get("/admin/uncertain?unlabelled_only=false")
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_label_uncertain_updates_record(client_manager, uncertain_file):
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        r = client_manager.post("/admin/uncertain/unc-1/label", json={"corrected_label": "Normal"})
    assert r.status_code == 200
    assert r.json()["corrected_label"] == "Normal"


def test_label_uncertain_preserves_other_records_and_file_integrity(client_manager, uncertain_file):
    """The atomic rewrite must update only the target row and keep every other row
    intact, leaving the file as valid one-object-per-line JSONL (no truncation)."""
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        client_manager.post("/admin/uncertain/unc-1/label", json={"corrected_label": "Normal"})

    with open(uncertain_file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == 2  # nothing dropped
    assert by_id["unc-1"]["corrected_label"] == "Normal"  # target updated
    assert by_id["unc-2"]["corrected_label"] == "Compression"  # other row untouched
    # No leftover temp files from the atomic write.
    assert not list(uncertain_file.parent.glob("*.tmp"))


def test_label_uncertain_invalid_label(client_manager, uncertain_file):
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        r = client_manager.post(
            "/admin/uncertain/unc-1/label", json={"corrected_label": "GarbledFault"}
        )
    assert r.status_code == 422


def test_label_uncertain_not_found(client_manager, uncertain_file):
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        r = client_manager.post(
            "/admin/uncertain/no-such-id/label", json={"corrected_label": "Normal"}
        )
    assert r.status_code == 404


# ── Model versioning endpoints ────────────────────────────────────────────────

_MANIFEST = {
    "active": "v1",
    "candidate": None,
    "versions": {
        "v1": {
            "clf": "xgb_classifier.pkl",
            "reg": "xgb_regressor.pkl",
            "trained_at": "2026-06-01",
            "macro_f1": 1.0,
            "rmse": 0.256,
        },
    },
}


@pytest.fixture()
def manifest_file(tmp_path):
    p = tmp_path / "manifest.json"
    with open(p, "w") as f:
        json.dump(_MANIFEST, f)
    return p


def test_get_model_versions(client_manager, manifest_file):
    with patch.object(admin_module, "_MANIFEST_PATH", manifest_file):
        r = client_manager.get("/admin/model/versions")
    assert r.status_code == 200
    assert r.json()["active"] == "v1"
    assert "v1" in r.json()["versions"]


def test_activate_model_version_not_found(client_manager, manifest_file):
    with patch.object(admin_module, "_MANIFEST_PATH", manifest_file):
        r = client_manager.post("/admin/model/activate", json={"version": "v99"})
    assert r.status_code == 404


def test_activate_model_version_success(client_manager, tmp_path):
    manifest = {**_MANIFEST, "versions": {"v1": {}, "v2": {}}}
    p = tmp_path / "manifest.json"
    with open(p, "w") as f:
        json.dump(manifest, f)
    with patch.object(admin_module, "_MANIFEST_PATH", p):
        r = client_manager.post("/admin/model/activate", json={"version": "v2"})
    assert r.status_code == 200
    assert r.json()["active"] == "v2"
    # Confirm manifest was persisted
    with open(p) as f:
        saved = json.load(f)
    assert saved["active"] == "v2"


def test_compare_model_versions(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/model/compare?days=30")
    assert r.status_code == 200
    body = r.json()
    assert "versions" in body
    assert "window_days" in body


# ── Pagination ────────────────────────────────────────────────────────────────


def test_audit_pagination_first_page(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/audit?limit=2&offset=0")
    assert r.status_code == 200
    assert r.headers["X-Total-Count"] == "3"
    body = r.json()
    assert len(body) == 2
    assert body[0]["timestamp"] == f"{_DAY}T12:00:00Z"  # newest first


def test_audit_pagination_second_page(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/audit?limit=2&offset=2")
    assert r.status_code == 200
    assert r.headers["X-Total-Count"] == "3"
    body = r.json()
    assert len(body) == 1
    assert body[0]["timestamp"] == f"{_DAY}T10:00:00Z"  # oldest, last page


def test_audit_pagination_rejects_negative_offset(client_manager, audit_file):
    with patch.object(admin_module, "_AUDIT_PATH", audit_file):
        r = client_manager.get("/admin/audit?offset=-1")
    assert r.status_code == 422


def test_feedback_pagination_pages_records_but_totals_all(client_manager, feedback_file):
    with patch.object(admin_module, "_FEEDBACK_PATH", feedback_file):
        r = client_manager.get("/admin/feedback?limit=1&offset=0")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3  # NPS computed over all records
    assert r.headers["X-Total-Count"] == "3"
    assert len(body["records"]) == 1  # but only one returned
    assert body["records"][0]["request_id"] == "req-3"  # newest first


def test_uncertain_pagination_fifo(client_manager, uncertain_file):
    with patch.object(admin_module, "_UNCERTAIN_PATH", uncertain_file):
        r = client_manager.get("/admin/uncertain?unlabelled_only=false&limit=1&offset=1")
    assert r.status_code == 200
    assert r.headers["X-Total-Count"] == "2"
    items = r.json()
    assert len(items) == 1
    assert items[0]["id"] == "unc-2"  # FIFO order: offset 1 → second item


# ── RAG store clear endpoint ──────────────────────────────────────────────────


def test_clear_rag_requires_manager_role():
    mock_artifacts = (
        None,
        None,
        None,
        None,
        {"model_name": "test", "clf_hash": "aa", "reg_hash": "bb"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_ENGINEER
    with patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts):
        with TestClient(api_main.app) as c:
            r = c.post("/admin/rag/clear")
    api_main.app.dependency_overrides.clear()
    assert r.status_code == 403


def test_clear_rag_missing_store_returns_404(client_manager, tmp_path):
    missing = tmp_path / "no_store"
    with patch.dict(os.environ, {"RAG_STORE_DIR": str(missing)}):
        r = client_manager.post("/admin/rag/clear")
    assert r.status_code == 404


def test_clear_rag_success_wipes_store_and_cache(client_manager, tmp_path):
    store_dir = tmp_path / "rag_store"
    store_dir.mkdir()
    audit = tmp_path / "audit.jsonl"
    # Seed in-memory handles to prove the endpoint drops them.
    api_main._artifacts["store"] = object()
    api_main._artifacts["fault_map"] = {"Fuel": ["x"]}
    with (
        patch.dict(os.environ, {"RAG_STORE_DIR": str(store_dir)}),
        patch("src.rag.ingest.clear_chroma_store", return_value=42) as mock_clear,
        patch("src.integration.supervisor.reset_rag_cache") as mock_reset,
        patch.object(api_main, "_AUDIT_PATH", audit),
    ):
        r = client_manager.post("/admin/rag/clear")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "cleared"
    assert body["chunks_removed"] == 42
    mock_clear.assert_called_once()
    mock_reset.assert_called_once()
    assert "store" not in api_main._artifacts
    assert "fault_map" not in api_main._artifacts
