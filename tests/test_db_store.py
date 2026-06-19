"""
Tests for the shared SQLite-backed stores (async jobs + explain cache).

These stores exist so state survives across API worker processes. Every helper
opens its own short-lived connection, which is exactly how a second worker would
read the file — so a value written by one call being visible to the next proves
the cross-worker contract. All tests use a temp DB; no shared state.
"""

from pathlib import Path

import pytest

from src.api import db


@pytest.fixture()
def store(tmp_path) -> Path:
    path = tmp_path / "store.db"
    db.init_db(path)
    return path


# ── Async jobs ────────────────────────────────────────────────────────────────


def test_job_lifecycle_pending_to_done(store):
    db.create_job("job-1", db_path=store)
    assert db.get_job("job-1", db_path=store) == {"status": "pending", "result": None, "error": None}

    db.set_job_result("job-1", {"fault_type": "Fuel", "severity": 22.5}, db_path=store)
    done = db.get_job("job-1", db_path=store)
    assert done["status"] == "done"
    assert done["result"] == {"fault_type": "Fuel", "severity": 22.5}
    assert done["error"] is None


def test_job_error_path(store):
    db.create_job("job-err", db_path=store)
    db.set_job_error("job-err", "boom", db_path=store)
    job = db.get_job("job-err", db_path=store)
    assert job["status"] == "error"
    assert job["error"] == "boom"
    assert job["result"] is None


def test_get_unknown_job_returns_none(store):
    assert db.get_job("no-such-job", db_path=store) is None


def test_prune_jobs_keeps_newest(store):
    for i in range(5):
        db.create_job(f"job-{i}", db_path=store)
    removed = db.prune_jobs(2, db_path=store)
    assert removed == 3
    # The two most recently created jobs survive; the oldest are gone.
    assert db.get_job("job-4", db_path=store) is not None
    assert db.get_job("job-3", db_path=store) is not None
    assert db.get_job("job-0", db_path=store) is None


# ── Explain raw-row cache ─────────────────────────────────────────────────────


def test_explain_row_roundtrip(store):
    row = [0.1, 0.2, 0.3]
    db.cache_explain_row("rid-1", row, db_path=store)
    assert db.get_explain_row("rid-1", db_path=store) == row


def test_get_unknown_explain_row_returns_none(store):
    assert db.get_explain_row("missing", db_path=store) is None


def test_explain_row_overwrites_same_request_id(store):
    db.cache_explain_row("rid-2", [1.0], db_path=store)
    db.cache_explain_row("rid-2", [2.0], db_path=store)
    assert db.get_explain_row("rid-2", db_path=store) == [2.0]


def test_prune_explain_rows_keeps_newest(store):
    for i in range(4):
        db.cache_explain_row(f"rid-{i}", [float(i)], db_path=store)
    removed = db.prune_explain_rows(1, db_path=store)
    assert removed == 3
    assert db.get_explain_row("rid-3", db_path=store) == [3.0]
    assert db.get_explain_row("rid-0", db_path=store) is None
