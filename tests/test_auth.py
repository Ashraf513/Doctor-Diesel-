"""
Tests for auth flow, role filtering, and audit log append.
All tests use a temp SQLite DB and temp audit file — no shared state.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Set env vars before importing app modules so auth.py reads the right secret.
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-1234567890abcdef")

_tmp_db = Path(tempfile.gettempdir()) / "diesel_auth_test.db"
_tmp_audit = Path(tempfile.gettempdir()) / "diesel_auth_test_audit.jsonl"
os.environ["USERS_DB_PATH"] = str(_tmp_db)
os.environ["AUDIT_LOG_PATH"] = str(_tmp_audit)

from datetime import datetime, timedelta, timezone

from src.api.auth import create_access_token, hash_password, verify_password
from src.api.db import create_user, get_user_by_username, init_db
from src.api.main import app

# Yesterday (UTC): the admin endpoints only count recent entries.
_DAY = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def fresh_db(tmp_path):
    """Reset the DB and audit log before each test."""
    db = tmp_path / "users.db"
    audit = tmp_path / "audit.jsonl"
    os.environ["USERS_DB_PATH"] = str(db)
    os.environ["AUDIT_LOG_PATH"] = str(audit)

    import src.api.admin as admin_mod
    import src.api.db as db_mod
    import src.api.main as main_mod

    db_mod._DB_PATH = db
    admin_mod._AUDIT_PATH = audit
    main_mod._AUDIT_PATH = audit

    init_db(db)
    create_user("mgr", hash_password("mgrpass"), "manager", db)
    create_user("eng", hash_password("engpass"), "engineer", db)
    create_user("op", hash_password("oppass"), "operator", db)
    yield


@pytest.fixture
def client():
    # Auth tests never run the model, so stub the trained artifacts (gitignored,
    # absent in CI) the same way the other API test modules do.
    mock_artifacts = (
        None,
        None,
        None,
        None,
        {"model_name": "test", "clf_hash": "aabbccdd", "reg_hash": "eeff0011"},
    )
    with patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts):
        with TestClient(app) as c:
            yield c


def _token(client, username: str, password: str) -> str:
    r = client.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ── Password hashing ──────────────────────────────────────────────────────────


def test_hash_and_verify_password():
    h = hash_password("secret")
    assert verify_password("secret", h)
    assert not verify_password("wrong", h)


def test_different_passwords_have_different_hashes():
    assert hash_password("a") != hash_password("a")  # bcrypt salts differ


# ── JWT ───────────────────────────────────────────────────────────────────────


def test_create_and_decode_token():
    from src.api.auth import decode_token

    token = create_access_token(1, "alice", "engineer")
    claims = decode_token(token)
    assert claims["user_id"] == 1
    assert claims["username"] == "alice"
    assert claims["role"] == "engineer"


def test_tampered_token_raises_401():
    from fastapi import HTTPException

    from src.api.auth import decode_token

    token = create_access_token(1, "alice", "engineer") + "x"
    with pytest.raises(HTTPException) as exc_info:
        decode_token(token)
    assert exc_info.value.status_code == 401


# ── Login endpoint ────────────────────────────────────────────────────────────


def test_login_returns_token_and_role(client):
    r = client.post("/auth/login", json={"username": "eng", "password": "engpass"})
    assert r.status_code == 200
    data = r.json()
    assert "access_token" in data
    assert data["role"] == "engineer"
    assert data["token_type"] == "bearer"


def test_login_wrong_password_returns_401(client):
    r = client.post("/auth/login", json={"username": "eng", "password": "wrongpass"})
    assert r.status_code == 401


def test_login_unknown_user_returns_401(client):
    r = client.post("/auth/login", json={"username": "ghost", "password": "x"})
    assert r.status_code == 401


# ── Self-registration (privilege-escalation guard, finding C-1) ────────────────


def test_register_creates_operator(client):
    r = client.post(
        "/auth/register",
        json={"username": "selfsignup", "password": "longenoughpw"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["role"] == "operator"


def test_register_allows_self_assigned_engineer(client):
    """A client may self-assign the non-privileged `engineer` role at signup."""
    r = client.post(
        "/auth/register",
        json={"username": "selfeng", "password": "longenoughpw", "role": "engineer"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["role"] == "engineer"


def test_register_rejects_self_assigned_manager(client):
    """A client must never be able to self-assign `manager` (finding C-1): the
    admin-only role is rejected at the schema (422), no account is created, and
    no token is issued."""
    r = client.post(
        "/auth/register",
        json={"username": "wannabeadmin", "password": "longenoughpw", "role": "manager"},
    )
    assert r.status_code == 422, r.text
    # The rejected username must not have been persisted.
    assert get_user_by_username("wannabeadmin") is None


def test_register_rejects_short_password(client):
    r = client.post(
        "/auth/register",
        json={"username": "shortpw", "password": "short"},
    )
    assert r.status_code == 422


def test_register_enforces_12_char_minimum(client):
    """Backend matches the UI's 12-char policy (audit M-1): 8/11 chars are
    rejected, exactly 12 is accepted."""
    for pw in ("12345678", "12345678901"):  # 8 and 11 chars → rejected
        r = client.post("/auth/register", json={"username": "twelvep", "password": pw})
        assert r.status_code == 422, f"{pw!r} ({len(pw)} chars) should be rejected"
    r = client.post("/auth/register", json={"username": "twelvep", "password": "123456789012"})
    assert r.status_code == 200, r.text  # exactly 12 chars → accepted


# ── /auth/me ──────────────────────────────────────────────────────────────────


def test_me_returns_current_user(client):
    token = _token(client, "eng", "engpass")
    r = client.get("/auth/me", headers=_auth(token))
    assert r.status_code == 200
    assert r.json()["username"] == "eng"
    assert r.json()["role"] == "engineer"


def test_me_without_token_returns_401(client):
    r = client.get("/auth/me")
    assert r.status_code == 401


# ── Health probes (no auth) ───────────────────────────────────────────────────


def test_health_requires_no_token(client):
    assert client.get("/health").status_code == 200


def test_health_ready_requires_no_token(client):
    r = client.get("/health/ready")
    assert r.status_code in (200, 503)  # 503 if ML artifacts not loaded in test


# ── /predict auth guard ───────────────────────────────────────────────────────


def test_predict_without_token_returns_401(client):
    r = client.post("/predict", json={"features": [0.0] * 84})
    assert r.status_code == 401


def test_diagnose_without_token_returns_401(client):
    r = client.post("/diagnose", json={"features": [0.0] * 84})
    assert r.status_code == 401


# ── Admin — role enforcement ──────────────────────────────────────────────────


def test_admin_users_requires_manager(client):
    eng_token = _token(client, "eng", "engpass")
    r = client.get("/admin/users", headers=_auth(eng_token))
    assert r.status_code == 403


def test_admin_users_accessible_by_manager(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/users", headers=_auth(mgr_token))
    assert r.status_code == 200
    usernames = [u["username"] for u in r.json()]
    assert "eng" in usernames and "op" in usernames


def test_admin_create_user(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.post(
        "/admin/users",
        json={"username": "newop", "password": "newoppassword", "role": "operator"},
        headers=_auth(mgr_token),
    )
    assert r.status_code == 201
    assert r.json()["username"] == "newop"
    assert r.json()["role"] == "operator"


def test_admin_create_user_invalid_role(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.post(
        "/admin/users",
        json={"username": "x", "password": "x", "role": "superuser"},
        headers=_auth(mgr_token),
    )
    assert r.status_code == 422


def test_admin_deactivate_user(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    users = client.get("/admin/users", headers=_auth(mgr_token)).json()
    op_id = next(u["id"] for u in users if u["username"] == "op")
    r = client.delete(f"/admin/users/{op_id}", headers=_auth(mgr_token))
    assert r.status_code == 204
    # Deactivated user can no longer login
    r = client.post("/auth/login", json={"username": "op", "password": "oppass"})
    assert r.status_code == 401


def test_admin_deactivate_nonexistent_user(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.delete("/admin/users/99999", headers=_auth(mgr_token))
    assert r.status_code == 404


# ── Audit log ─────────────────────────────────────────────────────────────────


def test_audit_returns_empty_when_no_log(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/audit", headers=_auth(mgr_token))
    assert r.status_code == 200
    assert r.json() == []


def test_audit_returns_written_entries(client, tmp_path):
    audit_path = Path(os.environ["AUDIT_LOG_PATH"])
    entries = [
        {
            "timestamp": "2026-06-13T10:00:00Z",
            "endpoint": "/diagnose",
            "username": "eng",
            "role": "engineer",
            "fault_type": "Compression",
            "severity": 22.5,
            "urgency": "HIGH",
            "latency_ms": 120.0,
        },
        {
            "timestamp": "2026-06-13T10:01:00Z",
            "endpoint": "/predict",
            "username": "op",
            "role": "operator",
            "fault_type": "Normal",
            "severity": 0.0,
            "urgency": None,
            "latency_ms": 45.0,
        },
    ]
    with open(audit_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/audit", headers=_auth(mgr_token))
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_audit_filter_by_role(client):
    audit_path = Path(os.environ["AUDIT_LOG_PATH"])
    with open(audit_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "endpoint": "/diagnose",
                    "role": "engineer",
                    "fault_type": "Fuel",
                    "username": "eng",
                    "severity": 10.0,
                    "urgency": "HIGH",
                    "latency_ms": 80.0,
                    "timestamp": "t",
                }
            )
            + "\n"
        )
        f.write(
            json.dumps(
                {
                    "endpoint": "/predict",
                    "role": "operator",
                    "fault_type": "Normal",
                    "username": "op",
                    "severity": 0.0,
                    "urgency": None,
                    "latency_ms": 30.0,
                    "timestamp": "t",
                }
            )
            + "\n"
        )

    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/audit?role=engineer", headers=_auth(mgr_token))
    result = r.json()
    assert len(result) == 1
    assert result[0]["fault_type"] == "Fuel"


def test_audit_requires_manager(client):
    eng_token = _token(client, "eng", "engpass")
    r = client.get("/admin/audit", headers=_auth(eng_token))
    assert r.status_code == 403


# ── Refresh-token pattern (access + refresh, with rotation) ───────────────────


def _refresh_token(client, username: str, password: str) -> str:
    r = client.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["refresh_token"]


def test_login_returns_refresh_token(client):
    r = client.post("/auth/login", json={"username": "eng", "password": "engpass"})
    assert r.status_code == 200
    assert r.json()["refresh_token"]  # non-empty


def test_refresh_returns_new_token_pair(client):
    rt = _refresh_token(client, "eng", "engpass")
    r = client.post("/auth/refresh", json={"refresh_token": rt})
    assert r.status_code == 200
    data = r.json()
    assert data["access_token"]
    assert data["refresh_token"] and data["refresh_token"] != rt  # rotated
    assert data["role"] == "engineer"


def test_refresh_missing_body_returns_422(client):
    r = client.post("/auth/refresh")
    assert r.status_code == 422


def test_refresh_with_access_token_rejected(client):
    access = _token(client, "eng", "engpass")
    r = client.post("/auth/refresh", json={"refresh_token": access})
    assert r.status_code == 401  # access token is not a refresh token


def test_refresh_rotation_revokes_old_token(client):
    rt = _refresh_token(client, "eng", "engpass")
    assert client.post("/auth/refresh", json={"refresh_token": rt}).status_code == 200
    # Replaying the consumed refresh token must fail (rotation + blacklist).
    assert client.post("/auth/refresh", json={"refresh_token": rt}).status_code == 401


def test_refreshed_access_token_works(client):
    rt = _refresh_token(client, "eng", "engpass")
    new_access = client.post("/auth/refresh", json={"refresh_token": rt}).json()["access_token"]
    r = client.get("/auth/me", headers=_auth(new_access))
    assert r.status_code == 200
    assert r.json()["username"] == "eng"


def test_refresh_token_rejected_on_access_endpoint(client):
    rt = _refresh_token(client, "eng", "engpass")
    r = client.get("/auth/me", headers=_auth(rt))
    assert r.status_code == 401


def test_refresh_preserves_role(client):
    rt = _refresh_token(client, "mgr", "mgrpass")
    r = client.post("/auth/refresh", json={"refresh_token": rt})
    assert r.status_code == 200
    assert r.json()["role"] == "manager"


# ── JWT invalidation / blacklist ──────────────────────────────────────────────


def test_revoke_jti_roundtrip():
    """is_jti_revoked reflects a prior revoke_jti for the same jti."""
    from src.api.db import is_jti_revoked, revoke_jti

    db = Path(os.environ["USERS_DB_PATH"])
    assert is_jti_revoked("jti-abc", db) is False
    revoke_jti("jti-abc", expires_at=None, db_path=db)
    assert is_jti_revoked("jti-abc", db) is True


def test_purge_expired_revocations_removes_only_expired():
    from src.api.db import is_jti_revoked, purge_expired_revocations, revoke_jti

    db = Path(os.environ["USERS_DB_PATH"])
    revoke_jti("expired-jti", expires_at=1, db_path=db)  # 1970 → expired
    revoke_jti("future-jti", expires_at=4_102_444_800, db_path=db)  # year 2100
    removed = purge_expired_revocations(db)
    assert removed == 1
    assert is_jti_revoked("expired-jti", db) is False
    assert is_jti_revoked("future-jti", db) is True


def test_logout_revokes_token(client):
    token = _token(client, "eng", "engpass")
    # Token works before logout
    assert client.get("/auth/me", headers=_auth(token)).status_code == 200
    # Logout
    r = client.post("/auth/logout", headers=_auth(token))
    assert r.status_code == 200
    assert r.json()["status"] == "logged out"
    # Same token now rejected
    r = client.get("/auth/me", headers=_auth(token))
    assert r.status_code == 401
    assert "revoked" in r.json()["detail"].lower()


def test_logout_without_token_returns_401(client):
    r = client.post("/auth/logout")
    assert r.status_code == 401


def test_logout_revokes_paired_refresh_token(client):
    """Passing the refresh token to /auth/logout must revoke it too, so it can no
    longer be exchanged for new access tokens (full session termination)."""
    login = client.post("/auth/login", json={"username": "eng", "password": "engpass"}).json()
    access, refresh = login["access_token"], login["refresh_token"]

    r = client.post("/auth/logout", headers=_auth(access), json={"refresh_token": refresh})
    assert r.status_code == 200
    assert r.json()["refresh_revoked"] is True

    # The revoked refresh token can no longer mint a new access token.
    r2 = client.post("/auth/refresh", json={"refresh_token": refresh})
    assert r2.status_code == 401


def test_logout_tolerates_invalid_refresh_token(client):
    """A malformed/invalid refresh token in the logout body is ignored, not fatal —
    the access token is still revoked and logout succeeds."""
    access = _token(client, "eng", "engpass")
    r = client.post("/auth/logout", headers=_auth(access), json={"refresh_token": "not-a-jwt"})
    assert r.status_code == 200
    assert r.json()["refresh_revoked"] is False
    assert client.get("/auth/me", headers=_auth(access)).status_code == 401


def test_logout_does_not_affect_other_tokens(client):
    t1 = _token(client, "eng", "engpass")
    t2 = _token(client, "eng", "engpass")  # second login → different jti
    client.post("/auth/logout", headers=_auth(t1))
    assert client.get("/auth/me", headers=_auth(t1)).status_code == 401
    assert client.get("/auth/me", headers=_auth(t2)).status_code == 200


# ── Admin stats ───────────────────────────────────────────────────────────────


def test_admin_stats_returns_empty_when_no_log(client):
    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/stats", headers=_auth(mgr_token))
    assert r.status_code == 200
    body = r.json()
    assert body["total_requests"] == 0
    assert body["daily_counts"] == {}
    assert body["fault_distribution"] == {}


def test_admin_stats_aggregates_correctly(client):
    audit_path = Path(os.environ["AUDIT_LOG_PATH"])
    entries = [
        {
            "timestamp": f"{_DAY}T10:00:00Z",
            "endpoint": "/predict",
            "fault_type": "Normal",
            "latency_ms": 50.0,
            "role": "operator",
        },
        {
            "timestamp": f"{_DAY}T11:00:00Z",
            "endpoint": "/diagnose",
            "fault_type": "Fuel",
            "latency_ms": 120.0,
            "role": "engineer",
        },
    ]
    with open(audit_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/stats?days=30", headers=_auth(mgr_token))
    body = r.json()
    assert body["total_requests"] == 2
    assert body["fault_distribution"]["Fuel"] == 1
    assert body["fault_distribution"]["Normal"] == 1
    assert body["avg_latency_ms"] == 85.0
    assert body["daily_counts"][_DAY] == 2


def test_admin_stats_requires_manager_role(client):
    eng_token = _token(client, "eng", "engpass")
    r = client.get("/admin/stats", headers=_auth(eng_token))
    assert r.status_code == 403


def test_admin_stats_days_parameter(client):
    audit_path = Path(os.environ["AUDIT_LOG_PATH"])
    # One old entry (60 days ago), one recent
    from datetime import timedelta

    old_ts = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    new_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = [
        {"timestamp": old_ts, "fault_type": "Intake", "latency_ms": 80.0, "role": "operator"},
        {"timestamp": new_ts, "fault_type": "Fuel", "latency_ms": 100.0, "role": "engineer"},
    ]
    with open(audit_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    mgr_token = _token(client, "mgr", "mgrpass")
    r = client.get("/admin/stats?days=7", headers=_auth(mgr_token))
    assert r.json()["total_requests"] == 1  # only the recent one
