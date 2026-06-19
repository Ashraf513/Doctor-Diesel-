"""
User store — SQLite via stdlib sqlite3.
Schema:
    users(id, username, hashed_password, role, is_active, created_at)
    revoked_tokens(jti, expires_at, revoked_at)   ← JWT blacklist
    async_jobs(job_id, status, result, error, created_at)  ← cross-worker job queue
    explain_rows(request_id, raw_row, created_at)          ← SHAP raw-row cache

Roles: operator | engineer | manager

This module is the single shared-state store. It is backed by an on-disk SQLite
file, so every state that must survive across (and be visible to) multiple API
worker processes lives here — not in per-process memory. That is why the async
job queue and the explain raw-row cache are persisted here rather than in an
in-process dict: under `uvicorn --workers N` an in-memory store on worker A is
invisible to worker B, so a job submitted on one worker would 404 when polled on
another. SQLite gives all workers one consistent view.
"""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from src.data.constants import REPO_ROOT

_DB_PATH = Path(__import__("os").environ.get("USERS_DB_PATH", str(REPO_ROOT / "data" / "users.db")))

VALID_ROLES = {"operator", "engineer", "manager"}

_DDL = """
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT    NOT NULL UNIQUE,
    hashed_password TEXT    NOT NULL,
    role            TEXT    NOT NULL CHECK(role IN ('operator','engineer','manager')),
    is_active       INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

# JWT revocation list. A token is identified by its `jti` claim. We store the
# token's `exp` (unix seconds) so expired entries can be purged — a revoked
# token that has already expired is rejected by signature/expiry checks anyway.
_DDL_REVOKED = """
CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti        TEXT PRIMARY KEY,
    expires_at INTEGER,
    revoked_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# Cross-worker async diagnosis queue. `result` holds the JSON-encoded diagnosis
# (NULL until done); `created_at` (unix seconds) orders entries for capacity pruning.
_DDL_JOBS = """
CREATE TABLE IF NOT EXISTS async_jobs (
    job_id     TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    result     TEXT,
    error      TEXT,
    created_at INTEGER NOT NULL
);
"""

# Cross-worker cache of the raw feature row behind a prediction, so /predict/{id}/explain
# can recompute SHAP on whichever worker handles the follow-up request.
_DDL_EXPLAIN = """
CREATE TABLE IF NOT EXISTS explain_rows (
    request_id TEXT PRIMARY KEY,
    raw_row    TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
"""

# Wait up to this long (ms) for a competing writer's lock instead of erroring,
# so concurrent workers serialise cleanly rather than raising "database is locked".
_BUSY_TIMEOUT_MS = 5000


def init_db(db_path: Path | None = None) -> None:
    """Create all tables if they do not exist."""
    path = db_path or _DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(_DDL)
        conn.execute(_DDL_REVOKED)
        conn.execute(_DDL_JOBS)
        conn.execute(_DDL_EXPLAIN)
        conn.commit()


@contextmanager
def _conn(db_path: Path | None = None):
    path = db_path or _DB_PATH
    conn = sqlite3.connect(str(path), timeout=_BUSY_TIMEOUT_MS / 1000)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def get_user_by_username(username: str, db_path: Path | None = None) -> dict | None:
    """Return the user row as a dict, or None if not found / inactive."""
    with _conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND is_active = 1", (username,)
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Path | None = None) -> dict | None:
    """Return the user row as a dict, or None if not found."""
    with _conn(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def list_users(db_path: Path | None = None) -> list[dict]:
    """Return all users (active and inactive), without hashed_password."""
    with _conn(db_path) as conn:
        rows = conn.execute(
            "SELECT id, username, role, is_active, created_at FROM users ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def create_user(
    username: str,
    hashed_password: str,
    role: str,
    db_path: Path | None = None,
) -> dict:
    """Insert a new user. Raises ValueError on duplicate username or invalid role."""
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")
    with _conn(db_path) as conn:
        try:
            cursor = conn.execute(
                "INSERT INTO users (username, hashed_password, role) VALUES (?, ?, ?)",
                (username, hashed_password, role),
            )
            user_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"Username '{username}' already exists.")
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row)


def deactivate_user(user_id: int, db_path: Path | None = None) -> bool:
    """Soft-delete a user (sets is_active=0). Returns True if a row was updated."""
    with _conn(db_path) as conn:
        cursor = conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user_id,))
    return cursor.rowcount > 0


# ── JWT revocation (blacklist) ─────────────────────────────────────────────────


def revoke_jti(jti: str, expires_at: int | None = None, db_path: Path | None = None) -> None:
    """Add a token's jti to the blacklist. Idempotent (INSERT OR IGNORE)."""
    if not jti:
        return
    with _conn(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO revoked_tokens (jti, expires_at) VALUES (?, ?)",
            (jti, int(expires_at) if expires_at is not None else None),
        )


def is_jti_revoked(jti: str | None, db_path: Path | None = None) -> bool:
    """Return True if the jti is on the blacklist. Defensive: a missing table
    (DB not yet initialised) is treated as 'not revoked' rather than an error."""
    if not jti:
        return False
    try:
        with _conn(db_path) as conn:
            row = conn.execute("SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)).fetchone()
        return row is not None
    except sqlite3.OperationalError:
        return False


def purge_expired_revocations(db_path: Path | None = None) -> int:
    """Delete blacklist entries whose token has already expired. Returns rows removed."""
    now = int(time.time())
    with _conn(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM revoked_tokens WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now,),
        )
    return cursor.rowcount


# ── Async diagnosis jobs (cross-worker) ────────────────────────────────────────


def create_job(job_id: str, db_path: Path | None = None) -> None:
    """Register a new job in the 'pending' state."""
    with _conn(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO async_jobs (job_id, status, result, error, created_at) "
            "VALUES (?, 'pending', NULL, NULL, ?)",
            (job_id, int(time.time())),
        )


def set_job_result(job_id: str, result: dict, db_path: Path | None = None) -> None:
    """Mark a job done and store its (JSON-encoded) result."""
    with _conn(db_path) as conn:
        conn.execute(
            "UPDATE async_jobs SET status = 'done', result = ? WHERE job_id = ?",
            (json.dumps(result), job_id),
        )


def set_job_error(job_id: str, error: str, db_path: Path | None = None) -> None:
    """Mark a job failed and store its error message."""
    with _conn(db_path) as conn:
        conn.execute(
            "UPDATE async_jobs SET status = 'error', error = ? WHERE job_id = ?",
            (error, job_id),
        )


def get_job(job_id: str, db_path: Path | None = None) -> dict | None:
    """Return {status, result, error} for a job, or None if it is unknown/expired.

    `result` is decoded back into a dict (None until the job is done).
    """
    with _conn(db_path) as conn:
        row = conn.execute(
            "SELECT status, result, error FROM async_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    if row is None:
        return None
    return {
        "status": row["status"],
        "result": json.loads(row["result"]) if row["result"] else None,
        "error": row["error"],
    }


def prune_jobs(max_entries: int, db_path: Path | None = None) -> int:
    """Keep only the most recently created `max_entries` jobs. Returns rows removed."""
    with _conn(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM async_jobs WHERE job_id NOT IN ("
            "  SELECT job_id FROM async_jobs ORDER BY created_at DESC, rowid DESC LIMIT ?"
            ")",
            (max_entries,),
        )
    return cursor.rowcount


# ── Explain raw-row cache (cross-worker) ───────────────────────────────────────


def cache_explain_row(
    request_id: str, raw_row: list[float], db_path: Path | None = None
) -> None:
    """Store the raw feature row behind a prediction, keyed by request_id."""
    with _conn(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO explain_rows (request_id, raw_row, created_at) "
            "VALUES (?, ?, ?)",
            (request_id, json.dumps(list(raw_row)), int(time.time())),
        )


def get_explain_row(request_id: str, db_path: Path | None = None) -> list[float] | None:
    """Return the cached raw feature row for a request_id, or None if not cached."""
    with _conn(db_path) as conn:
        row = conn.execute(
            "SELECT raw_row FROM explain_rows WHERE request_id = ?", (request_id,)
        ).fetchone()
    return json.loads(row["raw_row"]) if row else None


def prune_explain_rows(max_entries: int, db_path: Path | None = None) -> int:
    """Keep only the most recently cached `max_entries` rows. Returns rows removed."""
    with _conn(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM explain_rows WHERE request_id NOT IN ("
            "  SELECT request_id FROM explain_rows ORDER BY created_at DESC, rowid DESC LIMIT ?"
            ")",
            (max_entries,),
        )
    return cursor.rowcount
