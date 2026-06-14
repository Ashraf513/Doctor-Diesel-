"""
User store — SQLite via stdlib sqlite3.
Schema:
    users(id, username, hashed_password, role, is_active, created_at)
    revoked_tokens(jti, expires_at, revoked_at)   ← JWT blacklist

Roles: operator | engineer | manager
"""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from src.data.constants import REPO_ROOT

_DB_PATH = Path(
    __import__("os").environ.get("USERS_DB_PATH", str(REPO_ROOT / "data" / "users.db"))
)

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


def init_db(db_path: Path | None = None) -> None:
    """Create the users + revoked_tokens tables if they do not exist."""
    path = db_path or _DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(_DDL)
        conn.execute(_DDL_REVOKED)
        conn.commit()


@contextmanager
def _conn(db_path: Path | None = None):
    path = db_path or _DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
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
        row = conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        ).fetchone()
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
        cursor = conn.execute(
            "UPDATE users SET is_active = 0 WHERE id = ?", (user_id,)
        )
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
            row = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)
            ).fetchone()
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
