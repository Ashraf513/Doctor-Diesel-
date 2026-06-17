"""
Auth module — JWT creation/validation and FastAPI dependency.

Required env vars:
    JWT_SECRET_KEY  — random 32-byte hex string (e.g. openssl rand -hex 32)
    JWT_ALGORITHM   — optional, defaults to HS256
    JWT_EXPIRE_HOURS — optional, defaults to 1 (short-lived; use /auth/refresh)
"""

import os
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt as _bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

from src.api.db import get_user_by_username, is_jti_revoked

_oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# Constant-time sentinel: computed once at startup so that failed logins
# (unknown username) take the same time as valid-username/wrong-password.
# This prevents timing-based username enumeration.
_DUMMY_HASH: str = _bcrypt.hashpw(b"__timing_sentinel__", _bcrypt.gensalt(12)).decode()

_ALGORITHM = os.environ.get("JWT_ALGORITHM", "HS256")
# Short-lived access token (audit L-1); long sessions use /auth/refresh.
_EXPIRE_HOURS = int(os.environ.get("JWT_EXPIRE_HOURS", "1"))
# Refresh tokens are long-lived: the client exchanges them for fresh access
# tokens without re-authenticating. Default 7 days.
_REFRESH_EXPIRE_DAYS = int(os.environ.get("REFRESH_EXPIRE_DAYS", "7"))


def _secret() -> str:
    key = os.environ.get("JWT_SECRET_KEY")
    if not key:
        raise EnvironmentError("JWT_SECRET_KEY not set — add it to .env")
    return key


# ── Password helpers ──────────────────────────────────────────────────────────


def hash_password(plain: str) -> str:
    return _bcrypt.hashpw(plain.encode(), _bcrypt.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    return _bcrypt.checkpw(plain.encode(), hashed.encode())


# ── Token helpers ─────────────────────────────────────────────────────────────


def _create_token(user_id: int, username: str, role: str, token_type: str, expire) -> str:
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "type": token_type,  # "access" | "refresh"
        "exp": expire,
        "jti": str(uuid.uuid4()),  # unique token ID — enables per-token revocation
    }
    return jwt.encode(payload, _secret(), algorithm=_ALGORITHM)


def create_access_token(user_id: int, username: str, role: str) -> str:
    """Short-lived token presented on every authenticated request."""
    expire = datetime.now(timezone.utc) + timedelta(hours=_EXPIRE_HOURS)
    return _create_token(user_id, username, role, "access", expire)


def create_refresh_token(user_id: int, username: str, role: str) -> str:
    """Long-lived token exchanged at /auth/refresh for a new access token."""
    expire = datetime.now(timezone.utc) + timedelta(days=_REFRESH_EXPIRE_DAYS)
    return _create_token(user_id, username, role, "refresh", expire)


def decode_token(token: str, expected_type: str | None = None) -> dict:
    """Decode and validate a JWT. Raises HTTPException 401 on any failure.

    Also rejects tokens whose `jti` has been revoked (see /auth/logout) and,
    when `expected_type` is given, tokens of the wrong kind (e.g. presenting a
    refresh token to an access-only endpoint). Tokens minted before typing was
    added have no `type` claim and are treated as "access" for compatibility.
    Returns claims including `jti`, `exp`, and `type`.
    """
    try:
        payload = jwt.decode(token, _secret(), algorithms=[_ALGORITHM])
        user_id = payload.get("sub")
        username = payload.get("username")
        role = payload.get("role")
        if not user_id or not username or not role:
            raise JWTError("missing claims")
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_type = payload.get("type", "access")
    if expected_type is not None and token_type != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Expected a {expected_type} token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    jti = payload.get("jti")
    if is_jti_revoked(jti):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "user_id": int(user_id),
        "username": username,
        "role": role,
        "jti": jti,
        "exp": payload.get("exp"),
        "type": token_type,
    }


# ── FastAPI dependency ────────────────────────────────────────────────────────


def get_current_user(token: str = Depends(_oauth2_scheme)) -> dict:
    """FastAPI dependency: validate JWT and confirm user is still active in DB.

    Refresh tokens are rejected here — they are only valid at /auth/refresh.
    """
    claims = decode_token(token, expected_type="access")
    user = get_user_by_username(claims["username"])
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or deactivated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"user_id": user["id"], "username": user["username"], "role": user["role"]}


def get_current_claims(token: str = Depends(_oauth2_scheme)) -> dict:
    """Like get_current_user but returns the full validated token claims,
    including `jti` and `exp`. Used by /auth/logout to revoke the presented token."""
    return decode_token(token)


def require_role(*roles: str):
    """Dependency factory: raise 403 if the current user's role is not in roles."""

    def _check(current_user: dict = Depends(get_current_user)) -> dict:
        if current_user["role"] not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user['role']}' not permitted. Required: {list(roles)}",
            )
        return current_user

    return _check


# ── Login helper (used by /auth/login endpoint) ───────────────────────────────


def authenticate_user(username: str, password: str) -> dict | None:
    """Return user dict if credentials are valid, else None.

    Always runs bcrypt regardless of whether the username exists to prevent
    timing-based username enumeration.
    """
    user = get_user_by_username(username)
    candidate_hash = user["hashed_password"] if user else _DUMMY_HASH
    ok = verify_password(password, candidate_hash)
    return user if (user and ok) else None
