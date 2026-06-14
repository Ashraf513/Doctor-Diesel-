"""
Seed script — bootstrap initial users before the API starts.

Creates one user per role (manager, engineer, operator) using passwords from
environment variables. If a user already exists it is skipped, so this script
is safe to re-run.

Usage:
    python -m src.api.seed_users

Environment variables:
    SEED_MANAGER_USER     default: admin
    SEED_MANAGER_PASS     required
    SEED_ENGINEER_USER    default: engineer1
    SEED_ENGINEER_PASS    required
    SEED_OPERATOR_USER    default: operator1
    SEED_OPERATOR_PASS    required
    EVAL_TOKEN_USER       default: eval_service  (service account for eval harness)
    EVAL_TOKEN_PASS       required if you want the eval harness to call protected endpoints

Also writes EVAL_TOKEN to stdout so it can be captured into EVAL_TOKEN env var.
"""
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

from src.api.auth import create_access_token, hash_password
from src.api.db import create_user, get_user_by_username, init_db

_SEED_USERS = [
    ("SEED_MANAGER",  "admin",      "manager"),
    ("SEED_ENGINEER", "engineer1",  "engineer"),
    ("SEED_OPERATOR", "operator1",  "operator"),
]


def seed() -> None:
    init_db()
    errors: list[str] = []

    for prefix, default_user, role in _SEED_USERS:
        username = os.environ.get(f"{prefix}_USER", default_user)
        password = os.environ.get(f"{prefix}_PASS")
        if not password:
            print(f"  SKIP {role} '{username}' — {prefix}_PASS not set", file=sys.stderr)
            errors.append(f"{prefix}_PASS not set")
            continue

        if get_user_by_username(username):
            print(f"  SKIP {role} '{username}' — already exists")
            continue

        try:
            create_user(username, hash_password(password), role)
            print(f"  CREATED {role} '{username}'")
        except ValueError as exc:
            print(f"  ERROR creating {role} '{username}': {exc}", file=sys.stderr)
            errors.append(str(exc))

    # Eval service account — engineer role so it can call /predict and /diagnose
    eval_user = os.environ.get("EVAL_TOKEN_USER", "eval_service")
    eval_pass = os.environ.get("EVAL_TOKEN_PASS")
    if eval_pass:
        if not get_user_by_username(eval_user):
            try:
                user = create_user(eval_user, hash_password(eval_pass), "engineer")
                token = create_access_token(user["id"], eval_user, "engineer")
                print(f"  CREATED eval service account '{eval_user}' (engineer)")
                print(f"\nEVAL_TOKEN={token}")
                print("  Add EVAL_TOKEN to .env so eval/run.py can call protected endpoints.")
            except ValueError as exc:
                print(f"  ERROR creating eval account: {exc}", file=sys.stderr)
        else:
            # Re-issue token for existing eval account
            existing = get_user_by_username(eval_user)
            token = create_access_token(existing["id"], eval_user, "engineer")
            print(f"  SKIP eval service account '{eval_user}' — already exists")
            print(f"\nEVAL_TOKEN={token}")
    else:
        print("  SKIP eval service account — EVAL_TOKEN_PASS not set", file=sys.stderr)

    if errors:
        print(f"\nSeed completed with {len(errors)} warning(s).", file=sys.stderr)
        sys.exit(1)
    else:
        print("\nSeed complete.")


if __name__ == "__main__":
    seed()
