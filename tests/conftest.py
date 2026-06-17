"""Pytest session setup.

Disables the slowapi rate limiter for the whole test session. The limiter uses
process-wide in-memory storage, and the suite issues far more than the per-minute
login/predict limits from a single client address — without this, later tests
would receive 429 responses. Must run before src.api.main is imported, so it
lives at module import time in conftest.py (collected before any test module).
"""

import os

os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-1234567890abcdef")
# Keep the API suite fast and deterministic: don't load the heavy figure vector
# store on every TestClient lifespan. The figure feature is covered directly in
# test_figures.py; the `figures` response field still defaults to [].
os.environ.setdefault("FIGURES_ENABLED", "false")
