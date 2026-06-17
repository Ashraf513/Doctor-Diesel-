"""Tests for startup environment variable validation."""

import pytest

from src.api.main import _validate_env


def test_passes_when_all_required_vars_set(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-1234567890abcdef1234")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    _validate_env()  # must not raise


def test_fails_without_jwt_secret(monkeypatch):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        _validate_env()


def test_fails_without_anthropic_key(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-1234567890abcdef1234")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        _validate_env()


def test_error_message_includes_hint(monkeypatch):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with pytest.raises(RuntimeError, match="secrets.token_hex"):
        _validate_env()


def test_fails_when_both_required_vars_missing(monkeypatch):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="STARTUP FAILED"):
        _validate_env()
