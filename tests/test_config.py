"""Tests for the central pydantic-settings configuration."""

from src.api.config import Settings, get_settings


def test_defaults(monkeypatch):
    for var in [
        "CONFIDENCE_THRESHOLD",
        "RATE_LIMIT_ENABLED",
        "REFRESH_EXPIRE_DAYS",
        "EMAIL_ALERTS_ENABLED",
        "RERANK_ENABLED",
        "REDACTION_ENABLED",
        "GUARDRAILS_STRICT",
        "JWT_EXPIRE_HOURS",
    ]:
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.confidence_threshold == 0.7
    assert s.rate_limit_enabled is True
    assert s.refresh_expire_days == 7
    assert s.jwt_expire_hours == 1
    assert s.email_alerts_enabled is False
    assert s.rerank_enabled is False
    assert s.guardrails_strict is False


def test_reads_typed_env(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.55")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    monkeypatch.setenv("REFRESH_EXPIRE_DAYS", "14")
    s = Settings()
    assert s.confidence_threshold == 0.55
    assert s.rate_limit_enabled is False
    assert s.refresh_expire_days == 14


def test_bool_parsing_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("EMAIL_ALERTS_ENABLED", "true")
    monkeypatch.setenv("REDACTION_ENABLED", "TRUE")
    s = Settings()
    assert s.email_alerts_enabled is True
    assert s.redaction_enabled is True


def test_cors_origins_list(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://a.com, https://b.com")
    assert Settings().cors_origins_list == ["https://a.com", "https://b.com"]


def test_alert_recipients(monkeypatch):
    monkeypatch.setenv("ALERT_EMAIL_TO", "a@x.com, b@x.com")
    assert Settings().alert_recipients == ["a@x.com", "b@x.com"]


def test_ignores_unknown_env(monkeypatch):
    monkeypatch.setenv("SOME_TOTALLY_UNRELATED_VAR", "x")
    Settings()  # extra="ignore" — must not raise


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
