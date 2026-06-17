"""Tests for the email alert service and its /diagnose integration.

No real SMTP is ever contacted — smtplib is mocked. The service is fail-soft:
disabled or unconfigured → no-op returning False.
"""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import src.api.email_service as email_service
from src.data.constants import N_FEATURES

_HIGH = {
    "fault_type": "Compression",
    "confidence": 0.95,
    "severity": 40.0,
    "urgency": "HIGH",
    "repair_summary": "Inspect cylinder compression.",
    "sources": [],
    "retrieved_chunks": [],
}
_NORMAL = {
    "fault_type": "Normal",
    "confidence": 0.95,
    "severity": 0.0,
    "urgency": "NONE",
    "repair_summary": "No fault detected. Engine operating normally.",
    "sources": [],
    "retrieved_chunks": [],
}
_USER = {"user_id": 1, "username": "eng", "role": "engineer"}


# ── send_email gating ─────────────────────────────────────────────────────────


def test_send_email_disabled_returns_false(monkeypatch):
    monkeypatch.setenv("EMAIL_ALERTS_ENABLED", "false")
    assert email_service.send_email("s", "b") is False


def test_send_email_enabled_but_unconfigured_returns_false(monkeypatch):
    monkeypatch.setenv("EMAIL_ALERTS_ENABLED", "true")
    monkeypatch.delenv("SMTP_HOST", raising=False)
    assert email_service.send_email("s", "b") is False


def test_send_email_success_with_mocked_smtp(monkeypatch):
    monkeypatch.setenv("EMAIL_ALERTS_ENABLED", "true")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("ALERT_EMAIL_FROM", "alerts@example.com")
    monkeypatch.setenv("ALERT_EMAIL_TO", "ops@example.com, ops2@example.com")
    monkeypatch.setenv("SMTP_USE_TLS", "false")
    with patch("src.api.email_service.smtplib.SMTP") as mock_smtp:
        ok = email_service.send_email("subj", "body")
    assert ok is True
    instance = mock_smtp.return_value.__enter__.return_value
    assert instance.send_message.called


def test_send_email_swallows_smtp_errors(monkeypatch):
    monkeypatch.setenv("EMAIL_ALERTS_ENABLED", "true")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("ALERT_EMAIL_FROM", "alerts@example.com")
    monkeypatch.setenv("ALERT_EMAIL_TO", "ops@example.com")
    with patch("src.api.email_service.smtplib.SMTP", side_effect=OSError("boom")):
        assert email_service.send_email("s", "b") is False  # never raises


# ── high-urgency gating ───────────────────────────────────────────────────────


def test_send_high_urgency_alert_skips_non_high():
    with patch("src.api.email_service.send_email") as mock_send:
        assert email_service.send_high_urgency_alert(_NORMAL, _USER) is False
        mock_send.assert_not_called()


def test_send_high_urgency_alert_sends_for_high():
    with patch("src.api.email_service.send_email", return_value=True) as mock_send:
        assert email_service.send_high_urgency_alert(_HIGH, _USER) is True
        mock_send.assert_called_once()


def test_format_high_urgency_alert_contains_fault_details():
    subject, body = email_service.format_high_urgency_alert(_HIGH, _USER)
    assert "Compression" in subject
    assert "Compression" in body
    assert "eng" in body


# ── /diagnose integration ─────────────────────────────────────────────────────


def _client_with_diagnosis(result: dict, alert_mock):
    import src.api.main as api_main
    from src.api.auth import get_current_user

    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "test", "clf_hash": "abc123ef", "reg_hash": "def456ab"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _USER
    ctx = (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch(
            "src.api.main.predict_fault",
            return_value={"fault_type": "Normal", "confidence": 0.95, "severity": 0.0},
        ),
        patch("src.api.main.run_diagnosis", return_value=result),
        patch("src.api.main.send_high_urgency_alert", alert_mock),
    )
    return api_main, ctx


def test_diagnose_high_urgency_triggers_alert():
    alert = MagicMock(return_value=True)
    api_main, ctx = _client_with_diagnosis(_HIGH, alert)
    with ctx[0], ctx[1], ctx[2], ctx[3]:
        with TestClient(api_main.app) as c:
            r = c.post("/diagnose", json={"features": [0.0] * N_FEATURES})
    api_main.app.dependency_overrides.clear()
    assert r.status_code == 200
    assert alert.called
    passed_result = alert.call_args[0][0]
    assert passed_result["urgency"] == "HIGH"
    assert passed_result["fault_type"] == "Compression"


def test_diagnose_normal_does_not_alert():
    alert = MagicMock(return_value=False)
    api_main, ctx = _client_with_diagnosis(_NORMAL, alert)
    with ctx[0], ctx[1], ctx[2], ctx[3]:
        with TestClient(api_main.app) as c:
            r = c.post("/diagnose", json={"features": [0.0] * N_FEATURES})
    api_main.app.dependency_overrides.clear()
    assert r.status_code == 200
    assert not alert.called
