"""Tests for PII redaction. Presidio itself is mocked — never loaded for real."""

import json
import os
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import src.api.redaction as redaction

# ── redact_text ───────────────────────────────────────────────────────────────


def test_redact_text_disabled_returns_unchanged():
    with patch.dict(os.environ, {"REDACTION_ENABLED": "false"}):
        assert redaction.redact_text("John Doe") == "John Doe"


def test_redact_text_empty_or_nonstring_passthrough():
    with patch.dict(os.environ, {"REDACTION_ENABLED": "true"}):
        assert redaction.redact_text("") == ""
        assert redaction.redact_text(None) is None


def test_redact_text_uses_presidio_when_enabled():
    mock_analyzer, mock_anon = MagicMock(), MagicMock()
    mock_analyzer.analyze.return_value = ["match"]
    mock_anon.anonymize.return_value = MagicMock(text="<PERSON>")
    with (
        patch.dict(os.environ, {"REDACTION_ENABLED": "true"}),
        patch("src.api.redaction._engines", return_value=(mock_analyzer, mock_anon)),
    ):
        out = redaction.redact_text("John Doe")
    assert out == "<PERSON>"
    mock_analyzer.analyze.assert_called_once()


def test_redact_text_failsoft_on_error():
    with (
        patch.dict(os.environ, {"REDACTION_ENABLED": "true"}),
        patch("src.api.redaction._engines", side_effect=ImportError("no presidio")),
    ):
        assert redaction.redact_text("John Doe") == "John Doe"  # never raises


# ── redact_entry ──────────────────────────────────────────────────────────────


def test_redact_entry_disabled_is_noop():
    entry = {"comment": "call me at 555-1234"}
    with patch.dict(os.environ, {"REDACTION_ENABLED": "false"}):
        assert redaction.redact_entry(entry) is entry


def test_redact_entry_redacts_only_free_text_fields():
    mock_analyzer, mock_anon = MagicMock(), MagicMock()
    mock_analyzer.analyze.return_value = []
    mock_anon.anonymize.return_value = MagicMock(text="<REDACTED>")
    entry = {"comment": "my email is a@b.com", "rating": 1, "fault_type": "Fuel"}
    with (
        patch.dict(os.environ, {"REDACTION_ENABLED": "true"}),
        patch("src.api.redaction._engines", return_value=(mock_analyzer, mock_anon)),
    ):
        out = redaction.redact_entry(entry)
    assert out["comment"] == "<REDACTED>"
    assert out["rating"] == 1  # non-text untouched
    assert out["fault_type"] == "Fuel"  # not a free-text field
    assert entry["comment"] == "my email is a@b.com"  # original not mutated


# ── Integration: feedback write goes through redaction ─────────────────────────


def test_feedback_write_is_redacted(tmp_path):
    import src.api.main as api_main
    from src.api.auth import get_current_user

    fb_path = tmp_path / "feedback.jsonl"
    api_main.app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 1,
        "username": "eng",
        "role": "engineer",
    }
    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "t", "clf_hash": "h", "reg_hash": "r"},
    )
    redactor = MagicMock(
        side_effect=lambda e: {**e, "comment": "<REDACTED>"} if "comment" in e else e
    )
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch("src.api.main._FEEDBACK_PATH", fb_path),
        patch("src.api.main.redact_entry", redactor),
    ):
        with TestClient(api_main.app) as c:
            r = c.post(
                "/diagnose/req1/feedback", json={"rating": 1, "comment": "call me at 555-1234"}
            )
    api_main.app.dependency_overrides.clear()

    assert r.status_code == 200
    written = json.loads(fb_path.read_text(encoding="utf-8").splitlines()[0])
    assert written["comment"] == "<REDACTED>"
