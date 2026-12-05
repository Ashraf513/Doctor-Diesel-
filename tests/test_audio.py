"""Voice I/O tests — speech-to-text + text-to-speech. OpenAI is always mocked."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import src.api.audio as audio
import src.api.main as api_main
from src.api.auth import get_current_user

_MOCK_USER = {"user_id": 1, "username": "testuser", "role": "engineer"}


def _settings(**overrides):
    """A stand-in Settings object with sensible voice defaults."""
    base = dict(
        audio_enabled=True,
        openai_api_key="sk-test",
        whisper_model="whisper-1",
        whisper_language="en",
        whisper_prompt="Diesel engine maintenance and troubleshooting question.",
        tts_model="gpt-4o-mini-tts",
        tts_voice="alloy",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


# ── audio_enabled() gating ────────────────────────────────────────────────────


def test_audio_disabled_when_flag_off(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings(audio_enabled=False))
    assert audio.audio_enabled() is False


def test_audio_disabled_when_no_key(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings(openai_api_key=None))
    assert audio.audio_enabled() is False


def test_audio_enabled_when_flag_and_key_set(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    assert audio.audio_enabled() is True


# ── transcribe_audio() ────────────────────────────────────────────────────────


def test_transcribe_raises_when_not_configured(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings(audio_enabled=False))
    with pytest.raises(EnvironmentError):
        audio.transcribe_audio(b"data", "q.wav")


def test_transcribe_rejects_empty_audio(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    with pytest.raises(ValueError):
        audio.transcribe_audio(b"", "q.wav")


def test_transcribe_rejects_unsupported_format(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    with pytest.raises(ValueError):
        audio.transcribe_audio(b"\x00\x01", "q.txt")


def test_transcribe_rejects_oversized_audio(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    too_big = b"\x00" * (audio.MAX_AUDIO_BYTES + 1)
    with pytest.raises(ValueError):
        audio.transcribe_audio(too_big, "q.wav")


def test_transcribe_happy_path(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = SimpleNamespace(
        text="  how do I bleed the fuel system  "
    )
    with patch("openai.OpenAI", return_value=fake_client):
        text = audio.transcribe_audio(b"\x00\x01\x02", "q.wav")
    assert text == "how do I bleed the fuel system"
    fake_client.audio.transcriptions.create.assert_called_once()
    # Anti-hallucination params must be forwarded so short/quiet clips transcribe
    # faithfully instead of returning a filler word like "you".
    _, kwargs = fake_client.audio.transcriptions.create.call_args
    assert kwargs["language"] == "en"
    assert kwargs["temperature"] == 0
    assert kwargs["prompt"]


def test_transcribe_wraps_provider_error_as_runtimeerror(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.side_effect = Exception("boom")
    with patch("openai.OpenAI", return_value=fake_client):
        with pytest.raises(RuntimeError):
            audio.transcribe_audio(b"\x00\x01\x02", "q.wav")


# ── synthesize_speech() ───────────────────────────────────────────────────────


def test_synthesize_rejects_blank_text(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    with pytest.raises(ValueError):
        audio.synthesize_speech("   ")


def test_synthesize_happy_path(monkeypatch):
    monkeypatch.setattr(audio, "get_settings", lambda: _settings())
    fake_client = MagicMock()
    fake_client.audio.speech.create.return_value = SimpleNamespace(content=b"ID3audio")
    with patch("openai.OpenAI", return_value=fake_client):
        out = audio.synthesize_speech("torque the bolts to 25 Nm", voice="nova")
    assert out == b"ID3audio"
    _, kwargs = fake_client.audio.speech.create.call_args
    assert kwargs["voice"] == "nova"  # explicit override wins over default


# ── Endpoint tests ────────────────────────────────────────────────────────────


@pytest.fixture()
def client():
    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "test", "clf_hash": "abc123ef", "reg_hash": "def456ab"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_USER
    with (
        patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts),
        patch(
            "src.api.main.predict_fault",
            return_value={"fault_type": "Normal", "confidence": 0.95, "severity": 0.0},
        ),
        patch("src.api.main.run_diagnosis", return_value={}),
    ):
        with TestClient(api_main.app) as c:
            yield c
    api_main.app.dependency_overrides.clear()


def _wav():
    return {"audio": ("q.wav", b"\x00\x01\x02\x03", "audio/wav")}


# ── /voice/status (UI pre-flight: prime the mic before recording) ─────────────


def test_voice_status_reports_enabled(client):
    with patch("src.api.audio.audio_enabled", return_value=True):
        r = client.get("/voice/status")
    assert r.status_code == 200
    assert r.json() == {"enabled": True}


def test_voice_status_reports_disabled(client):
    with patch("src.api.audio.audio_enabled", return_value=False):
        r = client.get("/voice/status")
    assert r.status_code == 200
    assert r.json() == {"enabled": False}


def test_voice_transcribe_endpoint(client):
    with patch("src.api.audio.transcribe_audio", return_value="why won't it start"):
        r = client.post("/voice/transcribe", files=_wav())
    assert r.status_code == 200
    assert r.json() == {"text": "why won't it start"}


def test_voice_transcribe_returns_503_when_disabled(client):
    with patch("src.api.audio.transcribe_audio", side_effect=EnvironmentError("off")):
        r = client.post("/voice/transcribe", files=_wav())
    assert r.status_code == 503


def test_voice_transcribe_returns_422_on_bad_audio(client):
    with patch("src.api.audio.transcribe_audio", side_effect=ValueError("bad format")):
        r = client.post("/voice/transcribe", files=_wav())
    assert r.status_code == 422


def test_speak_endpoint_returns_audio(client):
    with patch("src.api.audio.synthesize_speech", return_value=b"ID3mp3bytes"):
        r = client.post("/speak", json={"text": "check the oil level"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mpeg"
    assert r.content == b"ID3mp3bytes"


def test_speak_returns_503_when_disabled(client):
    with patch("src.api.audio.synthesize_speech", side_effect=EnvironmentError("off")):
        r = client.post("/speak", json={"text": "hello"})
    assert r.status_code == 503


def test_voice_ask_full_loop(client):
    canned = {"answer": "Bleed the fuel system.", "sources": ["Fuel System"], "figures": []}
    with (
        patch("src.api.audio.transcribe_audio", return_value="how do I bleed the fuel system"),
        patch("src.api.main._answer_question", return_value=canned),
        patch("src.api.audio.synthesize_speech", return_value=b"spoken-mp3"),
    ):
        r = client.post("/voice/ask", files=_wav(), data={"speak": "true"})
    assert r.status_code == 200
    body = r.json()
    assert body["question"] == "how do I bleed the fuel system"
    assert body["answer"] == "Bleed the fuel system."
    assert body["sources"] == ["Fuel System"]
    # audio_base64 should decode back to the synthesized bytes
    import base64

    assert base64.b64decode(body["audio_base64"]) == b"spoken-mp3"


def test_voice_ask_text_only_when_speak_false(client):
    canned = {"answer": "Check the glow plugs.", "sources": [], "figures": []}
    with (
        patch("src.api.audio.transcribe_audio", return_value="cold start problem"),
        patch("src.api.main._answer_question", return_value=canned),
    ):
        r = client.post("/voice/ask", files=_wav(), data={"speak": "false"})
    assert r.status_code == 200
    assert r.json()["audio_base64"] is None


def test_voice_ask_survives_tts_failure(client):
    """If TTS dies, the text answer is still returned (audio is best-effort)."""
    canned = {"answer": "Replace the filter.", "sources": [], "figures": []}
    with (
        patch("src.api.audio.transcribe_audio", return_value="filter question"),
        patch("src.api.main._answer_question", return_value=canned),
        patch("src.api.audio.synthesize_speech", side_effect=RuntimeError("tts down")),
    ):
        r = client.post("/voice/ask", files=_wav(), data={"speak": "true"})
    assert r.status_code == 200
    assert r.json()["answer"] == "Replace the filter."
    assert r.json()["audio_base64"] is None
