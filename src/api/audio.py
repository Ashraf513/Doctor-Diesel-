"""
Voice I/O for the assistant — speech-to-text (STT) and text-to-speech (TTS).

Lets a field technician *speak* a question and *hear* the answer instead of
typing/reading, which matters when their hands are oily and they are stood next
to a running engine. Both directions go through the OpenAI audio API:

  - STT  : Whisper  (audio bytes  -> transcript text)
  - TTS  : gpt-4o-mini-tts (answer text -> spoken MP3 bytes)

Design rule (same as every other optional feature in this service): the whole
module is OFF by default and a graceful no-op until configured. `audio_enabled()`
gates the endpoints; it requires BOTH the AUDIO_ENABLED flag and an OPENAI_API_KEY,
so the existing text flow is never affected when audio is not set up. Every OpenAI
error is normalised to RuntimeError (transient/service) or EnvironmentError
(misconfiguration), so the API layer can map them to 502 / 503 exactly like the
LLM generation path does.
"""

import logging

from src.api.config import get_settings

logger = logging.getLogger("diesel_pdm.api.audio")

# Whisper accepts these container formats. We validate up front so a bad upload
# fails fast with a clear message instead of a cryptic OpenAI 400.
SUPPORTED_AUDIO_FORMATS = {
    "flac",
    "m4a",
    "mp3",
    "mp4",
    "mpeg",
    "mpga",
    "oga",
    "ogg",
    "wav",
    "webm",
}

# Guard against oversized uploads (Whisper's own server limit is 25 MB). Keeps a
# rogue/huge file from being buffered through the API before OpenAI rejects it.
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB


def audio_enabled() -> bool:
    """True only when voice features are switched on AND a provider key exists.

    Mirrors the other feature flags: a flag alone is not enough — without an
    OPENAI_API_KEY the calls would fail, so we treat that as 'disabled' and let
    the endpoints return a clean 503 rather than blowing up mid-request.
    """
    settings = get_settings()
    return bool(settings.audio_enabled and settings.openai_api_key)


def _require_enabled() -> None:
    if not audio_enabled():
        raise EnvironmentError(
            "Voice features are not configured. Set AUDIO_ENABLED=true and "
            "OPENAI_API_KEY to enable speech-to-text / text-to-speech."
        )


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    """Speech -> text via Whisper. Returns the transcript string.

    Raises:
      - ValueError       if the upload is empty, too large, or an unsupported format
      - EnvironmentError if voice is not configured
      - RuntimeError     if the OpenAI call fails
    """
    _require_enabled()

    if not audio_bytes:
        raise ValueError("Empty audio upload — nothing to transcribe.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError(
            f"Audio file is too large ({len(audio_bytes) / 1_048_576:.1f} MB); "
            f"the limit is {MAX_AUDIO_BYTES // 1_048_576} MB."
        )

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_AUDIO_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{ext or filename}'. Supported: "
            f"{', '.join(sorted(SUPPORTED_AUDIO_FORMATS))}."
        )

    from src.llm.clients import openai_client

    settings = get_settings()
    client = openai_client(api_key=settings.openai_api_key)  # timeout + retries (C-4)

    # Pinning language + a domain prompt + temperature=0 makes Whisper transcribe
    # short/quiet clips faithfully instead of emitting a filler hallucination like
    # "you" / "Thank you." when it thinks the audio is near-silent.
    extra: dict = {"temperature": 0}
    if getattr(settings, "whisper_language", ""):
        extra["language"] = settings.whisper_language
    if getattr(settings, "whisper_prompt", ""):
        extra["prompt"] = settings.whisper_prompt
    try:
        # The SDK accepts a (filename, bytes) tuple as the file argument.
        transcript = client.audio.transcriptions.create(
            model=settings.whisper_model,
            file=(filename, audio_bytes),
            **extra,
        )
    except Exception as exc:  # noqa: BLE001 — normalise every openai error
        raise RuntimeError(f"Speech-to-text failed: {exc}") from exc

    text = (transcript.text or "").strip()
    if not text:
        raise RuntimeError("Speech-to-text returned an empty transcript.")
    return text


def synthesize_speech(text: str, voice: str | None = None) -> bytes:
    """Text -> spoken MP3 bytes via OpenAI TTS. Returns raw audio bytes.

    Raises:
      - ValueError       if `text` is blank
      - EnvironmentError if voice is not configured
      - RuntimeError     if the OpenAI call fails
    """
    _require_enabled()

    text = (text or "").strip()
    if not text:
        raise ValueError("No text provided to synthesize.")

    from src.llm.clients import openai_client

    settings = get_settings()
    client = openai_client(api_key=settings.openai_api_key)  # timeout + retries (C-4)
    try:
        response = client.audio.speech.create(
            model=settings.tts_model,
            voice=voice or settings.tts_voice,
            input=text,
        )
        audio_bytes = response.content
    except Exception as exc:  # noqa: BLE001 — normalise every openai error
        raise RuntimeError(f"Text-to-speech failed: {exc}") from exc

    if not audio_bytes:
        raise RuntimeError("Text-to-speech returned no audio.")
    return audio_bytes
