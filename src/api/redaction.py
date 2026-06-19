"""
PII redaction using Microsoft Presidio.

User-supplied free text (feedback comments, free-text questions) can contain
personal data — names, emails, phone numbers — that we do not want sitting in
the audit/feedback logs. This module scrubs those fields before they are
persisted.

Feature-flagged and fail-soft: redaction only runs when REDACTION_ENABLED=true
and Presidio is installed. If disabled, unavailable, or the call fails, the text
is returned unchanged and the write proceeds — logging must never crash a request.

The Presidio engines are heavy (they load a spaCy model), so they are created
lazily on first use and cached for the process lifetime.
"""

import logging
import os

logger = logging.getLogger("diesel_pdm.redaction")

# Keys whose values are user-supplied free text and may carry PII. "input" is the
# /assistant endpoint's raw free-text field (a sensor vector OR a typed question) —
# it must be redacted too, or a question routed through /assistant would land in the
# audit log un-scrubbed while the same text via /ask (logged as "question") would not.
_FREE_TEXT_FIELDS = {"comment", "question", "repair_summary", "answer", "input"}

_analyzer = None
_anonymizer = None


def _enabled() -> bool:
    return os.environ.get("REDACTION_ENABLED", "false").lower() == "true"


def _engines():
    """Lazily build and cache the Presidio analyzer + anonymizer."""
    global _analyzer, _anonymizer
    if _analyzer is None or _anonymizer is None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        _analyzer = AnalyzerEngine()
        _anonymizer = AnonymizerEngine()
    return _analyzer, _anonymizer


def redact_text(text: str) -> str:
    """Return text with detected PII replaced by entity placeholders.

    No-op (returns input unchanged) when redaction is disabled, the input is not
    a non-empty string, Presidio is missing, or analysis fails.
    """
    if not _enabled() or not isinstance(text, str) or not text.strip():
        return text
    try:
        analyzer, anonymizer = _engines()
        results = analyzer.analyze(text=text, language="en")
        return anonymizer.anonymize(text=text, analyzer_results=results).text
    except Exception as exc:  # noqa: BLE001 — redaction must never break a write
        logger.warning("Redaction failed, leaving text unchanged: %s", exc)
        return text


def redact_entry(entry: dict, fields: set[str] | None = None) -> dict:
    """Return a copy of entry with its free-text fields redacted.

    Cheap no-op when redaction is disabled. Structured entries with no free-text
    fields pass through unchanged.
    """
    if not _enabled():
        return entry
    targets = fields or _FREE_TEXT_FIELDS
    out = dict(entry)
    for key in targets:
        if isinstance(out.get(key), str):
            out[key] = redact_text(out[key])
    return out
