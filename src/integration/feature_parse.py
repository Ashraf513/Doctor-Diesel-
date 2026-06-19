"""Normalize loosely-typed sensor input into a strict feature vector.

A user (or a UI form) may type the engine sensor readings as free-form text
instead of a JSON array, e.g. ``1, 2, 3``, ``1 2 3``, a pasted spreadsheet
column (one value per line), an already-bracketed ``[1, 2, 3]``, or a natural
sentence like "sensor one reads 1, the second is 2 ...". This module turns any
of those into the ``list[float]`` of exactly ``N_FEATURES`` values that
``/predict`` and ``/diagnose`` expect.

Strategy (chosen deliberately — see project decision 2026-06-17):

1. **Deterministic first.** Plain numeric input (commas / whitespace / newlines /
   brackets / JSON) is parsed exactly, with zero risk of an LLM silently
   altering, dropping, or reordering one of the 84 numbers. This needs no API
   key and is instant.
2. **LLM fallback.** Only when deterministic parsing fails (genuinely messy or
   natural-language input) do we ask the Anthropic provider to extract the
   ordered numbers, via forced tool-calling so the result is a typed array
   rather than prose. Gated by ``FEATURE_PARSE_LLM_ENABLED`` (default on) and the
   presence of ``ANTHROPIC_API_KEY``.

This lives in the integration layer (the API calls it; it must not import the
api layer). Like ``src/rag/generate.py`` it reads its env flags directly to stay
independent of ``src/api/config``.
"""

from __future__ import annotations

import math
import os

from src.data.constants import N_FEATURES

# Characters that separate or wrap numbers in loose input. Replaced with spaces
# before tokenizing so "[1, 2; 3]" and "1\n2\n3" both fall out as ["1","2","3"].
_SEPARATORS = "[](){},;\n\r\t"

# Cap the LLM output budget; ~84 numbers serialized as JSON is well under this.
_LLM_MAX_TOKENS = 4096


class FeatureParseError(ValueError):
    """Raised when input cannot be turned into a valid feature vector.

    A ``ValueError`` subclass so callers that already handle ValueError (and the
    API, which maps it to HTTP 422) treat a bad input as a client error rather
    than a server fault.
    """


def _llm_fallback_enabled() -> bool:
    return os.environ.get("FEATURE_PARSE_LLM_ENABLED", "true").lower() != "false"


def deterministic_parse(text: str) -> list[float] | None:
    """Parse a numeric string into floats, or return None if it isn't clean numbers.

    Handles comma-, space-, newline- and semicolon-separated values, with or
    without surrounding brackets, and JSON arrays. Returns None (rather than
    raising) when any token is non-numeric, so the caller can decide whether to
    fall back to the LLM. Non-finite tokens (inf/nan) parse to floats here and
    are rejected later by :func:`normalize_features`.
    """
    cleaned = text
    for ch in _SEPARATORS:
        cleaned = cleaned.replace(ch, " ")
    tokens = cleaned.split()
    if not tokens:
        return None
    values: list[float] = []
    for tok in tokens:
        try:
            values.append(float(tok))
        except ValueError:
            return None
    return values


def _llm_parse(text: str, n_features: int) -> list[float]:
    """Extract ordered numbers from free-form text via Anthropic forced tool-calling.

    Raises EnvironmentError if the provider is not configured (so the API can
    surface a 503), RuntimeError on a transient provider failure (502), and
    FeatureParseError if the model returns nothing usable (422).
    """
    import anthropic

    from src.llm.clients import anthropic_client

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set")

    model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")
    client = anthropic_client(api_key=api_key)  # timeout + retries (C-4)

    tool = {
        "name": "submit_sensor_values",
        "description": (
            "Submit the engine sensor readings extracted from the user's text as "
            "an ordered array of numbers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "values": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        f"The sensor values in the exact order they appear in the "
                        f"text (expected {n_features} values)."
                    ),
                }
            },
            "required": ["values"],
        },
    }
    system = (
        "You convert a user's free-form list of diesel engine sensor readings into "
        "an ordered array of numbers. Extract ONLY the numeric values, preserving "
        "their original order. Do NOT invent, drop, reorder, or round any value, and "
        "do not add commentary. Always respond by calling submit_sensor_values."
    )

    try:
        response = client.messages.create(
            model=model,
            max_tokens=_LLM_MAX_TOKENS,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_sensor_values"},
            messages=[{"role": "user", "content": text}],
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        raise EnvironmentError(
            f"Anthropic credentials rejected (status {exc.status_code}): {exc.message}"
        ) from exc
    except anthropic.RateLimitError as exc:
        raise RuntimeError(f"Anthropic rate limit exceeded: {exc}") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(
            f"Anthropic API error (status {exc.status_code}): {exc.message}"
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Anthropic API connection failed: {exc}") from exc

    for block in response.content:
        if getattr(block, "type", None) == "tool_use":
            raw = block.input.get("values") if isinstance(block.input, dict) else None
            if not isinstance(raw, list):
                break
            try:
                return [float(x) for x in raw]
            except (TypeError, ValueError) as exc:
                raise FeatureParseError(
                    "Could not interpret the values in the input as numbers."
                ) from exc
    raise FeatureParseError("Could not extract any sensor values from the input.")


def normalize_features(value: object, n_features: int = N_FEATURES) -> list[float]:
    """Coerce list-or-string input into exactly ``n_features`` finite floats.

    - A list/tuple is converted element-wise to floats.
    - A string is parsed deterministically; if that fails and the LLM fallback is
      enabled, the Anthropic provider is asked to extract the numbers.

    Raises :class:`FeatureParseError` (→ HTTP 422) for unparseable input, the
    wrong number of values, or non-finite values; EnvironmentError / RuntimeError
    propagate from the LLM fallback for the API to map to 503 / 502.
    """
    if isinstance(value, (list, tuple)):
        try:
            values = [float(x) for x in value]
        except (TypeError, ValueError) as exc:
            raise FeatureParseError("All features must be numbers.") from exc
    elif isinstance(value, str):
        values = deterministic_parse(value)
        if values is None:
            if not _llm_fallback_enabled():
                raise FeatureParseError(
                    "Could not parse the sensor values. Provide them as numbers "
                    "separated by commas, spaces, or new lines (e.g. '1, 2, 3')."
                )
            values = _llm_parse(value, n_features)
    else:
        raise FeatureParseError(
            "features must be an array of numbers or a string of values."
        )

    if any(not math.isfinite(x) for x in values):
        raise FeatureParseError("All features must be finite (no inf or nan values).")
    if len(values) != n_features:
        raise FeatureParseError(
            f"Expected {n_features} sensor values but got {len(values)}."
        )
    return values
