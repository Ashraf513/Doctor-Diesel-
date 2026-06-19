"""
LLM token-usage telemetry (audit #3).

Records the token counts returned on every Anthropic / OpenAI response to a
Prometheus counter, so the cost of each LLM call is observable and the
prompt-cache ROI (cache_read vs input tokens) is actually measurable. The counter
registers on the default ``prometheus_client`` registry, which the API's
Instrumentator already scrapes — so the metric appears at ``/metrics`` with no
extra wiring, and the rag/llm layers stay independent of the api layer.

Fully defensive by design: provider ``usage`` objects vary across SDK versions
and are absent in unit-test fakes (where attribute access yields a MagicMock, not
an int). Non-numeric / missing fields are skipped, and any error is swallowed —
telemetry must never break a generation call.
"""

import logging

from prometheus_client import Counter

logger = logging.getLogger("diesel_pdm.llm.usage")

# kind ∈ {input, output, cache_read, cache_write}; provider ∈ {anthropic, openai}.
_TOKENS = Counter(
    "diesel_pdm_llm_tokens_total",
    "LLM tokens consumed, by provider, model, and kind",
    ["provider", "model", "kind"],
)


def _num(value) -> float | None:
    """Return a non-negative number, or None for anything else (incl. test mocks)."""
    return float(value) if isinstance(value, (int, float)) and value >= 0 else None


def _add(provider: str, model: str, kind: str, value: float | None) -> None:
    if value:  # None or 0 → nothing to record
        _TOKENS.labels(provider=provider, model=model, kind=kind).inc(value)


def record_anthropic_usage(model: str, usage) -> None:
    """Record token counts from an Anthropic message ``usage`` block (best-effort)."""
    if usage is None:
        return
    try:
        inp = _num(getattr(usage, "input_tokens", None))
        out = _num(getattr(usage, "output_tokens", None))
        cache_read = _num(getattr(usage, "cache_read_input_tokens", None))
        cache_write = _num(getattr(usage, "cache_creation_input_tokens", None))
        if inp is None and out is None and cache_read is None and cache_write is None:
            return  # nothing numeric (e.g. a test fake) — skip silently
        _add("anthropic", model, "input", inp)
        _add("anthropic", model, "output", out)
        _add("anthropic", model, "cache_read", cache_read)
        _add("anthropic", model, "cache_write", cache_write)
        logger.info(
            "anthropic usage model=%s in=%s out=%s cache_read=%s cache_write=%s",
            model, inp, out, cache_read, cache_write,
        )
    except Exception as exc:  # noqa: BLE001 — telemetry must never break a call
        logger.debug("anthropic usage record failed: %s", exc)


def record_openai_usage(model: str, usage) -> None:
    """Record token counts from an OpenAI completion ``usage`` block (best-effort)."""
    if usage is None:
        return
    try:
        inp = _num(getattr(usage, "prompt_tokens", None))
        out = _num(getattr(usage, "completion_tokens", None))
        if inp is None and out is None:
            return
        _add("openai", model, "input", inp)
        _add("openai", model, "output", out)
        logger.info("openai usage model=%s in=%s out=%s", model, inp, out)
    except Exception as exc:  # noqa: BLE001 — telemetry must never break a call
        logger.debug("openai usage record failed: %s", exc)
