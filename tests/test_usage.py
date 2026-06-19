"""Tests for LLM token-usage telemetry (src/llm/usage.py).

Lock the defensive contract: real numeric usage increments the Prometheus counter,
while None and non-numeric (e.g. MagicMock) usage objects are silent no-ops that
never raise — telemetry must never break a generation call.
"""

import types
from unittest.mock import MagicMock

from src.llm import usage


def _counter_value(provider: str, model: str, kind: str) -> float:
    return usage._TOKENS.labels(provider=provider, model=model, kind=kind)._value.get()


def test_record_anthropic_usage_increments_each_kind():
    model = "test-anthropic-incr"
    ns = types.SimpleNamespace(
        input_tokens=100,
        output_tokens=40,
        cache_read_input_tokens=900,
        cache_creation_input_tokens=10,
    )
    before = {k: _counter_value("anthropic", model, k) for k in
              ("input", "output", "cache_read", "cache_write")}
    usage.record_anthropic_usage(model, ns)
    assert _counter_value("anthropic", model, "input") - before["input"] == 100
    assert _counter_value("anthropic", model, "output") - before["output"] == 40
    assert _counter_value("anthropic", model, "cache_read") - before["cache_read"] == 900
    assert _counter_value("anthropic", model, "cache_write") - before["cache_write"] == 10


def test_record_openai_usage_increments():
    model = "test-openai-incr"
    ns = types.SimpleNamespace(prompt_tokens=50, completion_tokens=7)
    before_in = _counter_value("openai", model, "input")
    before_out = _counter_value("openai", model, "output")
    usage.record_openai_usage(model, ns)
    assert _counter_value("openai", model, "input") - before_in == 50
    assert _counter_value("openai", model, "output") - before_out == 7


def test_record_usage_none_is_noop():
    # Must not raise.
    usage.record_anthropic_usage("m", None)
    usage.record_openai_usage("m", None)


def test_record_usage_nonnumeric_mock_is_silent_noop():
    """A MagicMock usage (attribute access yields a MagicMock, not an int) — as in
    the generate.py unit-test fakes — must not raise and must not increment."""
    model = "test-anthropic-mock"
    before = _counter_value("anthropic", model, "input")
    usage.record_anthropic_usage(model, MagicMock())
    usage.record_openai_usage(model, MagicMock())
    assert _counter_value("anthropic", model, "input") == before
