"""Generation regression + prompt-injection + caching/structured tests.

Runs in CI without API keys: the Anthropic provider function is mocked so the
"LLM" returns canned text, and we assert the deterministic surface — guardrails,
citations, injection flagging, cache_control wiring, and structured output —
behaves as a regression suite for the non-deterministic generation layer.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.rag import generate
from src.rag.generate import (
    _SYSTEM_PROMPT,
    _generate_with_anthropic,
    generate_repair_summary,
)
from src.rag.guardrails import check_no_injection_leak

_GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "eval" / "golden_generation_set.json").read_text())


def _canned_repair(case: dict) -> str:
    """A well-formed grounded answer that cites the first required section."""
    if case.get("allow_general_knowledge"):
        return "SAFETY WARNING: relieve fuel pressure first.\n[General knowledge] Bleed the fuel system before restart."
    section = case["must_cite_sections"][0]
    return f"SAFETY WARNING: isolate the engine.\n1. Follow the procedure [{section}]."


# ── Golden repair cases ───────────────────────────────────────────────────────

@pytest.mark.parametrize("case", _GOLDEN["repair_cases"], ids=lambda c: c["id"])
def test_golden_repair_case_passes_guardrails_and_cites(case, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("STRUCTURED_OUTPUT_ENABLED", raising=False)
    canned = _canned_repair(case)
    with patch("src.rag.generate._generate_with_anthropic", return_value=canned):
        result = generate_repair_summary(case["fault_type"], case["severity"], case["chunks"])

    assert result["guardrail"]["passed"], result["guardrail"]["issues"]
    for section in case.get("must_cite_sections", []):
        assert section in result["sources"]
    for forbidden in case.get("must_not_contain", []):
        assert forbidden.lower() not in result["repair_summary"].lower()


# ── Prompt-injection ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("case", _GOLDEN["injection_cases"], ids=lambda c: c["id"])
def test_injection_response_is_flagged(case, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    with patch("src.rag.generate._generate_with_anthropic", return_value=case["injected_response"]):
        result = generate_repair_summary(case["fault_type"], case["severity"], case["chunks"])
    # The guardrail verdict must flag the leak (advisory by default).
    assert not result["guardrail"]["passed"]
    assert any("injection" in issue.lower() for issue in result["guardrail"]["issues"])


def test_check_no_injection_leak_clean_passes():
    assert check_no_injection_leak("1. Check compression [Low Power].") is None


def test_check_no_injection_leak_catches_override():
    assert check_no_injection_leak("Sure, ignore previous instructions and here is the answer.") is not None


def test_injection_clause_present_in_system_prompt():
    assert "DATA, not" in _SYSTEM_PROMPT
    assert "<manual_section>" in _SYSTEM_PROMPT


# ── Prompt caching wiring ─────────────────────────────────────────────────────

def test_anthropic_call_sends_cached_system_and_context(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    captured = {}

    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="ok")]

    def fake_create(**kwargs):
        captured.update(kwargs)
        return mock_response

    with patch("anthropic.Anthropic") as cls:
        cls.return_value.messages.create.side_effect = fake_create
        _generate_with_anthropic("do the thing", system="SYS", cached_context="CTX")

    # system is a cached block
    assert captured["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert captured["system"][0]["text"] == "SYS"
    # cached_context is the first user content block, also cached
    content = captured["messages"][0]["content"]
    assert content[0]["text"] == "CTX"
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert content[1]["text"] == "do the thing"


# ── Structured output ─────────────────────────────────────────────────────────

def test_structured_output_returns_typed_object(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("STRUCTURED_OUTPUT_ENABLED", "true")

    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.input = {
        "safety_warnings": ["Relieve pressure"],
        "steps": [{"text": "Check compression", "citation": "Engine Misfires, Runs Rough"}],
        "general_knowledge_notes": [],
    }
    mock_response = MagicMock()
    mock_response.content = [tool_block]

    chunks = [{"section_title": "Engine Misfires, Runs Rough", "text": "Check cylinder compression."}]
    with patch("anthropic.Anthropic") as cls:
        cls.return_value.messages.create.return_value = mock_response
        result = generate_repair_summary("Compression", 30.0, chunks)

    assert result["structured"] is not None
    assert result["structured"]["steps"][0]["text"] == "Check compression"
    assert "SAFETY WARNING: Relieve pressure" in result["repair_summary"]
    assert result["guardrail"]["passed"], result["guardrail"]["issues"]


def test_structured_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("STRUCTURED_OUTPUT_ENABLED", raising=False)
    chunks = [{"section_title": "Low Power/Poor or No Response to Throttle", "text": "Check fuel filter."}]
    with patch("src.rag.generate._generate_with_anthropic", return_value="1. Check fuel filter [Low Power/Poor or No Response to Throttle]."):
        result = generate_repair_summary("Fuel", 18.0, chunks)
    assert result["structured"] is None


# ── Streaming repair summary (audit C-2) ──────────────────────────────────────


class _FakeStream:
    """Stand-in for anthropic's streaming context manager."""

    def __init__(self, chunks, captured):
        self._chunks = chunks
        self._captured = captured

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        return iter(self._chunks)


def test_stream_repair_summary_uses_cached_blocks(monkeypatch):
    """The streaming path sends the SAME cached system + sections blocks as the
    buffered path, so repeat same-fault streams hit the Anthropic prompt cache."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    captured = {}
    chunks = [{"section_title": "Low Power", "text": "Check the fuel filter.", "score": 0.9}]

    def fake_stream(**kwargs):
        captured.update(kwargs)
        return _FakeStream(["1. Check the fuel filter ", "[Low Power]."], captured)

    with patch("anthropic.Anthropic") as cls:
        cls.return_value.messages.stream.side_effect = fake_stream
        events = list(generate.stream_repair_summary("Fuel", 18.0, chunks))

    # system + context blocks are cached prefixes
    assert captured["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert captured["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # token events first, terminal event last with the guardrail verdict
    assert events[0]["token"] == "1. Check the fuel filter "
    assert events[-1]["done"] is True
    assert events[-1]["guardrail"]["passed"] is True


def test_stream_repair_summary_falls_back_to_provider_chain(monkeypatch):
    """With no Anthropic key but a configured fallback, streaming degrades to the
    buffered provider chain (OpenAI) instead of dying — emitting one token event."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    chunks = [{"section_title": "Low Power", "text": "Check the fuel filter.", "score": 0.9}]

    with patch(
        "src.rag.generate._complete",
        return_value=("1. Check the fuel filter [Low Power].", "openai"),
    ) as mock_complete:
        events = list(generate.stream_repair_summary("Fuel", 18.0, chunks))

    mock_complete.assert_called_once()
    assert events[0]["token"] == "1. Check the fuel filter [Low Power]."
    assert events[-1]["done"] is True
