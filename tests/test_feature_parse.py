"""Tests for loose sensor-input normalization (src.integration.feature_parse)."""

from unittest.mock import MagicMock, patch

import pytest

from src.data.constants import N_FEATURES
from src.integration.feature_parse import (
    FeatureParseError,
    deterministic_parse,
    normalize_features,
)


def _vec(n=N_FEATURES):
    return list(range(n))


# ── deterministic_parse ──────────────────────────────────────────────────────


def test_parse_comma_separated():
    assert deterministic_parse("1, 2, 3") == [1.0, 2.0, 3.0]


def test_parse_space_separated():
    assert deterministic_parse("1 2 3") == [1.0, 2.0, 3.0]


def test_parse_bracketed():
    assert deterministic_parse("[1, 2, 3]") == [1.0, 2.0, 3.0]


def test_parse_json_array():
    assert deterministic_parse("[1.5, -2.0, 3e2]") == [1.5, -2.0, 300.0]


def test_parse_newline_separated_pasted_column():
    assert deterministic_parse("1\n2\n3\n") == [1.0, 2.0, 3.0]


def test_parse_semicolon_and_mixed_separators():
    assert deterministic_parse("[1; 2,  3]") == [1.0, 2.0, 3.0]


def test_parse_natural_language_returns_none():
    # Non-numeric tokens → caller should fall back to the LLM.
    assert deterministic_parse("sensor one is 1, the second reads 2") is None


def test_parse_empty_returns_none():
    assert deterministic_parse("   ") is None


# ── normalize_features: lists ────────────────────────────────────────────────


def test_normalize_passthrough_list():
    out = normalize_features(_vec())
    assert out == [float(x) for x in _vec()]


def test_normalize_rejects_wrong_count_list():
    with pytest.raises(FeatureParseError, match="Expected"):
        normalize_features([0.0] * 10)


def test_normalize_rejects_non_finite():
    with pytest.raises(FeatureParseError, match="finite"):
        normalize_features([float("inf")] + [0.0] * (N_FEATURES - 1))


# ── normalize_features: strings (deterministic path) ─────────────────────────


def test_normalize_string_full_vector():
    text = ", ".join(str(x) for x in _vec())
    assert normalize_features(text) == [float(x) for x in _vec()]


def test_normalize_string_wrong_count():
    with pytest.raises(FeatureParseError, match="Expected"):
        normalize_features("1, 2, 3")


# ── normalize_features: LLM fallback ─────────────────────────────────────────


def _mock_anthropic_returning(values):
    block = MagicMock()
    block.type = "tool_use"
    block.input = {"values": values}
    response = MagicMock()
    response.content = [block]
    client = MagicMock()
    client.messages.create.return_value = response
    module = MagicMock()
    module.Anthropic.return_value = client
    return module


def test_normalize_uses_llm_when_deterministic_fails(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("FEATURE_PARSE_LLM_ENABLED", "true")
    fake_anthropic = _mock_anthropic_returning(_vec())
    with patch.dict("sys.modules", {"anthropic": fake_anthropic}):
        out = normalize_features("sensor one is 1, second 2 ... messy text")
    assert out == [float(x) for x in _vec()]
    fake_anthropic.Anthropic.return_value.messages.create.assert_called_once()


def test_llm_fallback_disabled_raises(monkeypatch):
    monkeypatch.setenv("FEATURE_PARSE_LLM_ENABLED", "false")
    with pytest.raises(FeatureParseError, match="Could not parse"):
        normalize_features("totally not numbers")


def test_llm_fallback_missing_key_raises_environment_error(monkeypatch):
    monkeypatch.setenv("FEATURE_PARSE_LLM_ENABLED", "true")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        normalize_features("messy non numeric text")


def test_llm_wrong_count_raises_parse_error(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fake_anthropic = _mock_anthropic_returning([1.0, 2.0, 3.0])  # too few
    with patch.dict("sys.modules", {"anthropic": fake_anthropic}):
        with pytest.raises(FeatureParseError, match="Expected"):
            normalize_features("some messy text needing the model")
