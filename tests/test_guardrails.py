"""Tests for RAG output guardrails and their integration with generation."""

import os
from unittest.mock import patch

import pytest

from src.rag.guardrails import (
    check_citation,
    check_grounded_specs,
    check_not_empty,
    extract_citations,
    validate_repair_summary,
)

_CHUNKS = [
    {"section_title": "Low Power", "text": "Check the fuel filter. Torque the cap to 50 Nm."}
]
_SOURCES = ["Low Power"]


# ── Individual checks ─────────────────────────────────────────────────────────


def test_extract_citations():
    assert extract_citations("Do X. [Low Power] Then Y. [Fuel System]") == [
        "Low Power",
        "Fuel System",
    ]


def test_check_not_empty():
    assert check_not_empty("") is not None
    assert check_not_empty("   ") is not None
    assert check_not_empty("text") is None


def test_check_citation_valid():
    assert check_citation("Replace it. [Low Power]", _SOURCES) is None


def test_check_citation_invalid():
    assert check_citation("Replace it. [Made Up Section]", _SOURCES) is not None


def test_check_citation_not_covered_is_accepted():
    assert check_citation("Not covered in retrieved sections.", _SOURCES) is None


def test_check_citation_general_knowledge_is_accepted():
    # An answer that openly draws on general knowledge needs no manual citation.
    assert (
        check_citation("[General knowledge] Bleed the fuel system before restart.", _SOURCES)
        is None
    )


def test_check_grounded_specs_allowed_when_general_knowledge():
    # A spec the manual does not contain is fine when flagged as general knowledge.
    assert (
        check_grounded_specs("[General knowledge] Typical injector torque is 30 Nm.", _CHUNKS)
        is None
    )


def test_check_grounded_specs_supported():
    assert check_grounded_specs("Torque the cap to 50 Nm. [Low Power]", _CHUNKS) is None


def test_check_grounded_specs_unsupported():
    msg = check_grounded_specs("Torque to 250 Nm. [Low Power]", _CHUNKS)
    assert msg is not None
    assert "250" in msg


def test_general_knowledge_line_does_not_license_fabricated_spec():
    """A [General knowledge] note on one line must NOT disable spec-grounding for
    a manual-attributed spec on another line (per-line scoping, not per-document)."""
    summary = (
        "Torque the head to 250 Nm [Low Power].\n"
        "[General knowledge] Always let the engine cool first."
    )
    msg = check_grounded_specs(summary, _CHUNKS)
    assert msg is not None
    assert "250" in msg


def test_general_knowledge_line_does_not_license_fabricated_citation():
    """A general-knowledge line elsewhere must not license a citation that maps to
    no retrieved source."""
    summary = (
        "Replace the pump. [Made Up Section]\n"
        "[General knowledge] Inspect the wiring."
    )
    assert check_citation(summary, _SOURCES) is not None


def test_citation_match_is_length_guarded():
    """A trivially short citation must not match an unrelated source."""
    from src.rag.guardrails import citation_matches_source

    assert citation_matches_source("Low Power", ["Low Power"]) is True
    assert citation_matches_source('Perkins Manual — "Low Power"', ["Low Power"]) is True
    assert citation_matches_source("a", ["Low Power"]) is False


# ── Aggregate verdict ─────────────────────────────────────────────────────────


def test_validate_passes_grounded_cited_summary():
    verdict = validate_repair_summary(
        "Check the fuel filter. Torque to 50 Nm. [Low Power]", _CHUNKS, _SOURCES
    )
    assert verdict["passed"] is True
    assert verdict["issues"] == []
    assert "Low Power" in verdict["citations"]


def test_validate_fails_on_invented_spec_and_missing_citation():
    verdict = validate_repair_summary("Tighten to 250 Nm.", _CHUNKS, _SOURCES)
    assert verdict["passed"] is False
    assert len(verdict["issues"]) == 2  # bad citation + unsupported spec


# ── Integration with generate_repair_summary ──────────────────────────────────


def test_generate_attaches_guardrail_verdict():
    good = "Check the fuel filter. [Low Power]"
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "GUARDRAILS_STRICT": "false"}):
        with patch("src.rag.generate._generate_with_anthropic", return_value=good):
            from src.rag.generate import generate_repair_summary

            res = generate_repair_summary("Fuel", 20.0, _CHUNKS)
    assert res["guardrail"]["passed"] is True


def test_generate_strict_mode_raises_on_guardrail_failure():
    bad = "Tighten to 250 Nm."  # invented spec, no valid citation
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "GUARDRAILS_STRICT": "true"}):
        with patch("src.rag.generate._generate_with_anthropic", return_value=bad):
            from src.rag.generate import generate_repair_summary

            with pytest.raises(ValueError, match="guardrails"):
                generate_repair_summary("Fuel", 20.0, _CHUNKS)


def test_generate_non_strict_keeps_failing_summary():
    bad = "Tighten to 250 Nm."
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "GUARDRAILS_STRICT": "false"}):
        with patch("src.rag.generate._generate_with_anthropic", return_value=bad):
            from src.rag.generate import generate_repair_summary

            res = generate_repair_summary("Fuel", 20.0, _CHUNKS)
    assert res["guardrail"]["passed"] is False
    assert res["repair_summary"] == bad  # advisory, not blocking
