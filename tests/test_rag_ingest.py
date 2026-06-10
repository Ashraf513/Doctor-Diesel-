"""Unit tests for RAG ingestion — no PDF or Chroma required."""
import pytest

from src.rag.ingest import (
    _SMCS_CODE_RE,
    chunk_by_troubleshooting_entry,
    clean_pdf_text,
)


def test_smcs_code_regex_matches_valid():
    assert _SMCS_CODE_RE.match("i01798135")
    assert _SMCS_CODE_RE.match("i12345678")


def test_smcs_code_regex_rejects_invalid():
    assert not _SMCS_CODE_RE.match("Troubleshooting Section")
    assert not _SMCS_CODE_RE.match("i123")           # too short
    assert not _SMCS_CODE_RE.match("59")             # bare page number
    assert not _SMCS_CODE_RE.match("Low Power")


def test_clean_pdf_text_collapses_spaced_chars():
    raw = ["E n g i n e M i s f i r e s"]
    cleaned = clean_pdf_text(raw)
    assert " " not in cleaned[0].replace("\n", "")


def test_clean_pdf_text_removes_running_header():
    raw = ["RENR2696-01\n59\nTroubleshooting Section\ni01234567\nLow Power\nBody text."]
    cleaned = clean_pdf_text(raw)
    assert "Troubleshooting Section" not in cleaned[0]
    assert "RENR2696-01" not in cleaned[0]


def test_chunk_by_troubleshooting_entry_basic():
    pages = [
        "i01234567\nLow Power\nProbable Causes\n1. Fuel filter blocked.\n2. Injector worn.",
        "i89012345\nEngine Misfires/Runs Rough\nProbable Causes\n1. Low compression.",
    ]
    chunks = chunk_by_troubleshooting_entry(pages)
    assert len(chunks) >= 2
    titles = [c["section_title"] for c in chunks]
    assert "Low Power" in titles
    assert "Engine Misfires/Runs Rough" in titles


def test_chunk_multiline_title_joined():
    pages = ["i01234567\nCan Not Reach Top Engine\nRPM\nProbable Causes\n1. Restriction."]
    chunks = chunk_by_troubleshooting_entry(pages)
    assert chunks[0]["section_title"] == "Can Not Reach Top Engine RPM"


def test_chunk_source_field():
    pages = ["i01234567\nLow Power\nProbable Causes\n1. Blocked air filter."]
    chunks = chunk_by_troubleshooting_entry(pages)
    assert chunks[0]["source"] == "Perkins 1104E/1106E Troubleshooting Manual"


def test_chunk_text_includes_title():
    pages = ["i01234567\nLow Power\nCheck the fuel system for restrictions."]
    chunks = chunk_by_troubleshooting_entry(pages)
    assert "Low Power" in chunks[0]["text"]
