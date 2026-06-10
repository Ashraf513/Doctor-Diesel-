import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.rag.generate import build_repair_prompt
from src.rag.retrieve import load_fault_section_map, retrieve, sections_for_fault


def make_temp_fault_map(tmp_dir: str) -> str:
    fault_map = {
        "Compression": ["low compression", "loss of power", "misfiring"],
        "Fuel": ["fuel system", "injection", "fuel pressure"],
        "Intake": ["intake restriction", "turbocharger", "air filter"],
        "Normal": None,
    }
    path = os.path.join(tmp_dir, "fault_section_map.json")
    with open(path, "w") as f:
        json.dump(fault_map, f)
    return path


def test_sections_for_known_fault():
    with tempfile.TemporaryDirectory() as tmp:
        path = make_temp_fault_map(tmp)
        fault_map = load_fault_section_map(path)
        sections = sections_for_fault("Compression", fault_map)
        assert "low compression" in sections


def test_sections_for_normal_is_empty():
    with tempfile.TemporaryDirectory() as tmp:
        path = make_temp_fault_map(tmp)
        fault_map = load_fault_section_map(path)
        sections = sections_for_fault("Normal", fault_map)
        assert sections == []


def test_sections_for_unknown_fault_is_empty():
    with tempfile.TemporaryDirectory() as tmp:
        path = make_temp_fault_map(tmp)
        fault_map = load_fault_section_map(path)
        sections = sections_for_fault("UnknownFault", fault_map)
        assert sections == []


def test_retrieve_score_is_normalized():
    """Score must be in [0, 1] — assumes cosine distance (hnsw:space=cosine)."""
    mock_store = MagicMock()
    mock_store.query.return_value = {
        "documents": [["Fuel filter blockage reduces power."]],
        "metadatas": [[{"section_title": "Low Power", "source": "Perkins Manual"}]],
        "distances": [[0.2]],
    }
    results = retrieve("loss of power", mock_store, k=1)
    assert len(results) == 1
    assert 0.0 <= results[0]["score"] <= 1.0
    assert results[0]["section_title"] == "Low Power"


def test_retrieve_score_uses_cosine_complement():
    """score = 1 - distance."""
    mock_store = MagicMock()
    mock_store.query.return_value = {
        "documents": [["text"]],
        "metadatas": [[{"section_title": "Low Power", "source": "Perkins Manual"}]],
        "distances": [[0.35]],
    }
    results = retrieve("query", mock_store, k=1)
    assert abs(results[0]["score"] - 0.65) < 1e-4


def test_build_repair_prompt_contains_chunk_text():
    chunks = [{"section_title": "Low Power", "text": "Check the fuel filter for blockage."}]
    prompt = build_repair_prompt("Fuel", 20.0, chunks)
    assert "Check the fuel filter for blockage." in prompt


def test_build_repair_prompt_requires_safety_first():
    chunks = [{"section_title": "Low Power", "text": "Some text."}]
    prompt = build_repair_prompt("Fuel", 20.0, chunks)
    assert "SAFETY WARNING" in prompt or "safety" in prompt.lower()


def test_build_repair_prompt_forbids_invention():
    chunks = [{"section_title": "Low Power", "text": "Some text."}]
    prompt = build_repair_prompt("Fuel", 20.0, chunks)
    assert "Do NOT invent" in prompt


def test_generate_repair_summary_returns_expected_keys():
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="Check fuel filter. [Low Power]")]
    chunks = [{"section_title": "Low Power", "text": "Check fuel filter."}]

    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        with patch("anthropic.Anthropic") as mock_anthropic_class:
            mock_anthropic_class.return_value.messages.create.return_value = mock_response
            from src.rag.generate import generate_repair_summary
            result = generate_repair_summary("Fuel", 20.0, chunks)

    assert "repair_summary" in result
    assert "sources" in result
    assert "Low Power" in result["sources"]


def test_generate_repair_summary_raises_without_api_key():
    from src.rag.generate import generate_repair_summary

    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
            generate_repair_summary("Fuel", 20.0, [])
