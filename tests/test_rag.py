import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.rag.generate import build_repair_prompt
from src.rag.ingest import chunk_by_troubleshooting_entry
from src.rag.retrieve import (
    build_bm25_index,
    load_fault_section_map,
    reciprocal_rank_fusion,
    retrieve,
    retrieve_bm25,
    retrieve_for_fault,
    retrieve_hybrid,
    sections_for_fault,
)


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
    # General knowledge is allowed, but only if labelled — never fabricated and
    # attributed to the manual.
    assert "Never fabricate" in prompt
    assert "[General knowledge]" in prompt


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

    chunks = [{"section_title": "Low Power", "text": "Check fuel filter."}]
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
            generate_repair_summary("Fuel", 20.0, chunks)


def test_generate_repair_summary_raises_on_empty_chunks():
    """Calling generate with no chunks violates the cardinal no-invention rule."""
    from src.rag.generate import generate_repair_summary

    with pytest.raises(ValueError, match="No manual sections retrieved"):
        generate_repair_summary("Fuel", 20.0, [])


# ── Multi-provider fallback ───────────────────────────────────────────────────

_CHUNKS = [{"section_title": "Low Power", "text": "Check fuel filter."}]


def test_generate_uses_anthropic_first():
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="From Claude [Low Power]")]
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b"}):
        with (
            patch("anthropic.Anthropic") as mock_cls,
            patch("src.rag.generate._generate_with_openai") as mock_openai,
        ):
            mock_cls.return_value.messages.create.return_value = mock_response
            from src.rag.generate import generate_repair_summary

            result = generate_repair_summary("Fuel", 20.0, _CHUNKS)
    assert result["provider"] == "anthropic"
    assert "From Claude" in result["repair_summary"]
    mock_openai.assert_not_called()


def test_generate_falls_back_to_openai_when_anthropic_fails():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b"}):
        with (
            patch(
                "src.rag.generate._generate_with_anthropic",
                side_effect=RuntimeError("anthropic down"),
            ),
            patch("src.rag.generate._generate_with_openai", return_value="From OpenAI [Low Power]"),
        ):
            from src.rag.generate import generate_repair_summary

            result = generate_repair_summary("Fuel", 20.0, _CHUNKS)
    assert result["provider"] == "openai"
    assert "From OpenAI" in result["repair_summary"]


def test_generate_raises_when_all_providers_fail():
    from src.rag.generate import generate_repair_summary

    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b"}):
        with (
            patch("src.rag.generate._generate_with_anthropic", side_effect=RuntimeError("a down")),
            patch("src.rag.generate._generate_with_openai", side_effect=RuntimeError("o down")),
        ):
            with pytest.raises(RuntimeError, match="All LLM providers failed"):
                generate_repair_summary("Fuel", 20.0, _CHUNKS)


def test_generate_raises_environmenterror_when_all_credentials_rejected():
    """A rejected/expired key is a config error → EnvironmentError, not a 502 RuntimeError.

    Regression: an invalid ANTHROPIC_API_KEY used to surface as the misleading
    "temporarily unavailable — please retry" 502. It must now map to the
    "contact an administrator" 503 path (EnvironmentError) instead.
    """
    from src.rag.generate import generate_repair_summary

    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b"}):
        with (
            patch("src.rag.generate._generate_with_anthropic", side_effect=EnvironmentError("rejected")),
            patch("src.rag.generate._generate_with_openai", side_effect=EnvironmentError("rejected")),
        ):
            with pytest.raises(EnvironmentError, match="rejected their credentials"):
                generate_repair_summary("Fuel", 20.0, _CHUNKS)


def test_generate_raises_runtimeerror_when_any_failure_is_transient():
    """A mix of config + transient failure stays a RuntimeError (502, retryable)."""
    from src.rag.generate import generate_repair_summary

    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b"}):
        with (
            patch("src.rag.generate._generate_with_anthropic", side_effect=EnvironmentError("rejected")),
            patch("src.rag.generate._generate_with_openai", side_effect=RuntimeError("rate limit")),
        ):
            with pytest.raises(RuntimeError, match="All LLM providers failed"):
                generate_repair_summary("Fuel", 20.0, _CHUNKS)


def test_generate_answer_falls_back_to_openai():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b"}):
        with (
            patch("src.rag.generate._generate_with_anthropic", side_effect=RuntimeError("down")),
            patch("src.rag.generate._generate_with_openai", return_value="OpenAI answer"),
        ):
            from src.rag.generate import generate_answer

            result = generate_answer("How do I check compression?", _CHUNKS)
    assert result["provider"] == "openai"
    assert result["answer"] == "OpenAI answer"


def test_retrieve_for_fault_normal_returns_empty():
    """Normal fault must not trigger any retrieval."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "fault_section_map.json")
        with open(path, "w") as f:
            json.dump({"Normal": None, "Fuel": ["Low Power"]}, f)
        fault_map = load_fault_section_map(path)
        mock_store = MagicMock()
        result = retrieve_for_fault("Normal", fault_map, mock_store, k=5)
        assert result == []
        mock_store.query.assert_not_called()


_SYNTHETIC_MANUAL = """Some preamble text.

i01798135
Low Power/Poor or No Response to Throttle
SMCS Code: 1000

Probable Cause:
Recommended Action:
1. Check the fuel filter.
2. Inspect the turbocharger.

i01798200
Engine Misfires, Runs Rough
SMCS Code: 1000

Probable Cause:
Recommended Action:
1. Check cylinder compression.
"""


def test_chunk_by_troubleshooting_entry_finds_sections():
    chunks = chunk_by_troubleshooting_entry([_SYNTHETIC_MANUAL])
    titles = [c["section_title"] for c in chunks]
    assert any("Low Power" in t for t in titles), f"Expected 'Low Power' in {titles}"
    assert any("Misfires" in t for t in titles), f"Expected 'Misfires' in {titles}"


def test_chunk_body_is_included():
    chunks = chunk_by_troubleshooting_entry([_SYNTHETIC_MANUAL])
    low_power = next((c for c in chunks if "Low Power" in c["section_title"]), None)
    assert low_power is not None
    assert "fuel filter" in low_power["text"].lower()


def test_chunk_includes_section_title_in_text():
    chunks = chunk_by_troubleshooting_entry([_SYNTHETIC_MANUAL])
    for c in chunks:
        assert c["section_title"] in c["text"], "Section title must appear in chunk text"


def test_chunk_source_label():
    chunks = chunk_by_troubleshooting_entry([_SYNTHETIC_MANUAL])
    for c in chunks:
        assert "Perkins" in c["source"]


# ── Hybrid retrieval tests ────────────────────────────────────────────────────

_SAMPLE_CHUNKS = [
    {
        "text": "Check fuel injectors for blockage and clean them thoroughly.",
        "section_title": "Fuel Injector Check",
        "source": "Perkins Manual",
        "score": 0.9,
    },
    {
        "text": "Inspect air filter and intake manifold for restrictions.",
        "section_title": "Intake Inspection",
        "source": "Perkins Manual",
        "score": 0.7,
    },
    {
        "text": "Measure compression pressure in each cylinder using gauge.",
        "section_title": "Compression Test",
        "source": "Perkins Manual",
        "score": 0.5,
    },
    {
        "text": "Low power may indicate worn piston rings or cylinder damage.",
        "section_title": "Low Power Diagnosis",
        "source": "Perkins Manual",
        "score": 0.4,
    },
    {
        "text": "Engine knock can be caused by incorrect fuel or timing issues.",
        "section_title": "Engine Knock",
        "source": "Perkins Manual",
        "score": 0.3,
    },
]


def test_build_bm25_index_returns_index():
    index = build_bm25_index(_SAMPLE_CHUNKS)
    assert index is not None
    # BM25Okapi has get_scores method
    scores = index.get_scores(["fuel", "injector"])
    assert len(scores) == len(_SAMPLE_CHUNKS)


def test_retrieve_bm25_returns_top_k():
    index = build_bm25_index(_SAMPLE_CHUNKS)
    results = retrieve_bm25("fuel injection problem", _SAMPLE_CHUNKS, index, k=3)
    assert len(results) == 3
    # Fuel injector chunk should rank highly for this query
    titles = [r["section_title"] for r in results]
    assert "Fuel Injector Check" in titles


def test_retrieve_bm25_scores_are_normalized():
    index = build_bm25_index(_SAMPLE_CHUNKS)
    results = retrieve_bm25("compression cylinder pressure", _SAMPLE_CHUNKS, index, k=5)
    for r in results:
        assert 0.0 <= r["score"] <= 1.0


def test_reciprocal_rank_fusion_merges_lists():
    list_a = [
        {"section_title": "A", "text": "a", "score": 0.9},
        {"section_title": "B", "text": "b", "score": 0.7},
    ]
    list_b = [
        {"section_title": "B", "text": "b", "score": 0.8},
        {"section_title": "C", "text": "c", "score": 0.6},
    ]
    merged = reciprocal_rank_fusion([list_a, list_b])
    # "B" appears in both lists — should be ranked highest
    assert merged[0]["section_title"] == "B"
    titles = [r["section_title"] for r in merged]
    assert "A" in titles
    assert "C" in titles


def test_rrf_scores_are_positive():
    list_a = [{"section_title": "X", "text": "x", "score": 1.0}]
    merged = reciprocal_rank_fusion([list_a])
    assert merged[0]["score"] > 0


def test_retrieve_hybrid_returns_k_results():
    mock_store = MagicMock()
    mock_store.query.return_value = {
        "documents": [[c["text"] for c in _SAMPLE_CHUNKS]],
        "metadatas": [
            [{"section_title": c["section_title"], "source": c["source"]} for c in _SAMPLE_CHUNKS]
        ],
        "distances": [[0.1, 0.3, 0.5, 0.7, 0.9]],
    }
    index = build_bm25_index(_SAMPLE_CHUNKS)
    results = retrieve_hybrid("fuel low power", mock_store, index, _SAMPLE_CHUNKS, k=3)
    assert len(results) == 3
    for r in results:
        assert "section_title" in r
        assert "score" in r


# ── Cohere reranking ──────────────────────────────────────────────────────────

import sys

_RERANK_CHUNKS = [
    {"text": "a", "section_title": "A"},
    {"text": "b", "section_title": "B"},
    {"text": "c", "section_title": "C"},
]


def test_rerank_disabled_returns_unchanged():
    from src.rag.retrieve import rerank_chunks

    with patch.dict(os.environ, {"RERANK_ENABLED": "false"}):
        out = rerank_chunks("query", _RERANK_CHUNKS, top_n=2)
    assert out == _RERANK_CHUNKS  # untouched when disabled


def test_rerank_no_api_key_returns_unchanged():
    from src.rag.retrieve import rerank_chunks

    with patch.dict(os.environ, {"RERANK_ENABLED": "true"}):
        os.environ.pop("COHERE_API_KEY", None)
        out = rerank_chunks("query", _RERANK_CHUNKS)
    assert out == _RERANK_CHUNKS


def test_rerank_reorders_chunks_with_mock_cohere():
    mock_cohere = MagicMock()
    mock_cohere.Client.return_value.rerank.return_value = MagicMock(
        results=[MagicMock(index=2, relevance_score=0.9), MagicMock(index=0, relevance_score=0.4)]
    )
    with (
        patch.dict(sys.modules, {"cohere": mock_cohere}),
        patch.dict(os.environ, {"RERANK_ENABLED": "true", "COHERE_API_KEY": "x"}),
    ):
        from src.rag.retrieve import rerank_chunks

        out = rerank_chunks("query", _RERANK_CHUNKS, top_n=2)
    assert len(out) == 2
    assert out[0]["section_title"] == "C"  # cohere put index 2 first
    assert out[1]["section_title"] == "A"
    assert out[0]["rerank_score"] == 0.9


def test_rerank_api_failure_returns_original_order():
    mock_cohere = MagicMock()
    mock_cohere.Client.return_value.rerank.side_effect = RuntimeError("cohere down")
    with (
        patch.dict(sys.modules, {"cohere": mock_cohere}),
        patch.dict(os.environ, {"RERANK_ENABLED": "true", "COHERE_API_KEY": "x"}),
    ):
        from src.rag.retrieve import rerank_chunks

        out = rerank_chunks("query", _RERANK_CHUNKS, top_n=2)
    assert out == _RERANK_CHUNKS  # fail-soft


def test_retrieve_for_fault_applies_rerank_when_enabled():
    fault_map = {"Fuel": ["Low Power"]}
    mock_store = MagicMock()
    mock_store.query.return_value = {
        "documents": [["d1", "d2", "d3"]],
        "metadatas": [[{"section_title": "S1"}, {"section_title": "S2"}, {"section_title": "S3"}]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    with (
        patch.dict(os.environ, {"RERANK_ENABLED": "true", "COHERE_API_KEY": "x"}),
        patch(
            "src.rag.retrieve.rerank_chunks", return_value=[{"section_title": "S3"}]
        ) as mock_rerank,
    ):
        out = retrieve_for_fault("Fuel", fault_map, mock_store, k=1)
    mock_rerank.assert_called_once()
    assert out[0]["section_title"] == "S3"
