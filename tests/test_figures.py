"""Tests for manual figure extraction + matching (diagrams attached to answers).

Pure-logic and schema tests run always. Tests that need the generated artifacts
(`python -m src.rag.figures`) skip cleanly when those are absent, mirroring how the
RAG tests treat a possibly-missing store.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.rag.figures import (
    _caption_key,
    _parse_page_captions,
    _ref_from_fig,
    figures_for_sections,
    match_figures,
    search_figures,
)
from src.rag.ingest import assign_sections_to_pages

# ── Synthetic fixtures ────────────────────────────────────────────────────────

_INDEX = [
    {
        "graphic_id": "g001",
        "illustration_no": 1,
        "caption": "Schematic for the fuel injection pump",
        "section_title": "Engine Wiring",
        "page": 25,
        "image_file": "g001.jpg",
    },
    {
        "graphic_id": "g002",
        "illustration_no": 2,
        "caption": "Typical sensor locations",
        "section_title": "Sensors and Electrical",
        "page": 19,
        "image_file": "g002.jpg",
    },
    {
        "graphic_id": "g003",
        "illustration_no": 3,
        "caption": "Oil pressure map",
        "section_title": "Engine Wiring",
        "page": 88,
        "image_file": "g003.jpg",
    },
]

_PAGE_TEXT = """RENR2696-01
61
Troubleshooting Section
g00908788
Illustration 1
Schematic for the fuel injection pump and ECM
power supply
Some following body text that is not a caption.
"""


# ── Caption parsing ───────────────────────────────────────────────────────────


def test_parse_page_captions_extracts_gid_and_caption():
    entries = _parse_page_captions(_PAGE_TEXT)
    assert len(entries) == 1
    e = entries[0]
    assert e["graphic_id"] == "g00908788"
    assert e["illustration_no"] == 1
    assert "fuel injection pump and ECM" in e["caption"]


def test_parse_page_captions_handles_no_figures():
    assert _parse_page_captions("Just some prose with no illustrations.") == []


# ── Section-link lookup ───────────────────────────────────────────────────────


def test_figures_for_sections_returns_matches():
    out = figures_for_sections(["Sensors and Electrical"], _INDEX, limit=5)
    assert len(out) == 1
    assert out[0]["graphic_id"] == "g002"
    assert out[0]["image_url"] == "/static/figures/g002.jpg"


def test_figures_for_sections_respects_limit():
    out = figures_for_sections(["Engine Wiring"], _INDEX, limit=1)
    assert len(out) == 1  # section has two figures, capped to one


def test_figures_for_sections_unknown_section_is_empty():
    assert figures_for_sections(["Nonexistent Section"], _INDEX) == []


# ── Semantic search (mocked store) ────────────────────────────────────────────


def _mock_store(metas, dists):
    store = MagicMock()
    store.query.return_value = {"metadatas": [metas], "distances": [dists]}
    return store


def test_search_figures_filters_below_threshold():
    store = _mock_store(
        [_INDEX[0], _INDEX[1]],
        [0.1, 0.9],  # similarities 0.9 and 0.1 → only the first clears 0.35
    )
    out = search_figures("fuel pump schematic", store, k=2, min_score=0.35)
    assert len(out) == 1
    assert out[0]["graphic_id"] == "g001"
    assert out[0]["score"] == pytest.approx(0.9, abs=1e-3)


def test_search_figures_empty_when_all_weak():
    store = _mock_store([_INDEX[0]], [0.8])  # similarity 0.2 < 0.35
    assert search_figures("unrelated", store, min_score=0.35) == []


# ── Combined matcher ──────────────────────────────────────────────────────────


def test_match_figures_dedups_semantic_and_section():
    # Semantic returns g001; section-link for "Engine Wiring" also contains g001 — no dup.
    store = _mock_store([_INDEX[0]], [0.1])
    out = match_figures("fuel pump", ["Engine Wiring"], _INDEX, store=store, limit=5)
    ids = [f["graphic_id"] for f in out]
    assert ids.count("g001") == 1
    assert "g003" in ids  # the other Engine Wiring figure is added via section-link


def test_match_figures_dedups_same_graphic_across_pages():
    # Same diagram rendered on two consecutive pages: same graphic_id, different
    # image_file. Must collapse to a single figure, not show as a duplicate.
    p189 = {**_INDEX[0], "page": 189, "image_file": "g001_p189.jpg"}
    p190 = {**_INDEX[0], "page": 190, "image_file": "g001_p190.jpg"}
    store = _mock_store([p189, p190], [0.1, 0.12])  # both clear the 0.35 floor
    out = match_figures("fuel pump schematic", [], _INDEX, store=store, limit=5)
    assert [f["graphic_id"] for f in out] == ["g001"]


def test_match_figures_respects_limit():
    store = _mock_store([_INDEX[0]], [0.1])
    out = match_figures("fuel pump", ["Engine Wiring"], _INDEX, store=store, limit=1)
    assert len(out) == 1


def test_caption_key_collapses_filler_but_keeps_distinguishers():
    # Slightly different wording for the SAME schematic → identical fingerprint.
    assert _caption_key("Schematic for the fuel injection pump and ECM power supply") == _caption_key(
        "Schematic for the fuel injection pump and the ECM power supply"
    )
    # Genuinely different diagrams (left vs right) must NOT collapse.
    assert _caption_key("1104 typical example of left side sensor locations") != _caption_key(
        "1104 typical example of right side sensor locations"
    )
    # Empty caption fingerprints to "" so uncaptioned figures never merge by caption.
    assert _caption_key("") == ""


def test_match_figures_collapses_near_identical_captions():
    # Same schematic reused across sections: different graphic_id, caption differs
    # only by a filler word. With limit > 1 these must collapse to one figure so
    # we show distinct diagrams, not near-identical revisions.
    a = {**_INDEX[0], "graphic_id": "g010", "image_file": "g010.jpg",
         "caption": "Schematic for the fuel injection pump and ECM power supply"}
    b = {**_INDEX[0], "graphic_id": "g011", "image_file": "g011.jpg",
         "caption": "Schematic for the fuel injection pump and the ECM power supply"}
    store = _mock_store([a, b], [0.1, 0.12])  # both clear the 0.35 floor
    out = match_figures("fuel pump schematic", [], _INDEX, store=store, limit=3)
    assert len(out) == 1
    assert out[0]["graphic_id"] == "g010"  # the higher-scored one is kept


def test_match_figures_no_store_uses_section_only():
    out = match_figures("anything", ["Sensors and Electrical"], _INDEX, store=None)
    assert [f["graphic_id"] for f in out] == ["g002"]


def test_match_figures_empty_when_nothing_confident():
    assert match_figures("", [], _INDEX, store=None) == []


def test_ref_from_fig_shapes_url_and_score():
    ref = _ref_from_fig(_INDEX[0], score=0.77)
    assert ref["image_url"] == "/static/figures/g001.jpg"
    assert ref["score"] == 0.77
    assert _ref_from_fig(_INDEX[0])["score"] is None


# ── Page→section mapping (shared helper) ──────────────────────────────────────


def test_assign_sections_to_pages_tracks_active_section():
    pages = [
        "i01798135\nLow Power/Poor or No Response to Throttle\nProbable Cause:\nbody",
        "more body for the same section on the next page",
        "i01798200\nEngine Misfires, Runs Rough\nRecommended Action:\nbody",
    ]
    titles = assign_sections_to_pages(pages)
    assert "Low Power" in titles[0]
    assert "Low Power" in titles[1]  # carried forward (no new section on page 2)
    assert "Misfires" in titles[2]


# ── Schema defaults ───────────────────────────────────────────────────────────


def test_response_schemas_default_figures_empty():
    from src.api.schemas import AskResponse, DiagnosisResult

    assert AskResponse(answer="x").figures == []
    diag = DiagnosisResult(
        fault_type="Normal",
        confidence=0.9,
        severity=0.0,
        urgency="NONE",
        repair_summary="ok",
        sources=[],
    )
    assert diag.figures == []


# ── Generated-artifact integrity (skips when not built) ───────────────────────

_REPO = Path(__file__).resolve().parents[1]
_INDEX_PATH = _REPO / "data" / "manual" / "figures_index.json"
_FIGURES_DIR = _REPO / "src" / "api" / "static" / "figures"


@pytest.mark.skipif(
    not _INDEX_PATH.exists(), reason="figures not built (run python -m src.rag.figures)"
)
def test_built_index_images_exist_on_disk():
    index = json.loads(_INDEX_PATH.read_text(encoding="utf-8"))
    assert len(index) > 0
    for fig in index:
        assert (_FIGURES_DIR / fig["image_file"]).exists(), f"missing {fig['image_file']}"
        assert fig["section_title"]  # every figure is attributed to a section
