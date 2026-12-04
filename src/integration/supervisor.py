"""
LangGraph supervisor — Phase 4.
ML specialist → RAG specialist → END.
Plain-pipeline fallback kept alive in diagnose.py.

LangSmith tracing activates automatically when LANGSMITH_API_KEY and
LANGCHAIN_TRACING_V2=true are set in the environment (.env loaded at startup).
"""

import logging
import os
import threading
from pathlib import Path
from typing import TypedDict

import numpy as np

from src.data.constants import REPO_ROOT

# LangSmith tracing — no-op if env vars are absent
try:
    from dotenv import load_dotenv

    load_dotenv(override=False)  # real env wins over .env (audit M-4)
except ImportError:
    pass

if os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true":
    try:
        import langsmith  # noqa: F401 — imported for side-effect (registers tracer)
    except ImportError:
        pass

logger = logging.getLogger("diesel_pdm.supervisor")

_DEFAULT_STORE_DIR = str(REPO_ROOT / "rag_store")
_DEFAULT_MAP_PATH = str(REPO_ROOT / "data" / "fault_section_map.json")

_ml_cache: dict | None = None
_rag_cache: dict | None = None
_ml_lock = threading.Lock()
_rag_lock = threading.Lock()
_graph_lock = threading.Lock()


def _get_ml_artifacts() -> dict:
    global _ml_cache
    with _ml_lock:
        if _ml_cache is None:
            from src.ml.predict import load_inference_artifacts

            pipeline, clf, reg, encoder, _ = load_inference_artifacts()
            _ml_cache = {"pipeline": pipeline, "clf": clf, "reg": reg, "encoder": encoder}
    return _ml_cache


def reset_rag_cache() -> None:
    """Invalidate the cached RAG store + fault map.

    Call after the on-disk store changes (e.g. clear or re-ingest) so the next
    diagnosis reloads fresh state instead of serving the stale handle.
    """
    global _rag_cache
    with _rag_lock:
        _rag_cache = None


def _get_rag_artifacts(store_dir: str, map_path: str) -> dict:
    global _rag_cache
    with _rag_lock:
        if _rag_cache is None:
            from src.rag.ingest import load_chroma_store
            from src.rag.retrieve import load_fault_section_map

            _rag_cache = {
                "store": load_chroma_store(store_dir),
                "fault_map": load_fault_section_map(map_path),
            }
    return _rag_cache


class DiagnosisState(TypedDict):
    raw_row: list[float]
    fault_type: str
    confidence: float
    severity: float
    urgency: str
    repair_summary: str
    sources: list[str]
    retrieved_chunks: list  # top-3 chunk dicts surfaced to API callers
    structured: dict | None  # typed repair (None unless structured output enabled)
    error: str


def ml_node(state: DiagnosisState) -> DiagnosisState:
    """ML specialist: predict fault type + severity from raw feature vector."""
    from src.ml.predict import predict_fault

    arts = _get_ml_artifacts()
    raw_row = np.array(state["raw_row"], dtype=np.float32)
    prediction = predict_fault(raw_row, arts["pipeline"], arts["clf"], arts["reg"], arts["encoder"])
    return {**state, **prediction}


def rag_node(state: DiagnosisState) -> DiagnosisState:
    """RAG specialist: retrieve manual sections + generate grounded repair summary."""
    from src.integration.diagnose import determine_urgency
    from src.rag.generate import generate_repair_summary
    from src.rag.retrieve import retrieve_for_fault

    fault_type = state["fault_type"]
    severity = state["severity"]
    urgency = determine_urgency(severity, fault_type)

    if fault_type == "Normal":
        return {
            **state,
            "urgency": "NONE",
            "repair_summary": "No fault detected. Engine operating normally.",
            "sources": [],
            "retrieved_chunks": [],
        }

    store_dir = os.environ.get("RAG_STORE_DIR", _DEFAULT_STORE_DIR)
    map_path = os.environ.get("FAULT_MAP_PATH", _DEFAULT_MAP_PATH)

    if not Path(store_dir).exists():
        return {
            **state,
            "urgency": urgency,
            "repair_summary": "[RAG store not built — run: python -m src.rag.ingest]",
            "sources": [],
            "retrieved_chunks": [],
        }

    arts = _get_rag_artifacts(store_dir, map_path)
    chunks = retrieve_for_fault(fault_type, arts["fault_map"], arts["store"], k=5)

    if not chunks:
        return {
            **state,
            "urgency": urgency,
            "repair_summary": f"[No manual sections retrieved for fault '{fault_type}']",
            "sources": [],
            "retrieved_chunks": [],
        }

    try:
        result = generate_repair_summary(fault_type, severity, chunks)
    except (EnvironmentError, RuntimeError) as exc:
        # No usable LLM key, or the provider is down: still return the prediction and the retrieved manual sections.
        logger.warning("Repair summary skipped, LLM unavailable: %s", exc)
        result = {
            "repair_summary": (
                "AI summary is unavailable right now. "
                "The matching Perkins manual sections are listed below."
            ),
            "sources": list(dict.fromkeys(c["section_title"] for c in chunks)),
        }

    top3 = [
        {
            "section_title": c["section_title"],
            "excerpt": c["text"][:400].strip(),
            "score": c["score"],
            "source": c.get("source", "Perkins 1104E/1106E Troubleshooting Manual"),
        }
        for c in chunks[:3]
    ]

    return {
        **state,
        "urgency": urgency,
        "repair_summary": result["repair_summary"],
        "sources": result["sources"],
        "retrieved_chunks": top3,
        "structured": result.get("structured"),
    }


def build_supervisor_graph():
    """Compile the LangGraph supervisor: ml_node → rag_node → END."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(DiagnosisState)
    graph.add_node("ml", ml_node)
    graph.add_node("rag", rag_node)
    graph.add_edge(START, "ml")
    graph.add_edge("ml", "rag")
    graph.add_edge("rag", END)
    return graph.compile()


_supervisor_graph = None


def run_diagnosis(raw_row: np.ndarray, artifacts: dict | None = None) -> dict:
    """
    Run the LangGraph supervisor on a single raw feature row.
    Returns the same dict shape as diagnose() in diagnose.py.

    Pass pre-loaded artifacts (keys: pipeline, clf, reg, encoder, optionally
    store + fault_map) from the API lifespan to avoid re-loading from disk.
    Without artifacts the supervisor uses its own module-level lazy caches.

    LangSmith traces each invocation as a named run in the 'diesel-pdm' project
    when LANGSMITH_API_KEY + LANGCHAIN_TRACING_V2=true are set.
    """
    global _supervisor_graph, _ml_cache, _rag_cache

    # Pre-populate caches from caller-supplied artifacts so nodes don't reload.
    if artifacts is not None:
        ml_keys = ("pipeline", "clf", "reg", "encoder")
        if all(k in artifacts for k in ml_keys):
            _ml_cache = {k: artifacts[k] for k in ml_keys}
        if "store" in artifacts and "fault_map" in artifacts:
            _rag_cache = {"store": artifacts["store"], "fault_map": artifacts["fault_map"]}

    with _graph_lock:
        if _supervisor_graph is None:
            _supervisor_graph = build_supervisor_graph()

    langsmith_project = os.environ.get("LANGCHAIN_PROJECT", "diesel-pdm")
    config = {"run_name": "diesel-pdm-diagnosis", "tags": ["diagnosis", "langgraph"]}
    if os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true":
        config["metadata"] = {"project": langsmith_project}

    initial_state: DiagnosisState = {
        "raw_row": raw_row.tolist(),
        "fault_type": "",
        "confidence": 0.0,
        "severity": 0.0,
        "urgency": "",
        "repair_summary": "",
        "sources": [],
        "retrieved_chunks": [],
        "error": "",
    }
    final_state = _supervisor_graph.invoke(initial_state, config=config)
    return {
        "fault_type": final_state["fault_type"],
        "confidence": final_state["confidence"],
        "severity": final_state["severity"],
        "urgency": final_state["urgency"],
        "repair_summary": final_state["repair_summary"],
        "sources": final_state["sources"],
        "retrieved_chunks": final_state.get("retrieved_chunks", []),
        "structured": final_state.get("structured"),
    }
