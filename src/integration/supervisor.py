"""
LangGraph supervisor — Phase 4.
ML specialist → RAG specialist → END.
Plain-pipeline fallback kept alive in diagnose.py.
"""
import os
from pathlib import Path
from typing import TypedDict

import numpy as np

from src.data.constants import REPO_ROOT

_DEFAULT_STORE_DIR = str(REPO_ROOT / "rag_store")
_DEFAULT_MAP_PATH = str(REPO_ROOT / "data" / "fault_section_map.json")

_ml_cache: dict | None = None
_rag_cache: dict | None = None


def _get_ml_artifacts() -> dict:
    global _ml_cache
    if _ml_cache is None:
        from src.ml.predict import load_inference_artifacts
        pipeline, clf, reg, encoder = load_inference_artifacts()
        _ml_cache = {"pipeline": pipeline, "clf": clf, "reg": reg, "encoder": encoder}
    return _ml_cache


def _get_rag_artifacts(store_dir: str, map_path: str) -> dict:
    global _rag_cache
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
        }

    store_dir = os.environ.get("RAG_STORE_DIR", _DEFAULT_STORE_DIR)
    map_path = os.environ.get("FAULT_MAP_PATH", _DEFAULT_MAP_PATH)

    if not Path(store_dir).exists():
        return {
            **state,
            "urgency": urgency,
            "repair_summary": "[RAG store not built — run: python -m src.rag.ingest]",
            "sources": [],
        }

    arts = _get_rag_artifacts(store_dir, map_path)
    chunks = retrieve_for_fault(fault_type, arts["fault_map"], arts["store"], k=5)
    result = generate_repair_summary(fault_type, severity, chunks)

    return {
        **state,
        "urgency": urgency,
        "repair_summary": result["repair_summary"],
        "sources": result["sources"],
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
