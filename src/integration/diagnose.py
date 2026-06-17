"""
Main integration entry point — Phase 4.
Plain-pipeline: ML → urgency → RAG → result dict.
LangGraph supervisor is the alternate path in supervisor.py.

Smoke test:
    python -m src.integration.diagnose --row 0
"""
import os
import threading
from pathlib import Path

import numpy as np

from src.data.constants import N_FEATURES, REPO_ROOT
from src.ml.predict import load_inference_artifacts, predict_fault

_DEFAULT_STORE_DIR = str(REPO_ROOT / "rag_store")
_DEFAULT_MAP_PATH = str(REPO_ROOT / "data" / "fault_section_map.json")

_URGENCY_THRESHOLDS = {"HIGH": 35, "MEDIUM": 15}
_HIGH_RISK_FAULTS = {"Compression", "Fuel"}
# Minimum severity for risk-fault elevation. Below this, fall through to
# normal severity thresholds so a 1% Compression read isn't paged HIGH.
_RISK_FAULT_SEVERITY_FLOOR = 10.0

# Module-level lazy cache so the Chroma store + embedding model load only once,
# regardless of whether the caller supplies an artifacts dict or not.
_rag_lock = threading.Lock()
_rag_store = None
_rag_fault_map: dict | None = None


def _get_rag_artifacts(store_dir: str, map_path: str):
    global _rag_store, _rag_fault_map
    with _rag_lock:
        if _rag_store is None or _rag_fault_map is None:
            from src.rag.ingest import load_chroma_store
            from src.rag.retrieve import load_fault_section_map
            _rag_store = load_chroma_store(store_dir)
            _rag_fault_map = load_fault_section_map(map_path)
    return _rag_store, _rag_fault_map


def determine_urgency(severity: float, fault_type: str) -> str:
    """Map severity percentage + fault type to urgency level.

    Compression and Fuel faults are elevated to HIGH when severity exceeds the
    risk-fault floor. Below the floor their urgency follows normal thresholds
    so a near-zero reading does not page HIGH.
    """
    if fault_type in _HIGH_RISK_FAULTS and severity >= _RISK_FAULT_SEVERITY_FLOOR:
        return "HIGH"
    if severity > _URGENCY_THRESHOLDS["HIGH"]:
        return "HIGH"
    if severity > _URGENCY_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def diagnose(raw_row: np.ndarray, artifacts: dict | None = None) -> dict:
    """
    Full predict→fix loop: raw sensor row → diagnosis + repair guidance.
    Returns {fault_type, confidence, severity, urgency, repair_summary, sources}.

    Pass pre-loaded artifacts dict (keys: pipeline, clf, reg, encoder, and optionally
    store + fault_map) to avoid reloading on every call (used by the API layer).
    Falls back to module-level lazy cache for RAG; falls back to disk load for ML.
    Falls back to plain pipeline result if RAG store is not yet built.
    """
    if artifacts is not None:
        prediction = predict_fault(
            raw_row,
            artifacts["pipeline"],
            artifacts["clf"],
            artifacts["reg"],
            artifacts["encoder"],
        )
    else:
        pipeline, clf, reg, encoder, _ = load_inference_artifacts()
        prediction = predict_fault(raw_row, pipeline, clf, reg, encoder)

    fault_type = prediction["fault_type"]
    severity = prediction["severity"]

    if fault_type == "Normal":
        return {
            **prediction,
            "urgency": "NONE",
            "repair_summary": "No fault detected. Engine operating normally.",
            "sources": [],
            "retrieved_chunks": [],
        }

    urgency = determine_urgency(severity, fault_type)

    store_dir = os.environ.get("RAG_STORE_DIR", _DEFAULT_STORE_DIR)
    map_path = os.environ.get("FAULT_MAP_PATH", _DEFAULT_MAP_PATH)
    rag_store_ready = Path(store_dir).exists()

    if not rag_store_ready:
        return {
            **prediction,
            "urgency": urgency,
            "repair_summary": "[RAG store not built — run: python -m src.rag.ingest]",
            "sources": [],
            "retrieved_chunks": [],
        }

    from src.rag.generate import generate_repair_summary
    from src.rag.retrieve import retrieve_for_fault

    if artifacts is not None and "store" in artifacts:
        store = artifacts["store"]
        fault_map = artifacts["fault_map"]
    else:
        store, fault_map = _get_rag_artifacts(store_dir, map_path)

    chunks = retrieve_for_fault(fault_type, fault_map, store, k=5)
    if not chunks:
        return {
            **prediction,
            "urgency": urgency,
            "repair_summary": f"[No manual sections retrieved for fault '{fault_type}' — check fault_section_map.json]",
            "sources": [],
            "retrieved_chunks": [],
        }

    rag_result = generate_repair_summary(fault_type, severity, chunks)

    return {
        **prediction,
        "urgency": urgency,
        "repair_summary": rag_result["repair_summary"],
        "sources": rag_result["sources"],
        "structured": rag_result.get("structured"),
        "retrieved_chunks": [
            {
                "section_title": c["section_title"],
                "excerpt": c["text"][:400].strip(),
                "score": c["score"],
                "source": c.get("source", "Perkins 1104E/1106E Troubleshooting Manual"),
            }
            for c in chunks[:3]
        ],
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="End-to-end diagnosis smoke test")
    parser.add_argument("--row", type=int, default=0,
                        help="Row index from data/processed/splits_60dB.npz test set")
    args = parser.parse_args()

    npz_path = REPO_ROOT / "data" / "processed" / "splits_60dB.npz"
    if npz_path.exists():
        data = np.load(str(npz_path), allow_pickle=True)
        X_test = data["X_test"]
        row_idx = min(args.row, len(X_test) - 1)
        raw_row = X_test[row_idx].astype(np.float32)
        print(f"Using row {row_idx} from {npz_path} (test set size: {len(X_test)})")
    else:
        print(f"Test splits not found at {npz_path} — using zero vector. Run make_splits first.")
        raw_row = np.zeros(N_FEATURES, dtype=np.float32)

    result = diagnose(raw_row)
    print(json.dumps(result, indent=2))
