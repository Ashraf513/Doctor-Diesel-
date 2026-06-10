"""
RAG retrieval — Phase 3.
Dense retrieval over ChromaDB + fault→section routing.

Test retrieval:
    python -m src.rag.retrieve "loss of power"
"""
import json
import sys
from typing import Any

from src.data.constants import REPO_ROOT

_DEFAULT_STORE_DIR = str(REPO_ROOT / "rag_store")
_DEFAULT_MAP_PATH = str(REPO_ROOT / "data" / "fault_section_map.json")

# Natural-language queries tuned to each fault type — better semantic match
# than concatenating raw section titles.
_FAULT_QUERIES: dict[str, str] = {
    "Compression": "engine misfires rough running low power compression loss cylinder noise",
    "Fuel": "low power poor acceleration engine stalls fuel system injection",
    "Intake": "intake air restriction low power excessive black smoke high temperature RPM",
}


def load_fault_section_map(map_path: str) -> dict:
    """Load the fault-type → manual section mapping JSON artifact."""
    with open(map_path) as f:
        return json.load(f)


def sections_for_fault(fault_type: str, fault_section_map: dict) -> list[str]:
    """Return candidate section titles for a fault type. Empty list for Normal."""
    return fault_section_map.get(fault_type) or []


def retrieve(query: str, store: Any, k: int = 5) -> list[dict]:
    """
    Dense retrieval: return top-k chunks with scores and section metadata.
    Each result: {text, section_title, score, source}.
    Score is cosine similarity (collection uses hnsw:space=cosine so distance ∈ [0,2];
    similarity = 1 - distance).
    """
    results = store.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [
        {
            "text": doc,
            "section_title": meta.get("section_title", "Unknown"),
            "source": meta.get("source", "Perkins Manual"),
            "score": round(1.0 - dist, 4),
        }
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]


def retrieve_for_fault(
    fault_type: str,
    fault_section_map: dict,
    store: Any,
    k: int = 5,
) -> list[dict]:
    """
    Retrieve top-k chunks for a fault type using a tuned natural-language query.
    Returns empty list for Normal — no RAG lookup needed.
    """
    sections = sections_for_fault(fault_type, fault_section_map)
    if not sections:
        return []
    query = _FAULT_QUERIES.get(fault_type, " ".join(sections[:3]))
    return retrieve(query, store, k=k)


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "loss of power"

    from src.rag.ingest import load_chroma_store

    store = load_chroma_store(_DEFAULT_STORE_DIR)
    results = retrieve(query, store, k=5)

    print(f'Query: "{query}"')
    print(f"Top-{len(results)} results:")
    print()
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r['section_title']}]  score={r['score']:.4f}")
        print(f"     {r['text'][:120].strip()}")
        print()
