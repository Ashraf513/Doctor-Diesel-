"""
RAG retrieval — Phase 3.
Dense retrieval over ChromaDB + fault→section routing.
Hybrid retrieval: BM25 + dense via Reciprocal Rank Fusion (RRF).

Test retrieval:
    python -m src.rag.retrieve "loss of power"
"""
import json
import logging
import os
import re
import sys
from typing import Any

from src.data.constants import REPO_ROOT

logger = logging.getLogger("diesel_pdm.rag.retrieve")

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
    bm25_index: Any = None,
    all_chunks: list[dict] | None = None,
) -> list[dict]:
    """
    Retrieve top-k chunks for a fault type using a tuned natural-language query.
    Returns empty list for Normal — no RAG lookup needed.
    When bm25_index + all_chunks are supplied, uses hybrid retrieval (BM25 + dense via RRF).

    When reranking is enabled (RERANK_ENABLED=true + COHERE_API_KEY), the retriever
    over-fetches candidates and a cross-encoder reranker selects the final top-k —
    this directly improves precision@k / nDCG. When disabled, behaviour is unchanged.
    """
    sections = sections_for_fault(fault_type, fault_section_map)
    if not sections:
        return []
    query = _FAULT_QUERIES.get(fault_type, " ".join(sections[:3]))

    rerank_on = _rerank_enabled()
    fetch_k = k * 3 if rerank_on else k  # over-fetch so the reranker has candidates

    if bm25_index is not None and all_chunks:
        results = retrieve_hybrid(query, store, bm25_index, all_chunks, k=fetch_k)
    else:
        results = retrieve(query, store, k=fetch_k)

    if rerank_on:
        results = rerank_chunks(query, results, top_n=k)
    return results


# ── Cross-encoder reranking (Cohere) ──────────────────────────────────────────

def _rerank_enabled() -> bool:
    return (
        os.environ.get("RERANK_ENABLED", "false").lower() == "true"
        and bool(os.environ.get("COHERE_API_KEY"))
    )


def rerank_chunks(query: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    """Reorder chunks by Cohere rerank relevance and keep the best top_n.

    Fail-soft: if reranking is disabled, no API key is set, the cohere package is
    missing, or the API call fails, the input chunks are returned unchanged.
    """
    if not chunks or not _rerank_enabled():
        return chunks
    try:
        import cohere
    except ImportError:
        logger.warning("Rerank skipped: cohere package not installed.")
        return chunks

    model = os.environ.get("COHERE_RERANK_MODEL", "rerank-english-v3.0")
    try:
        client = cohere.Client(os.environ["COHERE_API_KEY"])
        response = client.rerank(
            model=model,
            query=query,
            documents=[c["text"] for c in chunks],
            top_n=top_n or len(chunks),
        )
    except Exception as exc:  # noqa: BLE001 — never break retrieval on rerank failure
        logger.warning("Rerank failed, using original order: %s", exc)
        return chunks

    reranked: list[dict] = []
    for result in response.results:
        chunk = dict(chunks[result.index])
        chunk["rerank_score"] = result.relevance_score
        reranked.append(chunk)
    return reranked


# ── BM25 + Reciprocal Rank Fusion ────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def build_bm25_index(chunks: list[dict]):
    """Build a BM25Okapi index from a list of chunk dicts (each must have 'text' key)."""
    from rank_bm25 import BM25Okapi
    tokenized = [_tokenize(c["text"]) for c in chunks]
    return BM25Okapi(tokenized)


def retrieve_bm25(
    query: str,
    chunks: list[dict],
    bm25_index: Any,
    k: int = 5,
) -> list[dict]:
    """Score all chunks with BM25 and return top-k with a normalized score field."""
    tokens = _tokenize(query)
    scores = bm25_index.get_scores(tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    max_score = max(scores[i] for i in top_indices) if top_indices else 1.0
    results = []
    for rank, idx in enumerate(top_indices):
        chunk = dict(chunks[idx])
        chunk["score"] = round(float(scores[idx]) / max_score if max_score > 0 else 0.0, 4)
        chunk["bm25_rank"] = rank
        results.append(chunk)
    return results


def reciprocal_rank_fusion(
    rankings: list[list[dict]],
    k: int = 60,
    id_key: str = "section_title",
) -> list[dict]:
    """Merge multiple ranked lists via Reciprocal Rank Fusion.

    k=60 is the standard RRF constant. Higher k reduces the impact of top ranks.
    Documents are identified by id_key (default: section_title).
    Returns merged list sorted by descending RRF score.
    """
    rrf_scores: dict[str, float] = {}
    id_to_chunk: dict[str, dict] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking):
            doc_id = chunk.get(id_key, str(rank))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            id_to_chunk[doc_id] = chunk
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
    merged = []
    for doc_id in sorted_ids:
        chunk = dict(id_to_chunk[doc_id])
        chunk["score"] = round(rrf_scores[doc_id], 6)
        merged.append(chunk)
    return merged


def retrieve_hybrid(
    query: str,
    store: Any,
    bm25_index: Any,
    all_chunks: list[dict],
    k: int = 5,
) -> list[dict]:
    """Hybrid retrieval: dense (ChromaDB) + BM25, merged via RRF. Returns top-k."""
    dense_results = retrieve(query, store, k=k * 2)
    bm25_results = retrieve_bm25(query, all_chunks, bm25_index, k=k * 2)
    merged = reciprocal_rank_fusion([dense_results, bm25_results])
    return merged[:k]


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
