"""
RAGAS evaluation — Phase 5 supplement.
Industry-standard 0-1 RAG metrics to complement the custom LLM-as-judge section.

Metrics evaluated:
  Faithfulness      — every claim in the response is grounded in retrieved context
  AnswerRelevancy   — response addresses the fault query
  ContextPrecision  — relevant chunks are ranked higher in retrieval
  ContextRecall     — retrieved context covers the ground-truth sections

Pre-conditions (same as retrieval eval):
  pip install ragas langchain-anthropic fastembed
  python -m src.rag.ingest          # build the RAG store
  ANTHROPIC_API_KEY set in .env
"""

import os
import sys
import types
from pathlib import Path

# ragas ≤0.2.x imports ChatVertexAI from langchain_community.chat_models.vertexai,
# which was removed in langchain-community 0.2+. Stub it out before ragas loads.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _stub = types.ModuleType("langchain_community.chat_models.vertexai")
    _stub.ChatVertexAI = object  # type: ignore[attr-defined]
    sys.modules["langchain_community.chat_models.vertexai"] = _stub

_EVAL_SEVERITY = 30.0  # representative severity % used when generating summaries


def run_ragas_evaluation() -> dict:
    """
    Build one SingleTurnSample per non-Normal fault type then evaluate with
    Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall (RAGAS 0.2+).

    Self-contained: loads RAG store and fault map internally so it follows the
    same pattern as the other eval sections.
    Returns {"status": "SKIP — ..."} when any pre-condition is unmet.
    """
    try:
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError:
        return {
            "status": "SKIP — ragas not installed",
            "hint": "pip install ragas langchain-anthropic fastembed",
        }

    try:
        from langchain_anthropic import ChatAnthropic
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError:
        return {
            "status": "SKIP — langchain-anthropic not installed",
            "hint": "pip install langchain-anthropic",
        }

    from src.data.constants import REPO_ROOT
    from src.rag.generate import generate_repair_summary
    from src.rag.ingest import load_chroma_store
    from src.rag.retrieve import _FAULT_QUERIES, load_fault_section_map, retrieve_for_fault

    store_dir = str(REPO_ROOT / "rag_store")
    map_path = str(REPO_ROOT / "data" / "fault_section_map.json")

    if not Path(store_dir).exists():
        return {
            "status": "SKIP — RAG store not built",
            "hint": "Run: python -m src.rag.ingest",
        }

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {"status": "SKIP — ANTHROPIC_API_KEY not set"}

    store = load_chroma_store(store_dir)
    fault_map = load_fault_section_map(map_path)

    # Use Claude Haiku as the RAGAS judge LLM — cost-efficient for eval
    llm = LangchainLLMWrapper(ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=api_key))
    # AnswerRelevancy needs an embeddings model. Reuse the same local
    # all-MiniLM-L6-v2 model the RAG store uses so RAGAS does not fall back
    # to OpenAI embeddings (which would require OPENAI_API_KEY).
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    samples: list = []
    per_sample_meta: list[dict] = []

    for fault_type, gt_sections in fault_map.items():
        if gt_sections is None:
            continue

        query = _FAULT_QUERIES.get(fault_type, fault_type)
        chunks = retrieve_for_fault(fault_type, fault_map, store, k=5)
        if not chunks:
            continue

        try:
            rag = generate_repair_summary(fault_type, _EVAL_SEVERITY, chunks)
        except Exception as exc:
            print(
                f"[ragas_eval] WARNING: generation failed for {fault_type}: {exc}", file=sys.stderr
            )
            continue

        # Ground truth: GT section titles joined as a reference answer
        reference = ". ".join(gt_sections)
        samples.append(
            SingleTurnSample(
                user_input=query,
                retrieved_contexts=[c["text"] for c in chunks],
                response=rag["repair_summary"],
                reference=reference,
            )
        )
        per_sample_meta.append({"fault_type": fault_type, "n_chunks": len(chunks)})

    if not samples:
        return {
            "status": "SKIP — generation failed for all fault types (check ANTHROPIC_API_KEY and RAG store)"
        }

    dataset = EvaluationDataset(samples=samples)
    result = evaluate(dataset, metrics=metrics, llm=llm, embeddings=embeddings)

    import math

    _METRIC_KEYS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    scores: dict = {}
    for key in _METRIC_KEYS:
        try:
            val = result[key]
            # ragas 0.4.x returns a per-sample list per metric; average it.
            if isinstance(val, (list, tuple)):
                nums = [float(v) for v in val if v is not None and not math.isnan(float(v))]
                scores[key] = round(sum(nums) / len(nums), 4) if nums else None
            else:
                scores[key] = round(float(val), 4)
        except (KeyError, TypeError, ValueError):
            scores[key] = None

    # Attach per-sample breakdown when the result DataFrame is available
    try:
        df = result.to_pandas()
        for i, row_meta in enumerate(per_sample_meta):
            if i < len(df):
                for key in _METRIC_KEYS:
                    if key in df.columns:
                        row_meta[key] = round(float(df.iloc[i][key]), 4)
    except Exception:
        pass

    return {
        **scores,
        "n_samples": len(samples),
        "per_sample": per_sample_meta,
        "scale": "0–1 (RAGAS: 1.0 = perfect)",
    }
