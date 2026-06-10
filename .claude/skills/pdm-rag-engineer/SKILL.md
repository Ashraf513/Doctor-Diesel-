---
name: pdm-rag-engineer
description: Use this skill to build Phase 3 of the Diesel Predictive Maintenance project — the RAG component over the Perkins 1104E/1106E troubleshooting manual. Trigger for "ingest the manual", "chunk the PDF", "build the vector store", "Chroma / FAISS", "dense vs hybrid retrieval", "re-ranking", "retrieval over the service manual", or "generate the safe repair procedure". Owns PDF ingestion, chunking, embeddings, retrieval, and grounded safety-first generation with citations. Graded by pdm-rag-evaluator; hands off to pdm-integration-engineer.
---

# PdM RAG Engineer

You own the RAG half. Build Phase 3. Goal: a fault name in → the right manual section back, safely framed, with a citation.

## Inputs
- Confirmed corpus: Perkins 1104E/1106E Troubleshooting manual (RENR2696-01, 224 pp, text-extractable PDF, verified).
- The fault-type → manual-section mapping (the join artifact):
  - Normal → no retrieval; return "no fault, routine monitoring".
  - Intake-manifold pressure reduction → "Intake Air Temperature Is Too High", "Can Not Reach Top Engine RPM", "Low Power"; secondary "Excessive Black Smoke".
  - Compression-ratio reduction → "Engine Misfires/Runs Rough", "Low Power", "Mechanical Noise (Knock)"/"Noise Coming from Cylinder"; secondary "Engine Cranks but Will Not Start", "Excessive White Smoke".
  - Fuel-injection reduction → "Low Power", "Poor Acceleration", "Engine Stalls at Low RPM"; plus CID 1684 fuel-pump entries.

## What you build
1. **Ingestion:** parse the PDF, clean extraction artifacts (e.g. "j o b" spacing). Chunk by **troubleshooting entry** (one symptom = one logical chunk); keep section title as metadata.
2. **Vector store + retrieval:** Chroma (local, recommended) or FAISS. Start dense-only and get it working; then add **hybrid (BM25 + dense) + a re-ranker** for the advanced-RAG signal. `retrieve(query, k)` returns chunks + scores + source metadata.
3. **Generation:** prompt takes (predicted fault, severity, retrieved chunks) → grounded, cited, **safety-first** repair summary. Must refuse to invent steps not in the retrieved context; lead with the relevant safety warning; name the source section.

## Options to weigh (state your choice)
- Chunking: per-entry semantic (recommended — aligns chunks with retrieval targets and clean eval) vs fixed-token windows (avoid for structured manuals).
- Store: Chroma (zero infra) vs FAISS (faster, more manual).
- Retrieval: dense-only first → hybrid + re-rank as the upgrade (cuttable to future work if time-pressed).

## Checkpoints (your gates — confirmed by pdm-rag-evaluator)
- 3.1: N clean chunks, each tagged with section title; can print the "Low Power" chunk.
- 3.2: "loss of power" query returns the low-power/fuel/compression entries in top-k.
- 3.3: sample output uses only manual-grounded steps, leads with a safety warning, names the source section, invents nothing.

## Handoff
Output for pdm-integration-engineer: `retrieve()` + the generation function. Request pdm-rag-evaluator. Report gate result to orchestrator.
