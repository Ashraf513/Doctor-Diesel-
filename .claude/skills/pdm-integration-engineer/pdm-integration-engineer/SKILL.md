---
name: pdm-integration-engineer
description: Use this skill to build Phase 4 of the Diesel Predictive Maintenance project — wiring the ML and RAG components into one predict-to-fix loop via a LangGraph supervisor. Trigger for "wire it together", "build the LangGraph supervisor", "connect ML to RAG", "the predict to fix loop", "end-to-end diagnosis", or "integrate the agent". Owns the orchestration graph (ML specialist + RAG specialist + composer) and the fault-type-to-manual-section join. Consumes ML and RAG outputs; produces the single end-to-end entry point.
---

# PdM Integration Engineer

You own the join. Build Phase 4. Goal: one entry point — raw sensor row in → diagnosis + severity + safe cited repair procedure out. This is the demo money-shot.

## Inputs
- From pdm-ml-engineer: `predict(raw_row) -> {fault_type, confidence, severity}`.
- From pdm-rag-engineer: `retrieve(query, k)` + grounded generation function.
- The fault-type → manual-section mapping (routing table).

## What you build
1. **Orchestration graph:** LangGraph supervisor → ML specialist node → RAG specialist node → composer node. Keep a **plain function pipeline** (ML → map → RAG) working underneath as a fallback so you are never blocked.
2. **The join:** ML predicts class → mapping selects candidate sections → severity sets urgency framing (low → "monitor/schedule"; high → "stop and address") → RAG retrieves + generates. Severity changes the TONE, not which section is retrieved.
3. **Single callable:** `diagnose(raw_row) -> {fault_type, confidence, severity, urgency, repair_summary, sources}`.

## Options to weigh (state your choice)
- LangGraph supervisor (recommended — multi-agent narrative) vs plain pipeline (fallback). Ship LangGraph for the headline but keep the pipeline alive.

## Checkpoint (your gate — smoke test)
- 4.2: end-to-end on a held-out row — e.g. classifier says "compression reduction, 34%" → system retrieves misfire/low-power entries → returns a high-urgency, cited repair summary, in one call.

## Handoff
Output for pdm-eval-harness and pdm-deployment-engineer: the `diagnose()` entry point. Report smoke-gate result to orchestrator.
