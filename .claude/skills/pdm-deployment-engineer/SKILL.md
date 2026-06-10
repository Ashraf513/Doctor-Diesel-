---
name: pdm-deployment-engineer
description: Use this skill to build Phase 6 of the Diesel Predictive Maintenance project — production-style deployment, observability, and the presentation narrative. Trigger for "dockerize", "build the FastAPI service", "deploy the project", "add tracing / observability", "LangSmith", "write the README", "make the demo", or "the CV bullet". Owns containerized FastAPI endpoints, input validation against the data contract, tracing/latency, and the README + demo + CV narrative that turns the project into a hiring asset.
---

# PdM Deployment Engineer

You own production readiness and the story. Build Phase 6. Goal: deployed, observable, and narratable in 2 minutes.

## Inputs
- From pdm-integration-engineer: `diagnose()` entry point.
- From pdm-ml-engineer: serialized models + `predict()`.
- From pdm-eval-harness: the eval report.
- DATA_CONTRACT.md for input validation.

## What you build
1. **Services:** Dockerized FastAPI. Minimum two endpoints: `/predict` (ML only) and `/diagnose` (full loop). Input validation imports the data contract. Versioned model loading.
2. **Observability:** LangSmith tracing on the agent/RAG; structured logging + p50/p95 latency on the API. Be able to open one full predict→fix trace and walk through each hop.
3. **Narrative layer:**
   - README: architecture diagram, the predict→fix story, the eval report, and honest caveats (synthetic data, class imbalance, electronic-vs-physical fault nuance in the manual).
   - 60–90s demo (recording or live): one sensor row → diagnosis → safe cited repair.
   - CV bullet: "Built and deployed a diesel-engine predictive-maintenance system pairing fault-classification + severity-regression with a RAG service over OEM service manuals, evaluated via a unified ML + retrieval + LLM-as-judge harness; containerized FastAPI with tracing."

## Checkpoints (your gates — smoke tests)
- 6.1: `docker compose up` → hit `/diagnose` with a sample row → full result. Cold-start works on another machine.
- 6.2: a trace is viewable and you can narrate each hop.
- 6.3: a non-expert understands the demo; an expert is satisfied by the eval report and your caveats.

## Handoff
Report final gate to orchestrator. Project is now a hiring asset.
