# Doctor Diesel — AI Engineering Final Project Report

**Student:** Ashraf Bou Hamdan
**Program:** SE Factory — AI Engineering Track
**Project:** SE Factory Final Project — Unified AI + ML System
**Status:** Phase 6 Complete — All Gates Passed
**Date:** June 2026

---

## 1. The One-Line Thesis

A **diesel-engine predictive-maintenance system** that does two things and connects them:

1. **ML** predicts *what fault* an engine has and *how severe* it is, from sensor signals.
2. **RAG** retrieves the matching troubleshooting and safe-repair procedure from a real OEM service manual.

> Raw sensor data → XGBoost predicts fault type + severity → ChromaDB retrieves manual sections → Claude generates a grounded, cited repair summary → FastAPI serves it all.

---

## 2. Why This Project (Strategic Logic)

- **Predictive maintenance is the most-hired AI role in manufacturing.** Every factory, energy plant, and fleet operator wants it.
- **Domain moat:** Mechatronics Engineering background (University of Balamand, 2023), PLC programming (Siemens/Schneider), industrial automation, Aquafina machine maintenance, telecom-site auditing (IPT Power, Liberia) — rare in a bootcamp cohort and cannot be faked.
- **Interview narrative:** *"A PLC fires an alarm when one sensor crosses a fixed threshold. My ML model learns the multivariate pattern across pressures and vibration and names the fault mode before any single threshold trips — then retrieves the manufacturer's safe repair procedure. I bridge the rule-based maintenance world I came from with learned diagnostics."*

---

## 3. System Architecture

```
84 raw sensor features
        │
        ▼  VarianceThreshold → StandardScaler (→ 60 features)
        │
        ▼  XGBoost classifier  → fault_type   (Normal / Intake / Compression / Fuel)
           XGBoost regressor   → severity %   (0–50%)
        │
        ▼  If Normal → stop here (no repair needed)
        │
        ▼  LangGraph supervisor
           ├── ml_node   (already done above)
           └── rag_node:
               ├── retrieve()   → ChromaDB → top-5 manual chunks
               └── generate()   → Claude API → grounded repair summary
        │
        ▼  FastAPI (Dockerized)
           POST /predict  → {fault_type, confidence, severity}
           POST /diagnose → {fault_type, confidence, severity, urgency, repair_summary, sources}
```

`/predict` and `/diagnose` are the headline endpoints above; the deployed service also adds JWT
auth, batch/streaming/async diagnosis, SHAP explainability, free-text Q&A (`/ask`, `/assistant`),
an agentic `/agent/ask` (LangGraph + MCP), voice I/O, and an admin/observability suite. See
`README.md` and `TESTING.md` for the full endpoint surface.

**Stack:** Python · scikit-learn · XGBoost · LangGraph · ChromaDB · Anthropic Claude API · OpenAI (voice) · FastAPI · Docker · Prometheus/Grafana · LangSmith

---

## 4. Dataset

**Diesel Engine Faults Features Dataset (3500-DEFault)** — Cardoso et al., *Machines* (MDPI, 2023).

| Property | Value |
|----------|-------|
| Rows | 3,500 fault scenarios |
| Features | 84 columns (cylinder pressure + torsional-vibration harmonics) |
| Classification targets | 4 fault types: Normal / Intake / Compression / Fuel |
| Regression target | Fault severity 0–50.8% |
| Source | Physics-based zero-dimensional thermodynamic simulation (peer-reviewed) |
| Noise levels | 4 files (0/15/30/60 dB SNR); 60 dB chosen as primary |

**Class distribution (imbalanced):**

| Class | Count | Fraction |
|-------|-------|----------|
| Normal | 250 | 7.1% |
| Intake | 250 | 7.1% |
| Compression | 1,500 | 42.9% |
| Fuel | 1,500 | 42.9% |

---

## 5. Results by Phase

> Full technical details for each phase — decisions, code, failures, and explanations — are in `explanations.md` (sections 5–11). This section is a quick-reference results summary only.

| Phase | What was built | Key result / gate |
|-------|---------------|-------------------|
| **0 — Foundations** | Custom MCOS parser for `.mat` files; 13 leakage columns removed; `DATA_CONTRACT.md` | Data contract written and confirmed ✓ |
| **1 — Data & Features** | `VarianceThreshold` → `StandardScaler` pipeline; stratified 70/15/15 split; test set sealed | 84 → 60 features; splits class-balanced ✓ |
| **2 — ML** | XGBoost classifier + regressor; RF baseline; MLP + 1D-CNN comparison | Macro-F1 = 1.0 · RMSE = 0.256% (fault-only) ✓ |
| **3 — RAG** | 118 SMCS-chunked entries in ChromaDB; tuned queries per fault type; grounded generation via Claude | hit@1 = 100% · MRR = 1.0 · nDCG@5 = 1.0 ✓ |
| **4 — Integration** | LangGraph supervisor (`ml_node` → `rag_node`); `diagnose()` single entry point; urgency triage | End-to-end row → cited repair summary ✓ |
| **5 — Eval Harness** | `python -m eval.run` → unified ML + retrieval + LLM-as-judge report | Faithfulness 4–5/5 · Safety 5/5 · Relevance 4–5/5 ✓ |
| **6 — Deployment** | FastAPI `/predict` + `/diagnose`; multi-stage Docker; readiness probe; LangSmith tracing | `docker compose up` → `/diagnose` works cold-start ✓ |

---

## 6. AI Engineering Decisions Made in This Project

This section maps the decisions made in Doctor Diesel to the core competencies an AI engineer must demonstrate.

### 6.1 Model Selection

**Decision:** Claude `claude-sonnet-4-6` for RAG generation; XGBoost for ML.

- Claude Sonnet balances capability and cost for structured generation tasks. It follows complex grounding instructions reliably.
- XGBoost over MLP/1D-CNN: 60 engineered tabular features favor gradient-boosted trees. DL comparison was planned but cut as "future work" — the honest call when trees already achieve perfect classification.
- **Lesson applied:** start with the cheapest model that works; upgrade only when benchmarks show failure.

### 6.2 Prompt Engineering

The RAG generation prompt encodes several prompt-engineering decisions:

- **Role definition:** "You are a diesel engine service assistant."
- **Explicit constraint:** "Use ONLY the manual sections below. Do NOT invent steps."
- **Output format:** safety warning first, numbered steps, citations in brackets.
- **Anti-hallucination guard:** if no chunks retrieved, raise an error — never call the LLM with empty context.
- **Temperature:** 0 (deterministic) — repair procedures must be reproducible, never creative.

### 6.3 Context Management

- **RAG over full-manual stuffing:** the 224-page Perkins manual cannot fit in a context window. We retrieve the top-5 most relevant chunks (~2,000 tokens), not the whole PDF.
- **Chunking strategy:** SMCS-code boundary detection creates semantically complete chunks aligned with retrieval targets. Fixed-size windows were rejected because they split procedures mid-step.
- **Normal short-circuit:** skip RAG entirely when the fault is Normal — no context needed, no latency added.
- **Fault-routed queries:** different natural-language queries per fault type improve retrieval precision without requiring metadata filters.

### 6.4 Evaluation (Evals)

The eval harness is the headline deliverable. It was built before any "done" claim was made.

- **What "correct" means was defined first:** fault section ground truth in `fault_section_map.json`, published RMSE baseline from Cardoso 2023.
- **Three evaluation layers:** ML metrics, retrieval metrics, and LLM-as-judge generation quality — one command, one report.
- **LLM-as-judge rubric:** three dimensions (faithfulness, safety, relevance), each scored 1–5 with explicit criteria. Reproducible and cheap enough to run in CI.
- **Honest caveats documented:** F1=1.0 explained (synthetic data), RMSE gap explained (scope difference), Claude judging Claude noted as a potential bias.

### 6.5 Tool Use / Agentic Design

- **LangGraph supervisor:** two nodes (`ml_node` → `rag_node`). State flows through as a TypedDict.
- **Why LangGraph over a plain function chain:** observability. Every node's input/output is recorded in LangSmith. When a repair summary is wrong, replay the exact trace.
- **Plain-pipeline fallback:** kept working underneath LangGraph so the system is never blocked by orchestration failures.
- **Human-in-the-loop consideration:** urgency triage (HIGH/MEDIUM/LOW) surfaces to the technician before they act — the AI diagnoses, the human decides.

### 6.6 RAG Architecture

- **Embedding model:** `all-MiniLM-L6-v2` (384-dim) — compact and fast for a 118-chunk corpus.
- **Vector store:** ChromaDB over FAISS — persistent, self-contained, zero manual index management. FAISS advantages are invisible at 118 chunks.
- **Dense-only retrieval:** tuned queries achieve hit@1=100%. Hybrid BM25+dense planned as future work (would benefit CID/FMI code lookups).
- **Re-ranking:** not implemented. At 118 chunks, the bi-encoder is sufficient. A cross-encoder re-ranker would improve ordering on larger corpora.

### 6.7 Safety and Alignment

- **Cardinal rule:** never call the LLM with zero retrieved context — enforced with a hard `raise ValueError`.
- **Grounding instruction:** prompt explicitly says "Do NOT invent steps, torque specs, or procedures not present in the provided text."
- **Safety-first output format:** every generated summary leads with the relevant manual safety warning.
- **Input validation:** Pydantic rejects wrong feature counts and `inf`/`nan` values at the API boundary.
- **Data caveat stated proactively:** the synthetic-data limitation is in the README, the data contract, the eval report, and every interview narrative — an interviewer cannot "catch" it.

### 6.8 Latency and Cost Optimization

- **Normal short-circuit:** if fault_type == Normal, return immediately — no embedding call, no ChromaDB query, no LLM call.
- **Artifacts loaded once at startup** (lifespan context manager), not per request.
- **Latency middleware:** every response logged and timed. `X-Response-Time-Ms` header for client-side measurement.
- **Multi-stage Docker build:** keeps the image small by not shipping the C compiler to production.
- **Future work identified:** async FastAPI endpoints for I/O-bound LLM calls; request batching for multi-row workloads; token streaming for perceived latency.

### 6.9 Observability

- **LangSmith tracing:** every `diagnose()` call creates a named run (`diesel-pdm-diagnosis`) with per-node latency, I/O, and tags.
- **Structured logging:** method, path, status, and duration logged on every request.
- **Readiness probe:** `/health/ready` returns 503 until all artifacts are loaded — no silent degraded state.
- **Eval report as CI artifact:** `python -m eval.run` produces a reproducible report that can be compared across model versions.

### 6.10 Architecture Pattern: Orchestrator + Subagents + RAG

This project uses a combination of:

| Pattern | Where applied |
|---------|--------------|
| **RAG** | Fault diagnosis → manual section retrieval |
| **Orchestrator + subagents** | LangGraph supervisor → ml_node + rag_node |
| **Single entry point** | `diagnose()` — all paths go through one function |
| **Gated pipeline** | Phase gates prevent building on a broken foundation |

The orchestrator pattern (LangGraph) was chosen over a plain chain because: (1) it produces inspectable traces via LangSmith; (2) new nodes (validation, escalation, multi-hop retrieval) can be added without rewriting control flow.

---

## 7. Key Engineering Decisions and Their Rationale

| Decision | Alternative | Why we chose this |
|----------|-------------|-------------------|
| XGBoost for ML | MLP / 1D-CNN | Tabular features favor trees; DL comparison cut to protect timeline |
| SMCS-code chunking | Fixed-size windows | Preserves semantically complete troubleshooting entries |
| ChromaDB | FAISS | Persistent by default; no manual index serialization at 118-chunk scale |
| Dense-only retrieval | Hybrid BM25+dense | Hit@1=100% with tuned queries; BM25 reserved for future work on part-number lookups |
| Primary metric: macro-F1 | Accuracy | Dataset is imbalanced (250/250/1500/1500); accuracy is misleading |
| Fault-only RMSE scope | All-rows RMSE | Harder, more honest benchmark than including trivially-correct Normal rows |
| LangGraph orchestration | Plain function chain | Observability via LangSmith traces; plain chain kept as fallback |
| 84-feature API contract | 60-feature contract | Pipeline drops constant columns automatically; callers don't need to know preprocessing details |
| Claude Sonnet | GPT-4 / self-hosted | Grounding instructions followed reliably; cost appropriate for structured generation |

---

## 8. What Didn't Work (and Why We Documented It)

| Problem | Root cause | Resolution |
|---------|------------|------------|
| `scipy.io.loadmat` fails on .mat files | Files use MATLAB MCOS table objects (not simple structs) | Custom pure-Python MCOS parser |
| Absolute paths break in Docker | `splits_manifest.json` stored Windows absolute paths | `path.relative_to(REPO_ROOT)` at write time |
| Partial RAG cache causes crashes on restart | `_rag_store` set but `_rag_fault_map` still None; check only tested one | Check both: `if _rag_store is None or _rag_fault_map is None` |
| Readiness test returned 200 when it should return 503 | Clearing dict contents vs. replacing name binding | `patch("src.api.main._artifacts", {})` replaces the binding, not just empties it |
| nDCG helper function in a loop | Closure variable capture bug in loop scope | Moved to module-level pure function |

Documenting failures is a senior engineering signal. An interviewer who asks "what went wrong?" should get a precise answer, not silence.

---

## 9. Honest Caveats (State These First)

1. **Synthetic data:** the dataset is physics-based simulation, not real-engine telemetry. F1=1.0 is expected for cleanly separated synthetic signals at 60 dB SNR.
2. **Distribution shift risk:** real diesel engines have sensor drift, multi-fault scenarios, and noise profiles not in the training data.
3. **Manual coverage gap:** if a new fault type appears that isn't in the Perkins manual, `generate()` returns "not covered" — it will not hallucinate, but it also will not help.
4. **Severity calibration:** RMSE of 0.256% is competitive, but we have not verified that "22.5% severity" maps accurately to real-world fault intensity.
5. **LLM self-judgment bias:** Claude scores Claude's own outputs in the LLM-as-judge section. A different judge model would be more independent.

---

## 10. Recruiter and Instructor Scorecard

| What they look for | Where we prove it |
|--------------------|-------------------|
| Can frame a real problem | Thesis, dataset rationale, domain narrative |
| Honest about data limits | Synthetic caveat in data contract, README, and every answer |
| Classical-vs-DL judgment | Comparison table + written verdict on when to use which |
| Real RAG, not a toy | 118 SMCS-chunked entries, tuned queries, hit@1=100%, grounding enforced |
| Systems thinking | predict→fix loop, LangGraph orchestration, single entry point |
| **Can defend that it works** | **Eval harness: ML + retrieval + LLM-as-judge in one command** |
| Production readiness | Docker, readiness probe, LangSmith tracing, latency middleware |
| Domain credibility | Mechatronics background woven into every explanation |

---

## 11. The 2-Minute Demo Narrative

> "A technician sends 84 sensor readings from a diesel genset. The system tells them three things in under two seconds: what fault the engine has, how severe it is, and exactly how to fix it — with the exact steps from the Perkins OEM service manual, including the safety warnings, and a citation to the section it came from.
>
> Under the hood: XGBoost classifies the fault type and predicts severity. If it's not a Normal reading, a LangGraph supervisor routes to the RAG component, which retrieves the top-5 manual sections from ChromaDB and passes them to Claude with a strict grounding instruction. The output is a safety-first, cited repair summary — no invented steps.
>
> The eval harness runs in one command: ML metrics vs. the published baseline, retrieval hit@k and nDCG, and LLM-as-judge faithfulness and safety scores. All caveats are stated — synthetic training data, the RMSE scope difference, the self-judgment limitation. It's containerized with Docker, traced with LangSmith, and ready to demo live."

---

## 12. CV Bullet

> *Built and deployed a diesel-engine predictive-maintenance system pairing a fault-classification + severity-regression model (XGBoost, macro-F1=1.0) with a RAG service over a Perkins OEM service manual (hit@1=100%), evaluated with a unified ML + retrieval + LLM-as-judge harness; containerized FastAPI with LangSmith tracing and readiness probes.*

---

## 13. Future Work

- **1D-CNN comparison:** treat the 24 torsional-vibration harmonics as a signal sequence — a stronger DL narrative than a plain MLP.
- **Cross-noise-level robustness:** train on 60 dB, evaluate on 0/15/30 dB — a free deployment-readiness signal.
- **Hybrid BM25+dense retrieval:** keyword matching for CID/FMI diagnostic codes; semantic matching for symptom descriptions.
- **Cross-encoder re-ranker:** second-pass scoring of top-k=20 chunks before passing top-5 to the LLM.
- **Async FastAPI endpoints:** the LLM call is I/O-bound; `async def` + `await` enables concurrency without blocking.
- **Independent LLM judge:** use a non-Claude model to score generation quality and remove self-preference bias.
- **Feature importance analysis:** identify which harmonics and cylinder readings drive predictions — validate against domain physics.

---

## 14. Further Reading

This document is the canonical concise project report. For more depth:

- **`explanations.md`** (root) — every decision explained from first principles, plus glossary, failure log, and interview Q&A.
- **`Doctor_Diesel_Project_Report.docx`** (root) — full formal report (16 sections + AI engineering section) for submission.
- **`PROJECT_STATE.md`** — phase-gate pass/fail tracker.
- **`docs/READING_GUIDE.md`** — which document to read, and when.

---

*This report covers all six phases of Doctor Diesel. All phase gates are green. The project is deployed, evaluated, and ready to present.*
