# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Diesel Predictive Maintenance (SE Factory Project 8)**
ML fault diagnosis + RAG-based safe repair retrieval for diesel engines.
The thesis: predict what fault an engine has and how severe it is → retrieve the correct OEM repair procedure.

## Commands

```bash
# Install (Python 3.10+)
pip install -r requirements.txt
# or with uv:
uv pip install -e ".[dev]"

# Run all tests
pytest

# Run a single test file
pytest tests/test_data.py -v

# Run a single test
pytest tests/test_data.py::test_extract_features_returns_correct_shapes -v

# Lint
ruff check src/ eval/ tests/

# Format
black src/ eval/ tests/

# Run the API locally
uvicorn src.api.main:app --reload

# Run the full eval harness (Phase 5)
python -m eval.run

# Run ML inference on a single row
python -m src.ml.predict --row 0

# Start with Docker
docker compose up
```

## Architecture

The system is a **6-phase build** with hard gates between phases. Check `PROJECT_STATE.md` before starting any work to know which phase is active and what's pending.

```
Raw sensor features (84 columns)
    │
    ▼
src/data/          ← load, preprocess, split
    │
    ▼
src/ml/            ← RF/XGBoost/MLP classifier + regressor → predict()
    │
    ▼
src/integration/   ← diagnose() wires ML → RAG
    │         ▲
    │    src/rag/   ← ingest PDF → Chroma store → retrieve() → generate()
    ▼
src/api/           ← FastAPI: /predict (ML only) | /diagnose (full loop)
    │
    ▼
eval/run.py        ← unified report: ML metrics + retrieval metrics + LLM-as-judge
```

**The single entry point for the full loop** is `src/integration/diagnose.diagnose(raw_row)` — it returns `{fault_type, confidence, severity, urgency, repair_summary, sources}`.

**The eval harness** (`eval/run.py`) is the headline deliverable. Never remove or skip it. Run with `python -m eval.run`.

## Layer Boundaries

Each layer calls only the layer below it — `src/api` calls `src/integration`, `src/integration` calls `src/ml` and `src/rag`, never the reverse. `src/ml` and `src/rag` do not import from each other.

## Data

- **Source files:** 4 MATLAB `.mat` files in `Diesel Engine Faults Features Dataset (3500-DEFault)/`. These are MATLAB v5 MCOS table objects — `scipy.io.loadmat` **cannot** read them directly. Use Octave CLI or the Kaggle CSV mirror (`sujaykapadnis/diesel-engine-faults-features-dataset-3500`).
- **Primary noise level:** 60 dB (cleanest). The 0/15/30 dB files are used as a robustness eval axis only.
- **Column names** are not yet confirmed — run the data loading cells in `notebooks/02_ml_classical.ipynb` first and update `FAULT_TYPE_COLUMN` / `SEVERITY_COLUMN` in `DATA_CONTRACT.md`.
- **Fitted artifacts** (pipeline, encoder, models) live in `data/processed/` and `src/ml/models/` after training.
- **Fault→section map** for RAG eval ground truth: `data/fault_section_map.json`.

## ML Notes

- **Primary metric is macro-F1**, not accuracy. The dataset is imbalanced (~250/250/1500/1500). Using accuracy as a headline number is wrong.
- Always pass `class_weight='balanced'` to scikit-learn classifiers, compute sample weights for XGBoost, and build a class-weight tensor for PyTorch.
- Published baseline to beat: RF severity regression RMSE ≈ 0.10 % (MDPI *Machines*, 2023).
- The Colab notebooks (`notebooks/02_ml_classical.ipynb`, `notebooks/03_ml_deep_learning.ipynb`) are the training environment — not meant to run locally.

## RAG Notes

- Manual PDF: `data/manual/Perkins Troubleshooting 1104E and 1106E Engines.pdf`.
- **Cardinal rule in `src/rag/generate.py`:** never invent steps not present in retrieved context. The prompt enforces this; do not weaken it.
- `Normal` fault type must **not** trigger a RAG lookup — `diagnose()` short-circuits before calling RAG when fault_type == "Normal".
- Generation uses `claude-sonnet-4-6` via Anthropic API. Requires `ANTHROPIC_API_KEY` in `.env`.

## Environment Variables

Copy `.env.example` to `.env` and fill in:
- `ANTHROPIC_API_KEY` — required for RAG generation and LLM-as-judge eval
- `LANGSMITH_API_KEY` + `LANGCHAIN_TRACING_V2=true` — for LangGraph tracing (Phase 4+)
- `FAULT_TYPE_COLUMN` / `SEVERITY_COLUMN` — update after confirming column names from the CSV

## Phase Status

Phases are gated. Do not implement a later phase if an earlier gate is red.
See `PROJECT_STATE.md` for current status. Gate checkers: `/pdm-ml-evaluator` (after Phase 2), `/pdm-rag-evaluator` (after Phase 3).

**Protected — never cut:** Phase 4 (diagnose loop) and Phase 5 (eval harness).
**Cut first if behind:** 1D-CNN comparison, BM25 hybrid retrieval.

## Skills

Ten phase-gated skills live in `.claude/skills/`. Invoke them in order via their slash command. The **orchestrator** is the conductor — call it first so it reads `PROJECT_STATE.md`, announces the active phase, and tells you which skill to invoke next.

| Slash command | Phase | Owns | Gate checker |
|---|---|---|---|
| `/pdm-orchestrator` | All | `PROJECT_STATE.md` state machine | — (conductor) |
| `/pdm-data-engineer` | 0–1 | Data loading, EDA, splits, feature pipeline | — |
| `/pdm-ml-engineer` | 2 | RF / XGBoost / MLP, serialization, predict() | `/pdm-ml-evaluator` |
| `/pdm-ml-evaluator` | 2 gate | Checks macro-F1 honesty, no leakage, comparison table | — |
| `/pdm-rag-engineer` | 3 | PDF ingest, Chroma store, retrieve(), generate() | `/pdm-rag-evaluator` |
| `/pdm-rag-evaluator` | 3 gate | Checks grounding, no hallucination, citations | — |
| `/pdm-integration-engineer` | 4 | LangGraph supervisor, diagnose() entry point | — |
| `/pdm-eval-harness` | 5 | Unified eval report: ML + retrieval + LLM-as-judge | — |
| `/pdm-deployment-engineer` | 6 | FastAPI, Docker, LangSmith tracing, README, demo | — |
| `/pdm-demo-ui` | 6 (parallel) | HTML eval report with charts, demo frontend, result card design, semantic urgency colors | — |

**Workflow rule:** invoke `/pdm-orchestrator` at the start of each session — it outputs a 3-line status block, the current gate color, and the next skill to invoke. Never advance to a later phase while a gate is red.

**Known SKILL.md discrepancy:** `pdm-data-engineer/SKILL.md` states that `scipy.io.loadmat` works on the `.mat` files. It does **not** — the files contain MATLAB MCOS table objects that no Python library can decode. Actual approach: Octave CLI or the Kaggle CSV mirror (`sujaykapadnis/diesel-engine-faults-features-dataset-3500`). CLAUDE.md is authoritative; the SKILL.md note is stale.

**Gate rule from pdm-orchestrator:** an evaluator skill returns either `PASS` or `BLOCK`. A `BLOCK` result with a specific fix list is handed back to the engineer skill. Do not advance the phase until the evaluator returns `PASS`.
