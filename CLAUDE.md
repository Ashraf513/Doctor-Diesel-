# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Diesel Predictive Maintenance (SE Factory Final Project)**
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
src/api/           ← FastAPI: JWT auth · /predict · /diagnose · /ask · /assistant ·
    │                 /agent/ask · voice · admin · streaming/async (see README/TESTING)
    ▼
eval/run.py        ← unified report: ML metrics + retrieval metrics + LLM-as-judge
```

Beyond the core loop, the API layer also exposes `src/agent/` (a LangGraph ReAct agent + its tools), `src/mcp/` (the same tools over the Model Context Protocol, `python -m src.mcp.server`), and `src/llm/` (Anthropic/OpenAI clients with provider fallback). These are feature-flagged — see `src/api/config.py` for every env var and default, and `TESTING.md` for the full endpoint surface.

**The single entry point for the full loop** is `src/integration/diagnose.diagnose(raw_row)` — it returns `{fault_type, confidence, severity, urgency, repair_summary, sources}`.

**The eval harness** (`eval/run.py`) is the headline deliverable. Never remove or skip it. Run with `python -m eval.run`.

## Layer Boundaries

Each layer calls only the layer below it — `src/api` calls `src/integration`, `src/integration` calls `src/ml` and `src/rag`, never the reverse. `src/ml` and `src/rag` do not import from each other.

## Data

- **Source files:** 4 MATLAB `.mat` files in `Diesel Engine Faults Features Dataset (3500-DEFault)/`. These are MATLAB v5 MCOS table objects — `scipy.io.loadmat` and `h5py` **cannot** read them. They were decoded **once** (pure-Python MCOS parse, Phase 0) into committed CSVs at `data/csv/Features_2500RPM_{0,15,30,60}dB_full.csv`, which is what the runtime reads: `src/data/load.py` loads from `data/csv/`. You do not need MATLAB/Octave/Kaggle to run this project.
- **Primary noise level:** 60 dB (cleanest). The 0/15/30 dB files are used as a robustness eval axis only.
- **Columns are confirmed** (Phase 0 complete) and documented in `DATA_CONTRACT.md`: 84 features → 60 informative (24 constant `F_k` cols dropped), targets `Fault_type` (0–3) + `Severity`.
- **Fitted artifacts** (pipeline, encoder, models) live in `data/processed/` and `src/ml/models/` after training.
- **Fault→section map** for RAG eval ground truth: `data/fault_section_map.json`.

## ML Notes

- **Primary metric is macro-F1**, not accuracy. The dataset is imbalanced (~250/250/1500/1500). Using accuracy as a headline number is wrong.
- Always pass `class_weight='balanced'` to scikit-learn classifiers, compute sample weights for XGBoost, and build a class-weight tensor for PyTorch.
- Published baseline to beat: RF severity regression RMSE ≈ 0.10 % (MDPI *Machines*, 2023).
- Training runs locally via `python -m src.ml.run_training` (RF + XGBoost) and `python -m src.ml.run_dl_training` (MLP + 1D-CNN, updates the comparison table). The Colab notebooks (`notebooks/02_ml_classical.ipynb`, `notebooks/03_ml_deep_learning.ipynb`) mirror this for exploration/plots.

## RAG Notes

- Manual PDF: `data/manual/Perkins Troubleshooting 1104E and 1106E Engines.pdf`.
- **Cardinal rule in `src/rag/generate.py`:** never invent steps not present in retrieved context. The prompt enforces this; do not weaken it.
- `Normal` fault type must **not** trigger a RAG lookup — `diagnose()` short-circuits before calling RAG when fault_type == "Normal".
- Generation uses `claude-sonnet-4-6` via Anthropic API. Requires `ANTHROPIC_API_KEY` in `.env`.

## Environment Variables

Copy `.env.example` to `.env` and fill in. `src/api/config.py` is the single typed source of truth for every variable, its type, and default — read it rather than scattering `os.environ.get` calls. Required at startup (the app refuses to boot without them):
- `JWT_SECRET_KEY` — signs auth tokens (`python -c "import secrets; print(secrets.token_hex(32))"`)
- `ANTHROPIC_API_KEY` — required for RAG generation and LLM-as-judge eval

Optional / feature flags (all off by default unless noted): `LANGSMITH_API_KEY` + `LANGCHAIN_TRACING_V2=true` (tracing), `AGENT_ENABLED`, `AUDIO_ENABLED` (+ `OPENAI_API_KEY`), `WEB_SEARCH_ENABLED`, `RERANK_ENABLED`, `STRUCTURED_OUTPUT_ENABLED`, `GUARDRAILS_STRICT`, `EMAIL_ALERTS_ENABLED`, `REDACTION_ENABLED`, `FIGURES_ENABLED` (on), `FEATURE_PARSE_LLM_ENABLED` (on), `RATE_LIMIT_ENABLED` (on). See `src/api/config.py` for the full list.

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

**`.mat` decoding:** The four source `.mat` files contain MATLAB MCOS table objects. `scipy.io.loadmat`, `h5py`, and Octave were all attempted and **failed**. What actually worked (Phase 0): a custom pure-Python MCOS binary parser that read the file subsystem directly and exported the committed CSVs in `data/csv/` (output verified bit-faithful). The runtime reads those CSVs via `src/data/load.py` — no MATLAB/Octave/Kaggle dependency. See `explanations.md` §5. (The Kaggle mirror `sujaykapadnis/diesel-engine-faults-features-dataset-3500` and the Mendeley/IEEE original are provenance citations only.)

**Gate rule from pdm-orchestrator:** an evaluator skill returns either `PASS` or `BLOCK`. A `BLOCK` result with a specific fix list is handed back to the engineer skill. Do not advance the phase until the evaluator returns `PASS`.
