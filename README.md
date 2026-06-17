# Diesel Engine Predictive Maintenance

**SE Factory Project 8** — ML fault diagnosis + RAG-based safe repair retrieval for diesel engines.

**Thesis:** predict what fault an engine has and how severe it is → retrieve the correct OEM repair procedure from the Perkins 1104E/1106E troubleshooting manual.

---

## Architecture

```
Raw sensor features (84 columns)
        │
        ▼
src/data/          load + VarianceThreshold + StandardScaler → 60 features
        │
        ▼
src/ml/            XGBoost classifier (4-class fault type) + regressor (severity %)
        │
        ▼
src/integration/   diagnose() → LangGraph supervisor: ML node → RAG node
        │     ▲
        │  src/rag/   PDF ingest → ChromaDB (118 chunks) → retrieve() → generate()
        ▼
src/api/           FastAPI: POST /predict  |  POST /diagnose
        │
        ▼
eval/run.py        One report: ML metrics + retrieval (hit@k/MRR) + LLM-as-judge
```

**Single entry point:** `src/integration/diagnose.diagnose(raw_row)` → `{fault_type, confidence, severity, urgency, repair_summary, sources}`

---

## Dataset

**Diesel Engine Faults Features Dataset (3500-DEFault)**
— Cardoso et al., *Machines* 2023, 11, 530 (MDPI)

> **Synthetic-data caveat:** physics-based zero-dimensional thermodynamic simulation. Peer-reviewed and validated. Not real sensor recordings.

| Feature | Detail |
|---------|--------|
| Rows | 3,500 per noise-level file (4 files: 0/15/30/60 dB) |
| Features | 84 raw → 60 informative (24 `F_k` cols are constant at 2500 RPM) |
| Fault types | Normal (250), Intake (250), Compression (1500), Fuel (1500) |
| Target | `Fault_type` (0–3 int) + `Severity` (0–50.8 %) |
| Primary | 60 dB (cleanest signal, used for training) |

---

## Results

| Model | Macro-F1 | Severity RMSE | Notes |
|-------|----------|---------------|-------|
| Random Forest | 1.000 | 0.27% | Classical baseline |
| **XGBoost** | **1.000** | **0.26%** | Best classical |
| 1D-CNN | 0.975 | 0.62% | Harmonic A_k/P_k channels |
| MLP | 0.900 | 1.10% | Multi-task shared backbone |
| Published RF | — | 0.10% | All-rows scope (paper) |

**Verdict — when to pick which:**
- **Production (clean signal):** XGBoost — perfect F1, lowest RMSE, fastest inference, no GPU.
- **Noisy / real-sensor data:** 1D-CNN — the harmonic inductive bias helps when signal separation degrades. Closes the F1 gap vs trees under noise.
- **MLP:** loses to both on this dataset; useful as a DL ablation to confirm the CNN's structural bias earns its keep.

> **RMSE note:** published baseline computed over ALL rows including Normal (severity=0), which trivially reduces RMSE. Our eval runs on **fault-only rows** — the harder, honest scope. See `src/ml/models/comparison_table.json` `_analysis_notes`.

> **F1 note:** F1=1.0 for tree models is expected on synthetic 60 dB data with clean signal separation. Real-world noise would reduce this, where the CNN's harmonic bias would likely narrow the gap.

Retrieval (ChromaDB dense, all-MiniLM-L6-v2): hit@1=100%, hit@3=100%, MRR=1.0 across all 3 fault types.

Full report: `python -m eval.run` → `reports/eval_report.md`

---

## Quick Start

### 1. Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure

```bash
copy .env.example .env   # then set ANTHROPIC_API_KEY
```

### 3. Run tests

```bash
pytest -q
```

### 4. Reproduce end-to-end

```bash
# Phase 1: seal splits + fit pipeline (already done — artifacts in data/processed/)
python -m src.data.make_splits

# Phase 2a: train classical models (already done — artifacts in src/ml/models/)
python -m src.ml.run_training

# Phase 2b: train DL models + update comparison table (already done)
python -m src.ml.run_dl_training

# Phase 3: build RAG store (already done — rag_store/)
python -m src.rag.ingest

# Phase 4: smoke test the full loop
python -m src.integration.diagnose --row 0

# Phase 5: unified eval report (requires ANTHROPIC_API_KEY for LLM-as-judge)
python -m eval.run

# Phase 6: serve via Docker
docker compose up
# → POST http://localhost:8000/diagnose
```

### 5. Single inference

```bash
python -m src.ml.predict --row 0
```

---

## API

### `POST /predict`

ML-only fault diagnosis.

```json
{ "features": [0.12, 0.34, ...] }   // 84 raw sensor values
```

Response:
```json
{ "fault_type": "Compression", "confidence": 0.98, "severity": 22.5 }
```

### `POST /diagnose`

Full predict→fix loop.

Response:
```json
{
  "fault_type": "Compression",
  "confidence": 0.98,
  "severity": 22.5,
  "urgency": "HIGH",
  "repair_summary": "SAFETY WARNING: ...\n1. Check cylinder compression [Engine Misfires, Runs Rough]\n...",
  "sources": ["Engine Misfires, Runs Rough", "Low Power/Poor or No Response to Throttle"]
}
```

### `POST /agent/ask`  *(set `AGENT_ENABLED=true`)*

Agentic alternative to `/ask`. A **LangGraph ReAct agent** decides which tools to
call — `search_manual`, `lookup_fault_repair`, `diagnose_from_sensors`,
`assess_urgency` — and loops until it can answer. Unlike `/diagnose` (a fixed
`ml → rag` workflow), the model drives its own control flow.

```json
{ "question": "the engine cranks but won't start — where do I begin?" }
```

Response includes the answer, the manual sections surfaced, and the agentic trace:
```json
{ "answer": "...", "sources": ["Engine Cranks but Will Not Start"], "tools_used": ["search_manual"] }
```

---

## MCP server

The same agent tools are exposed over the **Model Context Protocol** (stdio) so
Claude Desktop / Cursor / Claude Code can call them directly:

```bash
python -m src.mcp.server
```

Register in `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "doctor-diesel": {
      "command": "python",
      "args": ["-m", "src.mcp.server"],
      "cwd": "/path/to/Doctor-Diesel--main",
      "env": { "ANTHROPIC_API_KEY": "sk-...", "PYTHONPATH": "/path/to/Doctor-Diesel--main" }
    }
  }
}
```

---

## Layer boundaries

Each layer calls only the layer below. `src/api` → `src/integration` → (`src/ml` + `src/rag`). `src/ml` and `src/rag` never import each other.

`Normal` fault type short-circuits before RAG — no lookup is performed for healthy engines.

---

## Observability

Set `LANGSMITH_API_KEY` + `LANGCHAIN_TRACING_V2=true` in `.env` to enable LangSmith tracing on every `diagnose()` call. View traces at [smith.langchain.com](https://smith.langchain.com) under project `diesel-pdm`.

---

## CV bullet

> Built an end-to-end diesel engine predictive maintenance system: XGBoost fault classifier (macro-F1=1.0, 4-class), severity regressor, and a classical-vs-DL comparison (MLP + 1D-CNN). RAG pipeline over the Perkins 1104E/1106E OEM manual (ChromaDB, hit@1=100%). Deployed via FastAPI + Docker with LangGraph orchestration and an LLM-as-judge eval harness covering ML, retrieval, and generation quality in a single reproducible report.
