# New Laptop Setup — Diesel PdM Project

This file is for onboarding the project on a fresh machine.
Paste it into Claude Code on the new laptop so it has full context.

---

## 1. System Requirements

| Tool | Version | Notes |
|------|---------|-------|
| Python | **3.10 or 3.11** | 3.12+ may have torch/chromadb compat issues |
| Git | Any recent | For cloning / version control |
| Docker Desktop | Latest | Required for Phase 6 (`docker compose up`) |
| Node.js | 18+ | Only needed if you use Claude Code's web features |

---

## 2. VSCode Extensions (install all)

Open VSCode → Extensions (`Ctrl+Shift+X`) → search each by ID:

| Extension | ID | Why |
|-----------|-----|-----|
| Python | `ms-python.python` | Interpreter, IntelliSense, run files |
| Pylance | `ms-python.vscode-pylance` | Type checking, fast autocomplete |
| Jupyter | `ms-toolsai.jupyter` | Run `.ipynb` notebooks inline |
| Jupyter Keymap | `ms-toolsai.jupyter-keymap` | Standard notebook shortcuts |
| Ruff | `charliermarsh.ruff` | Linter (project uses ruff, not flake8) |
| Black Formatter | `ms-python.black-formatter` | Auto-format on save |
| Docker | `ms-azuretools.vscode-docker` | Inspect containers / compose |
| YAML | `redhat.vscode-yaml` | Compose file editing |
| GitLens | `eamodio.gitlens` | Git blame / history (optional but useful) |
| DotENV | `mikestead.dotenv` | Syntax highlight for `.env` files |

### Recommended VSCode settings (`.vscode/settings.json`)

Create this file in the project root if it doesn't exist:

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/Scripts/python.exe",
  "editor.formatOnSave": true,
  "editor.defaultFormatter": "ms-python.black-formatter",
  "[python]": {
    "editor.defaultFormatter": "ms-python.black-formatter"
  },
  "ruff.enable": true,
  "jupyter.notebookFileRoot": "${workspaceFolder}"
}
```

---

## 3. Python Environment Setup

Run these in the project root (PowerShell or terminal):

```powershell
# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\Activate.ps1

# Install all dependencies (including dev tools: pytest, ruff, black)
pip install -e ".[dev]"

# OR if you prefer pip directly without pyproject.toml editable install:
pip install -r requirements.txt
pip install pytest ruff black
```

> If `torch` install is slow, install it first with the CPU-only wheel to save space:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

---

## 4. Python Libraries — What Each Does

| Library | Version | Role in Project |
|---------|---------|----------------|
| `scikit-learn` | ≥1.4 | RandomForest classifier + regressor, preprocessing pipeline, VarianceThreshold |
| `xgboost` | ≥2.1 | XGBoost classifier (Phase 2 ML comparison) |
| `torch` | ≥2.1 | MLP neural network (Phase 2 DL comparison) |
| `pandas` | ≥2.0 | CSV loading, data manipulation |
| `numpy` | ≥1.24 | Array ops, feature math |
| `fastapi` | ≥0.110 | REST API (`/predict`, `/diagnose`) — Phase 6 |
| `uvicorn` | ≥0.27 | ASGI server to run FastAPI |
| `httpx` | ≥0.27 | Async HTTP client (used in tests) |
| `pydantic` | ≥2.0 | Input validation schemas for the API |
| `chromadb` | ≥0.5 | Local vector store for RAG (Phase 3) |
| `sentence-transformers` | ≥2.5 | Embedding model (`all-MiniLM-L6-v2`) for RAG |
| `langgraph` | ≥0.1 | Supervisor graph wiring ML → RAG (Phase 4) |
| `anthropic` | ≥0.25 | Claude API calls for RAG generation + LLM-as-judge |
| `pymupdf` | ≥1.24 | PDF parsing — ingests the Perkins manual (Phase 3) |
| `joblib` | ≥1.3 | Serialize/load sklearn pipeline + models |
| `python-dotenv` | ≥1.0 | Loads `.env` at runtime |
| `langsmith` | ≥0.1 | Tracing / observability (Phase 6) |
| `pytest` | ≥8.0 | Test runner |
| `ruff` | ≥0.4 | Fast linter |
| `black` | ≥24.0 | Code formatter |

---

## 5. Environment Variables

Copy `.env.example` → `.env` and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Required | Where to get it |
|----------|----------|----------------|
| `ANTHROPIC_API_KEY` | **Yes** | console.anthropic.com → API Keys |
| `LANGSMITH_API_KEY` | Phase 6 only | smith.langchain.com → Settings |
| `LANGCHAIN_TRACING_V2` | Phase 6 only | Set to `true` |
| `LANGCHAIN_PROJECT` | Phase 6 only | Set to `diesel-pdm` |
| `FAULT_TYPE_COLUMN` | Auto-set | `Fault_type` (already in `.env.example`) |
| `SEVERITY_COLUMN` | Auto-set | `Severity` (already in `.env.example`) |

---

## 6. Verify the Install

Run these to confirm everything works:

```powershell
# All tests
pytest

# Lint check
ruff check src/ eval/ tests/

# Quick data load smoke test
python -c "from src.data.load import load_dataset; df = load_dataset('60dB'); print(df.shape)"

# RAG ingest (needs ANTHROPIC_API_KEY and the Perkins PDF in data/manual/)
python -m src.rag.ingest

# API (after ML models are trained and RAG store is built)
uvicorn src.api.main:app --reload
```

---

## 7. Key Paths to Know

```
data/
  csv/                   ← clean training CSVs (84 features + 2 targets)
  processed/             ← pipeline.pkl, encoder.pkl, splits, labeled CSVs
  manual/                ← Perkins 1104E/1106E PDF (RAG source)
  fault_section_map.json ← ground-truth map for RAG eval

src/
  data/      ← load.py, preprocess.py, splits.py
  ml/        ← train + predict (models/ subdir after training)
  rag/       ← ingest.py, retrieve.py, generate.py
  integration/ ← diagnose.py (the main end-to-end entry point)
  api/       ← main.py (FastAPI), schemas.py

eval/run.py  ← unified eval report (headline deliverable — never skip)
notebooks/   ← 01_eda.ipynb, 03_ml_deep_learning.ipynb (run on Colab)
```

---

## 8. Project Phase Status (as of 2026-06-10)

| Phase | What | Status |
|-------|------|--------|
| 0 | Repo scaffold, data loaded, DATA_CONTRACT | **DONE** |
| 1 | Splits + preprocessing pipeline | **DONE** (train=2450/val=525/test=525; 84→60 features) |
| 2 | RF + XGBoost + MLP training (Colab) | **PENDING** — run notebooks on Colab |
| 3 | RAG: PDF ingest → Chroma → generate() | **CODE DONE** — run `python -m src.rag.ingest` |
| 4 | diagnose() end-to-end loop | **CODE DONE** — needs Phase 2 artifacts |
| 5 | Eval harness (`eval/run.py`) | **PENDING** |
| 6 | FastAPI + Docker + LangSmith | **PENDING** |

> **Next action:** Run Phase 2 notebooks on Google Colab (free GPU), download the trained model
> artifacts to `src/ml/models/`, then run the RAG ingest and eval harness locally.

---

## 9. Colab Notebooks (Phase 2 ML Training)

Training happens on Google Colab (not locally) because of GPU requirements.

1. Upload `notebooks/03_ml_deep_learning.ipynb` to Google Colab
2. Upload `data/csv/Features_2500RPM_60dB_full.csv` (primary training file)
3. Upload `data/processed/` splits if already generated (they are — Phase 1 done)
4. Run all cells
5. Download artifacts back to `src/ml/models/`:
   - `classifier.pkl` (RF or XGBoost — best macro-F1)
   - `severity_regressor.pkl`
   - `pipeline.pkl` (already in `data/processed/` from Phase 1)
   - `label_encoder.pkl`

---

## 10. Docker (Phase 6)

Install Docker Desktop for Windows. After Phase 2 artifacts are in place:

```powershell
docker compose up
# API available at http://localhost:8000
# Health check: http://localhost:8000/health
# Diagnose: POST http://localhost:8000/diagnose
```

---

## Notes for Claude on New Laptop

- This is **SE Factory Project 8** — Diesel Predictive Maintenance
- Architecture: ML fault classifier → RAG repair retrieval → FastAPI
- Primary metric is **macro-F1**, not accuracy (dataset is imbalanced: 250/250/1500/1500)
- Dataset is **synthetic** (physics-based simulation, not real sensors) — state this in any presentation
- `CLAUDE.md` at the project root has full architecture, commands, and layer boundary rules
- `PROJECT_STATE.md` tracks phase gates — read it before starting any session
- The eval harness (`eval/run.py`) is the headline deliverable — never skip or remove it
- Skills are in `.claude/skills/` — invoke `/pdm-orchestrator` first every session
