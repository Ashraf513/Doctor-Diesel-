# Getting Started in VS Code

> Open **this folder** (`New folder/`, the `diesel-pdm` project) as the VS Code workspace root —
> not the parent. All commands below run from this folder.

## 1. Environment (one time)

```bash
# from the project root (this folder)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# (macOS/Linux: source .venv/bin/activate)

python -m pip install -U pip
pip install -r requirements.txt          # or:  pip install -e ".[dev]"
```

In VS Code: **Ctrl+Shift+P → Python: Select Interpreter →** pick `.venv`.

## 2. Secrets

```bash
cp .env.example .env        # Windows: copy .env.example .env
```
Edit `.env` and set `ANTHROPIC_API_KEY` (needed only for the RAG `generate()` step).
`Fault_type` / `Severity` are already the configured target column names.

## 3. What's already done (Phase 0 ✅)

The four `.mat` files are decoded and labeled — no MATLAB/Octave/scipy/Kaggle needed.

| Path | What |
|------|------|
| `data/csv/*.csv` | **Training sets** — 84 features + `Fault_type` + `Severity` (3500 rows each) |
| `data/processed/*_labeled_full.csv` | + `fault_name`, `affected_cylinder` for EDA/error analysis |
| `data/raw/*.csv` | faithful 97-col `.mat` decode (provenance) |
| `data/processed/label_summary.json` | label map, threshold, feature list |
| `DATA_CONTRACT.md` | filled & validated (classes 250/250/1500/1500, severity 0–50.8%) |

Re-generate any time from the repo root (parent of this folder):
`python mat_to_csv.py "Diesel Engine Faults Features Dataset (3500-DEFault)" csv_output`
then `python build_labeled_dataset.py csv_output "New folder"`.

## 4. Run order (next steps)

```bash
# Phase 1 — seal splits + fit & save preprocessing pipeline
python -m src.data.make_splits                 # 60dB primary; add --pca to compare
#   -> src/ml/models/pipeline.pkl, label_encoder.pkl
#   -> data/processed/splits_60dB.npz, splits_manifest.json

# sanity checks
pytest -q

# Phase 2 — ML (classical first; baseline to beat: RMSE ~0.10%)
#   notebooks/02_ml_classical.ipynb   or   python -m src.ml.train

# Phase 3 — RAG
python -m src.rag.ingest                        # build Chroma store from the Perkins manual
python -m src.rag.retrieve "loss of power"

# Phase 4 — end-to-end predict->fix
python -m src.integration.diagnose

# Phase 5 — evaluation harness (headline deliverable)
python -m eval.run

# Phase 6 — serve
docker compose up        # /diagnose endpoint
```

## Notes
- **Drop the 24 `F_k*` columns before training** — they're a constant frequency axis (zero variance); only 60 of 84 features carry signal.
- Imbalanced data: use `class_weight='balanced'`, report **macro-F1** (not accuracy).
- `60dB` is the cleanest level (primary); `0/15/30 dB` are for noise-robustness evaluation.
- The 9 `pdm-*` skills under `.claude/skills/` drive the phased build — ask the orchestrator "what's next".
