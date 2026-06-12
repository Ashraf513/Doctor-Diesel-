# Tomorrow's Runbook — Doctor Diesel

Get the project fully running and Docker-composed in one session.

---

## Pre-flight Checklist (do before starting)

- [ ] Kaggle account ready (to download dataset)
- [ ] Anthropic API key in hand
- [ ] Google Colab open
- [ ] Docker Desktop installed and running
- [ ] Python 3.11+ installed locally

---

## STEP 1 — Get the Training Data

1. Go to Kaggle and search:
   **"Diesel Engine Faults Features Dataset 3500-DEFault"** (Cardoso et al.)
2. Download the dataset — you need the 4 CSV files (one per noise level: 0dB, 15dB, 30dB, 60dB)
3. Create the folder and drop the CSVs in:
   ```
   data/csv/
     diesel_0dB_full.csv
     diesel_15dB_full.csv
     diesel_30dB_full.csv
     diesel_60dB_full.csv
   ```

**Checkpoint 1 ✓** — `data/csv/` has 4 CSV files, each ~3500 rows × 86 cols

---

## STEP 2 — Run ML Notebooks on Google Colab

Upload the notebooks from `notebooks/` to Colab one at a time.
Also upload your CSVs to Colab (or mount Kaggle directly).

### 2a — Classical ML (`02_ml_classical.ipynb`)

Run all cells. When done, download these files:

| File | Save to locally |
|------|----------------|
| `splits_60dB.npz` | `data/processed/` |
| `feature_pipeline.pkl` | `data/processed/` |
| `label_encoder.pkl` | `data/processed/` |
| `xgb_classifier.pkl` | `src/ml/models/` |
| `xgb_regressor.pkl` | `src/ml/models/` |
| `rf_classifier.pkl` | `src/ml/models/` |
| `rf_regressor.pkl` | `src/ml/models/` |
| `comparison_table.json` | `src/ml/models/` |

**Checkpoint 2a ✓** — all 8 files downloaded and placed in correct folders

### 2b — Deep Learning (`03_ml_deep_learning.ipynb`)

Run all cells. When done, download:

| File | Save to locally |
|------|----------------|
| `mlp_classifier.pt` (or `.pkl`) | `src/ml/models/` |
| `cnn_classifier.pt` (or `.pkl`) | `src/ml/models/` |

> If behind schedule, skip 2b — DL comparison is cuttable. XGBoost alone is enough to proceed.

**Checkpoint 2b ✓** — DL model weights in `src/ml/models/`

---

## STEP 3 — Create the Local Folders

Run in PowerShell from the project root:

```powershell
mkdir data\processed
mkdir src\ml\models
```

(Then paste your downloaded Colab files into them.)

---

## STEP 4 — Set Up `.env`

```powershell
copy .env.example .env
```

Open `.env` and fill in:

```
ANTHROPIC_API_KEY=sk-ant-...your-key-here...
```

Leave everything else as-is.

**Checkpoint 4 ✓** — `.env` exists and `ANTHROPIC_API_KEY` is set

---

## STEP 5 — Install Python Dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Checkpoint 5 ✓** — `pip install` completes with no errors

---

## STEP 6 — Build the RAG Vector Store (Phase 3)

Runs locally — no Colab needed. The PDF is already in the repo.

```powershell
python -m src.rag.ingest
```

Expected output:
```
Chunks created : 118
Store location : rag_store/
```

**Checkpoint 6 ✓** — `rag_store/` folder exists and has ~118 chunks

---

## STEP 7 — End-to-End Smoke Test (Phase 4)

```powershell
python -m src.integration.diagnose --row 0
```

Expected output: a JSON dict with `fault_type`, `confidence`, `severity`, `urgency`, `repair_summary`, `sources`.

**Checkpoint 7 ✓** — output has non-empty `repair_summary` and at least one `source`

---

## STEP 8 — Run the Full Eval Harness (Phase 5)

```powershell
python -m eval.run
```

Expected output:
```
Running ML evaluation ...     macro-F1=1.0  RMSE=...
Running retrieval evaluation ... hit@1=1.0  MRR=1.0  nDCG@5=...
Running generation evaluation (LLM-as-judge) ...  faithfulness=...
Eval report written to: reports/eval_report.md
```

**Checkpoint 8 ✓** — `reports/eval_report.md` exists with all 3 sections filled

---

## STEP 9 — Docker Compose (Phase 6)

```powershell
docker compose up --build
```

Wait for the healthcheck to pass (~30 seconds), then:

```powershell
# Test liveness
Invoke-WebRequest http://localhost:8000/health -UseBasicParsing

# Test readiness
Invoke-WebRequest http://localhost:8000/health/ready -UseBasicParsing
```

Both should return `{"status": "ok"}` / `{"status": "ready", ...}`.

**Checkpoint 9 ✓** — `/health/ready` returns 200 with `"rag_loaded": true`

---

## If Something Breaks

| Problem | Fix |
|---------|-----|
| `data/csv/ not found` | Re-check Step 1 — folder must be named exactly `data/csv/` |
| `xgb_classifier.pkl not found` | Re-check Step 2a — file must be in `src/ml/models/` |
| `ANTHROPIC_API_KEY not set` | Re-check Step 4 — `.env` must exist, not just `.env.example` |
| `rag_store/ not found` | Re-run Step 6: `python -m src.rag.ingest` |
| Docker healthcheck fails | Run `docker compose logs api` to see the error |
| Import errors on `pip install` | Make sure `.venv` is activated: `.venv\Scripts\Activate.ps1` |

---

## Done When

- [ ] `reports/eval_report.md` exists with ML + retrieval + LLM-as-judge scores
- [ ] `docker compose up` → `/health/ready` returns `"rag_loaded": true`
- [ ] `python -m src.integration.diagnose --row 0` returns a full JSON result with repair summary
