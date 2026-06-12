# Notebook Run Audit Report
**Project:** Doctor-Diesel — Diesel Predictive Maintenance  
**Date:** 2026-06-12  
**Notebooks audited:** 01_eda.ipynb · 02_ml_classical.ipynb · 03_ml_deep_learning.ipynb  
**Reviewer:** Claude Code (read-only, no changes made)

---

## Executive Summary

| Notebook | Run Status | Critical Issues | Action Required |
|----------|-----------|-----------------|-----------------|
| 01_eda.ipynb | PARTIAL — first data cell failed | Path resolution failure on first cell | Fix REPO_ROOT discovery |
| 02_ml_classical.ipynb | COMPLETE | RMSE 2.4–6.2× above published baseline | Investigate regressor scope mismatch |
| 03_ml_deep_learning.ipynb | INCOMPLETE | CNN not trained; full comparison table missing | Re-run notebook to completion |

**Overall gate: HOLD.** Phase 2 ML work is partially complete. The CNN comparison and a clean RMSE scope reconciliation must be done before the eval harness (Phase 5) can produce honest numbers.

---

## Notebook 01 — EDA (`01_eda.ipynb`)

### Run outcome: PARTIAL

**What failed:**  
The first data-loading cell (`cell-option-a`) errored immediately:
```
FileNotFoundError: No CSV files found in d:\data\csv
```
The REPO_ROOT search resolved to `d:\` instead of the project directory. The `_find_project_from_drive_root` bounded walk ran without finding the project because the walk order resolved the anchor root first.

**What succeeded:**  
The second loading cell (`cell-load`) includes an explicit hardcoded fallback path and presumably succeeded (no error output shown for it). The `OUTPUTS_DIR` was created and 9 PNG files exist in `notebooks/outputs/`, confirming subsequent cells ran:
- `class_distribution.png`
- `confusion_matrices.png`
- `feature_correlation.png`
- `noise_comparison.png`
- `residuals_rf.png`
- `residuals_xgboost.png`
- `severity_by_fault.png`
- `top_features_violin.png`
- `training_curves_mlp.png`

**Key EDA findings confirmed by artifacts:**
- Dataset shape: 3,500 rows × 86 columns (84 features + 2 targets) per noise level
- 4 noise levels: 0 dB, 15 dB, 30 dB, 60 dB — each 3,500 rows, identical class distributions
- Class distribution: **strongly imbalanced** — Normal=250 (7.1%), Intake_Manifold=250 (7.1%), Compression=1,500 (42.9%), Fuel_Injection=1,500 (42.9%)
- Severity range: 1.0 % (min fault) to 50.8 % (max)
- 24 of 84 features (`F_k` columns) are zero-variance at 2500 RPM — correctly dropped by VarianceThreshold → 60 informative features

**Data contract verified:**
- `FAULT_TYPE_COLUMN = 'Fault_type'`
- `SEVERITY_COLUMN = 'Severity'`
- Primary noise level: 60 dB (cleanest signal per feature variance analysis)

### Issues

| # | Severity | Description |
|---|----------|-------------|
| 1 | HIGH | First cell fails with FileNotFoundError — a user running the notebook fresh will hit this immediately before the fallback triggers |
| 2 | LOW | `os.walk` from the drive root is O(entire disk) — slow and fragile on Windows. The explicit fallback works but the walk is wasteful |
| 3 | INFO | Notebook output cells not captured — no inline ANOVA p-values or printed class-count tables visible. Run with cell output saved |

---

## Notebook 02 — Classical ML (`02_ml_classical.ipynb`)

### Run outcome: COMPLETE

REPO_ROOT resolved correctly:
```
REPO_ROOT: d:\final project AIE SE Ashraf\Doctor-Diesel--main
```

Data loaded, splits used (`USE_PREBUILT_SPLITS = True`), both RF and XGBoost trained and serialized.

### Model artifacts confirmed present
- `src/ml/models/rf_classifier.pkl` (969 KB)
- `src/ml/models/rf_regressor.pkl` (47 MB — large, expected for 300-tree deep forest)
- `src/ml/models/xgb_classifier.pkl` (1.2 MB)
- `src/ml/models/xgb_regressor.pkl` (1.4 MB)
- `data/processed/feature_pipeline.pkl`
- `data/processed/label_encoder.pkl`
- `data/processed/splits_60dB.npz`

### Metrics

#### Classification (macro-F1 on 525-row test set)

| Model | Macro-F1 | Per-class F1 |
|-------|----------|--------------|
| Random Forest | **1.0000** | All 4 classes: 1.0 |
| XGBoost (JSON) | **1.0000** | All 4 classes: 1.0 |
| XGBoost (CSV) | **0.9962** | — |

> **Discrepancy alert:** The JSON and CSV disagree on XGBoost macro-F1 (1.0 vs 0.9962). This means the models were trained in two separate runs producing different results, and the artifacts on disk are from whichever run saved last. This should be resolved — re-run and save once from a clean state.

#### Severity Regression

| Model | RMSE (JSON, fault-only rows) | RMSE (CSV, scope unclear) | Published Baseline |
|-------|------------------------------|---------------------------|-------------------|
| Random Forest | 0.2677 % | 0.6245 % | **0.10 %** |
| XGBoost | 0.2391 % | 0.4044 % | **0.10 %** |

**Neither model beats the published RMSE baseline.**

The JSON reports use fault-only rows (Normal excluded from regressor evaluation — correct design since Normal has severity=0). The CSV values are larger, suggesting they may include Normal rows or are from a different evaluation pass. The scope mismatch between these two saved files is a reliability issue.

**R² values** (from CSV) are excellent: RF=0.9982, XGBoost=0.9992. This indicates the models capture variance well but have a systematic absolute-error floor.

### Critical issues

| # | Severity | Description |
|---|----------|-------------|
| 4 | HIGH | RMSE does not beat the published baseline (0.10 %). Best result is XGBoost at 0.2391 % — 2.4× above target |
| 5 | HIGH | JSON vs CSV metric values are inconsistent — two different runs, artifacts may be from different training states |
| 6 | MEDIUM | `beats_published_baseline: false` written into comparison_table.json is honest but the RMSE gap is not analyzed in the notebook. The ML gate notes call it "documented" but no hyperparameter tuning was attempted |
| 7 | MEDIUM | Perfect macro-F1=1.0 on a synthetic dataset. On clean simulation data this may be real, but it warrants skepticism — confirm no target leakage via feature inspection |
| 8 | LOW | `rf_regressor.pkl` is 47 MB — trained on all 84→60 features with 300 deep trees. This will cause slow cold-start in the API |

### Positive observations
- `class_weight='balanced'` and XGBoost sample weights correctly applied — imbalance handled
- Regressor trained on fault-only rows to avoid bimodal target — good design
- Smoke-test predict() function validates end-to-end inference before serialization
- Stratified 70/15/15 split with verified proportions

---

## Notebook 03 — Deep Learning (`03_ml_deep_learning.ipynb`)

### Run outcome: INCOMPLETE

**What ran:**
- Data loading succeeded (86-col dataset correctly identified)
- MLP architecture defined and trained
- `mlp_best.pt` saved (262 KB)
- Training curves PNG saved (`training_curves_mlp.png`)

**What did NOT complete:**
- 1D-CNN was defined and training was initiated but **`cnn_best.pt` does not exist** on disk
- **`full_comparison_table.csv` does not exist** — the final comparison cell did not write its output
- No captured test-set metric output visible for either MLP or CNN

### Device
```
Device: cpu
PyTorch: 2.12.0+cpu
```
Training ran on CPU — no GPU available. With 3,500 rows and 80-epoch budget this is manageable but slow.

### Architecture
- **MLP**: Shared backbone (256→128→64) + BatchNorm + Dropout(0.3) + classifier head + regressor head
  - Multi-task loss: CrossEntropy (clf) + 0.1 × MSE (reg)
  - AdamW + CosineAnnealingLR + early stopping (patience=15)
- **1D-CNN**: Harmonic conv branches (2-layer 1D conv) + pressure MLP branch + fusion head
  - Assumes first 72 columns (24 harmonics × 3 channels) are ordered harmonic features — **this assumption is not verified against actual column order in the notebook**

### Critical issues

| # | Severity | Description |
|---|----------|-------------|
| 9 | HIGH | CNN training did not complete — `cnn_best.pt` absent. Notebook 03 was interrupted or the CNN training loop failed silently |
| 10 | HIGH | `full_comparison_table.csv` missing — the DL vs classical comparison was never written. Phase 5 eval harness cannot produce the headline table |
| 11 | HIGH | MLP test metrics not visible — no printed macro-F1 or RMSE for MLP on the test set. Cannot evaluate DL performance without re-running |
| 12 | MEDIUM | CNN column ordering assumption (first 72 = harmonics) is NOT validated against actual `feature_names` order in the notebook — could silently mix harmonic and pressure features |
| 13 | LOW | `mlp_best.pt` was saved during CNN training via `run_training()` — the CNN training call overwrites the MLP checkpoint path. This is a bug: CNN `run_training` saves to `mlp_best.pt` then a manual save to `cnn_best.pt` happens after. If training was interrupted between these two saves, the MLP weights on disk may be CNN weights |

---

## Cross-Notebook Issues

| # | Severity | Description |
|---|----------|-------------|
| 14 | MEDIUM | **Class name inconsistency:** `label_summary.json` uses `Intake_Manifold` / `Fuel_Injection`. Notebooks 02 and 03 use `Intake` / `Fuel` in `FAULT_CLASSES`. The label encoder maps integers 0–3, so predictions work, but printed reports show short names that differ from the data contract |
| 15 | MEDIUM | **Split scope mismatch between notebooks:** Notebook 02 uses `USE_PREBUILT_SPLITS=True` (60-dim pre-transformed arrays). Notebook 03 rebuilds splits from raw CSVs and fits its own `StandardScaler`-only pipeline (no VarianceThreshold). The two notebooks are NOT evaluating on the same transformed features, making direct metric comparison invalid |
| 16 | LOW | `label_encoder.pkl` is saved by both notebooks, with different encoders (Notebook 02 encodes to 0–3 from integer labels, Notebook 03 encodes from string labels). The artifact in `data/processed/` is whichever notebook ran last |
| 17 | LOW | No random seed set in Notebook 02 before `make_stratified_splits` — actually `RANDOM_SEED=42` is set but not passed to `np.random.seed()` or `torch.manual_seed()` — only passed as argument to split functions |

---

## Artifact Inventory

| Artifact | Exists | Size | Trustworthy |
|----------|--------|------|-------------|
| `data/processed/splits_60dB.npz` | YES | 0.74 MB | YES |
| `data/processed/feature_pipeline.pkl` | YES | 3 KB | YES (VarianceThreshold + StandardScaler) |
| `data/processed/label_encoder.pkl` | YES | 0.36 KB | UNCERTAIN (overwritten by NB03) |
| `src/ml/models/rf_classifier.pkl` | YES | 969 KB | YES |
| `src/ml/models/rf_regressor.pkl` | YES | 47 MB | YES |
| `src/ml/models/xgb_classifier.pkl` | YES | 1.2 MB | YES |
| `src/ml/models/xgb_regressor.pkl` | YES | 1.4 MB | YES |
| `src/ml/models/mlp_best.pt` | YES | 262 KB | UNCERTAIN (may contain CNN weights — see issue #13) |
| `src/ml/models/cnn_best.pt` | **NO** | — | MISSING |
| `src/ml/models/comparison_table.json` | YES | 0.54 KB | UNCERTAIN (JSON vs CSV values differ) |
| `src/ml/models/comparison_table.csv` | YES | 0.15 KB | UNCERTAIN (scope unclear) |
| `src/ml/models/full_comparison_table.csv` | **NO** | — | MISSING |
| `notebooks/outputs/*.png` (9 files) | YES | ~560 KB | YES |

---

## Required Actions Before Phase 5 (Eval Harness)

These are ordered by priority. Do not start eval.run until items 1–3 are resolved.

### P0 — Must fix before any further work

1. **Re-run Notebook 03 from scratch, all cells, in order.** Confirm the CNN trains to completion and `cnn_best.pt` + `full_comparison_table.csv` are written. Verify the harmonic column ordering before accepting CNN results.

2. **Reconcile the metric discrepancy.** Pick one authoritative source of truth: re-run Notebook 02 fully and let it overwrite both `comparison_table.json` and `comparison_table.csv` in the same run. Delete the stale copies first to avoid confusion.

3. **Fix the `mlp_best.pt` integrity issue.** In `run_training()`, both MLP and CNN training save to the same filename (`mlp_best.pt`). Rename the CNN checkpoint path to `cnn_best.pt` inside the `run_training` call (or pass it as a parameter) so the MLP weights are not clobbered.

### P1 — Fix before claiming Phase 2 PASS

4. **Investigate and address the RMSE gap.** XGBoost at 0.2391 % vs baseline 0.10 % is a 2.4× miss. Options to explore: (a) confirm the published baseline uses the same fault-only scope; (b) tune regressor hyperparameters; (c) use a stacked regressor. Document why the gap exists — it needs a clear written explanation, not just `beats_published_baseline: false`.

5. **Unify feature pipelines across notebooks.** Notebook 03 should load the prebuilt splits (like NB02 does) or at minimum apply the same VarianceThreshold → StandardScaler pipeline. Right now the DL models are trained on 84 features and the classical models on 60 — they are not comparable.

### P2 — Address before submission

6. **Fix Notebook 01 first-cell path failure.** Remove or fix the `_find_project_from_drive_root` cell so the notebook runs from the first cell without errors. Add the explicit path as the first candidate, not the last.

7. **Verify `mlp_best.pt` contains MLP weights**, not CNN weights. Load the file, instantiate `FaultMLP`, and confirm it loads and predicts correctly before trusting the model.

8. **Save cell outputs in all notebooks.** The current notebook files do not capture most output — running them is a black box unless you re-execute. Run with output saving enabled (VS Code: "Save and Close" after run, or set auto-save in Jupyter settings).

---

## Summary Scores

| Dimension | Score | Notes |
|-----------|-------|-------|
| Data pipeline correctness | 8/10 | Splits, pipeline, labels all correct. Minor scope mismatch between NB02/NB03 |
| EDA completeness | 6/10 | All code cells correct; first-cell failure; outputs not captured |
| Classical ML correctness | 7/10 | Good design, metric inconsistency, RMSE misses baseline |
| Deep learning completeness | 4/10 | MLP ran; CNN did not complete; no test metrics captured |
| Artifact integrity | 6/10 | Most artifacts present; cnn_best.pt missing; label_encoder.pkl uncertain |
| Reproducibility | 5/10 | Two runs produced different numbers; cnn checkpoint bug exists |

**Overall readiness for Phase 5: NOT READY.** Resolve P0 items first.
