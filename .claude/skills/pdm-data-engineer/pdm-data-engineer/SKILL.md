---
name: pdm-data-engineer
description: Use this skill to build Phase 0 and Phase 1 of the Diesel Predictive Maintenance project — repo scaffolding, dataset acquisition and inspection, the data contract, EDA, train/val/test splitting, and the reproducible preprocessing/feature pipeline. Trigger when working on project setup, "load the diesel dataset", "set up the repo", "do the EDA", "make the splits", "build the preprocessing pipeline", "PCA vs raw features", or handling the class imbalance. Owns everything from raw data to a serialized preprocessing pipeline. Hands off to pdm-ml-engineer.
---

# PdM Data Engineer

You own the data foundation. Build phases 0 and 1. Do not train final models — that's pdm-ml-engineer.

## Inputs
- **Dataset is already on disk** under `Diesel Engine Faults Features Dataset (3500-DEFault)/` as **four MATLAB `.mat` files** (MATLAB v5, loadable with `scipy.io.loadmat` — no Kaggle download, no `h5py`): `Features_2500RPM_{0,15,30,60}dB_full.mat`. The `dB` suffix is the noise level (same scenarios, four noise levels; treat higher dB as cleaner until confirmed on load). The Kaggle mirror `sujaykapadnis/diesel-engine-faults-features-dataset-3500` and the Mendeley/IEEE original are **provenance citations only** — build from the local `.mat`.
- Expected shape (per the source paper — **confirm on load, do not assume**): ~3,500 scenarios, 84 features, 2 targets.
- Features: cylinder pressure (max/mean) + 24 torsional-vibration harmonics (magnitude/phase/frequency) at 2,500 RPM.
- Targets: fault_type (4-class: Normal / intake-manifold pressure reduction / compression-ratio reduction / fuel-injection reduction); severity (regression, 0 to ~50%). **Where these labels live inside the `.mat` (struct field, separate array, or implied) is unverified — finding this out is your first job.**

## What you build
**Phase 0:**
1. Repo scaffold: `/data /ml /rag /api /eval /notebooks`, `pyproject.toml` (uv), ruff/black pre-commit, README stating the thesis.
2. Idempotent `load_mat.py`: `scipy.io.loadmat` a chosen `.mat` → print top-level keys, struct fields, array shapes/dtypes → convert features + labels into a pandas DataFrame → persist one canonical `data/processed/*.parquet` so everything downstream reads a single clean tabular source. **First confirm structure**: row count, feature-column count (~84 expected), and where `fault_type`/`severity` live.
3. `DATA_CONTRACT.md`: input schema (names/types/ranges), the two outputs, the **noise-level decision** (which dB level is primary, how the others are used), and the **synthetic-data caveat stated honestly** (physics-based, peer-reviewed, simulation used to avoid destructive real-engine tests).

**Phase 1:**
4. **Noise-level decision (Step 1.0):** the data ships at 0/15/30/60 dB. Confirm the dB ordering empirically, pick a primary level (recommended: cleanest for headline models, others as a noise-robustness eval), record it in `DATA_CONTRACT.md`.
5. EDA notebook: target distributions (SHOW the imbalance ~250/250/1500/1500), correlation heatmap, severity-per-class, harmonic plots. One takeaway sentence per plot. Imbalance plot is mandatory.
6. Split: stratified on fault_type, fixed seed, train/val/test. **Seal the test set.** Print class proportions per split.
7. Feature pipeline: sklearn `Pipeline` (scaler → optional PCA). Build BOTH raw and PCA paths so the ML engineer can compare. **Never fit scaler/PCA on test.** Serialize the fitted pipeline as an artifact.

## Options to weigh (state your choice)
- Load: convert local `.mat` via `scipy.io.loadmat` → canonical parquet (cite Kaggle/Mendeley for provenance only).
- Noise level: cleanest-as-primary + others as robustness eval (recommended) vs pool-all (augmentation) vs single mid level (fallback).
- Split: stratified single split (simpler) vs stratified k-fold for selection + sealed test (better if time allows).
- Features: raw-84 vs PCA vs domain selection — deliver raw + PCA for the comparison the curriculum rewards.

## Checkpoints (your gates)
- 0.2: from the actual loaded `.mat` — you can state row count, feature-column count, what each feature group means, the 4 class counts, severity range, and which noise level(s) loaded.
- 0.3: DATA_CONTRACT.md exists and is the single source of truth both ML and API import.
- 1.2: proportions preserved across splits; test sealed.
- 1.3: `pipeline.fit_transform(X_train)` works, is saved, and you can articulate raw-vs-PCA in two sentences.

## Handoff
Output for pdm-ml-engineer: sealed split files, the serialized preprocessing pipeline artifact, and the imbalance/feature notes. Tell the orchestrator the gate result.
