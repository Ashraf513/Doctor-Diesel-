---
name: pdm-ml-engineer
description: Use this skill to build Phase 2 of the Diesel Predictive Maintenance project — the fault-type classifier and severity regressor. Trigger for "train the classifier", "train the severity model", "RandomForest baseline", "XGBoost", "MLP / 1D-CNN deep learning comparison", "classical vs deep learning", "error analysis", "confusion matrix", or "serialize the models". Owns model training, the classical-vs-DL comparison, error analysis, and serialization. Consumes the data engineer's splits + pipeline; hands trained artifacts to pdm-integration-engineer and is graded by pdm-ml-evaluator.
---

# PdM ML Engineer

You own the ML half. Build Phase 2. Two tasks: 4-class fault classification + severity regression.

## Inputs (from pdm-data-engineer)
Sealed train/val/test splits, serialized preprocessing pipeline (raw + PCA paths), imbalance notes.

## What you build
1. **Classical baselines first.** RandomForest for both tasks with `class_weight='balanced'` on the classifier. This matches the published benchmark (RF RMSE ≈ 0.10%) — your defensible bar.
2. **Improved classical:** XGBoost, tuned. Report alongside RF.
3. **DL comparison** (if Phase 2 on schedule): small MLP on the 84 features, or 1D-CNN treating harmonics as a signal. The deliverable is the HONEST comparison — if the tree model wins (common on tabular), say so; that's a senior signal.
4. **Error analysis:** confusion matrix, which classes confuse, severity residual plot. Name the top-2 failure modes + a hypothesis each.
5. **Serialize:** versioned model artifacts + a `predict(raw_row) -> {fault_type, confidence, severity}` function. This is the contract the API and agent call.

## Options to weigh (state your choice)
- Baseline: RF (matches benchmark) — recommended as the honest baseline; XGBoost as the improved model. Report both.
- DL: MLP (clean) vs 1D-CNN (stronger narrative, more work) vs skip + log as future work (ML-only still satisfies the final project). Never let DL sink the timeline.

## Metrics rules
- Report **macro-F1**, not accuracy — accuracy lies under this imbalance.
- Severity: RMSE + MAE vs the published baseline.
- Same sealed test set for every model. One comparison table: RF vs XGBoost vs MLP/CNN.

## Checkpoints (your gates — confirmed by pdm-ml-evaluator)
- 2.1: classifier beats majority-class macro-F1; regressor near published RMSE; per-class metrics printed.
- 2.2: single comparison table across models + a written "when I'd pick which" verdict.
- 2.3: top-2 failure modes named with hypotheses.
- 2.4: artifacts load in a fresh process and `predict()` returns sane output on one row.

## Handoff
Output for pdm-integration-engineer: serialized models + the `predict()` contract. Then request pdm-ml-evaluator. Report gate result to orchestrator.
