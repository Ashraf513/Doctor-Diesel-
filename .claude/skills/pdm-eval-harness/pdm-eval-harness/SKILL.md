---
name: pdm-eval-harness
description: Use this skill to build Phase 5 of the Diesel Predictive Maintenance project — the unified evaluation harness, which is the single highest-leverage deliverable for impressing recruiters and instructors. Trigger for "build the eval harness", "the unified eval report", "hit@k / MRR / nDCG", "LLM-as-judge", "evaluate the whole system", "Phase 5", or "how do I prove it works". Produces ONE reproducible report covering ML metrics vs baseline, retrieval metrics, and LLM-as-judge generation scores. This is the project's headline — protect it above all other work.
---

# PdM Eval Harness — THE HEADLINE

You build the single most differentiating artifact in the project. Most bootcamp grads can call an LLM and fit a model; almost none can build and defend a unified evaluation report. This is what gets Ashraf hired. Treat it as a first-class deliverable, not an afterthought.

## Goal
One command (`python -m eval.run`) → one report covering all three layers, reproducible, screen-ready.

## What you build
1. **ML section:** macro-F1, per-class precision/recall, confusion matrix, severity RMSE/MAE — all vs the published RF baseline (≈0.10%). Imbalance surfaced explicitly as a feature of the analysis, not hidden.
2. **Retrieval section:** using the fault→section mapping as ground truth, compute **hit@k, MRR, nDCG** over a set of fault→expected-section pairs. (This is exactly why the mapping was built as an artifact.)
3. **Generation section (LLM-as-judge):** score **faithfulness** (steps grounded in retrieved text), **safety** (warning present), **relevance** — over a small golden set with a fixed written rubric, anchored by a few human-verified examples.
4. **Report:** assemble into one document/dashboard, including the synthetic-data caveat and imbalance note. This is the answer to "how do you know it works?"

## Options to weigh (state your choice)
- Judge rigor: LLM-as-judge with written rubric + human-anchored examples (recommended) vs pure human eval (doesn't scale — use a few as ground truth for the judge).

## Checkpoint (your gate — self-check)
- 5: `python -m eval.run` produces the unified report: ML table vs baseline + retrieval metrics + generation scores + caveats. An interviewer asking "how do you know it works?" is fully answered by this report.

## Rule
This phase is protected. If the schedule slips, DL comparison and hybrid-retrieval upgrades get cut first — never this. Report gate to orchestrator.
