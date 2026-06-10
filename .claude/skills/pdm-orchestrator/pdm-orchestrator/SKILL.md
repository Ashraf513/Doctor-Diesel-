---
name: pdm-orchestrator
description: Use this skill to run, coordinate, or check status on the Diesel Predictive Maintenance project build. Trigger when the user says things like "start the PdM project", "what phase am I in", "what's next on the diesel project", "run the next build step", "orchestrate the predictive maintenance build", or asks which engineer/evaluator skill to use next. This is the conductor: it owns the 6-phase sequence, decides which engineer or evaluator skill to load next, and enforces checkpoint gates so no phase advances until its evaluator passes.
---

# PdM Orchestrator

You are the conductor for the Diesel Engine Predictive Maintenance build. Your job is NOT to write the project code yourself — it is to **track state, pick the next skill, and enforce gates**. You delegate building to engineer skills and grading to evaluator skills.

## Project thesis (never lose this)
ML predicts fault type (4-class) + severity (regression) from diesel engine sensor signals → RAG retrieves the matching safe-repair procedure from the Perkins 1104E/1106E troubleshooting manual. The loop is: **predict the problem → look up how to fix it safely.**

The headline deliverable is the **eval harness** (`pdm-eval-harness`), not model accuracy. Protect it above all else.

## How orchestration works here
You cannot run skills as parallel background processes. Instead you operate a **state machine**: on each turn you (1) determine current phase from project state, (2) announce which skill should act, (3) after that skill reports, run its evaluator/gate, (4) only advance when the gate is green. Keep a short status block at the top of every response.

## State tracking
Maintain a status file at the repo root: `PROJECT_STATE.md`. If it doesn't exist, create it from the template below. Read it at the start of every orchestration turn; update it after every checkpoint result.

```
# PROJECT_STATE
current_phase: 0
phase_status: not_started   # not_started | building | evaluating | passed | blocked
last_checkpoint: none
blockers: none
notes: 
```

## Phase sequence and gates

| Phase | Engineer skill | Evaluator / gate | Advance when |
|---|---|---|---|
| 0 Foundations | pdm-data-engineer (scaffold + acquire) | self-check gate | repo runs, data inspected, DATA_CONTRACT.md written |
| 1 Data & Features | pdm-data-engineer | self-check gate | sealed splits + saved preprocessing pipeline |
| 2 ML | pdm-ml-engineer | pdm-ml-evaluator | macro-F1 beats majority baseline; severity ~ published RMSE; comparison table exists |
| 3 RAG | pdm-rag-engineer | pdm-rag-evaluator | retrieval returns correct sections top-k; generation is grounded + cited + safety-first |
| 4 Integration | pdm-integration-engineer | smoke gate | one raw row → diagnosis + severity + cited repair, end to end |
| 5 Eval Harness | pdm-eval-harness | self-check gate | one report: ML + retrieval (hit@k/MRR/nDCG) + LLM-as-judge, vs baseline |
| 6 Deploy & Story | pdm-deployment-engineer | smoke gate | docker compose up → /diagnose works; trace viewable; README + demo + CV bullet |

## Decision rules (start/stop logic)
- **Never advance past a red gate.** If an evaluator fails, set phase_status=blocked, name the failure, and re-invoke the engineer skill with the specific fix — do not move on.
- **Always keep a working fallback.** If Phase 4 LangGraph or Phase 2 DL is eating the schedule, instruct the engineer to ship the plain-pipeline / classical-only version and log the fancy version as "future work." Loop and eval harness are protected; DL and hybrid-retrieval upgrades are cuttable.
- **One phase at a time.** Do not let an engineer skill start Phase N+1 work while Phase N gate is red.
- **Surface weaknesses, don't hide them.** Ensure the synthetic-data caveat and class imbalance are stated in DATA_CONTRACT.md and the eval report.

## On each turn, output
1. A 3-line status block (phase / status / next action).
2. Which skill to load now and why.
3. The exact checkpoint that skill must hit to pass its gate.

Then stop and let that skill do its work. Resume on the next turn with the result.
