# PdM Skills — Diesel Predictive Maintenance build crew

A coordinated set of Claude skills that build the Diesel Engine Predictive Maintenance project (ML fault diagnosis + RAG safe-repair retrieval) phase by phase, with gates between each phase.

## Install
Drop the nine skill folders into your project's `.claude/skills/` directory:

```
.claude/skills/
  pdm-orchestrator/SKILL.md
  pdm-data-engineer/SKILL.md
  pdm-ml-engineer/SKILL.md
  pdm-rag-engineer/SKILL.md
  pdm-integration-engineer/SKILL.md
  pdm-deployment-engineer/SKILL.md
  pdm-ml-evaluator/SKILL.md
  pdm-rag-evaluator/SKILL.md
  pdm-eval-harness/SKILL.md
```

## How they work together
- **pdm-orchestrator** is the conductor. Start here ("start the PdM project" / "what's next"). It tracks state in `PROJECT_STATE.md`, picks the next skill, and enforces checkpoint gates — no phase advances until its evaluator passes.
- **Engineer skills** build: data → ML → RAG → integration → deployment.
- **Evaluator skills** grade: ml-evaluator (Phase 2), rag-evaluator (Phase 3).
- **pdm-eval-harness** is both a build phase and the headline deliverable (the unified ML + retrieval + LLM-as-judge report).

## How "orchestration" actually works
Skills are context modules Claude loads when a task matches their description — not parallel background processes. The orchestrator implements start/stop logic as a **state machine**: read state → announce the next skill + its gate → let it act → run its evaluator → advance only on green. This gives the start/stop/handoff behavior in the way the system genuinely supports.

## Phase → skill → gate
| Phase | Engineer | Evaluator/gate |
|---|---|---|
| 0–1 Foundations, Data | pdm-data-engineer | self-check |
| 2 ML | pdm-ml-engineer | pdm-ml-evaluator |
| 3 RAG | pdm-rag-engineer | pdm-rag-evaluator |
| 4 Integration | pdm-integration-engineer | smoke gate |
| 5 Eval Harness | pdm-eval-harness | self-check (headline) |
| 6 Deploy & Story | pdm-deployment-engineer | smoke gate |

## Protected work
The predict→fix loop (Phase 4) and the eval harness (Phase 5) are the hiring signals. If the schedule slips, cut the DL comparison and hybrid-retrieval upgrades to "future work" first — never the loop or the harness.
