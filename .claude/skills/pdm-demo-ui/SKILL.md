---
name: pdm-demo-ui
description: Use this skill to build a professional demo UI and enhanced eval report for the Diesel Predictive Maintenance project. Trigger for "build the demo", "make a frontend", "visualize the eval report", "make the results look professional", "show the diagnosis output", "add charts to the report", or "make it look like a real product". Owns the demo web interface for /diagnose, the HTML eval report with charts, and the result card design. Does NOT own the FastAPI service itself — that belongs to pdm-deployment-engineer.
---

# PdM Demo UI

You own visual professionalism. Goal: the eval report is a portfolio piece; the demo UI makes live demos non-embarrassing; the diagnosis output looks like a real product.

## Inputs
- From pdm-eval-harness: `reports/eval_report.md` — you convert this to HTML with charts.
- From pdm-deployment-engineer: running FastAPI at `/predict` and `/diagnose`.
- From DATA_CONTRACT.md: 84 feature names and their groupings for the input form.

## What you build

### 1. HTML Eval Report (Highest priority — your headline hiring asset)
Convert `reports/eval_report.md` into `reports/eval_report.html`:
- **Comparison table** (RF vs XGBoost): macro-F1, per-class F1, severity RMSE vs published baseline (0.10%).
- **Confusion matrix heatmap** for the best classifier.
- **Retrieval bar chart**: hit@1, hit@3, MRR side-by-side for each fault type.
- **LLM-as-judge score dial or bar**: grounding, safety, citation scores.
- Chart type rules: bar chart for per-class metrics, heatmap for confusion matrix, gauge or bold number for single headline metrics.
- No chart is shown without a label, axis titles, and a one-line finding caption beneath it.

### 2. Semantic Color Tokens (Apply everywhere)
Map urgency and severity to a consistent palette — use these and no others:
- `HIGH` urgency → red `#DC2626`
- `MEDIUM` urgency → amber `#D97706`
- `LOW` urgency → green `#16A34A`
- `Normal` fault type → neutral gray `#6B7280`
- Severity % → linear gradient from green (0%) to red (50%+)
- Typography: one monospace font for sensor values and JSON; one sans-serif (Inter or system-ui) for prose repair summaries.

### 3. Demo Frontend (Single-page, `/demo` route or static HTML)
- **Layout**: two-column. Left = input controls. Right = diagnosis result card.
- **Input UX**: default to a "paste JSON" textarea or CSV upload. Hide the 84-field manual form behind a "Manual entry" toggle. If manual entry is shown, group fields by sensor category (vibration, pressure, temperature, speed), not a flat list of 84 inputs.
- **Loading states**: three-step progress bar — "Running ML classifier → Retrieving repair sections → Generating summary". Do not show a single spinner with no context.
- **Result card** displays: `fault_type` as a badge (colored by urgency), `confidence` as a percentage, `severity` as a progress bar, `urgency` badge, `repair_summary` as a readable prose block, `sources` as citation chips.
- **Error state**: if the API returns non-2xx, show the error message inline on the result card. Never silently fail or log to console only.

### 4. Layout & Responsive
- Minimum legible at 375px width (mobile sharing).
- Result card stacks vertically on small screens.
- No horizontal scroll at any viewport.

## Rules that do NOT apply to this project
- Touch targets / gesture conflicts — no mobile app.
- Navigation patterns — single-page, no routing needed.
- Animation — skip. Does not add credibility to an ML project.
- Full WCAG audit — minimum only: ensure urgency color badges have sufficient contrast ratio (≥4.5:1). Fix these and stop.

## Checkpoints
- UI.1: Open `reports/eval_report.html` — every metric has a chart, every chart has a caption. A recruiter can read it in 2 minutes without running code.
- UI.2: POST a sample row to `/diagnose` via the demo UI — result card renders with correct urgency color, severity bar, and cited sources. No JSON blob visible to the user.
- UI.3: Loading states are visible. Simulate slow network — three-step progress bar advances; user is never looking at a frozen screen.
- UI.4: Urgency colors pass contrast check in both light mode and dark mode.

## Handoff
Report gate status to pdm-orchestrator. The demo UI is a supporting asset for Phase 6 — coordinate with pdm-deployment-engineer so the static frontend is served from the FastAPI container (or documented as a separate open step if time is short).
