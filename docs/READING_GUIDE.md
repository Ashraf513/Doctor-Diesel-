# Doctor Diesel — Reading Guide

Five documents exist for this project. This guide tells you which to read and when.

---

## Document Map

| Document | Purpose | Read when... |
|----------|---------|--------------|
| **`explanations.md`** (root) | Primary learning doc — every decision explained from first principles, with glossary, failure log, interview Q&A, and competency map | You are studying the project before an interview or exam |
| **`docs/AIE_Final_Project_Summary_Diesel_Predictive_Maintenance.md`** | Professional project report — architecture, results, AI engineering decisions, caveats, CV bullet | You need a concise single-page overview, or you are writing about the project |
| **`Doctor_Diesel_Project_Report.docx`** | Full formal report (16 sections + AI engineering section) for submission | You are submitting to SE Factory or sharing with an instructor |
| **`docs/Diesel_PdM_Master_Build_Plan.md`** | Original build plan — the reasoning behind each architectural choice | You want to understand WHY a specific decision was made during the build (**archived**: project is complete, some recommendations in it were superseded — see notes inside) |
| **`PROJECT_STATE.md`** | Phase gate status tracker | You want a quick pass/fail check on what was delivered |

---

## Reading Order by Goal

### "I want to understand the project deeply before an interview"
1. `explanations.md` — read cover to cover (sections 1–18)
2. `docs/AIE_Final_Project_Summary_Diesel_Predictive_Maintenance.md` — section 6 (AI engineering decisions) and section 9 (honest caveats)

### "I am a recruiter or instructor reviewing the project"
1. `docs/AIE_Final_Project_Summary_Diesel_Predictive_Maintenance.md` — full document (~10 min read)
2. `Doctor_Diesel_Project_Report.docx` — sections 13 (results), 14 (caveats), 16 (AI engineering decisions) if you want more depth

### "I want to understand one specific technical decision"
1. `explanations.md` section 13 — Key Decisions & Why
2. `docs/AIE_Final_Project_Summary_Diesel_Predictive_Maintenance.md` section 6 — AI Engineering Decisions (organized by competency)
3. `docs/Diesel_PdM_Master_Build_Plan.md` — the relevant phase section (original reasoning at decision time)

### "I want a quick results summary"
1. `PROJECT_STATE.md` — gate status table
2. `docs/AIE_Final_Project_Summary_Diesel_Predictive_Maintenance.md` section 5 — results table

---

## Key Facts (Quick Reference)

| Item | Value |
|------|-------|
| Fault classifier | XGBoost, Macro-F1 = 1.0 (4 classes) |
| Severity regressor | XGBoost, RMSE = 0.256% (fault-only rows) |
| RAG retrieval | ChromaDB, hit@1 = 100%, MRR = 1.0, nDCG@5 = 1.0 |
| Generation | Claude claude-sonnet-4-6, LLM-as-judge faithfulness 4–5/5 |
| Deployment | FastAPI + Docker, `docker compose up` → `/diagnose` works |
| Eval command | `python -m eval.run` → `reports/eval_report.md` |
| Primary learning doc | `explanations.md` |
