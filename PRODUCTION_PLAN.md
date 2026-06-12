# Production Readiness Plan

Demo date: 2026-06-14. All phases below begin after the demo passes.

---

## Demo Day Checklist (before anything else)

1. Set `ANTHROPIC_API_KEY` in `.env`
2. Commit the 6 staged fixes (Dockerfile, pyproject.toml, main.py, test_integration.py, ragas_eval.py, static/index.html)
3. Run `python -m eval.run` — capture the full report (RAGAS + LLM-as-judge numbers)
4. Run `docker compose up` and hit `/diagnose` with a real fault row
5. Open `http://localhost:8000/static/index.html` and walk through the demo UI

---

## Phase A — Security Baseline (Day 1–2 post-demo)

**Goal:** Safe to share a URL without it being abused.

| Task | What to do |
|------|-----------|
| API authentication | Add `X-API-Key` header middleware in `main.py`. Single static key from env var (`API_KEY`). Reject 401 if missing or wrong. |
| Rate limiting | Add `slowapi` (1 line on `/diagnose` — it calls the LLM). Cap at ~10 req/min per IP. |
| Secrets hardening | Document `.env.production.example`. Never commit `.env`. Add `API_KEY` to that template. |
| Docker: non-secret env vars | Move non-secret config (ports, log level) to `docker-compose.yml` `environment:` block. Keep secrets in `.env` only. |

---

## Phase B — Operational Reliability (Day 2–4 post-demo)

**Goal:** Crashes don't stay down; deploys are automated.

| Task | What to do |
|------|-----------|
| Restart policy | Add `restart: unless-stopped` to the `api` service in `docker-compose.yml` |
| Multi-worker | Change `CMD` in `Dockerfile` to Gunicorn + uvicorn workers: `gunicorn src.api.main:app -w 2 -k uvicorn.workers.UvicornWorker` |
| GitHub Actions CI | Add `.github/workflows/ci.yml`: run `pytest`, `ruff check`, and `docker build` on every push to `main` |
| Structured logging | Switch `basicConfig` in `main.py` to JSON format (add `python-json-logger`). Makes log aggregation (Datadog, CloudWatch, etc.) trivial. |
| LangSmith tracing | Set `LANGSMITH_API_KEY` + `LANGCHAIN_TRACING_V2=true` in `.env` — already wired in `supervisor.py`, just needs the key |

---

## Phase C — Code Quality (Day 4–7 post-demo)

**Goal:** The codebase is maintainable and the eval numbers are locked in.

| Task | What to do |
|------|-----------|
| `supervisor.py` tests | Write `tests/test_supervisor.py` — mock `ml_node` and `rag_node`, assert graph routes correctly |
| Lock eval numbers | After running `eval.run` with the API key, save the report to `reports/eval_report_v1.json` and commit it as the baseline |
| DL model doc gap | Add a one-line note to `src/ml/predict.py` that MLP/CNN are comparison-only and not in the inference path |
| Model versioning | Add a `version` + `trained_at` field to `comparison_table.json`; load and expose on `/health/ready` response |
| Input abuse protection | Add a `max_value=1e6` bound to `FeatureVector` in `schemas.py` — current check only rejects `inf`/`nan` |

---

## Phase D — Optional Enhancements (if time allows)

| Task | Value |
|------|-------|
| Response caching | Cache `/diagnose` results for identical feature vectors (Redis or in-memory LRU). LLM calls are the cost bottleneck. |
| Diagnosis audit log | Append each `/diagnose` request+result to a JSONL file or Postgres table for retraining feedback |
| Staging environment | Second `docker-compose.staging.yml` pointing at a test API key and a separate RAG store |
| BM25 hybrid retrieval | Already noted in CLAUDE.md as "cut first if behind" — add now if retrieval quality needs improvement |

---

## Sequencing Summary

```
Demo Day
  └─ A: Security    (must before sharing URL)
       └─ B: Ops    (must before leaving it unattended)
            └─ C: Quality  (must before calling it v1.0)
                 └─ D: Enhancements  (ongoing)
```

Estimated total effort: **4–7 days** of focused work after demo.
