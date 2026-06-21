# Diesel Predictive Maintenance — Master Build Plan

**Owner:** Ashraf Bou Hamdan
**Project:** ML fault diagnosis + RAG safe-repair retrieval (SE Factory Final Project / capstone)
**Window:** ~14 days, 6–8 hrs/day
**North star:** Impress recruiters & instructors by making *engineering judgment* visible — not by chasing accuracy. The eval harness and the working predict→fix loop are the headline.

---

> **ARCHIVED — Project complete as of June 2026. All 6 phases delivered. Phase gates: all green.**
>
> This document records the original build plan written before construction began. Read it to understand the reasoning behind architectural choices. A few recommendations below were superseded by what was actually discovered during the build — key corrections are noted inline. For what was actually built and why, see `explanations.md`.
>
> **Known superseded recommendations in this document:**
> - Step 0.2 Option A (`scipy.io.loadmat`) — **does not work** on these `.mat` files (MATLAB MCOS table objects). Actual solution: custom pure-Python MCOS parser (`mat_to_csv.py`). See correction note at Step 0.2.
> - Deep learning comparison was fully completed (MLP + 1D-CNN), not cut. See Phase 2 results in `explanations.md`.

---

## How to read this plan

Each step has: **the decision**, **your options (with a recommendation)**, **what you build**, and a **checkpoint** (a concrete "done when" test). Don't move past a checkpoint until it's green. The checkpoints are deliberately small so you always have a working thing.

The work is organized in **6 phases** across the architecture layers:

```
Layer 0  Foundations        (repo, env, data contract)
Layer 1  Data & Features    (load, clean, EDA, feature strategy)
Layer 2  ML Component       (classifier + regressor, baseline → DL)
Layer 3  RAG Component      (manual ingest, retrieval, generation)
Layer 4  Integration        (LangGraph supervisor, predict→fix loop)
Layer 5  Eval Harness       (the headline deliverable)
Layer 6  Deploy & Story     (Docker, FastAPI, observability, CV/demo)
```

---

# PHASE 0 — Foundations (Day 1)

**Goal:** A repo that runs, the on-disk `.mat` dataset loaded and actually looked at, and a written data contract. No modeling yet.

### Step 0.1 — Repo scaffold
**Decision:** monorepo vs split services.
- **Option A (recommended):** single repo, clean package layout (`/data`, `/ml`, `/rag`, `/api`, `/eval`, `/notebooks`). Simplest for a solo 14-day build; you can still containerize two services from one repo.
- Option B: separate repos per service. More "microservice-pure" but overhead you don't need.

**Build:** repo + virtualenv (uv), `pyproject.toml`, pre-commit (ruff/black), a one-line README stating the project thesis.

**Checkpoint 0.1:** `git clone` → install → `python -c "import project"` runs clean on a fresh env.

### Step 0.2 — Dataset load + first look
> **Reality note:** the dataset is already on disk under `Diesel Engine Faults Features Dataset (3500-DEFault)/` as **four MATLAB `.mat` files**, not a Kaggle CSV: `Features_2500RPM_{0,15,30,60}dB_full.mat`. The four files are the same scenarios at four noise levels (the `dB` suffix; treat higher dB as cleaner until confirmed). **Confirm this on load — do not assume.**

**Decision:** how to get from `.mat` to a tabular frame.
- ~~**Option A (recommended):** write a `load_mat.py` that `scipy.io.loadmat`s a chosen file~~ — **⚠️ SUPERSEDED: `scipy.io.loadmat` cannot read these files.** They store MATLAB MCOS table objects (not simple structs). `scipy`, `h5py`, and Octave were all attempted. **What actually worked:** a custom pure-Python MCOS binary parser (`mat_to_csv.py`) that reads the file subsystem directly. Output verified bit-faithful. See `explanations.md` section 5 and `src/data/mat_to_csv.py`.
- Option B: cite the Mendeley/IEEE original + Kaggle CSV mirror (`sujaykapadnis/diesel-engine-faults-features-dataset-3500`) in the README for provenance — this also works as a fallback.

**Build:** `load_mat.py` (idempotent) → load → print top-level keys, array shapes/dtypes, `df.shape`, `df.head()`, target distributions. **First job is to confirm structure**: how many rows, how many feature columns (the plan expects ~84), and where the `fault_type` and `severity` labels live (embedded in the `.mat`, or implied by file/group).

**Checkpoint 0.2:** you can state out loud, *from the actual loaded file*: row count, the feature columns' meaning (pressure vs the 24 harmonics × magnitude/phase/freq), the 4 class counts, the severity range — **and which noise level(s) you loaded**. If the `.mat` doesn't expose labels the way the plan assumes, you've found a real gap — resolve it here before moving on. If you can't explain a column, you're not done.

### Step 0.3 — Data contract (write it down)
**Build:** a short `DATA_CONTRACT.md`: input schema (feature names, types, ranges), the two outputs (fault_type ∈ 4 classes, severity ∈ [0, ~50]), and the **synthetic-data caveat** stated honestly (physics-based, peer-reviewed, simulation chosen to avoid destructive real-engine tests).

**Checkpoint 0.3:** the contract is the single source of truth that both the ML and API input validation will import. Stating the caveat *yourself, first* is a maturity signal — don't let an interviewer "catch" it.

> **Phase 0 outcome:** working repo, inspected data, written contract. You understand the data before touching a model.

---

# PHASE 1 — Data & Features (Day 2)

**Goal:** A reproducible preprocessing pipeline and a feature strategy you can defend.

### Step 1.0 — Noise-level strategy (new — the dataset forces this choice)
**Decision:** the data ships at four noise levels (`0/15/30/60 dB`). You must decide which you model on — the original plan silently assumed one clean table.
- **Option A (recommended):** train the headline models on the **cleanest** level (likely `60dB`), then report performance **degradation across `30 → 15 → 0 dB`** as a noise-robustness section. This turns the four files into a free, defensible eval axis and feeds straight into the Phase 5 harness — a strong "I thought about deployment noise" talking point.
- Option B: pool all four levels into one training set (built-in augmentation). Simpler story, but you lose the clean robustness curve; if you do this, *say why*.
- Option C: pick one realistic mid level (`30dB` or `15dB`) and treat the rest as future work. Acceptable fallback if time is tight.

**Build:** confirm the dB ordering empirically (load two levels, compare feature variance), pick a primary level, and record the choice + rationale in `DATA_CONTRACT.md`.

**Checkpoint 1.0:** `DATA_CONTRACT.md` states which level is primary, why, and how the others are used (robustness eval vs augmentation vs future work).

### Step 1.1 — EDA that earns its keep
**Build:** target distributions (show the imbalance: ~250/250/1500/1500), feature correlation heatmap, severity distribution per class, a couple of harmonic-magnitude plots by fault type.

**Checkpoint 1.1:** one notebook with 4–5 plots, each with a one-sentence takeaway. The imbalance plot is mandatory — it's a recurring talking point.

### Step 1.2 — Split strategy
**Decision:** how to split with imbalance + a regression target.
- **Option A (recommended):** stratified split on fault_type, fixed seed, train/val/test. Keep the test set sealed until the very end.
- Option B: stratified k-fold CV for model selection, single held-out test for final. Better, slightly more work — recommended if time allows.

**Checkpoint 1.2:** class proportions roughly preserved across splits (print them). Test set is sealed and you commit to not looking at it.

### Step 1.3 — Feature strategy on the 84 columns
**Decision:** raw vs reduced. This is a portfolio talking point — do the comparison, don't just pick one.
- **Option A:** all 84 raw features → tree models handle high-dim fine.
- **Option B (recommended to *show*):** PCA, plus feature-importance ranking → compare "raw vs engineered" performance. The curriculum explicitly rewards this comparison (Week 3).
- Option C: domain-driven selection (e.g. first N harmonics) — nice to mention as future work.

**Build:** an sklearn `Pipeline` (scaler → optional PCA) so preprocessing is reproducible and serializable. **Never fit the scaler on test.**

**Checkpoint 1.3:** `pipeline.fit_transform(X_train)` works, is saved as an artifact, and you can articulate the raw-vs-PCA trade-off in two sentences.

> **Phase 1 outcome:** sealed splits, a saved preprocessing pipeline, and the imbalance + feature story ready to narrate.

---

# PHASE 2 — ML Component (Days 3–5)

**Goal:** Two trained, evaluated, serialized models (fault classifier + severity regressor), with a classical baseline and a DL comparison.

### Step 2.1 — Classical baselines first (always)
**Decision:** which baseline.
- **Option A (recommended):** RandomForest for both tasks — matches the published benchmark (RF RMSE ≈ 0.10%), so you have a defensible bar.
- Option B: XGBoost — usually a bit stronger, great to include as the "tuned" model.
- **Recommended path:** RF as the honest baseline, XGBoost as the improved classical model. Report both.

**Build:** classifier (4-class, `class_weight='balanced'`) + regressor. Log metrics to an experiment tracker (even a CSV/MLflow-lite is fine).

**Checkpoint 2.1:** classifier beats majority-class baseline on **macro-F1** (not accuracy — accuracy lies under imbalance); regressor is in the neighborhood of the published RMSE. Per-class metrics printed.

### Step 2.2 — Deep learning comparison
**Decision:** is DL in scope? (It satisfies the Week 7 "DL vs classical" signal — worth it if Phase 2 is on schedule.)
- **Option A (recommended):** small MLP on the 84 features. Cleanest DL story for tabular/spectral data.
- Option B: 1D-CNN treating the harmonic sequence as a signal — stronger *narrative* (you're respecting the signal structure) but more work.
- Option C (fallback): skip DL, note it as planned. The final project only requires one ML component; ML-only still passes. **Don't let DL sink the timeline.**

**Build:** PyTorch model, same splits, same eval. The deliverable is the **honest comparison**, including if the classical model wins (it often does on tabular — saying so is a senior signal).

**Checkpoint 2.2:** a single comparison table: RF vs XGBoost vs MLP/CNN, on macro-F1 and RMSE, same test set. A short written verdict on "when I'd pick which."

### Step 2.3 — Error analysis
**Build:** confusion matrix, which classes get confused (likely the two big classes vs each other, or normal vs intake given small N), residual plot for severity.

**Checkpoint 2.3:** you can name your model's top-2 failure modes and a hypothesis for each. This is what instructors probe.

### Step 2.4 — Serialize
**Build:** save models + preprocessing pipeline as versioned artifacts; a `predict()` function that takes raw input → returns `{fault_type, confidence, severity}`.

**Checkpoint 2.4:** load artifacts in a fresh process, predict on one row, get sane output. This is the contract the API and the agent will call.

> **Phase 2 outcome:** serialized models, a defensible comparison table, error analysis. The ML half is done and explainable.

---

# PHASE 3 — RAG Component (Days 6–8)

**Goal:** Ask "what do I do about a [fault]?" and get the right manual section back, safely framed, with a citation.

### Step 3.1 — Manual ingestion
**Build:** parse the confirmed Perkins 1104E/1106E troubleshooting PDF. Clean the extraction artifacts (the "j o b" spacing). Chunk by **troubleshooting entry** (each symptom = one logical chunk), keeping the section title as metadata.

**Decision:** chunking granularity.
- **Option A (recommended):** semantic chunks per troubleshooting entry — aligns chunks with retrieval targets, which makes eval clean.
- Option B: fixed-size token windows — simpler but splits procedures awkwardly. Avoid for structured manuals.

**Checkpoint 3.1:** N clean chunks, each tagged with its section title; you can print the chunk for "Low Power/Poor Response."

### Step 3.2 — Vector store + retrieval
**Decision:** store and retrieval mode.
- **Option A (recommended):** Chroma (local, zero infra) with an open embedding model.
- Option B: FAISS — faster, slightly more manual. Either is fine; pick one and justify.
- **Retrieval:** start dense-only, then add **hybrid (BM25 + dense) + a re-ranker** — this satisfies the Week 8 advanced-RAG signal and measurably improves results. Do dense first (working), then upgrade.

**Build:** ingest → embed → store; a `retrieve(query, k)` returning chunks + scores + source metadata.

**Checkpoint 3.2:** querying "loss of power" returns the low-power / fuel / compression entries in the top-k. Eyeball it before trusting it.

### Step 3.3 — Generation with safety framing
**Build:** a prompt that takes (predicted fault, severity, retrieved chunks) → produces a **grounded, cited, safety-first** repair summary. Must refuse to invent steps not in the retrieved context (anti-hallucination instruction + "cite the section").

**Checkpoint 3.3:** output for a sample fault includes only manual-grounded steps, leads with the relevant safety warning, and names the source section. No invented torque specs.

> **Phase 3 outcome:** a standalone RAG service that turns a fault name into a safe, cited repair procedure.

---

# PHASE 4 — Integration: the predict→fix loop (Days 8–9)

**Goal:** One entry point: raw sensor row in → diagnosis + severity + safe repair procedure out. This is the demo money-shot.

### Step 4.1 — Orchestration shape
**Decision:** how much agent.
- **Option A (recommended):** LangGraph supervisor → ML specialist node → RAG specialist node → composer. Matches your agreed architecture and the multi-agent narrative.
- Option B: a plain function pipeline (ML → map → RAG). Simpler, less "agentic." Use as fallback if LangGraph eats time.
- **Recommendation:** LangGraph for the headline, but keep the plain pipeline working underneath so you're never blocked.

### Step 4.2 — The join (your mapping artifact)
**Build:** wire in the fault-type → manual-section mapping. ML predicts the class → mapping selects the candidate sections → severity sets the urgency framing → RAG retrieves + generates.

**Checkpoint 4.2:** end-to-end on a held-out row: classifier says "compression reduction, 34%" → system retrieves misfire/low-power entries → returns a high-urgency, cited repair summary. The whole loop runs in one call.

> **Phase 4 outcome:** the working "predict → fix" loop. This is the 30-second demo that sells the project.

---

# PHASE 5 — Eval Harness (Days 10–11) — THE HEADLINE

**Goal:** One harness that evaluates ML, retrieval, and generation, and produces a report you can put on screen. *This is the single highest-leverage thing in the project — most grads can't build or defend one.*

### Step 5.1 — ML metrics
**Build:** macro-F1, per-class precision/recall, confusion matrix, severity RMSE/MAE — vs the published baseline. Imbalance surfaced explicitly.

### Step 5.2 — Retrieval metrics
**Build:** using your mapping as ground truth, compute **hit@k, MRR, nDCG** over a set of fault→expected-section pairs. This is exactly why the mapping was built as an artifact.

### Step 5.3 — Generation quality (LLM-as-judge)
**Build:** an LLM-as-judge scoring **faithfulness** (are steps grounded in retrieved text?), **safety** (is the warning present?), and **relevance**. Small golden set, fixed rubric.

**Decision:** judge rigor.
- **Option A (recommended):** LLM-as-judge with a written rubric + a few human-verified examples to anchor it.
- Option B: pure human eval — doesn't scale but include a few as ground truth for the judge.

**Checkpoint 5 (the big one):** `python -m eval.run` produces one report: ML table vs baseline, retrieval metrics, generation scores, plus the imbalance and synthetic-data notes. **If an interviewer asks "how do you know it works?" — this report is the answer.**

> **Phase 5 outcome:** a defensible, reproducible eval report across all three components. This is what gets you hired.

---

# PHASE 6 — Deploy & Story (Days 12–14)

**Goal:** Production-style services, observability, and a narrative you can deliver in 2 minutes.

### Step 6.1 — Services
**Build:** Dockerized FastAPI. Two endpoints minimum: `/predict` (ML) and `/diagnose` (full loop). Input validation imports the data contract. Versioned model loading.

**Checkpoint 6.1:** `docker compose up` → hit `/diagnose` with a sample row → get the full result. Cold-start works on another machine.

### Step 6.2 — Observability
**Build:** LangSmith tracing on the agent/RAG; basic structured logging + p50/p95 latency on the API. Show a trace of one full predict→fix run.

**Checkpoint 6.2:** you can open a trace and walk an interviewer through each hop.

### Step 6.3 — The narrative layer
**Build:**
- README with architecture diagram, the predict→fix story, the eval report, and the honest caveats (synthetic data, imbalance, electronic-vs-physical fault nuance in the manual).
- A 60–90s demo (screen recording or live): one sensor row → diagnosis → safe cited repair.
- CV bullet: *"Built and deployed a diesel-engine predictive-maintenance system pairing a fault-classification + severity-regression model with a RAG service over OEM service manuals, evaluated with a unified ML + retrieval + LLM-as-judge harness; containerized FastAPI with tracing."*

**Checkpoint 6.3:** a non-expert understands the demo; an expert is satisfied by the eval report and your caveats.

> **Phase 6 outcome:** deployed, observable, and *narratable*. The project is now a hiring asset, not just code.

---

## The recruiter/instructor scorecard (what they're actually grading)

| What they look for | Where you prove it |
|---|---|
| Can frame a real problem | Phase 0 thesis + data contract |
| Honest about data limits | Synthetic caveat, imbalance — stated first |
| Classical-vs-DL judgment | Phase 2 comparison table + verdict |
| Real RAG, not a toy | Phase 3 hybrid retrieval + re-ranking + citations |
| Systems thinking | Phase 4 predict→fix loop, LangGraph |
| **Can defend that it works** | **Phase 5 eval harness — the headline** |
| Production readiness | Phase 6 Docker, tracing, latency |
| Domain credibility | Throughout — your mechatronics moat in the narration |

---

## Timeline at a glance

| Days | Phase | Outcome |
|---|---|---|
| 1 | 0 Foundations | repo + inspected data + contract |
| 2 | 1 Data & Features | splits + pipeline + imbalance story |
| 3–5 | 2 ML | serialized models + comparison + error analysis |
| 6–8 | 3 RAG | cited, safe repair retrieval |
| 8–9 | 4 Integration | working predict→fix loop |
| 10–11 | 5 Eval | the unified report (headline) |
| 12–14 | 6 Deploy & Story | Docker + tracing + demo + CV |

**Buffer reality:** the schedule is tight. If you slip, the protected items are the **predict→fix loop (Phase 4)** and the **eval harness (Phase 5)** — those are the hiring signals. DL comparison and hybrid-retrieval upgrades are the first things to cut to "future work" if needed. Never cut the eval harness.
