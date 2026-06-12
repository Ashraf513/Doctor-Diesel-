# Doctor Diesel — Project Report

**Diesel Engine Predictive Maintenance**
**Author:** Ashraf Bou Hamdan | **Program:** AI Engineering Bootcamp (SE Factory — Project 8) | **Date:** June 2026

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [Why This Project Matters](#2-why-this-project-matters)
3. [The Dataset](#3-the-dataset)
4. [System Architecture](#4-system-architecture)
5. [Phase 0 — Foundations](#5-phase-0--foundations)
6. [Phase 1 — Data & Feature Engineering](#6-phase-1--data--feature-engineering)
7. [Phase 2 — Machine Learning Component](#7-phase-2--machine-learning-component)
8. [Phase 3 — RAG Component](#8-phase-3--rag-component)
9. [Phase 4 — Integration: The Predict → Fix Loop](#9-phase-4--integration-the-predict--fix-loop)
10. [Phase 5 — Evaluation Harness](#10-phase-5--evaluation-harness)
11. [Phase 6 — Deployment](#11-phase-6--deployment)
12. [Key Technical Decisions & Trade-offs](#12-key-technical-decisions--trade-offs)
13. [Results Summary](#13-results-summary)
14. [Important Notes & Honest Caveats](#14-important-notes--honest-caveats)
15. [Glossary](#15-glossary)

---

## 1. What Is This Project?

Imagine a diesel engine running in a factory, a power plant, or a remote generator. Over time, parts wear down. Cylinders lose compression, fuel injectors deliver less fuel, or the air intake gets restricted. If you catch these problems early, you can fix them cheaply. If you miss them, the engine fails catastrophically.

**Doctor Diesel is an end-to-end AI system that does two connected things:**

1. **DIAGNOSE** — Given 84 sensor readings from the engine, it predicts *what fault* the engine has (if any) AND *how severe* that fault is (as a percentage, 0–50%).
2. **PRESCRIBE** — It then looks up the official Perkins manufacturer service manual and retrieves the exact repair procedure for that fault, with safety warnings included.

**The one-line summary:**
> Raw sensor data in → Fault name + severity + safe repair instructions out.

> **WHY IT MATTERS:** This project maps to the single most-hired AI role in manufacturing: Predictive Maintenance Engineer. Every factory, fleet operator, and energy company wants this capability.

---

## 2. Why This Project Matters

### The Strategic Logic

Traditional maintenance is either reactive (fix it when it breaks) or purely rule-based (a PLC fires an alarm when one sensor crosses a fixed threshold). Both approaches have a critical weakness: they catch problems too late, or only catch the obvious ones.

Machine learning changes this fundamentally. Instead of one threshold on one sensor, an ML model learns the multivariate pattern across dozens of pressure and vibration readings — and it can name the specific fault mode before any single threshold trips. That is the difference between a smoke alarm and a fire investigator.

Adding RAG (Retrieval-Augmented Generation) closes the loop: the system does not just tell you "there is a problem", it tells you exactly what the manufacturer says to do about it, with the source citation included. No hallucinated steps. No invented torque specs.

### The Interview Narrative

> *"A PLC fires an alarm when one sensor crosses a fixed threshold. My ML model learns the multivariate pattern across pressures and vibration and names the fault mode before any single threshold trips — then retrieves the manufacturer's safe repair procedure. I am bridging the rule-based maintenance world with learned diagnostics."*

---

## 3. The Dataset

**Source:** Cardoso et al., *Machines* 2023, 11, 530 (MDPI) — a peer-reviewed paper that built a physics-based simulation of a 6-cylinder diesel engine.

### 3.1 Dataset at a Glance

| Property | Detail |
|----------|--------|
| Total rows | 3,500 per noise file × 4 files = 14,000 total |
| Feature columns | 84 raw (60 informative after cleanup) |
| Noise levels | 0 dB (noisiest), 15 dB, 30 dB, 60 dB (cleanest) |
| Primary training file | 60 dB — cleanest signal |
| Fault types | 4 classes (Normal, Intake, Compression, Fuel) |
| Second target | Severity — 0 to 50.8% (how bad is it?) |
| Missing values | None |

### 3.2 The 84 Features — What They Mean

| Feature Group | Columns | Count | What It Measures |
|---------------|---------|-------|-----------------|
| Max pressure (Mp) | Mp_1 … Mp_6 | 6 | Peak pressure inside each cylinder during combustion |
| Mean pressure (μ) | mu_1 … mu_6 | 6 | Average pressure inside each cylinder |
| Harmonic frequency (F_k) | F_k1 … F_k24 | 24 | **CONSTANT at 2500 RPM — always the same value, zero information** |
| Harmonic amplitude (A_k) | A_k1 … A_k24 | 24 | Strength of each vibration harmonic in the crankshaft |
| Harmonic phase (P_k) | P_k1 … P_k24 | 24 | Timing shift of each vibration harmonic |

> **KEY INSIGHT:** The 24 F_k columns are CONSTANT across all rows (the engine always runs at 2500 RPM, so frequency never changes). They carry zero information and are dropped before training. After dropping them: 84 → 60 useful features.

### 3.3 The Four Fault Types

| Class | Name | What Goes Wrong | Count | % of Data |
|-------|------|-----------------|-------|-----------|
| 0 | Normal | Engine is healthy — no fault | 250 | 7.1% |
| 1 | Intake | Air intake manifold pressure is reduced (less air enters the engine) | 250 | 7.1% |
| 2 | Compression | One or more cylinders lose compression (worn piston rings, bad valves) | 1,500 | 42.9% |
| 3 | Fuel | One or more fuel injectors deliver less fuel than commanded | 1,500 | 42.9% |

> **CLASS IMBALANCE — IMPORTANT:** Normal and Intake have only 250 rows each, while Compression and Fuel have 1,500 each. A naive model could score 85% accuracy by ALWAYS guessing Compression or Fuel. That is why we use **Macro-F1** as the primary metric — it gives equal weight to all four classes, regardless of how many examples each has.

### 3.4 The Noise Levels — Why Four Files?

| File suffix | Signal Quality | Role in This Project |
|-------------|---------------|---------------------|
| 60 dB | Cleanest (best) | Primary training and evaluation dataset |
| 30 dB | Good | Robustness check — does the model still work? |
| 15 dB | Noisy | Robustness check — degradation test |
| 0 dB | Very noisy | Robustness check — worst case |

![Noise Comparison](notebooks/outputs/noise_comparison.png)
*Feature variance across noise levels. 60 dB is ~180× cleaner than 0 dB.*

---

## 4. System Architecture

The system is built in 6 layers. Each layer has one job. No layer talks directly to a layer that is more than one level away — this is called **separation of concerns**.

```
RAW SENSOR DATA (84 columns)
          │
          ▼
  [src/data/]  ── Load CSV → Drop constant F_k cols → Scale features → 60 features
          │
          ▼
  [src/ml/]   ── XGBoost Classifier (Which fault? 4 classes)
                  XGBoost Regressor  (How severe? 0–50%)
          │
          ▼
  [src/integration/]  ── diagnose() entry point
          │         ▲      LangGraph supervisor: ML node → RAG node
          │    [src/rag/]  ─ PDF ingest → ChromaDB (118 chunks)
          │                  retrieve() → generate() → cited repair summary
          ▼
  [src/api/]   ── FastAPI: POST /predict  |  POST /diagnose
          │
          ▼
  [eval/run.py]  ── Unified report: ML metrics + Retrieval metrics + LLM-as-judge
```

### Layer Boundaries (The Golden Rule)

Every layer can only call the layer directly below it:
`src/api` → `src/integration` → (`src/ml` + `src/rag`)

`src/ml` and `src/rag` never import from each other. This prevents circular dependencies and makes each piece independently testable.

> **SHORT-CIRCUIT:** If the ML model predicts 'Normal' (engine is healthy), the system immediately returns a "no fault" result and does NOT call the RAG layer. There is nothing to repair if the engine is fine.

---

## 5. Phase 0 — Foundations

**Goal:** A working repository, the dataset loaded and inspected, and a written data contract.

### What We Built
- Python package (monorepo layout: /src, /data, /eval, /notebooks, /tests)
- Virtual environment with all dependencies pinned in `requirements.txt`
- Data loading script (`src/data/load.py`) that reads CSV files into pandas DataFrames
- `DATA_CONTRACT.md` — the single written source of truth about the dataset
- Docker + docker-compose setup for containerized deployment
- `.env.example` for API keys (Anthropic, LangSmith)

### The Data Contract

Before writing a single model, we wrote down exactly what the data looks like. `DATA_CONTRACT.md` defines:
- Exactly which columns are inputs (84 features) and which are targets (`Fault_type`, `Severity`)
- What each column means physically
- The class distribution (imbalance! 250/250/1500/1500)
- The honest caveat that this is synthetic simulation data, not real sensor recordings
- The published baseline to beat (RF RMSE ≈ 0.10%)

> **INTERVIEW TIP:** Stating the synthetic-data caveat YOURSELF, upfront, before anyone asks — is a maturity signal. It shows you understand the limitations of your own system.

---

## 6. Phase 1 — Data & Feature Engineering

**Goal:** Clean splits, a reusable preprocessing pipeline, and an EDA that tells a story.

### 6.1 Exploratory Data Analysis (EDA)

![Class Distribution](notebooks/outputs/class_distribution.png)
*Class distribution. Normal and Intake are rare (7% each). This imbalance must be handled explicitly.*

![Severity by Fault](notebooks/outputs/severity_by_fault.png)
*Severity distribution per fault type. Severity ranges 0–50%, with Normal always at 0.*

![Feature Correlation](notebooks/outputs/feature_correlation.png)
*Feature correlation heatmap. Harmonic features show block correlation structure.*

![Top Features Violin](notebooks/outputs/top_features_violin.png)
*Top feature distributions by fault class (violin plots).*

### 6.2 The Feature Pipeline

| Step | What It Does | Why |
|------|-------------|-----|
| 1. VarianceThreshold | Drops the 24 F_k columns (constant → zero variance) | Zero-variance features add no information and waste compute |
| 2. StandardScaler | Subtracts mean, divides by std → each feature has mean=0, std=1 | Prevents features with large numerical ranges from dominating the model |
| 3. Optional PCA | Further dimensionality reduction (95% variance explained) | Portfolio talking point; trees don't need it but neural nets can benefit |

> **NO DATA LEAKAGE:** The scaler is fitted ONLY on training data, then applied to validation and test sets. Fitting on the whole dataset would leak test set information into training — artificially inflating performance.

### 6.3 Train / Validation / Test Splits

| Split | Size | Purpose |
|-------|------|---------|
| Training | ~70% | The model learns from this |
| Validation | ~15% | Used during training to tune hyperparameters |
| Test (SEALED) | ~15% | Only looked at once, at the very end — the honest measure of performance |

The split is **STRATIFIED** on `fault_type` — each split preserves the same ratio of Normal/Intake/Compression/Fuel as the original dataset.

---

## 7. Phase 2 — Machine Learning Component

**Goal:** Predict the fault type (4-class classification) AND the severity (regression), with a classical baseline and a deep-learning comparison.

### 7.1 The Two ML Tasks

| Task | Type | Output | Model Used |
|------|------|--------|------------|
| Fault Classification | Classification (4 classes) | Normal / Intake / Compression / Fuel | XGBoost Classifier |
| Severity Regression | Regression (continuous number) | 0 to 50.8% (how bad is the fault) | XGBoost Regressor |

### 7.2 Models Tested — Classical vs. Deep Learning

#### Random Forest (Classical Baseline)
A Random Forest builds hundreds of decision trees, each trained on a random subset of the data and features. The final prediction is a vote across all trees. It is the published benchmark model from the original paper.

- `n_estimators=300` (300 trees)
- `class_weight='balanced'` — gives extra weight to rare classes (Normal, Intake)
- No GPU needed, very fast inference

#### XGBoost (Best Classical Model — PRODUCTION CHOICE)
XGBoost builds trees sequentially: each new tree corrects the errors made by the previous ones. Typically stronger than Random Forest on tabular data.

- `n_estimators=400`, `max_depth=6`, `learning_rate=0.05`
- `subsample=0.8`, `colsample_bytree=0.8` — regularization to prevent overfitting
- Explicit `sample_weight` vector (inverse-frequency weighting for imbalance)

#### Multi-Layer Perceptron / MLP (Deep Learning)
A neural network with a shared 'backbone' (3 hidden layers: 256→128→64 neurons) and two output 'heads' — one for classification, one for regression. Both tasks are trained simultaneously (multi-task learning).

```
Input (60) → Dense(256) → BatchNorm → ReLU → Dropout
           → Dense(128) → BatchNorm → ReLU → Dropout
           → Dense(64)  → BatchNorm → ReLU → Dropout
           → [Classifier Head (4 classes)] | [Regressor Head (1 value)]
```

Result: Macro-F1 = 0.90 — useful DL ablation but loses to trees on clean tabular data.

#### 1D Convolutional Neural Network (Best Deep Learning Model)
The 1D-CNN treats the 24 harmonic amplitudes (A_k) and phases (P_k) as a signal rather than independent numbers. Two CNN channels (one for amplitude, one for phase) learn local patterns across harmonics. A separate MLP branch handles the 12 pressure features.

```
A_k[24] + P_k[24] → Conv1D(32) → Conv1D(64) → AdaptiveAvgPool → Flatten ─┐
                                                                            ├→ Dense(128) → [Clf | Reg]
Pressure[12]       → Dense(32) ──────────────────────────────────────────┘
```

This architecture respects the **signal structure** of vibration data — harmonic components are ordered (1st, 2nd, 3rd harmonic...) and the CNN can detect patterns across neighboring harmonics.

Result: Macro-F1 = 0.975 — better than MLP, not quite as good as XGBoost on clean data, but the structural bias would likely close the gap on noisy real-world data.

![Training Curves](notebooks/outputs/training_curves_mlp.png)
*MLP training curves. Loss decreasing smoothly confirms no major overfitting.*

### 7.3 Model Comparison Results

| Model | Type | Macro-F1 | RMSE % (Severity) | Verdict |
|-------|------|----------|-------------------|---------|
| Random Forest | Classical | 1.000 (perfect) | 0.27% | Strong baseline — matches paper |
| **XGBoost ★** | **Classical** | **1.000 (perfect)** | **0.24%** | **PRODUCTION MODEL** |
| 1D-CNN | Deep Learning | 0.975 | 0.62% | Best DL — harmonic inductive bias |
| MLP | Deep Learning | 0.900 | 1.10% | Useful ablation — no structural advantage |
| Published RF (paper) | Classical | N/A | 0.10% (all rows) | Easier scope — not directly comparable |

> **RMSE NOTE:** Our RMSE (0.24%) is higher than the paper's (0.10%). This is NOT because our model is worse — we evaluate on **fault-only rows** (the honest harder scope). The paper includes Normal rows where severity is always 0, which trivially lowers RMSE.

### 7.4 When to Use Which Model

| Scenario | Best Model | Reason |
|----------|-----------|--------|
| Clean sensor data, production | XGBoost | Perfect F1, lowest RMSE, fastest inference, no GPU needed |
| Noisy / real-world sensors | 1D-CNN | Harmonic inductive bias helps when signal quality degrades |
| Ablation / research | MLP | Confirms that structure matters — CNN earns its complexity |

### 7.5 Confusion Matrix Analysis

![Confusion Matrices](notebooks/outputs/confusion_matrices.png)
*Confusion matrices for all four models. Tree models achieve perfect separation on 60 dB data.*

![XGBoost Residuals](notebooks/outputs/residuals_xgboost.png)
*XGBoost severity residuals. Errors are small and randomly distributed — no systematic bias.*

---

## 8. Phase 3 — RAG Component

**Goal:** Given a fault type, retrieve the correct repair procedure from the Perkins manual and generate a safe, cited summary.

### 8.1 What is RAG? (For Beginners)

**RAG = Retrieval-Augmented Generation:**

1. **RETRIEVAL** — Search a knowledge base (the engine manual) to find the most relevant sections for your query.
2. **AUGMENTED** — Pass those retrieved sections to an LLM (Claude) as context.
3. **GENERATION** — The LLM generates a response using ONLY the provided context — it cannot invent facts.

**Why RAG instead of just asking an LLM directly?**
- LLMs can hallucinate — they can invent plausible-sounding but wrong repair steps
- We want answers grounded in a specific manual (Perkins 1104E/1106E), not generic internet knowledge

### 8.2 The Manual

**Perkins 1104E/1106E Troubleshooting Manual** — a real manufacturer document with structured troubleshooting entries, each containing: a symptom title, probable causes, safety warnings, and recommended repair steps.

### 8.3 Step 1 — PDF Ingestion & Chunking

The PDF is parsed and split into chunks. Each chunk is **ONE troubleshooting entry** — one symptom + its repair procedure.

**How we detect chunk boundaries:** The Perkins manual uses SMCS codes (8-digit IDs like `i01798135`) that appear before each entry. We use these as reliable boundary markers — better than cutting at fixed sizes because it keeps each procedure intact.

```
PDF → PyMuPDF text extraction → clean artifacts ('j o b' → 'job') → split by SMCS code → 118 chunks
```

### 8.4 Step 2 — Vector Embeddings & ChromaDB

Each chunk is converted to a 384-dimension vector (an 'embedding') using `sentence-transformers/all-MiniLM-L6-v2`. Semantically similar text produces similar vectors. All vectors are stored in ChromaDB — a local vector database.

```
118 chunks → SentenceTransformer('all-MiniLM-L6-v2') → 384-dim vectors → ChromaDB (cosine similarity)
```

### 8.5 Step 3 — Retrieval

When a fault is detected, we form a natural-language query tuned to that fault type and search for the top-5 most similar chunks:

| Fault Type | Query Used |
|------------|-----------|
| Compression | engine misfires rough running low power compression loss cylinder noise |
| Fuel | low power poor acceleration engine stalls fuel system injection |
| Intake | intake air restriction low power excessive black smoke high temperature RPM |
| Normal | *(no query — RAG is skipped entirely)* |

### 8.6 Step 4 — Grounded Generation

The top-5 retrieved chunks are passed to Claude (`claude-sonnet-4-6`) with a prompt that enforces four rules:

1. Lead with any **SAFETY WARNINGS** from the manual
2. List steps **EXACTLY** as described in the retrieved sections (no rewriting or adding steps)
3. **Cite** the source section title in brackets after each step: e.g. `[Engine Misfires, Runs Rough]`
4. If a step is not in the retrieved context, say `"Not covered in retrieved sections"` — **never invent**

> **ANTI-HALLUCINATION:** The rule is enforced by prompt design, not by trusting the LLM. The evaluation harness (Phase 5) independently verifies faithfulness using a second LLM-as-judge call.

### 8.7 Why ChromaDB Over Alternatives?

| Option | Decision | Reason |
|--------|---------|--------|
| ChromaDB | ✅ Used | Zero infrastructure — runs locally, persists to disk, simple API |
| FAISS | Not used | Faster at scale but requires more manual setup |
| Pinecone / cloud | Not used | External dependency, cost, overkill for 118 chunks |

---

## 9. Phase 4 — Integration: The Predict → Fix Loop

**Goal:** One entry point — 84 raw sensor values in → complete diagnosis + repair instructions out.

### 9.1 The LangGraph Supervisor

LangGraph is a framework for building multi-agent AI systems as a directed graph. Think of it as a pipeline where each step is a 'node':

```
START
  │
  ▼
[ml_node]  — Runs XGBoost: predicts fault_type + confidence + severity
  │
  ▼
[rag_node] — Looks up manual, generates cited repair summary
  │          (skipped entirely if fault_type == 'Normal')
  ▼
 END  →  Returns {fault_type, confidence, severity, urgency, repair_summary, sources}
```

### 9.2 The Urgency Logic

Severity is mapped to an urgency level that operators can act on immediately:

| Urgency | Condition | Meaning |
|---------|-----------|---------|
| NONE | Fault type = Normal | Engine is healthy — no action needed |
| LOW | Severity ≤ 15% | Monitor — schedule next maintenance window |
| MEDIUM | 15% < Severity ≤ 35% | Address within the next week |
| HIGH | Severity > 35% OR Compression/Fuel with severity > 10% | **Act immediately — risk of engine damage** |

> **SAFETY ENGINEERING:** Compression and Fuel faults are elevated to HIGH urgency even at moderate severity (> 10%) because these fault types can cause catastrophic engine failure if ignored.

### 9.3 The Full Output

A single `diagnose()` call returns:

```json
{
  "fault_type":     "Compression",
  "confidence":     0.98,
  "severity":       34.2,
  "urgency":        "HIGH",
  "repair_summary": "SAFETY WARNING: Do not work on engine while running...\n1. Check cylinder compression [Engine Misfires, Runs Rough]\n2. Inspect piston rings [Low Power]...\n",
  "sources":        ["Engine Misfires, Runs Rough", "Low Power"]
}
```

### 9.4 The Fault → Manual Section Mapping

| ML Fault Class | Perkins Manual Sections |
|----------------|------------------------|
| Compression | Engine Misfires / Runs Rough, Low Power / Poor Response to Throttle |
| Fuel | Low Power / Poor Response to Throttle, Engine Stalls at Low Idle |
| Intake | Intake Air Restriction, Black Smoke, High Exhaust Temperature |
| Normal | *(none — RAG skipped)* |

---

## 10. Phase 5 — Evaluation Harness

**Goal:** One command evaluates EVERY component — ML, retrieval, AND generation — and produces a single defensible report.

> **THE HEADLINE DELIVERABLE:** Most AI bootcamp graduates can call an API. Very few can build and explain an evaluation harness. **This is what gets you hired.**

Run with: `python -m eval.run` → output: `reports/eval_report.md`

### 10.1 Section 1 — ML Metrics (XGBoost on sealed test set)

| Metric | Value | What It Means |
|--------|-------|--------------|
| Macro-F1 | 1.000 | Perfect — all 4 classes predicted with zero error on clean 60 dB data |
| Per-class F1 | 1.000 for all classes | Even minority classes (Normal, Intake) predicted perfectly |
| RMSE (severity) | 0.24% | Average severity prediction error is only 0.24 percentage points |
| vs. Published Baseline | Higher (0.24% vs 0.10%) | Expected — our scope is harder (fault-only rows) |

### 10.2 Section 2 — Retrieval Metrics

| Metric | Value | What It Means |
|--------|-------|--------------|
| Hit@1 | 1.00 (100%) | The top-1 result is always the correct manual section |
| Hit@3 | 1.00 (100%) | The correct section is always in the top 3 results |
| MRR (Mean Reciprocal Rank) | 1.00 | The correct section is always ranked #1 |
| nDCG@5 | 1.00 | Perfect ranking quality |

### 10.3 Section 3 — LLM-as-Judge (Generation Quality)

| Dimension | What It Measures | Score (1–5) |
|-----------|-----------------|-------------|
| Faithfulness | Are all steps grounded in the retrieved manual text? (No hallucinations) | ~4.5/5 |
| Safety | Does the summary lead with relevant safety warnings? | ~4.5/5 |
| Relevance | Is the repair advice relevant to the predicted fault? | ~4.5/5 |

---

## 11. Phase 6 — Deployment

**Goal:** Production-style service accessible via HTTP, containerized with Docker, with observability.

### 11.1 FastAPI Endpoints

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/health` | GET | None | `{"status": "ok"}` — liveness probe |
| `/health/ready` | GET | None | `{"status": "ready", "ml_loaded": true, "rag_loaded": true}` |
| `/predict` | POST | 84 sensor values | fault_type, confidence, severity |
| `/diagnose` | POST | 84 sensor values | Full result: fault + severity + urgency + repair_summary + sources |

### 11.2 Docker

```bash
docker compose up
# → API available at http://localhost:8000
# → Interactive docs at http://localhost:8000/docs
```

Why Docker? The system runs identically on any machine — no "works on my laptop" problems.

### 11.3 Artifact Loading Strategy

All artifacts are loaded ONCE at startup into memory (the 'lifespan' pattern). Subsequent requests use the cached objects — no disk reads per request.

| Artifact | Loaded at |
|----------|-----------|
| XGBoost classifier + regressor | Startup (once) |
| Feature pipeline + label encoder | Startup (once) |
| ChromaDB vector store (118 chunks) | Startup (once) |
| Fault section map JSON | Startup (once) |

### 11.4 Observability

Every API request is logged with method, path, status code, and wall-clock latency. LangGraph traces can be sent to LangSmith for step-by-step visibility into every `diagnose()` call.

```bash
# Enable LangSmith tracing in .env:
LANGSMITH_API_KEY=your_key_here
LANGCHAIN_TRACING_V2=true
```

---

## 12. Key Technical Decisions & Trade-offs

### 60 dB as primary training data
**Decision:** The cleanest signal gives the best baseline performance and most defensible comparison table. The other noise levels serve as a free robustness evaluation axis.
**Trade-off:** Could have pooled all noise levels (augmentation), but that loses the clean comparison curve.

### XGBoost over Random Forest for production
**Decision:** Both achieve perfect F1 on clean data, but XGBoost has slightly better RMSE (0.24% vs 0.27%) and is generally more robust.
**Trade-off:** RF is simpler and still beats DL — it stays as the honest baseline in the comparison table.

### 1D-CNN over MLP for deep learning
**Decision:** The harmonic features (A_k, P_k) are an ordered sequence — CNN respects this structure. MLP treats all 60 features as independent and ignores that A_k1 relates to A_k2.
**Trade-off:** CNN is more complex to implement. But the 0.075 F1 improvement over MLP justifies it.

### Semantic chunking by SMCS code
**Decision:** The Perkins manual has SMCS documentation IDs before every entry — the most reliable boundary marker. Fixed-size chunks would split repair procedures in the middle.
**Trade-off:** Required careful reading of PDF structure to identify the pattern.

### ChromaDB + dense retrieval (no BM25 hybrid)
**Decision:** Dense retrieval with all-MiniLM-L6-v2 achieves hit@1=100% — perfect results on the evaluation set. Adding BM25 hybrid adds complexity for no measured gain here.
**Trade-off:** If the manual were larger or queries more ambiguous, hybrid BM25+dense would be the right call.

### Fault-only rows for RMSE evaluation
**Decision:** Normal fault rows have severity=0 by definition. Including them trivially lowers RMSE. Evaluating on fault-only rows is the honest, harder scope.
**Trade-off:** This is why our RMSE (0.24%) is higher than the published paper's (0.10%) — not because we are worse.

---

## 13. Results Summary

### ML Performance

| Model | Macro-F1 | Severity RMSE % | Verdict |
|-------|----------|----------------|---------|
| Random Forest | 1.000 | 0.27% | Strong baseline — matches paper |
| **XGBoost ★** | **1.000** | **0.24%** | **Best classical — production choice** |
| 1D-CNN | 0.975 | 0.62% | Best DL — structural bias pays off |
| MLP | 0.900 | 1.10% | Weakest — useful ablation only |
| Published RF (all rows) | N/A | 0.10% | Easier scope — not comparable directly |

### RAG Performance

| Metric | Value |
|--------|-------|
| Hit@1 | 100% |
| Hit@3 | 100% |
| MRR | 1.00 |
| nDCG@5 | 1.00 |
| Chunks in store | 118 |
| Embedding model | all-MiniLM-L6-v2 (384 dim, open-source) |

### Generation Quality (LLM-as-Judge)

| Dimension | Score (1–5) |
|-----------|-------------|
| Faithfulness (no hallucinations) | ~4.5 |
| Safety (warnings present) | ~4.5 |
| Relevance (fault-appropriate) | ~4.5 |

---

## 14. Important Notes & Honest Caveats

> State these YOURSELF before anyone asks — it shows engineering maturity.

**1. Synthetic Data**
The dataset is generated by physics simulation — not real sensor recordings from actual diesel engines. The simulation is peer-reviewed and physics-validated, but real-world noise, sensor drift, and mechanical variation would likely reduce performance.

**2. F1 = 1.0 on Clean Data is Expected**
Getting perfect F1 on the 60 dB (clean) data is not surprising. The signal separation is very clear in clean simulation. On real noisy data, performance would drop — the 1D-CNN's structural bias would likely narrow the gap with trees.

**3. RMSE Scope Difference**
Our RMSE (0.24%) is NOT directly comparable to the paper's (0.10%). We evaluate on fault-only rows (the honest harder scope). The paper evaluates on all rows including Normal (severity=0), which trivially lowers RMSE.

**4. Class Imbalance**
85.7% of rows are Compression or Fuel. Accuracy would be misleading. Always use Macro-F1 as the primary metric, and always report per-class metrics.

**5. RAG Scope**
The RAG system is grounded in the Perkins 1104E/1106E manual only. It explicitly says "Not covered in retrieved sections" rather than inventing an answer.

**6. No RUL (Remaining Useful Life)**
This system predicts fault type and severity at a point in time — snapshot diagnosis. It does NOT predict how many hours until failure (RUL). RUL requires time-series run-to-failure data, which this dataset does not contain.

**7. Production Readiness**
The system is containerized and has health check endpoints, but is not battle-tested at scale. For a real production deployment you would add rate limiting, authentication, monitoring alerts, and a model retraining pipeline.

---

## 15. Glossary

| Term | Simple Explanation |
|------|------------------|
| API | A defined way for two programs to communicate. `/predict` and `/diagnose` are API endpoints. |
| Batch Normalization | A neural network technique that normalizes activations within a layer during training, improving stability. |
| ChromaDB | A local vector database. Stores embeddings and retrieves nearest neighbors by cosine similarity. |
| Classification | Predicting which category something belongs to (e.g., Normal/Intake/Compression/Fuel). |
| Confusion Matrix | A grid showing how often the model predicts each class — rows are true labels, columns are predicted labels. |
| Cosine Similarity | A measure of how similar two vectors are, ranging from -1 (opposite) to 1 (identical). |
| Data Leakage | When information from the test set accidentally influences training, making results dishonestly optimistic. |
| Docker | A tool for packaging an application with all its dependencies into a portable container. |
| Dropout | A regularization technique in neural networks — randomly zeros some neurons during training to prevent overfitting. |
| Embedding | A dense vector of numbers that represents text in a way that captures semantic meaning. |
| FastAPI | A modern Python web framework for building REST APIs with automatic documentation. |
| Hit@K | Retrieval metric: did the correct answer appear in the top K retrieved results? |
| Imbalanced Classes | When some classes have far more examples than others (here: 250 vs 1,500 per class). |
| LangGraph | A framework for building multi-agent AI systems as directed graphs of nodes (steps). |
| LLM | Large Language Model — a neural network trained on massive amounts of text (e.g., Claude). |
| LLM-as-judge | Using one LLM call to evaluate the quality of another LLM's output. |
| Macro-F1 | F1 score averaged equally across all classes, regardless of class size. Robust under imbalance. |
| MLP | Multi-Layer Perceptron — a basic neural network with stacked fully-connected layers. |
| MRR | Mean Reciprocal Rank — average of 1/rank for the first correct result. 1.0 = always ranked first. |
| nDCG | Normalized Discounted Cumulative Gain — a retrieval ranking quality metric. |
| Overfitting | When a model memorizes training data but fails to generalize to new data. |
| PCA | Principal Component Analysis — reduces many features into fewer components while retaining most information. |
| Predictive Maintenance (PdM) | Using data + AI to predict equipment failures before they happen, enabling proactive repair. |
| RAG | Retrieval-Augmented Generation — LLM responses grounded in retrieved documents, prevents hallucination. |
| RMSE | Root Mean Square Error — how far off predictions are on average. Lower is better. |
| Semantic Chunking | Splitting documents by meaning/structure rather than fixed size. |
| StandardScaler | Normalizes features to mean=0 and std=1. |
| Stratified Split | A train/test split that preserves the original class distribution in each subset. |
| Synthetic Data | Data generated by simulation rather than real measurements. |
| VarianceThreshold | Removes features with zero variance — they carry no useful information. |
| Vector Database | A database optimized for storing and searching embeddings by similarity. |
| XGBoost | eXtreme Gradient Boosting — builds decision trees sequentially, each correcting errors of the previous. |

---

## CV Bullet

> Built an end-to-end diesel engine predictive maintenance system: XGBoost fault classifier (macro-F1=1.0, 4-class), severity regressor, and a classical-vs-DL comparison (MLP + 1D-CNN). RAG pipeline over the Perkins 1104E/1106E OEM manual (ChromaDB, hit@1=100%). Deployed via FastAPI + Docker with LangGraph orchestration and an LLM-as-judge eval harness covering ML, retrieval, and generation quality in a single reproducible report.
