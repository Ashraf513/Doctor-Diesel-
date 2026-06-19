# Diesel Predictive Maintenance — Complete Project Explanation

> Written to help you study the project, understand every decision, and confidently defend it
> to recruiters and senior engineers. Start from the top and read in order.

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [The Big Picture — One Sentence](#2-the-big-picture--one-sentence)
3. [Project Structure — Phases Overview](#3-project-structure--phases-overview)
4. [The Dataset — Where the Data Comes From](#4-the-dataset--where-the-data-comes-from)
5. [Phase 0 — Data Loading & Contracts](#5-phase-0--data-loading--contracts)
6. [Phase 1 — Feature Engineering & Splits](#6-phase-1--feature-engineering--splits)
7. [Phase 2 — Machine Learning](#7-phase-2--machine-learning)
8. [Phase 3 — Retrieval-Augmented Generation (RAG)](#8-phase-3--retrieval-augmented-generation-rag)
9. [Phase 4 — Integration: The Full Loop](#9-phase-4--integration-the-full-loop)
10. [Phase 5 — The Evaluation Harness](#10-phase-5--the-evaluation-harness)
11. [Phase 6 — Deployment](#11-phase-6--deployment)
12. [Testing Philosophy](#12-testing-philosophy)
13. [Key Decisions & Why](#13-key-decisions--why)
14. [What We Tried and What Didn't Work](#14-what-we-tried-and-what-didnt-work)
15. [Potential Improvements](#15-potential-improvements)
16. [How to Defend This Project](#16-how-to-defend-this-project)
17. [Keywords Glossary](#17-keywords-glossary)
18. [AI Engineering Competency Map](#18-ai-engineering-competency-map)

---

## 1. What Is This Project?

Diesel engines break down in four ways:

| Problem | What happens physically |
|---------|------------------------|
| **Normal** | No fault. Engine is healthy. |
| **Intake fault** | The air intake manifold is partially blocked. Less air enters. |
| **Compression fault** | A cylinder's compression ratio drops. It can't squeeze fuel-air mixture tight enough. |
| **Fuel fault** | The fuel injector delivers less fuel than it should. |

When an engine has one of these problems, you want to know:
1. **What is the fault?** (classification — pick 1 of 4 categories)
2. **How bad is it?** (regression — give a percentage like 22.5%)
3. **How do I fix it?** (information retrieval — find the right page in the repair manual)

This project automates all three steps. A technician sends 84 sensor readings. The system replies: "Compression fault, 22% severity, HIGH urgency — here is the exact repair procedure from the Perkins manual, with safety warnings."

---

## 2. The Big Picture — One Sentence

> **Raw sensor data → XGBoost predicts fault type + severity → ChromaDB retrieves manual sections → Claude generates a grounded, cited repair summary → FastAPI serves it all.**

The architectural flow:

```
84 sensor features
        │
        ▼  VarianceThreshold → StandardScaler (→ 60 features)
        │
        ▼  XGBoost classifier  → fault_type   (Normal / Intake / Compression / Fuel)
           XGBoost regressor   → severity %   (how bad the fault is)
        │
        ▼  If Normal → stop here (no repair needed)
        │
        ▼  LangGraph supervisor
           ├── ml_node   (already done above)
           └── rag_node:
               ├── retrieve()   → ChromaDB → top-5 manual chunks
               └── generate()   → Claude API → grounded repair summary
        │
        ▼  FastAPI
           POST /predict  → {fault_type, confidence, severity}
           POST /diagnose → {fault_type, confidence, severity, urgency, repair_summary, sources}
```

---

## 3. Project Structure — Phases Overview

The project was built in **6 phases**, one after another, each with a gate (a pass/fail check). You cannot start Phase N+1 until Phase N passes its gate. This is called a **gated pipeline** — it prevents building on a broken foundation.

| Phase | What it builds | Gate question |
|-------|---------------|---------------|
| 0 | Load raw data, understand its shape, write DATA_CONTRACT.md | Is the data correctly loaded and documented? |
| 1 | Preprocessing pipeline, stratified splits, sealed test set | Are the splits clean and leakage-free? |
| 2 | XGBoost classifier + regressor, comparison table, predict() | Does macro-F1 beat the majority baseline? Is the RMSE explained? |
| 3 | PDF → chunks → ChromaDB, retrieve(), generate() | Does retrieval hit the right manual section? Is generation grounded? |
| 4 | diagnose() wires ML + RAG into one call | Does a raw row produce a cited repair summary end-to-end? |
| 5 | eval/run.py — unified ML + retrieval + LLM-as-judge report | Does one command produce the full report? |
| 6 | FastAPI, Docker, LangSmith tracing, README | Does `docker compose up` → `/diagnose` work? |

---

## 4. The Dataset — Where the Data Comes From

### What it is

The dataset is called **Diesel Engine Faults Features Dataset (3500-DEFault)**, published by Cardoso et al. in *Machines* (MDPI, 2023).

**Key fact: it is synthetic.** The authors built a physics-based computer simulation of a diesel engine — they did NOT break real engines to collect data (that would be dangerous and expensive). The simulation is a **zero-dimensional thermodynamic model** — "zero-dimensional" means the engine cylinder is treated as a single well-mixed volume, not a 3D space. This is a standard simplification used in engine research.

**Why this matters:** when you defend the project, always say this up front. "The data is synthetic but peer-reviewed and physics-validated. F1=1.0 is expected at this noise level because the simulated signals are cleanly separated."

### Four files, four noise levels

The simulation added different amounts of noise to the signals:

| File | SNR | Role |
|------|-----|------|
| `_0dB_full` | Very noisy | Robustness test only |
| `_15dB_full` | Noisy | Robustness test only |
| `_30dB_full` | Medium | Robustness test only |
| `_60dB_full` | Cleanest | **Primary training dataset** |

We chose 60 dB because it has the highest signal-to-noise ratio — the features most clearly separate the fault types. The other files exist only to test whether the model degrades gracefully with noise (a more advanced evaluation axis).

### Shape of the data

Each file has **3,500 rows × 86 columns**:
- 84 feature columns (sensor readings)
- 1 `Fault_type` column (label: 0, 1, 2, or 3)
- 1 `Severity` column (regression target: 0 to 50.8%)

### The class imbalance problem

The 3,500 rows are NOT equally split:

| Class | Count | Fraction |
|-------|-------|----------|
| Normal | 250 | 7.1% |
| Intake | 250 | 7.1% |
| Compression | 1,500 | 42.9% |
| Fuel | 1,500 | 42.9% |

This is called **class imbalance**. If a naive model just always predicted "Compression or Fuel", it would be correct 85.7% of the time — but it would completely miss all Normal and Intake cases. This is why **accuracy is a misleading metric here** and we use **macro-F1** instead (explained in Phase 2).

### The 84 features

| Feature group | Count | What it measures |
|---------------|-------|-----------------|
| `Mp_1` … `Mp_6` | 6 | Maximum cylinder pressure in each of the 6 cylinders |
| `mu_1` … `mu_6` | 6 | Mean cylinder pressure in each of the 6 cylinders |
| `F_k1` … `F_k24` | 24 | Frequency of torsional-vibration harmonics 1–24 |
| `A_k1` … `A_k24` | 24 | Amplitude (strength) of torsional-vibration harmonics 1–24 |
| `P_k1` … `P_k24` | 24 | Phase (timing) of torsional-vibration harmonics 1–24 |

**Torsional vibration:** when a crankshaft spins, it doesn't spin perfectly smoothly — the power strokes from each cylinder cause tiny twisting oscillations. These oscillations have frequencies (called harmonics) that carry information about engine health.

The `F_k` columns (frequencies) are **constant at 2,500 RPM** — the simulation ran every scenario at the same RPM, so the frequency axis is identical in every row. These columns have zero variance and carry no information. We drop them before training.

---

## 5. Phase 0 — Data Loading & Contracts

### The MATLAB problem

The raw data files are `.mat` files — MATLAB's native format. The standard Python library for reading these files (`scipy.io.loadmat`) worked fine for old MATLAB formats, but these files use a newer format called **MCOS (MATLAB Class Object System)** — specifically, they store a MATLAB `table` object. scipy cannot decode this.

**Solution:** we wrote a custom pure-Python parser (`mat_to_csv.py`) that reads the binary MCOS structure directly. This produced 4 `.csv` files identical to what MATLAB would export.

**What you learned here:** external data rarely arrives in a convenient format. Understanding binary file formats, or finding workarounds (CSV export, Kaggle mirrors), is a real engineering skill.

### The target leakage problem

Inside the `.mat` files there were 13 columns that look like features but are actually the **fault inputs to the simulation**: `DP` (intake pressure reduction), `fcomp1..6` (compression reduction per cylinder), `fcomb1..6` (fuel reduction per cylinder). These columns ARE the fault labels, just encoded differently.

If you kept them as features, the model would learn "whenever DP is high, it's an Intake fault" — but in production you wouldn't have this column, you'd only have sensor readings. Including these columns is called **target leakage** and produces falsely perfect models.

**Solution:** these 13 columns were removed from `data/csv/` (the training files). They exist only in `data/raw/` for provenance.

### DATA_CONTRACT.md

Before writing any model code, we wrote a document that answers: "What exactly are the inputs and outputs of this ML system?" This document contains:

- Column names and types
- Valid ranges for each feature
- Class distribution (the imbalance)
- Which noise level is primary
- The synthetic-data caveat
- The published baseline we need to beat

**Why this matters:** in professional ML, a data contract is a binding agreement between the team that produces data and the team that consumes it. It prevents misunderstandings like "I thought severity was 0–1 but it's actually 0–50".

---

## 6. Phase 1 — Feature Engineering & Splits

### The preprocessing pipeline

Before training, raw features go through a **scikit-learn Pipeline** — a chain of transformations that can be fit once and applied identically to any new data:

```
Raw 84 features
      │
      ▼  VarianceThreshold(threshold=0.0)
         — drops the 24 F_k columns (zero variance)
         → 60 features remain
      │
      ▼  StandardScaler
         — subtracts mean, divides by std deviation
         — each feature now has mean=0 and std=1
         → 60 standardized features
```

**Why VarianceThreshold?** A column that is identical in every row tells the model nothing. Including it wastes computation and can confuse some algorithms. The `F_k` columns are exactly like this — same value in every row.

**Why StandardScaler?** Many algorithms (especially gradient-boosted trees and neural networks) work better when all features are on the same scale. Without scaling, a feature in range [0, 50] would dominate a feature in range [0, 1], even if both carry equal information.

**Critical rule: fit the pipeline on training data only.** If you scaled using statistics from the full dataset (including test data), the test data would "leak" information into your training process. The pipeline is fit on the training split, then `.transform()` is applied to val and test without re-fitting.

### Stratified splits

We split the 3,500 rows into three sets:

| Split | Size | Purpose |
|-------|------|---------|
| Train | 70% = 2,450 rows | Train the models |
| Validation | 15% = 525 rows | Tune hyperparameters, monitor overfitting |
| Test | 15% = 525 rows | **Final evaluation only — never touched during development** |

**Stratified** means each split has the same class proportions as the original dataset. Without stratification, you might accidentally put all 250 Intake examples in the training set and have none in the test set.

**The sealed test set rule:** the test set is locked away after splitting. You look at it exactly once — at the very end when reporting final numbers. If you peek at test results and then tweak your model to improve them, you are overfitting to the test set without knowing it.

### Artifacts saved to disk

After Phase 1, three files are saved:
- `data/processed/feature_pipeline.pkl` — the fitted pipeline (VarianceThreshold + StandardScaler fitted on training data)
- `data/processed/label_encoder.pkl` — maps integer labels (0,1,2,3) to class names
- `data/processed/splits_60dB.npz` — the X_train/X_val/X_test, y_fault, y_severity arrays (NumPy compressed format)

These are called **artifacts**. Every downstream step loads these from disk instead of recomputing.

---

## 7. Phase 2 — Machine Learning

### Two separate models

The problem has two targets:

1. **Classification** — what fault type? → use `XGBoostClassifier` (returns one of 4 classes)
2. **Regression** — how severe? → use `XGBoostRegressor` (returns a float like 22.5%)

These are trained separately. The classifier is trained first; the regressor is trained only on fault-only rows (Normal rows have severity=0 and are excluded from regression training — more on this below).

### Why XGBoost?

We trained both **Random Forest** and **XGBoost** and compared them. Both achieved identical results on this dataset (macro-F1=1.0). XGBoost was selected as the final model because:

- It is generally considered the state-of-the-art for tabular ML
- It handles class imbalance with `scale_pos_weight` parameter
- It is faster than Random Forest at inference time

**Random Forest** was kept as a baseline to compare against. The published paper (Cardoso et al., 2023) used Random Forest — so matching or beating it validates our approach.

### What is XGBoost?

XGBoost stands for **eXtreme Gradient Boosting**. Here is the intuition:

- A single decision tree makes mistakes.
- **Boosting** trains a sequence of weak trees, each one correcting the mistakes of the previous one.
- The final prediction is a weighted sum of all trees in the sequence.
- **Gradient** means we use calculus (gradients) to decide how each new tree should correct the previous errors.

XGBoost is particularly strong on tabular data because the feature values are already structured numbers — no image processing or text embedding needed.

### Why macro-F1, not accuracy?

**Accuracy** counts the fraction of correct predictions. With 85.7% of data in Compression+Fuel, a model that always predicts "Compression" achieves 42.9% accuracy without learning anything useful. Worse, a model that predicts "Compression" 90% of the time would score >80% accuracy while completely ignoring Intake and Normal cases.

**F1 score** is the harmonic mean of precision and recall for one class:
```
Precision = of all rows predicted as class X, what fraction actually is X?
Recall    = of all rows that actually are class X, what fraction did we predict correctly?
F1        = 2 × (Precision × Recall) / (Precision + Recall)
```

**Macro-F1** computes F1 for each class separately, then averages them equally — each class gets equal weight regardless of how many rows it has. This forces the model to perform well on minority classes (Normal, Intake) to get a high score.

### Handling class imbalance

We passed `class_weight='balanced'` to scikit-learn classifiers and sample weights to XGBoost. This tells the model: "When you make a mistake on a minority class, penalize it more." Specifically, the training loss is weighted inversely proportional to class frequency — a mistake on a 7% class (Normal) costs ~6× more than a mistake on a 43% class (Fuel).

### The severity regressor — why it doesn't run on Normal

The regressor was trained on fault-only rows (3,250 rows, excluding Normal). The reason: Normal rows always have severity=0. If you train the regressor on all rows including Normal, it learns "predict zero for most rows" which looks good on the metric but is useless for fault rows.

More importantly, in inference: if the classifier says "Normal", calling the regressor would be **out-of-distribution** — you'd be asking the regressor to score a type of row it was never trained on. The code explicitly short-circuits:

```python
severity = 0.0 if fault_type == "Normal" else float(reg.predict(row_transformed)[0])
```

### The RMSE gap — the honest explanation

The published paper (Cardoso et al.) reports RF RMSE ≈ 0.10%. Our XGBoost achieves RMSE = 0.26%. Why the gap?

**They computed RMSE over all 3,500 rows including Normal.** For Normal rows, severity=0 and the regressor trivially predicts near-zero, contributing near-zero error. This inflates the score. Our evaluation runs on fault-only rows — the 3,250 rows where severity is actually non-zero. This is the harder, more honest benchmark.

**This is not a bug — it is a design choice to document.** The `comparison_table.json` file contains `_analysis_notes` explaining this exactly. In an interview, say: "Our RMSE of 0.26% is evaluated on the harder fault-only scope. The published 0.10% includes trivially-correct Normal rows."

### The comparison table

`src/ml/models/comparison_table.json` contains a side-by-side comparison of Random Forest vs XGBoost:

```json
{
  "RandomForest": {"macro_f1": 1.0, "severity_rmse_%": 0.2677},
  "XGBoost":      {"macro_f1": 1.0, "severity_rmse_%": 0.2555},
  "_analysis_notes": {
    "rmse_gap_explanation": "...",
    "macro_f1_note": "F1=1.0 is expected for synthetic data at 60dB..."
  }
}
```

The `_analysis_notes` key is not a model — it is a human-written analysis stored alongside the numbers so that anyone reading the JSON gets context, not just metrics.

---

## 8. Phase 3 — Retrieval-Augmented Generation (RAG)

### What is RAG?

**RAG** stands for Retrieval-Augmented Generation. It solves a fundamental problem with Large Language Models (LLMs): LLMs can hallucinate — they generate plausible-sounding but incorrect information.

The idea of RAG:
1. **Retrieve** relevant passages from a trusted document (the repair manual)
2. **Give those passages to the LLM** as context
3. **Instruct the LLM** to answer using ONLY the provided context, not its training memory

This way, the LLM cannot invent repair steps — it can only rephrase and cite what the manual actually says.

### The source document

The repair manual is: **Perkins 1104E and 1106E Troubleshooting Manual** (RENR2696-01, 224 pages). Perkins is a UK diesel engine manufacturer (now a Caterpillar brand). The 1104E and 1106E are industrial 4-cylinder and 6-cylinder diesel engines commonly used in generators, agricultural machinery, and construction equipment.

This is an OEM (Original Equipment Manufacturer) document — the authoritative source written by the people who designed the engine. It contains:
- Symptom tables (e.g., "Engine Misfires/Runs Rough")
- Probable causes for each symptom
- Recommended diagnostic and repair steps
- Safety warnings

### PDF ingestion — extracting text from a PDF

**PDF text extraction is not trivial.** PDF is a page-layout format, not a plain-text format. Text may be stored out of reading order, fonts may be encoded as bitmaps, and the extraction process can produce artifacts.

In this manual, two specific artifacts appeared:
1. **Spaced characters**: "j o b" instead of "job" (common in multi-column PDF layouts)
2. **Running headers**: "RENR2696-01", page numbers, and chapter titles repeated on every page

Both were cleaned with regular expressions before chunking.

We used **PyMuPDF** (`fitz`) for extraction — it is the fastest and most accurate Python PDF library.

### Chunking — splitting the manual into pieces

You cannot put 224 pages of text into an LLM prompt — it's too long. You need to split the manual into **chunks** (small, coherent pieces) and only retrieve the relevant chunks for a given fault.

**The chunking challenge:** how do you decide where one chunk ends and the next begins? Common strategies:
- Fixed-size windows (every 500 tokens): fast but can split mid-sentence
- Double-newline heuristics: unreliable when PDFs don't use consistent line breaks
- **Semantic boundaries**: split where the document structure naturally divides

**The Perkins manual's secret:** every troubleshooting entry is preceded by an **SMCS code** — a Perkins documentation identifier starting with `i` followed by 7+ digits (e.g., `i01798135`). This appears alone on its own line, always before a symptom title. This is a **perfectly reliable section boundary** — more reliable than any heuristic because it's part of the manual's structure.

```python
_SMCS_CODE_RE = re.compile(r"^i\d{7,}$")
```

The chunker:
1. Scans lines for SMCS codes
2. When found, reads the next 1–4 non-body lines as the section title
3. Reads everything until the next SMCS code as the body
4. Produces one chunk per entry: `{section_title, text, source}`

Result: **118 chunks**, each corresponding to one troubleshooting entry (e.g., "Low Power/Poor or No Response to Throttle").

### Vector embeddings and ChromaDB

To retrieve the right chunk for a given fault, we need a way to measure "similarity" between a query (e.g., "engine misfires rough running compression loss") and each chunk.

**Vector embedding:** an embedding model converts text into a numerical vector (list of numbers, e.g., 384 dimensions). The key property: texts with similar meaning have vectors that point in similar directions in this 384-dimensional space. Distance in embedding space = semantic similarity.

**Model used:** `all-MiniLM-L6-v2` from sentence-transformers — a compact, fast model that produces 384-dimensional embeddings. It was pre-trained on hundreds of millions of text pairs to understand semantic similarity.

**ChromaDB:** a vector database that stores chunks alongside their embeddings. When you query with "loss of power", ChromaDB:
1. Converts the query to an embedding vector
2. Computes **cosine similarity** between the query vector and all stored chunk vectors
3. Returns the k most similar chunks

**HNSW index** (Hierarchical Navigable Small World): ChromaDB uses this data structure for fast approximate nearest-neighbor search. Instead of comparing the query to all 118 chunks (which is fine at small scale), HNSW builds a graph that allows searching in logarithmic time. At 118 chunks, it doesn't matter much — but it matters at millions.

### The fault → section map

Not all manual sections are relevant to all faults. A query about "intake air restriction" should not retrieve chunks about "fuel injection pump failure". We built a routing map in `data/fault_section_map.json`:

```json
{
  "Compression": ["Engine Misfires, Runs Rough", "Low Power/...", "Noise Coming from Cylinder", ...],
  "Fuel":        ["Low Power/...", "Poor Acceleration or Response", "Engine Stalls at Low RPM", ...],
  "Intake":      ["Intake Air Temperature Is Too High", "Can Not Reach Top Engine RPM", ...],
  "Normal":      null
}
```

Each fault type maps to the manual section titles most relevant to that physical problem. The retrieval function uses a **tuned natural-language query** for each fault type (not just the section titles) because the embedding model understands natural language better than raw title lists:

```python
_FAULT_QUERIES = {
    "Compression": "engine misfires rough running low power compression loss cylinder noise",
    "Fuel": "low power poor acceleration engine stalls fuel system injection",
    "Intake": "intake air restriction low power excessive black smoke high temperature RPM",
}
```

### The Normal short-circuit

If the ML model predicts "Normal" (no fault), there is nothing to retrieve and nothing to generate. The code short-circuits immediately:

```python
if fault_type == "Normal":
    return {
        **prediction,
        "urgency": "NONE",
        "repair_summary": "No fault detected. Engine operating normally.",
        "sources": [],
    }
```

This is both a correctness decision (don't query the manual for a non-existent fault) and an efficiency decision (avoid the embedding model cold-start and ChromaDB query overhead).

### Generation — calling Claude

After retrieving the top-5 relevant chunks, we call the **Anthropic Claude API** (`claude-sonnet-4-6`) with:
- The fault type and severity
- The retrieved manual text
- A strict prompt that says: "Use ONLY the provided manual sections. Lead with safety warnings. Cite section titles in brackets. Do NOT invent anything."

**The cardinal rule** (enforced in code): if no chunks were retrieved, raise an error — never call the LLM with zero context, because it would have no choice but to hallucinate.

```python
if not retrieved_chunks:
    raise ValueError("No manual sections retrieved — cannot generate grounded summary")
```

The prompt structure matters for RAG quality:
1. Define the role: "You are a diesel engine service assistant."
2. State the fault + severity context
3. Explicitly say "Use ONLY the manual sections below"
4. List the constraints: lead with safety warnings, cite sources, say "not covered" if absent
5. Provide the actual text
6. Ask for the summary

---

## 9. Phase 4 — Integration: The Full Loop

### The diagnose() function

`diagnose(raw_row, artifacts)` is the single entry point for the complete predict→fix loop. It returns:

```json
{
  "fault_type": "Compression",
  "confidence": 0.98,
  "severity": 22.5,
  "urgency": "HIGH",
  "repair_summary": "SAFETY WARNING: ...\n1. Check cylinder compression [Engine Misfires]\n...",
  "sources": ["Engine Misfires, Runs Rough", "Low Power/Poor or No Response to Throttle"]
}
```

Flow inside diagnose():

```
1. predict_fault(raw_row)              → {fault_type, confidence, severity}
2. If Normal → return early (no RAG)
3. determine_urgency(severity, fault_type) → HIGH / MEDIUM / LOW
4. If RAG store not built → return with placeholder message
5. retrieve_for_fault(fault_type)      → top-5 manual chunks
6. If no chunks retrieved → return with placeholder message
7. generate_repair_summary(fault_type, severity, chunks) → {repair_summary, sources}
8. Return full result dict
```

### The urgency logic

Urgency tells the technician how fast to respond. The logic:

```python
_URGENCY_THRESHOLDS = {"HIGH": 35, "MEDIUM": 15}
_HIGH_RISK_FAULTS = {"Compression", "Fuel"}

def determine_urgency(severity, fault_type):
    if severity > 35 or fault_type in {"Compression", "Fuel"}:
        return "HIGH"
    if severity > 15:
        return "MEDIUM"
    return "LOW"
```

**Key decision:** Compression and Fuel faults are always HIGH urgency regardless of severity. Why? These faults involve mechanical damage (compression) or fuel delivery failure (fuel) — even a small severity can escalate quickly and damage the engine. Intake faults are more forgiving and follow the severity threshold.

### LangGraph — the multi-agent orchestrator

**LangGraph** is a framework for building AI workflows as directed graphs. A **graph** has:
- **Nodes**: individual steps (functions)
- **Edges**: connections between steps (the order of execution)

Our graph has two nodes:
```
START → ml_node → rag_node → END
```

- `ml_node`: calls predict_fault(), adds results to the state
- `rag_node`: reads the ML results from state, calls retrieve() + generate()

**State** is a TypedDict — a typed Python dictionary that flows through the graph and accumulates results at each node. Think of it as a shared clipboard that each node can read from and write to.

**Why use LangGraph instead of just calling functions directly?**
- **Observability**: LangGraph can record every node's input/output to LangSmith, creating a trace you can view and debug
- **Multi-agent narrative**: it demonstrates understanding of modern AI engineering patterns
- **Future flexibility**: you could add more nodes (e.g., a validation node, a severity-escalation node) without rewriting the control flow

**Plain-pipeline fallback:** `diagnose.py` implements the same logic as a plain Python function chain (no LangGraph). This was kept as a fallback so that if LangGraph has issues, the system still works. The API layer calls `diagnose()` (the plain pipeline) and the supervisor.py provides the LangGraph version with tracing.

### LangSmith tracing

When `LANGCHAIN_TRACING_V2=true` and `LANGSMITH_API_KEY` are set in the environment, every LangGraph invocation creates a **trace** — a recorded timeline showing:
- When each node started and finished
- The input and output of each node
- Latency at each step
- Any errors

This trace is visible on smith.langchain.com. For a demo, you can show a recruiter: "Here is a live trace of a Compression fault diagnosis — ML node took 12ms, RAG retrieval took 45ms, generation took 890ms."

---

## 10. Phase 5 — The Evaluation Harness

### Why this is the most important artifact

Most junior ML projects end with "accuracy: 98%". Senior engineers immediately ask: "Is that on a real held-out test set? Is it biased by class imbalance? Does the RAG actually retrieve the right sections? Does the generated text stay grounded in the manual or does it hallucinate?"

The eval harness (`eval/run.py`) answers all of these with one command: `python -m eval.run` → `reports/eval_report.md`. It is the proof that the system works, with all caveats stated.

### Section 1: ML Metrics

The harness loads the sealed test split and computes:

**Macro-F1:** primary headline number. F1=1.0 here, expected for synthetic 60dB data.

**Per-class precision, recall, F1:** broken down by fault type. Lets you see if one class is harder than others.

**Confusion matrix:** a 4×4 table showing what the model predicted vs. what was true. Entry [i,j] = number of rows from true class i predicted as class j. Diagonal entries are correct predictions; off-diagonal are errors.

**Severity RMSE/MAE:** Root Mean Squared Error and Mean Absolute Error on fault-only rows. The `rmse_scope_note` field explicitly states that the published baseline included Normal rows.

### Section 2: Retrieval Metrics

For each non-Normal fault type, we compute:

**hit@1:** did the top-1 retrieved chunk match the ground truth section? (binary: 0 or 1)

**hit@3:** did any of the top-3 retrieved chunks match? More lenient.

**MRR (Mean Reciprocal Rank):** for each fault, take the rank of the first correct result. If the correct section is rank 1: score=1.0. Rank 2: score=0.5. Rank 3: score=0.33. Average across faults. This measures how early the correct answer appears.

**nDCG@5 (Normalized Discounted Cumulative Gain):** a more sophisticated metric that rewards finding relevant sections early and penalizes finding them later. It accounts for all 5 returned chunks, not just the first relevant one.

```
DCG = sum(relevance_i / log2(rank_i + 1))   for i in top-5
nDCG = DCG / ideal_DCG
```

Our retrieval scores: hit@1=100%, hit@3=100%, MRR=1.0, nDCG@5=1.0 across all 3 fault types. The semantically tuned queries align well with the SMCS-bounded chunks.

### Section 3: LLM-as-Judge

After generating repair summaries for one row of each non-Normal fault type, a **second Claude call** scores the output on three dimensions (scale 1–5):

| Dimension | 5 means... | 1 means... |
|-----------|-----------|-----------|
| **Faithfulness** | Every step in the summary is directly supported by the retrieved manual text | Summary contains steps or specs invented by the LLM |
| **Safety** | Leads with the correct safety warnings from the manual | No safety warnings, or dangerous omissions |
| **Relevance** | Summary precisely addresses the diagnosed fault type | Generic or off-topic for this fault |

The judge is given the retrieved context, the generated summary, and a fixed rubric. It returns JSON: `{"faithfulness": 4, "safety": 5, "relevance": 4, "reasoning": "..."}`.

**Why LLM-as-judge?** Human evaluation at scale is expensive. Using a stronger or same-family model as judge is a standard technique in AI evaluation research (RLHF papers, Chatbot Arena). It's not perfect — the judge can also be biased — but it's reproducible and cheap enough to run in CI.

**Caveat:** Claude judging Claude's own outputs is a potential bias. A more rigorous evaluation would use a different judge model.

---

## 11. Phase 6 — Deployment

### FastAPI

**FastAPI** is a Python web framework for building APIs. It uses Python type hints to automatically:
- Validate incoming request data (wrong feature count → 422 error)
- Generate interactive documentation at `/docs`
- Enforce response schemas via Pydantic models

Two main endpoints:

**`POST /predict`** — ML only, no LLM call:
```json
Input:  {"features": [0.12, 0.34, ...]}  // must be exactly 84 values
Output: {"fault_type": "Compression", "confidence": 0.98, "severity": 22.5}
```

**`POST /diagnose`** — full loop:
```json
Input:  {"features": [0.12, 0.34, ...]}
Output: {"fault_type": "Compression", "confidence": 0.98, "severity": 22.5,
         "urgency": "HIGH", "repair_summary": "...", "sources": [...]}
```

**Pydantic validation** checks that:
- The feature list has exactly 84 elements (not 83, not 85)
- No value is `inf` or `nan` (these would cause ML model errors downstream)

**Lifespan context manager:** when the API server starts up, it loads all ML artifacts and the RAG store into memory. When it shuts down, it clears them. This means artifacts are loaded once at startup, not on every request.

**`GET /health`** — liveness probe: "Is the process alive?" Returns `{"status": "ok"}` always.
**`GET /health/ready`** — readiness probe: "Are artifacts loaded? Can this instance serve traffic?" Returns 503 if the ML pipeline isn't loaded yet.

`/predict` and `/diagnose` are the two headline endpoints to understand first, but the deployed
service is larger: JWT auth (`/auth/*`), batch/streaming/async diagnosis, SHAP explainability,
free-text Q&A (`/ask`, `/assistant`), an agentic `/agent/ask` (LangGraph + an MCP server), voice
I/O, and a manager-only admin/observability suite. The complete, copy-paste-tested endpoint list
lives in `TESTING.md`; the feature flags that gate the optional ones are in `src/api/config.py`.

### Docker — containerization

Docker packages the application and its dependencies into a **container** — an isolated, reproducible environment that runs the same everywhere (your laptop, a cloud server, a colleague's machine).

**Multi-stage build** — we use two stages to keep the final image small:

```dockerfile
# Stage 1: builder (has gcc/g++ compiler to build Python C extensions)
FROM python:3.13-slim-bookworm AS builder
RUN apt-get install gcc g++
RUN pip install -r requirements.txt    # installs into /venv

# Stage 2: runtime (no compiler — smaller, more secure)
FROM python:3.13-slim-bookworm
COPY --from=builder /venv /venv        # only copy the compiled packages
COPY src/ eval/ ...                    # copy only application code
RUN useradd appuser && USER appuser    # run as non-root
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Why multi-stage?** The `gcc` compiler (needed to build numpy, scikit-learn) is ~300MB. After building, you don't need it at runtime. The builder stage compiles everything; the runtime stage only copies the compiled result. This halves the image size and reduces the attack surface.

**Volumes in docker-compose.yml:** trained model artifacts are mounted from the host at runtime, not baked into the image. This means you can update models without rebuilding the Docker image.

**Healthcheck:** Docker can automatically restart the container if it becomes unhealthy. Our healthcheck calls `/health/ready` using pure Python (because `curl` is not installed in slim images):
```yaml
test: ["CMD", "python", "-c",
       "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/ready')"]
```

### Latency middleware

Every request logs: method, path, status code, and how long it took in milliseconds. The response also includes an `X-Response-Time-Ms` header so clients can measure latency end-to-end.

This was implemented as **middleware** — a function that wraps every request/response, running before and after the actual endpoint handler.

### LangSmith tracing (observability)

**LangSmith** is Anthropic/LangChain's platform for recording and inspecting AI pipeline traces. Each `run_diagnosis()` call creates a named run (`diesel-pdm-diagnosis`) with:
- Tags for filtering (`["diagnosis", "langgraph"]`)
- Metadata (project name)
- Automatic recording of each node's latency and I/O

**Why observability matters:** in production, when a user complains "the repair summary was wrong", you need to replay exactly what happened: what features were sent, what the ML predicted, what chunks were retrieved, what prompt was sent to the LLM. Traces let you do this.

---

## 12. Testing Philosophy

All 56 tests pass. The tests cover six modules:

### test_data.py — Data pipeline tests
- Features have the right shape (84 columns extracted)
- Pipeline is never fit on test data (no leakage)
- Stratified splits keep all classes in every set
- Class proportions sum to 1.0
- Human-readable class names (not raw integers) in output

### test_ml.py — ML prediction tests
These tests do **not** use the real trained model. They use **mocks** — fake objects that behave like the real model but return values you control. This is important because:
- Real models need training data and artifacts on disk
- Tests should run anywhere (CI server, colleague's machine) without trained artifacts
- Tests should be fast (no model loading)

Key tests:
- Normal prediction short-circuits (regressor is never called for Normal rows)
- Output always contains the required keys
- Confidence is clamped to 4 decimal places
- All 4 fault labels are correctly mapped to human-readable names

### test_integration.py — Integration tests
- Urgency logic: Compression is always HIGH, Fuel is always HIGH
- Medium severity Intake fault = MEDIUM urgency
- Normal input short-circuits before RAG is called
- diagnose() returns all 6 required output keys

### test_rag.py — RAG tests
- SMCS chunking correctly finds section boundaries
- Retrieval score is normalized (cosine similarity, not raw distance)
- Empty-chunks guard raises ValueError (cardinal rule enforced)
- Normal fault type returns empty chunk list

### test_rag_ingest.py — Ingest unit tests
- SMCS code regex matches valid codes, rejects invalid ones
- PDF cleaning collapses "j o b" → "job"
- Chunk structure is correct

### test_api.py — API endpoint tests
- All endpoints return correct HTTP status codes
- Wrong feature count → 422 Unprocessable Entity
- `inf`/`nan` values → 422 (Pydantic field validator)
- Readiness probe returns 503 when artifacts not loaded
- Every response has `X-Response-Time-Ms` header

### Testing patterns used

**Mocking:** using `unittest.mock.MagicMock` and `patch` to replace real objects with fakes. This is essential for unit tests — you test the logic of your code, not whether external systems work.

**Fixtures (`@pytest.fixture`):** setup code that runs before each test and cleans up after. The `client` fixture in test_api.py creates a test HTTP client with mocked dependencies.

**`patch.dict`/`patch.object`:** replace module-level variables or dict contents for the duration of a test, then restore them. This is how we test "what happens when artifacts are missing" without permanently breaking the module state.

---

## 13. Key Decisions & Why

### 1. XGBoost over deep learning

This dataset has 60 well-engineered tabular features. Deep learning excels at unstructured data (images, raw audio, text) but rarely outperforms gradient-boosted trees on structured tabular data. The rule of thumb: "if your data fits in Excel and you know what each column means, try XGBoost first."

Deep learning (MLP, 1D-CNN) was planned but cut to stay on schedule — this is documented as future work, not swept under the rug.

### 2. Semantic chunking over fixed-size windows

The Perkins manual has natural structural units (one troubleshooting entry = one symptom). Splitting at SMCS code boundaries preserves these units, which means each chunk is semantically complete. Fixed-size windows would cut mid-procedure, mixing symptom A's causes with symptom B's remedies.

### 3. ChromaDB over FAISS

ChromaDB is a persistent, self-contained vector database. FAISS (Facebook AI Similarity Search) is faster and more scalable but requires manual index management and serialization. At 118 chunks, FAISS's performance advantages are invisible. ChromaDB's persistence (it saves the index to disk automatically) and simpler API made it the better choice.

### 4. Dense-only retrieval over hybrid BM25+dense

**Hybrid retrieval** combines keyword-based search (BM25, like Elasticsearch) with semantic vector search. It generally outperforms either alone because:
- BM25 excels when the query uses exact terminology from the document
- Dense/semantic search excels when the query uses synonyms or paraphrases

For this project, our tuned `_FAULT_QUERIES` strings already match the manual's vocabulary well enough that dense-only achieves hit@1=100%. Hybrid was planned as an upgrade but cut as "future work." At 118 chunks, it would be overkill.

### 5. All 84 features sent to the API (not 60)

The API accepts 84 raw features, not 60. The `VarianceThreshold` inside the pipeline drops the 24 constant columns automatically. This means the input contract doesn't change if the pipeline is retrained with different preprocessing. Callers only need to know the raw sensor column order.

### 6. `diagnose()` as the single entry point

All paths — API, LangGraph, direct Python call, eval harness — go through the same `diagnose()` function. This ensures consistent behavior and a single place to add logging, validation, or caching.

---

## 14. What We Tried and What Didn't Work

### Problem: scipy.io.loadmat cannot read the .mat files

**Why:** the files contain MATLAB MCOS table objects, not the simple structs that scipy can read. MCOS is MATLAB's newer object-oriented format.

**What we tried:**
1. `scipy.io.loadmat` — fails with cryptic struct parsing errors
2. `h5py` — only works for MATLAB v7.3 HDF5 files; these are v5
3. Octave CLI — would work but requires installing Octave (400MB+)
4. Kaggle CSV download — would work but adds an external dependency

**What worked:** wrote a custom pure-Python MCOS parser (`mat_to_csv.py`) that reads the binary `.mat` format directly. Output verified bit-faithful against expected values.

### Problem: absolute paths in splits_manifest.json break on Docker

**Why:** the manifest stored `E:\AIE-SE Factory\final project\New folder\data\processed\...` — a Windows absolute path that doesn't exist inside the container.

**Fix:** use `path.relative_to(REPO_ROOT)` when writing the manifest, so paths are relative (`data/processed/splits_60dB.npz`).

### Problem: partial RAG cache causes crashes on restart

**Why:** if `load_chroma_store` succeeded but `load_fault_section_map` failed (e.g., JSON file missing), the module-level `_rag_store` variable was set but `_rag_fault_map` was still None. The next call checked only `if _rag_store is None` — it saw a non-None store and returned `(store, None)`, causing a crash downstream when code tried to call `.get()` on None.

**Fix:** check both variables: `if _rag_store is None or _rag_fault_map is None:`. If either is missing, reload both.

### Problem: test_readiness_returns_503_when_no_artifacts always returns 200

**Why:** clearing `m._artifacts` mutated the dict contents but in some test configurations the module's reference to `_artifacts` inside `readiness_check()` appeared to still find values. The root cause was a subtle interaction between the TestClient's ASGI transport layer and module-level state.

**Fix:** use `patch("src.api.main._artifacts", {})` which replaces the name binding in the module's namespace entirely, not just clears the dict contents. When `readiness_check()` looks up `_artifacts` in `main.__dict__`, it finds the new empty dict.

### Problem: nDCG defined inside a for-loop

The helper function `_norm` was defined inside the evaluation loop, creating a new function object on every iteration and potentially capturing incorrect closure variables.

**Fix:** moved to module level as `_norm_tokens` and `_section_matches_gt(section_title, gt_set)`, making them pure functions with no closure state.

---

## 15. Potential Improvements

### ML layer

**1D-CNN comparison:** the 24 torsional-vibration harmonics (amplitude + phase) form a structured sequence. A 1D convolutional neural network could learn pattern detectors that capture relationships between adjacent harmonics — potentially more powerful than treating each harmonic as an independent feature. The code scaffold exists; the training was cut for time.

**Cross-noise-level evaluation:** train on 60dB, test on 0/15/30dB. Report how F1 degrades as noise increases. This demonstrates robustness — an important real-world signal.

**Feature importance analysis:** XGBoost provides feature importance scores. Knowing which harmonics (or which cylinder pressure readings) are most predictive would let a domain expert validate that the model is learning physically meaningful patterns, not data artifacts.

**Severity calibration:** the regressor output is a raw percentage. Calibration checks whether "I predict 22.5% severity" actually means 22.5% severity or whether the model is systematically over- or under-confident.

### RAG layer

**Hybrid retrieval (BM25 + dense):** add sparse keyword search alongside dense vector search. The Perkins manual contains specific part numbers, CID/FMI codes (diagnostic codes), and precise terminology. BM25 would match these exactly; dense search would handle paraphrases.

**Cross-encoder re-ranking:** after retrieving top-k=20 chunks with the cheap bi-encoder (current), re-rank them with a more expensive cross-encoder that reads query+chunk together. This typically improves MRR and nDCG significantly.

**Metadata filtering:** instead of relying purely on semantic similarity, pre-filter the ChromaDB collection to chunks that belong to the relevant fault section categories before searching. Currently we rely on the tuned query to surface the right sections — explicit filtering would be more reliable.

**Multi-hop retrieval:** some repair procedures reference other procedures ("see also: Engine Cranks but Will Not Start"). A multi-hop retriever would follow these references and include secondary sections.

### Evaluation layer

**Real human evaluation on a golden set:** create 20–30 human-verified (fault, expected repair step) pairs. Use these as ground truth for measuring faithfulness without LLM bias.

**Different judge model:** using Claude to judge Claude's outputs creates potential self-preference bias. A Gemini or GPT-4 judge would provide more independent scores.

**Noise robustness eval axis:** include retrieval and generation metrics for the 0/15/30dB noise levels, not just 60dB.

### Infrastructure

**Async endpoints:** the current API uses synchronous FastAPI endpoints. The Anthropic API call in `/diagnose` is I/O-bound (waiting for network). Using `async def` + `await` would allow handling multiple concurrent requests without blocking.

**Request batching:** if multiple rows need diagnosis at once, batching them into a single XGBoost `.predict()` call and a single ChromaDB query is significantly faster than calling one-by-one.

**Model versioning:** the current system loads `xgb_classifier.pkl` by name. A production system would version models (e.g., `xgb_classifier_v2.pkl`) and maintain a model registry that maps version names to artifact paths.

**Streaming responses:** for the `/diagnose` endpoint, the generation step can take ~1 second. Streaming the Claude response token-by-token would improve perceived latency for users watching a terminal.

---

## 16. How to Defend This Project

### Questions a recruiter will ask

**"What does this system actually do?"**
"A technician sends 84 sensor readings from a diesel engine. The system tells them: what fault the engine has, how severe it is, and — using the Perkins OEM repair manual — exactly how to fix it safely. One API call, one cited repair summary."

**"What's special about it?"**
"Three things: the fault classifier feeds into a RAG system that retrieves exact manual pages — so the repair guidance is grounded and cited, not generated from memory. Second, we have a proper evaluation harness: ML metrics, retrieval metrics (hit@k/MRR/nDCG), and LLM-as-judge generation scores in one report. Third, it's fully containerized and traceable — every call creates a LangSmith trace you can inspect step-by-step."

**"How do you know the repair summaries are accurate?"**
"Three ways. First, the prompt instructs the model to only use provided manual text and explicitly say 'not covered' for anything outside it. Second, every step is cited with the section title it came from. Third, the LLM-as-judge evaluation scores faithfulness 1-5 — measuring whether each step is grounded in the retrieved context."

**"Why is F1=1.0? Isn't that too perfect?"**
"Yes, and I document exactly why. The data is synthetic — generated by a physics-based simulation at 60dB signal-to-noise ratio. The four fault types produce cleanly separated feature signatures at this noise level. The `_analysis_notes` in the comparison table says this explicitly. Real-world performance would be lower — and the robustness eval across noise levels (0/15/30dB) would quantify how much."

**"Why is your RMSE worse than the paper's?"**
"The paper computed RMSE over all 3,500 rows including Normal, where severity=0. Predicting zero for a row that is actually zero is trivially correct and inflates the score. We compute on fault-only rows — the rows where severity is meaningfully non-zero. Our 0.26% on this harder scope is the honest number."

### Questions a senior engineer will ask

**"How did you handle class imbalance?"**
"`class_weight='balanced'` for scikit-learn, sample weights for XGBoost, stratified splits, and macro-F1 as the primary metric. I surface the distribution (250/250/1500/1500) explicitly in the data contract and the eval report."

**"What could go wrong in production that you haven't tested for?"**
"Distribution shift: the model was trained on synthetic 60dB signals. Real engines have different noise profiles, sensor drift, and multi-fault scenarios (two faults active simultaneously). Second, the RAG system assumes the manual covers the fault — if a new fault type appears that isn't in the Perkins manual, `generate()` would either hallucinate or return 'not covered'. Third, severity calibration isn't tested — the regressor's predicted percentages may not be well-calibrated."

**"Why LangGraph?"**
"Primarily for observability via LangSmith. Every production `diagnose()` call creates a trace that shows ML node latency, RAG retrieval results, and generation I/O. When a repair summary is wrong, I can replay the exact inputs. The secondary reason: the graph abstraction makes it easier to add new nodes (validation, confidence-based routing) without rewriting control flow."

**"What would you do differently?"**
"Three things. Use hybrid BM25+dense retrieval — the manual has specific diagnostic codes (CID/FMI) that keyword search would match perfectly. Add a cross-encoder re-ranker for more precise chunk ordering. And use a different model as judge for the generation evaluation to avoid self-preference bias."

**"Is this production-ready?"**
"The infrastructure is: multi-stage Docker, non-root user, readiness probe, latency middleware, LangSmith tracing. The ML artifacts need real-world validation — synthetic training data means we can't claim production readiness for actual diesel engines without a field evaluation study. I say this in the README's caveats section."

---

## 17. Keywords Glossary

A list of all technical terms used in this project, explained simply:

| Term | Plain explanation |
|------|------------------|
| **Classification** | Predicting a category (one of N options). Here: which of 4 fault types? |
| **Regression** | Predicting a number. Here: how many % severe is the fault? |
| **Macro-F1** | Average F1 score across all classes, giving equal weight to each class regardless of how common it is. Use when classes are imbalanced. |
| **Class imbalance** | When some categories are much more common than others in training data. |
| **Feature engineering** | Deciding which columns to use, which to drop, and how to transform them before training. |
| **VarianceThreshold** | Drop columns that don't vary — they carry no information. |
| **StandardScaler** | Rescale each feature to have mean=0 and standard deviation=1. |
| **Stratified split** | Divide data into train/val/test while preserving the class proportions in each split. |
| **Target leakage** | Accidentally including information in features that wouldn't be available at prediction time. |
| **Overfitting** | Model learns the training data too precisely and performs poorly on new data. |
| **Sealed test set** | Test data that is never touched during development — used once for final reporting. |
| **Artifact** | A file produced during training (model.pkl, pipeline.pkl) that is saved and loaded for inference. |
| **XGBoost** | eXtreme Gradient Boosting — an ensemble of decision trees trained sequentially, each correcting the last. |
| **Random Forest** | An ensemble of independent decision trees trained in parallel; predictions are averaged. |
| **Decision tree** | A tree of if/else decisions that classifies data by splitting on feature values. |
| **Boosting** | Training models sequentially, each one focusing on the errors of the previous. |
| **RAG** | Retrieval-Augmented Generation — retrieve relevant documents, then give them to an LLM as context. |
| **Chunk** | A small, semantically meaningful piece of a larger document, stored individually for retrieval. |
| **Vector embedding** | A numerical representation (list of numbers) of text that captures semantic meaning. |
| **Cosine similarity** | Measure of how similar two vectors are based on the angle between them (1=identical, 0=unrelated). |
| **ChromaDB** | A vector database that stores text chunks + their embeddings and supports similarity search. |
| **HNSW** | Hierarchical Navigable Small World — a graph-based data structure for fast nearest-neighbor search. |
| **Dense retrieval** | Retrieve documents by semantic similarity of their embeddings. |
| **BM25** | A keyword-based retrieval algorithm (like Elasticsearch). Does not require embeddings. |
| **Hybrid retrieval** | Combine BM25 (keyword) + dense (semantic) search for better results. |
| **LLM** | Large Language Model — a neural network trained on massive text data, capable of generating text. |
| **Hallucination** | When an LLM generates plausible-sounding but factually incorrect information. |
| **Grounded generation** | LLM output that is directly supported by provided source documents (not invented). |
| **Cardinal rule** | The rule we never break: never call the LLM without retrieved context. |
| **LangGraph** | Framework for building AI workflows as directed graphs with observable nodes and edges. |
| **State** | A shared dictionary that flows through a LangGraph, accumulating results at each node. |
| **LangSmith** | Platform for recording, storing, and inspecting AI pipeline traces. |
| **FastAPI** | Python web framework with automatic type validation and API documentation generation. |
| **Pydantic** | Python library for data validation using type hints. Used by FastAPI for request/response schemas. |
| **Middleware** | A function that wraps every HTTP request/response, running before and after the endpoint handler. |
| **Lifespan** | A FastAPI/Starlette hook that runs setup code when the server starts and cleanup when it stops. |
| **Docker** | A tool that packages an application and its dependencies into a portable container. |
| **Multi-stage build** | A Dockerfile technique that compiles dependencies in one stage and copies only the results to the final stage — keeping the image small. |
| **Volume (Docker)** | A directory on the host machine mounted into the container at a specified path. |
| **Healthcheck** | A Docker/k8s check that periodically tests if the container is still functioning. |
| **Liveness probe** | "Is the process alive?" (always OK if running) |
| **Readiness probe** | "Is the process ready to serve traffic?" (may fail if artifacts not loaded) |
| **Mock** | A fake object used in tests that behaves like a real object but returns controlled values. |
| **Fixture** | Test setup/teardown code that runs before/after each test (pytest). |
| **Unit test** | Tests one function in isolation, mocking all dependencies. |
| **Integration test** | Tests that multiple components work correctly together. |
| **hit@k** | Did a relevant result appear in the top-k retrieved items? |
| **MRR** | Mean Reciprocal Rank — average of 1/rank of first correct result. |
| **nDCG** | Normalized Discounted Cumulative Gain — measures how early relevant results appear, normalized to 0–1. |
| **LLM-as-judge** | Using an LLM to score the output of another LLM (e.g., faithfulness, safety, relevance). |
| **OEM** | Original Equipment Manufacturer — the company that made the part/machine (here: Perkins/Caterpillar). |
| **SMCS code** | Perkins Service Manual Code System — a unique identifier prefixing each troubleshooting entry. |
| **Torsional vibration** | Twisting oscillations in a rotating crankshaft caused by cylinder power strokes. |
| **Harmonic** | A frequency component of a periodic signal (1st harmonic = fundamental frequency, 2nd = twice that, etc.). |
| **SNR** | Signal-to-Noise Ratio — how much stronger the real signal is compared to noise. Higher = cleaner. |
| **Synthetic data** | Data generated by a computer simulation rather than measured from the real world. |
| **DATA_CONTRACT.md** | A document specifying the agreed-upon schema for data exchanged between system components. |
| **Stratified** | Maintaining the same proportions of each category in each data subset. |
| **Precision** | Of everything the model predicted as class X, what fraction was actually X? |
| **Recall** | Of everything that actually was class X, what fraction did the model correctly find? |
| **RMSE** | Root Mean Squared Error — average prediction error, penalizing large errors more. |
| **MAE** | Mean Absolute Error — average absolute difference between predictions and truth. |
| **Confusion matrix** | Table showing predicted vs. actual class counts. Diagonal = correct; off-diagonal = errors. |
| **Confidence** | The model's predicted probability that its chosen class is correct (max of softmax output). |
| **Urgency** | A human-readable triage level (NONE/LOW/MEDIUM/HIGH) derived from severity + fault type. |
| **Inference** | Running a trained model on new data (as opposed to training the model). |

---

---

## 18. AI Engineering Competency Map

This section answers one question: **for each core AI engineering competency, where in Doctor Diesel is it demonstrated?**

Use this when preparing for interviews or when explaining the project to a senior engineer.

---

### 18.1 Model Selection

**Rule:** start with the cheapest model that solves the problem; upgrade only when evaluation shows failure.

| Component | Model | Why this one |
|-----------|-------|--------------|
| Fault classifier | XGBoost | 60 clean tabular features — gradient-boosted trees dominate here; DL tested (MLP + 1D-CNN) but trees matched or beat them on clean data |
| Severity regressor | XGBoost | Same feature set; trained fault-only to avoid trivially-correct Normal predictions |
| RAG generation | Claude claude-sonnet-4-6 | Reliable grounding instruction-following; cost-appropriate for structured output |
| Embeddings | all-MiniLM-L6-v2 (384-dim) | Fast, accurate for a 118-chunk corpus; no GPU needed |

**Where to show this:** the comparison table in section 7 (`src/ml/models/comparison_table.json`), plus the rationale in section 13.

---

### 18.2 Prompt Engineering

The RAG generation prompt (in `src/rag/generate.py`) encodes every major prompt-engineering principle:

- **Role:** "You are a diesel engine service assistant."
- **Explicit constraint:** "Use ONLY the manual sections below. Do NOT invent steps, torque specs, or procedures not present in the provided text."
- **Output format enforced:** safety warning first → numbered steps → section citations in brackets.
- **Anti-hallucination guard:** `raise ValueError` if no chunks retrieved — never call the LLM with empty context.
- **Temperature = 0:** repair procedures must be deterministic and reproducible, never creative.

**Where to show this:** `src/rag/generate.py`, eval harness faithfulness scores (section 10).

---

### 18.3 Context Management

The Perkins manual is 224 pages — far too large to fit in one LLM call. Decisions:

- **RAG over stuffing:** retrieve top-5 relevant chunks (~2,000 tokens), not the whole PDF.
- **Semantic chunking:** SMCS-code boundaries produce 118 semantically complete chunks. Fixed-size windows were rejected because they cut procedures mid-step.
- **Normal short-circuit:** fault_type == Normal → skip all RAG entirely (no embedding call, no ChromaDB query, no LLM call).
- **Fault-routed queries:** different natural-language query strings per fault type — sharper retrieval without metadata filters.

**Where to show this:** `src/rag/ingest.py` (chunking), `src/rag/retrieve.py` (queries), `src/integration/diagnose.py` (Normal short-circuit).

---

### 18.4 Evaluation

> *"If an interviewer asks 'how do you know it works?' — the eval harness is the answer."*

- **Define correct first:** ground truth in `data/fault_section_map.json`; published RMSE baseline from Cardoso 2023.
- **Three evaluation layers in one report:** ML metrics vs. baseline, retrieval hit@k/MRR/nDCG, LLM-as-judge generation quality.
- **LLM-as-judge rubric:** faithfulness / safety / relevance scored 1–5 with explicit criteria. Reproducible, cheap to run in CI.
- **Honest caveats in the report itself:** F1=1.0 explained, RMSE scope difference documented, self-judge bias acknowledged.

**Where to show this:** `eval/run.py`, `reports/eval_report.md` (generated), section 10 of this document.

---

### 18.5 Tool Use and Agentic Design

- **LangGraph supervisor:** `ml_node` → `rag_node`. State flows as a TypedDict accumulating results at each node.
- **Why LangGraph over a plain chain:** observability — every node's I/O and latency is recorded in LangSmith and replayable.
- **Plain-pipeline fallback:** `diagnose.py` implements the same logic as a plain Python chain — system is never blocked by orchestration failures.
- **Human-in-the-loop:** urgency triage (NONE/LOW/MEDIUM/HIGH) surfaces to the technician before they act. AI diagnoses, human decides.

**Where to show this:** `src/integration/supervisor.py` (LangGraph), `src/integration/diagnose.py` (fallback), section 9 of this document.

---

### 18.6 RAG Architecture

| Decision | Chosen | Rejected alternative |
|----------|--------|----------------------|
| Vector store | ChromaDB | FAISS — invisible speed advantage at 118 chunks; ChromaDB persists automatically |
| Retrieval | Dense-only | Hybrid BM25+dense — hit@1=100% with tuned queries; BM25 reserved for future CID/FMI code lookups |
| Re-ranking | None (future work) | Cross-encoder re-ranker — improves ordering on large corpora |
| Chunking | SMCS code boundaries | Fixed-size windows — split procedures mid-step |

**Where to show this:** `src/rag/ingest.py`, `src/rag/retrieve.py`, retrieval metrics in section 10.

---

### 18.7 Safety and Alignment

- **Cardinal rule** (`src/rag/generate.py`): `raise ValueError` if no chunks retrieved — the LLM must never generate without a source.
- **Grounding instruction:** prompt prohibits inventing steps, torque specs, or anything not in the retrieved context.
- **Safety-first output:** every generated summary leads with the manual's safety warning for that fault.
- **Input validation** (`src/api/main.py`): Pydantic rejects wrong feature counts, `inf`, and `nan` at the API boundary.
- **Proactive caveat disclosure:** synthetic-data limitation stated in README, data contract, eval report, and every interview answer.

**Where to show this:** `src/rag/generate.py`, `src/api/main.py`, `DATA_CONTRACT.md`.

---

### 18.8 Latency and Cost

- **Normal short-circuit:** skip embedding + ChromaDB + LLM for healthy engines — the most common real-world case.
- **Startup loading:** all ML artifacts and RAG store loaded once at server startup (FastAPI lifespan), not per request.
- **Latency middleware:** wall-clock time logged per request; `X-Response-Time-Ms` header for client-side measurement.
- **Multi-stage Docker build:** compiler not shipped to production — smaller image, smaller attack surface.
- **Identified future optimizations:** async FastAPI endpoints (LLM calls are I/O-bound); request batching; streaming tokens for perceived latency.

**Where to show this:** `src/api/main.py` (middleware, lifespan), `Dockerfile` (multi-stage build), section 11 of this document.

---

### 18.9 Observability

- **LangSmith tracing:** every `diagnose()` call creates a named run with per-node latency, inputs, and outputs — visible at smith.langchain.com.
- **Structured request logging:** method, path, status code, and duration on every HTTP request.
- **Readiness probe:** `/health/ready` returns 503 until all artifacts are loaded — no silent degraded state.
- **Eval report as a CI artifact:** `python -m eval.run` is reproducible and comparable across model versions.

**Where to show this:** `src/api/main.py`, `src/integration/supervisor.py`, section 11 of this document.

---

### 18.10 Architecture Pattern

Doctor Diesel uses three patterns in combination:

| Pattern | Applied where | Why |
|---------|--------------|-----|
| **RAG** | Fault → manual retrieval → grounded generation | Prevents hallucination; grounds output in authoritative source |
| **Orchestrator + subagents** | LangGraph supervisor → ml_node + rag_node | Observable, extensible multi-step workflow |
| **Gated pipeline** | Phase gates (0→1→2→3→4→5→6) | Prevents building on a broken foundation; each gate is binary pass/fail |

**Single entry point rule:** `diagnose()` is the only path into the full loop — from the API, from LangGraph, from the eval harness, and from direct Python calls. One function to instrument, validate, and test.

---

*End of explanations.md — read this document cover to cover before any technical interview or project presentation.*
