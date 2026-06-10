# AIE Final Project — Handoff Summary

**Prepared for:** Ashraf Bou Hamdan
**Purpose:** Context primer for a fresh Claude project category. Read this first — it captures the core idea, the dataset decision, and why, so a new chat understands everything without re-deriving it.

---

## 1. The one-line idea

A **diesel-engine predictive-maintenance system** that does two things and connects them:

1. **ML** predicts *what fault* an engine has and *how severe* it is, from its sensor signals.
2. **RAG** retrieves the matching troubleshooting + safe-repair procedure from a real engine service manual.

**The loop:** *Predict the problem → look up how to fix it safely.* ML diagnoses; RAG explains the fix.

This is SE Factory **Project 8** (Unified AI + ML System): one AI component (RAG/agent) + one ML component (prediction/classification/scoring), deployed as production-style services. It also maps directly to shortlist idea **#2 — Multi-agent predictive maintenance engine** (the most-hired manufacturing AI role).

---

## 2. Why this project (the strategic logic)

- **Predictive maintenance is the single most-hired AI role in manufacturing.** Every factory, energy plant, and fleet operator wants it.
- **It sits on a real domain moat.** Mechatronics background — PLC programming (Siemens/Schneider), Aquafina machine maintenance, IPT Power telecom-site auditing, equipment troubleshooting — is rare in a bootcamp cohort and cannot be faked by CS grads.
- **The interview narrative writes itself:** *"A PLC fires an alarm when one sensor crosses a fixed threshold. My ML model learns the multivariate pattern across pressures and vibration and names the fault mode before any single threshold trips — then retrieves the manufacturer's safe repair procedure. I'm bridging the rule-based maintenance world I came from with learned diagnostics."*
- **Engine signals (cylinder pressure, torsional vibration harmonics) are real engineering quantities Ashraf can explain credibly** — that visible domain fluency is the differentiator.

---

## 3. The dataset: Diesel Engine Faults Features Dataset (3500 / "DEFault")

**Source:** Mendeley Data / IEEE DataPort (also mirrored on Kaggle as `sujaykapadnis/diesel-engine-faults-features-dataset-3500`). Peer-reviewed origin (published in *Machines*, MDPI, 2023).

> **On-disk reality (read before building):** the local copy is **four MATLAB `.mat` files** (`Features_2500RPM_{0,15,30,60}dB_full.mat`, MATLAB v5), **not a CSV** — load with `scipy.io.loadmat`, then convert to a tabular frame. The `dB` suffix is a **noise level** (same scenarios, four levels), so Phase 1 adds a decision: which level to model on (recommended: cleanest as primary, the rest as a noise-robustness eval). Confirm row count, the 84 columns, and where the labels live *on load* — don't assume the CSV layout below.

### What it contains
- **3,500 rows** (fault scenarios), **84 feature columns** + severity labels.
- **Features come from two signal sources:**
  - **Cylinder pressure** — max and mean pressure values per cylinder.
  - **Torsional vibration** of the crankshaft/flywheel — first 24 harmonics (magnitude, phase, frequency), at a fixed 2,500 RPM.

### What you predict (the 2 ML targets)
1. **Fault type — 4-class classification:**
   - Normal (no fault)
   - Pressure reduction in the intake manifold
   - Compression-ratio reduction in the cylinders
   - Reduction of fuel injected into the cylinders
2. **Fault severity — regression** (0 up to ~50%): *how bad* the fault is. This is the "how urgent" signal.

### Important characteristics
- **Synthetic but trustworthy:** generated from a peer-reviewed zero-dimensional thermodynamic + crankshaft torsional-vibration model — not real sensors, but physics-based and academically validated. (The authors used simulation specifically to avoid inducing destructive failures in real engines.)
- **Class imbalance:** ~250 normal, ~250 intake-manifold, ~1,500 compression, ~1,500 fuel. Handle with stratified splits + class weighting — and *show* this in the eval harness (it's a positive signal, not a problem to hide).
- **No time-series / run-to-failure data**, so **no RUL** (Remaining Useful Life). This is snapshot-based fault diagnosis + severity, which is fine — RUL was never a requirement.
- **Published baseline to benchmark against:** a Random Forest regressor hit RMSE ≈ 0.10%. Beating or matching it is a clean, defensible eval story.

---

## 4. Why this dataset over the alternatives

The selection filter that mattered most: **the dataset must support 2–3 genuine ML predictions AND pair with a real machine type that has a real service manual with fault codes** — so the ML output and the RAG manual are about the *same machine* and the "predict → fix" loop holds.

| Dataset | Verdict | Reason |
|---|---|---|
| **Diesel Engine DEFault** | ✅ **CHOSEN** | Peer-reviewed; 2 real targets (type + severity); strongest mechatronics moat; genset manuals are everywhere |
| UCI Hydraulic Systems | Strong runner-up | Real rig data, 4 component-condition targets — the other genuinely good option |
| AI4I 2020 (milling) | Safe floor | Clean but simple synthetic; abstract failures; weak DL story; "too generic" risk |
| NASA Turbofan (C-MAPSS) | Rejected | Great for RUL, but no public civilian turbofan manual → breaks the RAG link |
| Microsoft Azure PdM | Rejected | Abstract "machines 1–100"; no real machine → no real manual |
| Car engine / OBD-II sets | Rejected | Real cars already emit DTC fault codes, so ML becomes redundant; available datasets are single-label or unlabeled |
| US Electric Power Generators | Rejected | Geographic/infrastructure inventory — no sensor data, no faults, wrong data type |
| ziya07 "engine fault" sets | Rejected | Untraceable provenance — fails the "trusted/study-backed" rule |

**Anchor framing:** present the engine as a **diesel genset** (generator set) — relatable, and gensets/diesel engines have abundant free service manuals (Cummins, Perkins, FG Wilson, Caterpillar) with fault-code troubleshooting tables.

---

## 5. System architecture (agreed shape)

```
LangGraph supervisor
    ├── ML specialist  → fault-type classifier + severity regressor
    │                     (RandomForest/XGBoost baseline → MLP or 1D-CNN as DL comparison)
    └── RAG specialist → hybrid retrieval + re-ranking over the engine service manual
                          → returns fault-code entry + safe repair procedure
    → Evaluation harness (ML metrics + retrieval metrics + LLM-as-judge)
    → Dockerized FastAPI deployment, observability (LangSmith / OTel)
```

- **DL comparison is justified here** (unlike AI4I): 84 high-dimensional spectral features make an MLP/1D-CNN a legitimate contender vs the classical baseline. This satisfies the Project 7 "DL vs classical" signal. ML-only still satisfies Project 8 if time is tight.
- **Stack:** Python, scikit-learn, PyTorch, LangGraph, ChromaDB/FAISS, FastAPI, Docker, LangSmith.

---

## 6. Open tasks / what's NOT done yet

1. **Source the manual** (Ashraf's task): pick a public diesel engine/genset service manual with a fault-code + troubleshooting table to serve as the RAG corpus.
2. **Map the 4 research fault types → manual troubleshooting sections.** The dataset's labels are research categories, not literal manufacturer codes — e.g. "compression-ratio reduction" → the manual's "low compression / loss of power" entry. Small design step, not a blocker.
3. **Feature handling:** plan feature selection / PCA on the 84 vibration-harmonic features (also a good portfolio talking point).
4. **14-day build plan** — not yet produced in detail.
5. **CV update** to feature the completed project once deployed.

---

## 7. Constraints & profile (for the new chat's context)

- **Background:** Mechatronics Engineering, University of Balamand (2023). PLC (Siemens/Schneider), industrial automation, solar PV, equipment maintenance, telecom auditing (IPT Power, Liberia).
- **Goal:** land an AI engineering role as fast as possible; positioned as a **domain-specialist** (industrial/predictive-maintenance), not a generalist bootcamp grad.
- **Build window:** ~14 days, ~6–8 hrs/day. Self-rated 7/10 across LangGraph, RAG, ML pipelines, PyTorch.
- **Working principles:** strategy-first then execution; honest prioritization over flattery; depth over breadth (2–3 deep deployed projects beat many shallow ones); apply before graduation once deployed artifacts exist.
- **Highest-leverage signal for hiring:** a defensible **evaluation harness** (retrieval metrics, LLM-as-judge, ML metrics) — most fresh grads can call an LLM API but can't build and defend an eval harness.
