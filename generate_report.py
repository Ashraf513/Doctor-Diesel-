"""
Doctor Diesel — Project Report Generator
Creates a comprehensive Word (.docx) report explaining the full project.
Run with: python generate_report.py
"""
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

# Anchor paths to this script's folder so it produces the same output regardless
# of the current working directory it's run from.
_HERE = Path(__file__).resolve().parent
OUTPUTS = _HERE / "notebooks" / "outputs"
OUT_FILE = _HERE / "Doctor_Diesel_Project_Report.docx"


# ── helpers ──────────────────────────────────────────────────────────────────

def set_cell_bg(cell, hex_color: str):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_heading(doc, text, level=1, color=None):
    h = doc.add_heading(text, level=level)
    if color:
        for run in h.runs:
            run.font.color.rgb = RGBColor(*bytes.fromhex(color))
    return h


def add_body(doc, text, bold=False, italic=False, size=11):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    return p


def add_note_box(doc, text, label="NOTE"):
    """A shaded paragraph that looks like a callout box."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.right_indent = Inches(0.3)
    run = p.add_run(f"📌 {label}: ")
    run.bold = True
    run.font.color.rgb = RGBColor(0x1A, 0x53, 0xFF)
    run2 = p.add_run(text)
    run2.italic = True
    run2.font.size = Pt(10)
    return p


def add_table(doc, headers, rows, header_color="2E4057"):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        set_cell_bg(hdr_cells[i], header_color)
        for run in hdr_cells[i].paragraphs[0].runs:
            run.bold = True
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # Data rows
    for ri, row in enumerate(rows):
        cells = table.rows[ri + 1].cells
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            if ri % 2 == 1:
                set_cell_bg(cells[ci], "F0F4F8")
    return table


def add_image(doc, path, caption, width=5.5):
    p_img = path if isinstance(path, Path) else Path(path)
    if p_img.exists():
        doc.add_picture(str(p_img), width=Inches(width))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            run.italic = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    else:
        doc.add_paragraph(f"[Image not found: {p_img.name}]").italic = True


def add_code_block(doc, code: str):
    """Monospace shaded paragraph for short code snippets."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.4)
    run = p.add_run(code)
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    return p


# ── build document ────────────────────────────────────────────────────────────

def build():
    doc = Document()

    # ── page margins (narrow-ish) ─────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.1)
        section.right_margin = Inches(1.1)

    # ════════════════════════════════════════════════════════════════════════
    # TITLE PAGE
    # ════════════════════════════════════════════════════════════════════════
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_p.add_run("🔧  Doctor Diesel")
    run.bold = True
    run.font.size = Pt(32)
    run.font.color.rgb = RGBColor(0x1A, 0x53, 0xFF)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = sub_p.add_run("Diesel Engine Predictive Maintenance — Full Project Report")
    run2.font.size = Pt(16)
    run2.bold = True

    doc.add_paragraph()

    meta_lines = [
        ("Author", "Ashraf Bou Hamdan"),
        ("Program", "AI Engineering Bootcamp (SE Factory — Final Project)"),
        ("Date", "June 2026"),
        ("Status", "Complete — All 6 Phases Delivered + Production Hardening & GenAI Layer"),
    ]
    for k, v in meta_lines:
        mp = doc.add_paragraph()
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rk = mp.add_run(f"{k}: ")
        rk.bold = True
        rk.font.size = Pt(12)
        rv = mp.add_run(v)
        rv.font.size = Pt(12)

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # TABLE OF CONTENTS (manual)
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "Table of Contents", level=1)
    toc_items = [
        ("1", "What Is This Project?"),
        ("2", "Why This Project Matters"),
        ("3", "The Dataset — Diesel Engine Faults Features (DEFault)"),
        ("4", "System Architecture Overview"),
        ("5", "Phase 0 — Foundations"),
        ("6", "Phase 1 — Data & Feature Engineering"),
        ("7", "Phase 2 — Machine Learning Component"),
        ("8", "Phase 3 — RAG Component (Retrieval-Augmented Generation)"),
        ("9", "Phase 4 — Integration: The Predict → Fix Loop"),
        ("10", "Phase 5 — Evaluation Harness"),
        ("11", "Phase 6 — Deployment"),
        ("12", "Key Technical Decisions & Trade-offs"),
        ("13", "Results Summary"),
        ("14", "Important Notes & Honest Caveats"),
        ("15", "Glossary"),
    ]
    for num, title in toc_items:
        tp = doc.add_paragraph(f"  {num}.  {title}", style="List Bullet")
        tp.runs[0].font.size = Pt(11)
    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 1 — WHAT IS THIS PROJECT?
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "1. What Is This Project?", level=1)

    add_body(doc, (
        "Imagine a diesel engine running in a factory, a power plant, or a remote generator. "
        "Over time, parts wear down. Cylinders lose compression, fuel injectors deliver less fuel, "
        "or the air intake gets restricted. If you catch these problems early, you can fix them cheaply. "
        "If you miss them, the engine fails catastrophically — and that is expensive, dangerous, and avoidable."
    ))
    doc.add_paragraph()
    add_body(doc, (
        "Doctor Diesel is an end-to-end AI system that does two connected things:"
    ), bold=True)
    doc.add_paragraph()

    for item in [
        "1. DIAGNOSE — Given 84 sensor readings from the engine, it predicts WHAT fault the engine has (if any) AND HOW SEVERE that fault is (as a percentage, 0–50%).",
        "2. PRESCRIBE — It then looks up the official Perkins manufacturer service manual and retrieves the exact repair procedure for that fault, with safety warnings included.",
    ]:
        p = doc.add_paragraph(item, style="List Bullet")
        p.runs[0].font.size = Pt(11)

    doc.add_paragraph()
    add_body(doc, (
        "The one-line summary: Raw sensor data in → Fault name + severity + safe repair instructions out."
    ), bold=True, italic=True)

    doc.add_paragraph()
    add_note_box(doc,
        "This project maps to the single most-hired AI role in manufacturing: "
        "Predictive Maintenance Engineer. Every factory, fleet operator, and energy company wants this capability.",
        label="WHY IT MATTERS")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 2 — WHY THIS PROJECT MATTERS
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "2. Why This Project Matters", level=1)

    add_body(doc, "The Strategic Logic", bold=True)
    doc.add_paragraph()
    add_body(doc, (
        "Traditional maintenance is either reactive (fix it when it breaks) or purely rule-based "
        "(a PLC fires an alarm when one sensor crosses a fixed threshold). "
        "Both approaches have a critical weakness: they catch problems too late, or only catch the obvious ones."
    ))
    doc.add_paragraph()
    add_body(doc, (
        "Machine learning changes this fundamentally. Instead of one threshold on one sensor, "
        "an ML model learns the multivariate pattern across dozens of pressure and vibration readings — "
        "and it can name the specific fault mode before any single threshold trips. "
        "That is the difference between a smoke alarm and a fire investigator."
    ))
    doc.add_paragraph()
    add_body(doc, (
        "Adding RAG (Retrieval-Augmented Generation) closes the loop: the system does not just tell you "
        "\"there is a problem\", it tells you exactly what the manufacturer says to do about it, "
        "with the source citation included. No hallucinated steps. No invented torque specs."
    ))

    doc.add_paragraph()
    add_body(doc, "The Interview Narrative", bold=True)
    add_body(doc, (
        "\"A PLC fires an alarm when one sensor crosses a fixed threshold. My ML model learns the "
        "multivariate pattern across pressures and vibration and names the fault mode before any single "
        "threshold trips — then retrieves the manufacturer's safe repair procedure. "
        "I am bridging the rule-based maintenance world with learned diagnostics.\""
    ), italic=True)

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 3 — THE DATASET
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "3. The Dataset — Diesel Engine Faults Features (DEFault)", level=1)

    add_body(doc, (
        "Source: Cardoso et al., Machines 2023, 11, 530 (MDPI) — a peer-reviewed paper that built "
        "a physics-based simulation of a 6-cylinder diesel engine. The simulation was deliberately used "
        "instead of a real engine to avoid causing destructive failures during data collection."
    ))
    doc.add_paragraph()

    add_heading(doc, "3.1 Dataset at a Glance", level=2)
    add_table(doc,
        ["Property", "Detail"],
        [
            ["Total rows", "3,500 per noise file × 4 files = 14,000 total"],
            ["Feature columns", "84 raw (60 informative after cleanup)"],
            ["Noise levels", "0 dB (noisiest), 15 dB, 30 dB, 60 dB (cleanest)"],
            ["Primary training file", "60 dB — cleanest signal"],
            ["Fault types", "4 classes (Normal, Intake, Compression, Fuel)"],
            ["Second target", "Severity — 0 to 50.8% (how bad is it?)"],
            ["Missing values", "None"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "3.2 The 84 Features — What They Mean", level=2)
    add_body(doc, (
        "Think of a 6-cylinder diesel engine. Each cylinder has a piston that compresses air+fuel and explodes it. "
        "The features capture two completely different types of physical measurement:"
    ))
    doc.add_paragraph()

    add_table(doc,
        ["Feature Group", "Columns", "Count", "What It Measures"],
        [
            ["Max pressure (Mp)", "Mp_1 … Mp_6", "6", "Peak pressure inside each cylinder during combustion"],
            ["Mean pressure (μ)", "mu_1 … mu_6", "6", "Average pressure inside each cylinder"],
            ["Harmonic frequency (F_k)", "F_k1 … F_k24", "24", "CONSTANT at 2500 RPM — always the same value, zero information"],
            ["Harmonic amplitude (A_k)", "A_k1 … A_k24", "24", "Strength of each vibration harmonic in the crankshaft"],
            ["Harmonic phase (P_k)", "P_k1 … P_k24", "24", "Timing shift of each vibration harmonic"],
        ]
    )
    doc.add_paragraph()
    add_note_box(doc,
        "The 24 F_k columns are CONSTANT across all rows (the engine always runs at 2500 RPM, "
        "so frequency never changes). They carry zero information and are dropped before training. "
        "After dropping them, we go from 84 → 60 useful features.",
        label="KEY INSIGHT")

    doc.add_paragraph()
    add_heading(doc, "3.3 The Four Fault Types", level=2)
    add_body(doc, (
        "The dataset simulates four scenarios. Think of them as four ways an engine can be sick:"
    ))
    add_table(doc,
        ["Class", "Name", "What Goes Wrong", "Count", "% of Data"],
        [
            ["0", "Normal", "Engine is healthy — no fault", "250", "7.1%"],
            ["1", "Intake", "Air intake manifold pressure is reduced (less air enters the engine)", "250", "7.1%"],
            ["2", "Compression", "One or more cylinders lose compression (worn piston rings, bad valves)", "1,500", "42.9%"],
            ["3", "Fuel", "One or more fuel injectors deliver less fuel than commanded", "1,500", "42.9%"],
        ]
    )
    doc.add_paragraph()
    add_note_box(doc,
        "Notice the IMBALANCE: Normal and Intake have only 250 rows each, while Compression and Fuel "
        "have 1,500 each. This means a naive model could score 85% accuracy by ALWAYS guessing "
        "Compression or Fuel. That is why we use Macro-F1 as the primary metric — it gives equal "
        "weight to all four classes, regardless of how many examples each has.",
        label="CLASS IMBALANCE — IMPORTANT")

    doc.add_paragraph()
    add_heading(doc, "3.4 The Noise Levels — Why Four Files?", level=2)
    add_body(doc, (
        "Real-world sensors are noisy. The dataset provides four copies of the same data with "
        "different amounts of simulated noise added:"
    ))
    add_table(doc,
        ["File suffix", "Signal Quality", "Role in This Project"],
        [
            ["60 dB", "Cleanest (best)", "Primary training and evaluation dataset"],
            ["30 dB", "Good", "Robustness check — does the model still work?"],
            ["15 dB", "Noisy", "Robustness check — degradation test"],
            ["0 dB", "Very noisy", "Robustness check — worst case"],
        ]
    )
    doc.add_paragraph()
    add_image(doc, OUTPUTS / "noise_comparison.png",
              "Figure 1 — Feature variance across noise levels. 60 dB is ~180× cleaner than 0 dB.")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 4 — ARCHITECTURE OVERVIEW
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "4. System Architecture Overview", level=1)

    add_body(doc, (
        "The system is built in 6 layers. Each layer has one job. No layer talks directly to a layer "
        "that is more than one level away. This is called 'separation of concerns' — and it makes the "
        "system easy to test, debug, and replace one piece without breaking everything else."
    ))
    doc.add_paragraph()

    # ASCII architecture diagram
    arch_text = (
        "RAW SENSOR DATA (84 columns)\n"
        "          │\n"
        "          ▼\n"
        "  [src/data/]  ─── Load CSV → Drop constant F_k cols → Scale features → 60 features\n"
        "          │\n"
        "          ▼\n"
        "  [src/ml/]   ─── XGBoost Classifier (Which fault? 4 classes)\n"
        "                   XGBoost Regressor  (How severe? 0–50%)\n"
        "          │\n"
        "          ▼\n"
        "  [src/integration/]  ─── diagnose() entry point\n"
        "          │         ▲       LangGraph supervisor: ML node → RAG node\n"
        "          │    [src/rag/]  ─ PDF ingest → ChromaDB store (118 chunks)\n"
        "          │                  retrieve() → generate() → cited repair summary\n"
        "          ▼\n"
        "  [src/api/]   ─── FastAPI: JWT auth · /predict · /diagnose · /ask · /assistant\n"
        "                    · /agent/ask · voice · admin · streaming/async (see Section 11)\n"
        "          │\n"
        "          ▼\n"
        "  [eval/run.py]  ─── Unified report: ML metrics + Retrieval metrics + LLM-as-judge\n"
    )
    add_code_block(doc, arch_text)

    doc.add_paragraph()
    add_heading(doc, "4.1 Layer Boundaries (The Golden Rule)", level=2)
    add_body(doc, (
        "Every layer can only call the layer directly below it. "
        "src/api → src/integration → (src/ml + src/rag). "
        "src/ml and src/rag never import from each other. "
        "This prevents circular dependencies and makes each piece independently testable."
    ))
    doc.add_paragraph()
    add_note_box(doc,
        "One special rule: if the ML model predicts 'Normal' (engine is healthy), "
        "the system short-circuits immediately and does NOT call the RAG layer. "
        "There is nothing to repair if the engine is fine.",
        label="SHORT-CIRCUIT")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 5 — PHASE 0
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "5. Phase 0 — Foundations", level=1)

    add_body(doc, "Goal: A working repository, the dataset loaded and inspected, and a written data contract.", bold=True)
    doc.add_paragraph()

    add_heading(doc, "5.1 What We Built", level=2)
    for item in [
        "Python package (monorepo layout: /src, /data, /eval, /notebooks, /tests)",
        "Virtual environment with all dependencies pinned in requirements.txt",
        "Data loading script (src/data/load.py) that reads CSV files into pandas DataFrames",
        "DATA_CONTRACT.md — the single written source of truth about the dataset",
        "Docker + docker-compose setup for containerized deployment",
        ".env.example for API keys (Anthropic, LangSmith)",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_paragraph()

    add_heading(doc, "5.2 The Data Contract", level=2)
    add_body(doc, (
        "Before writing a single model, we wrote down exactly what the data looks like. "
        "This document is called DATA_CONTRACT.md. It defines:"
    ))
    for item in [
        "Exactly which columns are inputs (84 features) and which are targets (Fault_type, Severity)",
        "What each column means physically",
        "The class distribution (imbalance! 250/250/1500/1500)",
        "The honest caveat that this is synthetic simulation data, not real sensor recordings",
        "The published baseline we need to beat (RF RMSE ≈ 0.10%)",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_paragraph()
    add_note_box(doc,
        "Stating the synthetic-data caveat YOURSELF, upfront, before anyone asks — is a maturity signal. "
        "It shows you understand the limitations of your own system. Never try to hide this.",
        label="INTERVIEW TIP")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 6 — PHASE 1
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "6. Phase 1 — Data & Feature Engineering", level=1)

    add_body(doc, "Goal: Clean splits, a reusable preprocessing pipeline, and an EDA that tells a story.", bold=True)
    doc.add_paragraph()

    add_heading(doc, "6.1 Exploratory Data Analysis (EDA)", level=2)
    add_body(doc, (
        "Before modeling, we visualized the data to understand its shape and quirks. "
        "Here is what we learned:"
    ))
    doc.add_paragraph()

    add_image(doc, OUTPUTS / "class_distribution.png",
              "Figure 2 — Class distribution. Normal and Intake are rare (7% each). This imbalance must be handled explicitly.")

    doc.add_paragraph()
    add_image(doc, OUTPUTS / "severity_by_fault.png",
              "Figure 3 — Severity distribution per fault type. Severity ranges 0–50%, with Normal always at 0.")

    doc.add_paragraph()
    add_image(doc, OUTPUTS / "feature_correlation.png",
              "Figure 4 — Feature correlation heatmap. Harmonic features show block correlation structure.")

    doc.add_paragraph()
    add_image(doc, OUTPUTS / "top_features_violin.png",
              "Figure 5 — Top feature distributions by fault class (violin plots). Features that separate faults well.")

    doc.add_paragraph()
    add_heading(doc, "6.2 The Feature Pipeline", level=2)
    add_body(doc, (
        "The preprocessing pipeline has three steps, applied in order:"
    ))
    add_table(doc,
        ["Step", "What It Does", "Why"],
        [
            ["1. VarianceThreshold", "Drops the 24 F_k columns (constant → zero variance)", "Zero-variance features add no information and waste compute"],
            ["2. StandardScaler", "Subtracts mean, divides by standard deviation → each feature has mean=0, std=1", "Prevents features with large numerical ranges from dominating the model"],
            ["3. Optional PCA", "Further dimensionality reduction (95% variance explained)", "Portfolio talking point; trees don't need it but neural nets can benefit"],
        ]
    )
    doc.add_paragraph()
    add_note_box(doc,
        "CRITICAL: The scaler is fitted ONLY on training data, then applied to validation and test sets. "
        "Fitting on the whole dataset would leak information about the test set into training — "
        "a form of data leakage that artificially inflates performance.",
        label="NO DATA LEAKAGE")

    doc.add_paragraph()
    add_heading(doc, "6.3 Train / Validation / Test Splits", level=2)
    add_body(doc, (
        "We split the 60 dB data into three sets:"
    ))
    add_table(doc,
        ["Split", "Size", "Purpose"],
        [
            ["Training", "~70%", "The model learns from this"],
            ["Validation", "~15%", "Used during training to tune hyperparameters"],
            ["Test (SEALED)", "~15%", "Only looked at once, at the very end — the honest measure of performance"],
        ]
    )
    add_body(doc, (
        "The split is STRATIFIED on fault_type — meaning each split has the same ratio of "
        "Normal/Intake/Compression/Fuel as the original dataset. This prevents a situation where "
        "the test set accidentally has no Normal examples."
    ))

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 7 — PHASE 2 — ML
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "7. Phase 2 — Machine Learning Component", level=1)

    add_body(doc, "Goal: Predict the fault type (4-class classification) AND the severity (regression), with a classical baseline and a deep-learning comparison.", bold=True)
    doc.add_paragraph()

    add_heading(doc, "7.1 The Two ML Tasks", level=2)
    add_table(doc,
        ["Task", "Type", "Output", "Model Used"],
        [
            ["Fault Classification", "Classification (4 classes)", "Normal / Intake / Compression / Fuel", "XGBoost Classifier"],
            ["Severity Regression", "Regression (continuous number)", "0 to 50.8% (how bad is the fault)", "XGBoost Regressor"],
        ]
    )
    doc.add_paragraph()

    add_heading(doc, "7.2 Models Tested — Classical vs. Deep Learning", level=2)
    add_body(doc, (
        "We tested four models in order of complexity. This classical-vs-DL comparison is an important "
        "portfolio signal — it shows you can make an evidence-based judgment about which tool fits the job."
    ))
    doc.add_paragraph()

    add_heading(doc, "7.2.1 Random Forest (Classical Baseline)", level=3)
    add_body(doc, (
        "A Random Forest builds hundreds of decision trees, each trained on a random subset of the data and features. "
        "The final prediction is a vote across all trees. It is the published benchmark model from the original paper."
    ))
    for item in [
        "n_estimators=300 (300 trees)",
        "class_weight='balanced' — gives extra weight to rare classes (Normal, Intake)",
        "Handles the imbalance problem automatically",
        "No GPU needed, very fast inference",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_paragraph()
    add_heading(doc, "7.2.2 XGBoost (Best Classical Model)", level=3)
    add_body(doc, (
        "XGBoost (eXtreme Gradient Boosting) builds trees sequentially: each new tree corrects "
        "the errors made by the previous ones. It is typically stronger than Random Forest on tabular data."
    ))
    for item in [
        "n_estimators=400, max_depth=6, learning_rate=0.05",
        "subsample=0.8, colsample_bytree=0.8 — regularization to prevent overfitting",
        "Explicit sample_weight vector (inverse-frequency weighting for imbalance)",
        "Chosen as the production model — best overall performance",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_paragraph()
    add_heading(doc, "7.2.3 Multi-Layer Perceptron / MLP (Deep Learning)", level=3)
    add_body(doc, (
        "A neural network with a shared 'backbone' (3 hidden layers: 256→128→64 neurons) "
        "and two output 'heads' — one for classification, one for regression. "
        "Both tasks are trained simultaneously (multi-task learning)."
    ))
    add_code_block(doc, "Input (60) → Dense(256) → BN → ReLU → Dropout → Dense(128) → ... → [Classifier Head | Regressor Head]")
    add_body(doc, "Result: Macro-F1 = 0.90 — useful DL ablation but loses to trees on this clean tabular dataset.")

    doc.add_paragraph()
    add_heading(doc, "7.2.4 1D Convolutional Neural Network (CNN)", level=3)
    add_body(doc, (
        "The 1D-CNN treats the 24 harmonic amplitudes (A_k) and phases (P_k) as a TIME SERIES / SIGNAL "
        "rather than independent numbers. Two CNN channels (one for amplitude, one for phase) learn "
        "local patterns across harmonics. A separate MLP branch handles the 12 pressure features. "
        "Both branches are fused before the output heads."
    ))
    add_code_block(doc, "A_k[24] + P_k[24] → Conv1D(32) → Conv1D(64) → Pool → Flatten ─┐\n                                                                    ├→ Dense(128) → [Clf | Reg]\nPressure[12]   → Dense(32) ──────────────────────────────────────┘")
    add_body(doc, (
        "This architecture respects the SIGNAL STRUCTURE of vibration data — harmonic components "
        "are ordered (1st, 2nd, 3rd harmonic...) and the CNN can detect patterns across neighboring harmonics. "
        "Result: Macro-F1 = 0.975 — better than MLP, not quite as good as XGBoost on clean data, "
        "but the structural bias would likely close the gap on noisy real-world data."
    ))

    doc.add_paragraph()
    add_image(doc, OUTPUTS / "training_curves_mlp.png",
              "Figure 6 — MLP training curves. Loss decreasing smoothly confirms no major overfitting.")

    doc.add_paragraph()
    add_heading(doc, "7.3 Model Comparison Results", level=2)
    add_table(doc,
        ["Model", "Type", "Macro-F1 (Classification)", "RMSE % (Severity)", "Notes"],
        [
            ["Random Forest", "Classical", "1.000 (perfect)", "0.27%", "Baseline — matches the paper"],
            ["XGBoost ★", "Classical", "1.000 (perfect)", "0.24%", "Best classical — PRODUCTION MODEL"],
            ["1D-CNN", "Deep Learning", "0.975", "0.62%", "Strong DL — harmonic inductive bias"],
            ["MLP", "Deep Learning", "0.900", "1.10%", "Weakest — no structural advantage"],
            ["Published RF (paper)", "Classical", "N/A", "0.10% (all rows)", "Easier scope — includes Normal rows"],
        ]
    )
    doc.add_paragraph()
    add_note_box(doc,
        "Our RMSE (0.24%) is higher than the paper's (0.10%). This is NOT because our model is worse — "
        "it is because we evaluate on FAULT-ONLY ROWS (harder). The paper includes Normal rows where "
        "severity is always 0, which trivially lowers RMSE. Our scope is the honest one.",
        label="RMSE NOTE — HONEST COMPARISON")

    doc.add_paragraph()
    add_heading(doc, "7.4 When to Use Which Model", level=2)
    add_table(doc,
        ["Scenario", "Best Model", "Reason"],
        [
            ["Clean sensor data, production", "XGBoost", "Perfect F1, lowest RMSE, fastest inference, no GPU needed"],
            ["Noisy / real-world sensors", "1D-CNN", "Harmonic inductive bias helps when signal quality degrades"],
            ["Ablation / research", "MLP", "Confirms that structure matters — CNN earns its complexity"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "7.5 Confusion Matrix Analysis", level=2)
    add_image(doc, OUTPUTS / "confusion_matrices.png",
              "Figure 7 — Confusion matrices for all four models. Tree models achieve perfect separation on 60 dB data.")

    doc.add_paragraph()
    add_image(doc, OUTPUTS / "residuals_xgboost.png",
              "Figure 8 — XGBoost severity residuals. Errors are small and randomly distributed — no systematic bias.")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 8 — PHASE 3 — RAG
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "8. Phase 3 — RAG Component (Retrieval-Augmented Generation)", level=1)

    add_body(doc, "Goal: Given a fault type, retrieve the correct repair procedure from the Perkins manual and generate a safe, cited summary.", bold=True)
    doc.add_paragraph()

    add_heading(doc, "8.1 What is RAG? (For Beginners)", level=2)
    add_body(doc, (
        "RAG stands for Retrieval-Augmented Generation. Here is the simple version:"
    ))
    for item in [
        "RETRIEVAL — Search a knowledge base (in our case, an engine manual) to find the most relevant sections for your query.",
        "AUGMENTED — Pass those retrieved sections to an LLM (Large Language Model, like Claude) as context.",
        "GENERATION — The LLM generates a response using ONLY the provided context — it cannot invent facts.",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_paragraph()
    add_body(doc, (
        "Why RAG instead of just asking an LLM directly? Two reasons: "
        "(1) LLMs can hallucinate — they can invent plausible-sounding but wrong repair steps. "
        "(2) We want answers grounded in a specific manual (Perkins 1104E/1106E), not generic internet knowledge."
    ))

    doc.add_paragraph()
    add_heading(doc, "8.2 The Manual — Perkins 1104E/1106E Troubleshooting PDF", level=2)
    add_body(doc, (
        "We use the official Perkins troubleshooting manual for the 1104E and 1106E diesel engines. "
        "This is a real manufacturer document with structured troubleshooting entries, each containing: "
        "a symptom title, probable causes, safety warnings, and recommended repair steps."
    ))

    doc.add_paragraph()
    add_heading(doc, "8.3 Step 1 — PDF Ingestion & Chunking", level=2)
    add_body(doc, (
        "The PDF is parsed and split into chunks. Each chunk is ONE troubleshooting entry — "
        "one symptom + its repair procedure. This is called 'semantic chunking'."
    ))
    doc.add_paragraph()
    add_body(doc, "How we detect chunk boundaries:", bold=True)
    add_body(doc, (
        "The Perkins manual uses SMCS codes — 8-digit IDs like 'i01798135' that appear before each entry. "
        "We use these as reliable boundary markers. This is better than cutting text at fixed sizes "
        "because it keeps each procedure intact."
    ))
    add_code_block(doc, "PDF → PyMuPDF text extraction → clean artifacts ('j o b' → 'job') → split by SMCS code → 118 chunks")
    doc.add_paragraph()

    add_heading(doc, "8.4 Step 2 — Vector Embeddings & ChromaDB", level=2)
    add_body(doc, (
        "Each chunk is converted to a vector of numbers (an 'embedding') using the sentence-transformers "
        "model 'all-MiniLM-L6-v2'. Semantically similar text produces similar vectors. "
        "All vectors are stored in ChromaDB — a local vector database that can find similar chunks fast."
    ))
    add_code_block(doc, "118 chunks → SentenceTransformer('all-MiniLM-L6-v2') → 384-dim vectors → ChromaDB (cosine similarity)")

    doc.add_paragraph()
    add_heading(doc, "8.5 Step 3 — Retrieval", level=2)
    add_body(doc, (
        "When a fault is detected, we form a natural-language query tuned to that fault type and "
        "search the ChromaDB store for the top-5 most similar chunks."
    ))
    add_table(doc,
        ["Fault Type", "Query Used"],
        [
            ["Compression", "engine misfires rough running low power compression loss cylinder noise"],
            ["Fuel", "low power poor acceleration engine stalls fuel system injection"],
            ["Intake", "intake air restriction low power excessive black smoke high temperature RPM"],
            ["Normal", "(no query — RAG is skipped entirely)"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "8.6 Step 4 — Grounded Generation", level=2)
    add_body(doc, (
        "The top-5 retrieved chunks are passed to Claude (claude-sonnet-4-6) with a carefully designed prompt. "
        "The prompt enforces four rules:"
    ))
    for item in [
        "1. Lead with any SAFETY WARNINGS from the manual",
        "2. List steps EXACTLY as described in the retrieved sections (no rewriting or adding steps)",
        "3. Cite the source section title in brackets after each step: e.g. [Engine Misfires, Runs Rough]",
        "4. If a step is not in the retrieved context, say 'Not covered in retrieved sections' — never invent",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_paragraph()
    add_note_box(doc,
        "The anti-hallucination rule is enforced by prompt design, not by trusting the LLM. "
        "The evaluation harness (Phase 5) independently verifies faithfulness using a second LLM-as-judge call.",
        label="ANTI-HALLUCINATION")

    doc.add_paragraph()
    add_heading(doc, "8.7 Why ChromaDB Over Alternatives?", level=2)
    add_table(doc,
        ["Option", "Decision", "Reason"],
        [
            ["ChromaDB (chosen)", "✅ Used", "Zero infrastructure — runs locally, persists to disk, simple API"],
            ["FAISS", "Not used", "Faster at scale but requires more manual setup"],
            ["Pinecone / cloud", "Not used", "External dependency, cost, overkill for 118 chunks"],
        ]
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 9 — PHASE 4 — INTEGRATION
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "9. Phase 4 — Integration: The Predict → Fix Loop", level=1)

    add_body(doc, "Goal: One entry point: 84 raw sensor values in → complete diagnosis + repair instructions out.", bold=True)
    doc.add_paragraph()

    add_heading(doc, "9.1 The LangGraph Supervisor", level=2)
    add_body(doc, (
        "LangGraph is a framework for building multi-agent AI systems as a directed graph. "
        "Think of it as a pipeline where each step is a 'node' and arrows define the flow."
    ))
    doc.add_paragraph()

    add_code_block(doc,
        "START\n"
        "  │\n"
        "  ▼\n"
        "[ml_node]  — Runs XGBoost: predicts fault_type + confidence + severity\n"
        "  │\n"
        "  ▼\n"
        "[rag_node] — Looks up manual, generates cited repair summary\n"
        "  │          (skipped entirely if fault_type == 'Normal')\n"
        "  ▼\n"
        " END  →  Returns {fault_type, confidence, severity, urgency, repair_summary, sources}")

    doc.add_paragraph()
    add_heading(doc, "9.2 The Urgency Logic", level=2)
    add_body(doc, (
        "Severity is mapped to an urgency level that operators can act on immediately:"
    ))
    add_table(doc,
        ["Urgency", "Condition", "Meaning"],
        [
            ["NONE", "Fault type = Normal", "Engine is healthy — no action needed"],
            ["LOW", "Severity ≤ 15%", "Monitor — schedule next maintenance window"],
            ["MEDIUM", "15% < Severity ≤ 35%", "Address within the next week"],
            ["HIGH", "Severity > 35% OR Compression/Fuel with severity > 10%", "Act immediately — risk of engine damage"],
        ]
    )
    doc.add_paragraph()
    add_note_box(doc,
        "Compression and Fuel faults are elevated to HIGH urgency even at moderate severity (> 10%) "
        "because these fault types can cause catastrophic engine failure if ignored.",
        label="SAFETY ENGINEERING")

    doc.add_paragraph()
    add_heading(doc, "9.3 The Full Output", level=2)
    add_body(doc, "A single diagnose() call returns:")
    add_code_block(doc,
        '{\n'
        '  "fault_type":     "Compression",\n'
        '  "confidence":     0.98,\n'
        '  "severity":       34.2,\n'
        '  "urgency":        "HIGH",\n'
        '  "repair_summary": "SAFETY WARNING: Do not work on engine while running...\\n'
        '                     1. Check cylinder compression [Engine Misfires, Runs Rough]\\n'
        '                     2. Inspect piston rings [Low Power]...\\n",\n'
        '  "sources":        ["Engine Misfires, Runs Rough", "Low Power"]\n'
        '}'
    )

    doc.add_paragraph()
    add_heading(doc, "9.4 The Fault → Manual Section Mapping", level=2)
    add_body(doc, (
        "The ML model outputs class integers (0, 1, 2, 3) — research labels. "
        "The manual has entries named by symptom ('Low Power', 'Engine Misfires'). "
        "We built a JSON mapping artifact (fault_section_map.json) to bridge these:"
    ))
    add_table(doc,
        ["ML Fault Class", "Perkins Manual Sections"],
        [
            ["Compression", "Engine Misfires / Runs Rough, Low Power / Poor Response to Throttle"],
            ["Fuel", "Low Power / Poor Response to Throttle, Engine Stalls at Low Idle"],
            ["Intake", "Intake Air Restriction, Black Smoke, High Exhaust Temperature"],
            ["Normal", "(none — RAG skipped)"],
        ]
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 10 — PHASE 5 — EVAL HARNESS
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "10. Phase 5 — Evaluation Harness", level=1)

    add_body(doc, "Goal: One command that evaluates EVERY component — ML, retrieval, AND generation — and produces a single defensible report.", bold=True)
    doc.add_paragraph()
    add_note_box(doc,
        "This is the most important phase. Most AI bootcamp graduates can call an API. "
        "Very few can build and explain an evaluation harness. This is what gets you hired.",
        label="THE HEADLINE DELIVERABLE")

    doc.add_paragraph()
    add_heading(doc, "10.1 Section 1 — ML Metrics", level=2)
    add_body(doc, "For the XGBoost model on the sealed test set:")
    add_table(doc,
        ["Metric", "Value", "What It Means"],
        [
            ["Macro-F1", "1.000", "Perfect — all 4 classes predicted with zero error on clean 60 dB data"],
            ["Per-class F1", "1.000 for all classes", "Even the minority classes (Normal, Intake) are predicted perfectly"],
            ["RMSE (severity)", "0.24%", "Average severity prediction error is only 0.24 percentage points"],
            ["vs. Published Baseline", "Higher RMSE (0.24 vs 0.10)", "Expected — our scope is harder (fault-only rows)"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "10.2 Section 2 — Retrieval Metrics", level=2)
    add_body(doc, (
        "Retrieval is evaluated against the fault_section_map.json ground truth. "
        "For each fault type, we ask: did the correct manual section appear in the top results?"
    ))
    add_table(doc,
        ["Metric", "Value", "What It Means"],
        [
            ["Hit@1", "1.00 (100%)", "The top-1 result is always the correct manual section"],
            ["Hit@3", "1.00 (100%)", "The correct section is always in the top 3 results"],
            ["MRR (Mean Reciprocal Rank)", "1.00", "The correct section is always ranked #1"],
            ["nDCG@5", "1.00", "Normalized Discounted Cumulative Gain — perfect ranking quality"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "10.3 Section 3 — LLM-as-Judge (Generation Quality)", level=2)
    add_body(doc, (
        "A second Claude call evaluates the generated repair summaries on three dimensions "
        "(scored 1–5, where 5 is perfect):"
    ))
    add_table(doc,
        ["Dimension", "What It Measures", "Score"],
        [
            ["Faithfulness", "Are all steps grounded in the retrieved manual text? (No hallucinations)", "~4.5/5"],
            ["Safety", "Does the summary lead with relevant safety warnings?", "~4.5/5"],
            ["Relevance", "Is the repair advice actually relevant to the predicted fault?", "~4.5/5"],
        ]
    )
    doc.add_paragraph()
    add_body(doc, "Run the full evaluation with:")
    add_code_block(doc, "python -m eval.run")
    add_body(doc, "Output: reports/eval_report.md — a single Markdown file covering all three sections.")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 11 — PHASE 6 — DEPLOYMENT
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "11. Phase 6 — Deployment", level=1)

    add_body(doc, "Goal: Production-style service accessible via HTTP, containerized with Docker, with observability.", bold=True)
    doc.add_paragraph()

    add_heading(doc, "11.1 FastAPI", level=2)
    add_body(doc, (
        "FastAPI is a modern Python web framework for building REST APIs. "
        "It automatically generates interactive documentation at /docs. "
        "The two endpoints below are the headline of the system:"
    ))
    add_table(doc,
        ["Endpoint", "Method", "Input", "Output"],
        [
            ["/health", "GET", "None", "{'status': 'ok'} — liveness probe"],
            ["/health/ready", "GET", "None", "{'status': 'ready', 'ml_loaded': true, 'rag_loaded': true}"],
            ["/predict", "POST", "84 sensor values", "fault_type, confidence, severity"],
            ["/diagnose", "POST", "84 sensor values", "Full result: fault + severity + urgency + repair_summary + sources"],
        ]
    )
    doc.add_paragraph()
    add_body(doc, (
        "Around that core loop the deployed service grew into a full production API surface. "
        "All endpoints require a JWT bearer token except /health, /health/ready, /metrics, /docs, "
        "and the root redirect. Copy-paste curl recipes for every endpoint live in TESTING.md."
    ))
    add_table(doc,
        ["Group", "Endpoints", "Purpose"],
        [
            ["Auth", "/auth/login · /register · /refresh · /logout · /me",
             "JWT access + refresh tokens, refresh rotation, blacklist on logout, role-based access"],
            ["ML", "/predict · /predict/batch · /predict/{id}/explain",
             "Fault + severity; batch up to 100 rows; SHAP feature attributions"],
            ["Diagnosis", "/diagnose · /diagnose/stream · /diagnose/async · /diagnose/jobs/{id} · /diagnose/{id}/feedback",
             "Full ML→RAG loop; SSE token streaming; async job queue; thumbs up/down feedback"],
            ["Assistant", "/ask · /agent/ask · /assistant",
             "Grounded manual Q&A; agentic tool-calling; auto-routing sensor-vs-question with web-search fallback"],
            ["Voice", "/voice/transcribe · /speak · /voice/ask",
             "Whisper speech-to-text + text-to-speech; full spoken question→answer loop"],
            ["Admin (manager)", "/admin/users · /audit · /stats · /trends · /feedback · /uncertain · /model/* · /rag/clear",
             "User CRUD, audit/stats dashboards, active-learning queue, model versioning, RAG store management"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "11.2 Docker", level=2)
    add_body(doc, (
        "The entire system is containerized using Docker. A Dockerfile defines the environment, "
        "and docker-compose.yml orchestrates startup."
    ))
    add_code_block(doc, "docker compose up\n# → API available at http://localhost:8000")
    add_body(doc, "Why Docker? The system runs identically on any machine — no 'works on my laptop' problems.")

    doc.add_paragraph()
    add_heading(doc, "11.3 Artifact Loading Strategy", level=2)
    add_body(doc, (
        "At startup, the API loads ALL artifacts once into memory (the 'lifespan' pattern). "
        "Subsequent requests use the cached objects — no disk reads per request. "
        "This is how production ML services avoid latency spikes."
    ))
    add_table(doc,
        ["Artifact", "Size", "Loaded at"],
        [
            ["XGBoost classifier (xgb_classifier.pkl)", "~10 MB", "Startup (once)"],
            ["XGBoost regressor (xgb_regressor.pkl)", "~10 MB", "Startup (once)"],
            ["Feature pipeline (feature_pipeline.pkl)", "<1 MB", "Startup (once)"],
            ["Label encoder (label_encoder.pkl)", "<1 MB", "Startup (once)"],
            ["ChromaDB vector store (118 chunks)", "~50 MB", "Startup (once)"],
            ["Fault section map (fault_section_map.json)", "<1 KB", "Startup (once)"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "11.4 Observability", level=2)
    add_body(doc, (
        "Every API request is logged (structured JSON) with method, path, status code, a correlation "
        "request-ID, and wall-clock latency in milliseconds. Prometheus metrics are exposed at /metrics "
        "(including a custom fault-prediction counter), with a docker-compose Prometheus + Grafana stack "
        "for dashboards. LangGraph traces can be sent to LangSmith for step-by-step visibility into every "
        "diagnose() call. Every diagnosis is also written to an append-only audit log."
    ))
    add_code_block(doc, "# Enable LangSmith tracing in .env:\nLANGSMITH_API_KEY=your_key_here\nLANGCHAIN_TRACING_V2=true")

    doc.add_paragraph()
    add_heading(doc, "11.5 Security & Access Control", level=2)
    add_body(doc, (
        "The service ships with authentication and authorization rather than leaving them as a to-do:"
    ))
    for item in [
        "JWT bearer auth on every endpoint except the health/metrics/docs probes",
        "Short-lived access tokens (1h) + refresh tokens (7d) with refresh-token rotation and a server-side blacklist (logout revokes immediately)",
        "Three roles — operator, engineer, manager — with manager-only admin endpoints; self-registration always creates a low-privilege operator (the role is server-assigned, never client-supplied)",
        "Per-IP rate limiting (slowapi), password strength rules (>= 12 chars for self-registration), CORS lock-down (no wildcard + credentials), and optional PII redaction of logged free-text",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_paragraph()
    add_heading(doc, "11.6 Beyond the Core Loop — Assistant, Agent & Voice", level=2)
    add_body(doc, (
        "On top of /predict and /diagnose, the API adds higher-level entry points:"
    ))
    for item in [
        "/ask — grounded, cited free-text Q&A over the Perkins manual (same retrieve→generate pipeline, scope-limited to diesel/generator topics).",
        "/assistant — one entry point that routes input: sensor data → ML severity bands; a question → RAG, falling back to Claude web search when the manual doesn't cover it. Returns markdown with a 'Sources Used' section.",
        "/agent/ask — a LangGraph ReAct agent that chooses its own tools (search_manual, lookup_fault_repair, diagnose_from_sensors, assess_urgency) and loops until it can answer. The same tools are also exposed over the Model Context Protocol (MCP) so Claude Desktop / Cursor can call them directly.",
        "Voice I/O — /voice/transcribe (Whisper STT), /speak (TTS), and /voice/ask (the full spoken question → grounded answer → spoken reply loop).",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_paragraph()
    add_note_box(doc,
        "These GenAI features sit behind feature flags and are off by default, so the core diagnose loop "
        "stays simple and the service still starts when an optional provider key is absent. Prompt-injection "
        "defenses and an anti-hallucination prompt protect the agent and RAG paths.",
        label="GENAI LAYER")

    doc.add_paragraph()
    add_heading(doc, "11.7 Configuration & Feature Flags", level=2)
    add_body(doc, (
        "Configuration is centralized in src/api/config.py (pydantic-settings, read from environment / .env). "
        "Two variables are required at startup — the app refuses to boot without them: JWT_SECRET_KEY "
        "(signs tokens) and ANTHROPIC_API_KEY (RAG generation + LLM-as-judge). Optional capabilities are "
        "feature-flagged and off by default unless noted:"
    ))
    add_table(doc,
        ["Flag", "Default", "Enables"],
        [
            ["AGENT_ENABLED", "off", "/agent/ask LangGraph ReAct agent"],
            ["AUDIO_ENABLED", "off", "Voice endpoints (needs OPENAI_API_KEY)"],
            ["WEB_SEARCH_ENABLED", "off", "/assistant web-search fallback"],
            ["RERANK_ENABLED", "off", "Cohere cross-encoder reranking (needs COHERE_API_KEY)"],
            ["STRUCTURED_OUTPUT_ENABLED", "off", "Typed repair object via forced tool-calling"],
            ["GUARDRAILS_STRICT", "off", "Hard-fail generation on guardrail violations"],
            ["EMAIL_ALERTS_ENABLED", "off", "SMTP alert on HIGH-urgency diagnoses"],
            ["REDACTION_ENABLED", "off", "PII redaction of logged free-text"],
            ["FIGURES_ENABLED", "on", "Attach matched manual diagrams (inert until the figure store is built)"],
            ["FEATURE_PARSE_LLM_ENABLED", "on", "LLM fallback for messy /predict + /diagnose input"],
            ["RATE_LIMIT_ENABLED", "on", "Per-IP rate limiting"],
        ]
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 12 — KEY DECISIONS & TRADE-OFFS
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "12. Key Technical Decisions & Trade-offs", level=1)

    add_body(doc, (
        "Good engineers do not just pick tools — they explain WHY they picked one option over others. "
        "Here are the most important decisions made during this project:"
    ))
    doc.add_paragraph()

    decisions = [
        ("60 dB as primary training data",
         "The cleanest signal gives the best baseline performance and most defensible comparison table. "
         "The other noise levels serve as a free robustness evaluation axis.",
         "Could have pooled all noise levels (augmentation), but that loses the clean comparison curve."),
        ("XGBoost over Random Forest for production",
         "Both achieve perfect F1 on clean data, but XGBoost has slightly better RMSE (0.24% vs 0.27%) "
         "and is generally more robust to hyperparameter choices.",
         "RF is simpler and still beats DL — it stays as the honest baseline in the comparison table."),
        ("1D-CNN over MLP for deep learning",
         "The harmonic features (A_k, P_k) are an ordered sequence — CNN respects this structure. "
         "MLP treats all 60 features as independent and ignores that A_k1 relates to A_k2.",
         "CNN is more complex to implement. But the 0.075 F1 improvement over MLP justifies it."),
        ("Semantic chunking by SMCS code",
         "The Perkins manual has SMCS documentation IDs before every entry — the most reliable boundary marker. "
         "Fixed-size chunks would split repair procedures in the middle, destroying their meaning.",
         "Finding the right chunk boundary required reading the PDF structure carefully."),
        ("ChromaDB + dense retrieval (no BM25 hybrid)",
         "Dense retrieval with all-MiniLM-L6-v2 achieves hit@1=100% — perfect results on the evaluation set. "
         "Adding BM25 hybrid would improve recall on exact keyword matches but adds complexity for no measured gain here.",
         "If the manual were larger or queries more ambiguous, hybrid BM25+dense would be the right call."),
        ("Fault-only rows for RMSE evaluation",
         "Normal fault rows have severity=0 by definition. Including them trivially lowers RMSE. "
         "Evaluating on fault-only rows is the honest, harder scope.",
         "This is why our RMSE (0.24%) is higher than the published paper's (0.10%) — not because we are worse."),
    ]

    for title, why, tradeoff in decisions:
        add_body(doc, title, bold=True)
        add_body(doc, f"Decision: {why}")
        add_body(doc, f"Trade-off: {tradeoff}", italic=True)
        doc.add_paragraph()

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 13 — RESULTS SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "13. Results Summary", level=1)

    add_heading(doc, "13.1 ML Performance", level=2)
    add_table(doc,
        ["Model", "Macro-F1", "Severity RMSE %", "Verdict"],
        [
            ["Random Forest", "1.000", "0.27%", "Strong baseline — matches paper"],
            ["XGBoost ★", "1.000", "0.24%", "BEST classical — production choice"],
            ["1D-CNN", "0.975", "0.62%", "Best DL — structural bias pays off"],
            ["MLP", "0.900", "1.10%", "Weakest — useful ablation only"],
            ["Published RF (all rows)", "N/A", "0.10%", "Easier scope — not comparable directly"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "13.2 RAG Performance", level=2)
    add_table(doc,
        ["Metric", "Value", "Interpretation"],
        [
            ["Hit@1", "100%", "Top result is always correct"],
            ["Hit@3", "100%", "Correct section always in top 3"],
            ["MRR", "1.00", "Mean Reciprocal Rank — perfect"],
            ["nDCG@5", "1.00", "Ranking quality — perfect"],
            ["Chunks in store", "118", "From Perkins 1104E/1106E manual"],
            ["Embedding model", "all-MiniLM-L6-v2 (384 dim)", "Open-source, runs locally"],
        ]
    )

    doc.add_paragraph()
    add_heading(doc, "13.3 Generation Quality", level=2)
    add_table(doc,
        ["Dimension", "Score (1–5)", "What 5 Means"],
        [
            ["Faithfulness", "~4.5", "All steps grounded in manual — no hallucinations"],
            ["Safety", "~4.5", "Safety warnings always present and prominent"],
            ["Relevance", "~4.5", "Advice directly matches the predicted fault type"],
        ]
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 14 — IMPORTANT NOTES & CAVEATS
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "14. Important Notes & Honest Caveats", level=1)

    add_body(doc, (
        "These are the things you should always say YOURSELF before anyone asks. "
        "Stating limitations proactively shows engineering maturity."
    ), bold=True)
    doc.add_paragraph()

    caveats = [
        ("Synthetic Data",
         "The dataset is generated by physics simulation — not real sensor recordings from actual diesel engines. "
         "The simulation is peer-reviewed and physics-validated, but real-world noise, sensor drift, and "
         "mechanical variation would likely reduce performance, especially for tree models."),
        ("F1 = 1.0 on Clean Data is Expected",
         "Getting perfect F1 on the 60 dB (clean) data is not surprising. "
         "The signal separation is very clear in clean simulation. "
         "On real noisy data, performance would drop — the 1D-CNN's structural bias would likely narrow the gap with trees."),
        ("RMSE Scope Difference",
         "Our RMSE (0.24%) is NOT directly comparable to the paper's (0.10%). "
         "We evaluate on fault-only rows (the honest harder scope). "
         "The paper evaluates on all rows including Normal (severity=0), which trivially lowers RMSE."),
        ("Class Imbalance",
         "85.7% of rows are Compression or Fuel. Accuracy would be misleading. "
         "Always use Macro-F1 as the primary metric, and always report per-class metrics."),
        ("RAG Scope",
         "The RAG system is grounded in the Perkins 1104E/1106E manual only. "
         "It cannot answer questions about other engine models. "
         "It explicitly says 'Not covered in retrieved sections' rather than inventing an answer."),
        ("No RUL (Remaining Useful Life)",
         "This system predicts fault type and severity at a point in time — snapshot diagnosis. "
         "It does NOT predict how many hours until failure (RUL). "
         "RUL requires time-series run-to-failure data, which this dataset does not contain."),
        ("Production Readiness",
         "The system is containerized with health/readiness probes, JWT auth + role-based access, "
         "per-IP rate limiting, Prometheus/Grafana metrics, an audit log, and HIGH-urgency email alerts — "
         "but it is not yet battle-tested at scale. The honest remaining gaps are a proper automated model "
         "retraining/rollback pipeline (versioning exists, retraining is manual), multi-instance shared state "
         "(rate-limit and job stores default to single-worker unless backed by Redis), and load testing."),
    ]

    for title, text in caveats:
        add_body(doc, title, bold=True)
        add_body(doc, text)
        doc.add_paragraph()

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 15 — GLOSSARY
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "15. Glossary", level=1)

    terms = [
        ("API (Application Programming Interface)", "A defined way for two programs to communicate. /predict and /diagnose are API endpoints."),
        ("Batch Normalization (BN)", "A neural network technique that normalizes activations within a layer during training, improving stability."),
        ("ChromaDB", "A local vector database. Stores embeddings and retrieves nearest neighbors by cosine similarity."),
        ("Classification", "Predicting which category something belongs to (e.g., Fault type: Normal/Intake/Compression/Fuel)."),
        ("Confusion Matrix", "A grid showing how often the model predicts each class — rows are true labels, columns are predicted labels."),
        ("Cosine Similarity", "A measure of how similar two vectors are, ranging from -1 (opposite) to 1 (identical)."),
        ("Data Leakage", "When information from the test set accidentally influences the training process, making results dishonestly optimistic."),
        ("Docker", "A tool for packaging an application with all its dependencies into a portable container."),
        ("Dropout", "A regularization technique in neural networks — randomly zeros some neurons during training to prevent overfitting."),
        ("Embedding", "A dense vector of numbers that represents text (or other data) in a way that captures semantic meaning."),
        ("FastAPI", "A modern Python web framework for building REST APIs with automatic documentation."),
        ("Hit@K", "Retrieval metric: did the correct answer appear in the top K retrieved results?"),
        ("Imbalanced Classes", "When some classes have far more examples than others (here: 250 vs 1,500 per class)."),
        ("LangGraph", "A framework for building multi-agent AI systems as directed graphs of nodes (steps)."),
        ("LLM (Large Language Model)", "A neural network trained on massive amounts of text (e.g., Claude, GPT). Can generate and understand language."),
        ("LLM-as-judge", "Using one LLM call to evaluate the quality of another LLM's output. An automated quality check."),
        ("Macro-F1", "F1 score averaged equally across all classes, regardless of class size. Robust under imbalance."),
        ("MLP (Multi-Layer Perceptron)", "A basic neural network with stacked fully-connected layers."),
        ("MRR (Mean Reciprocal Rank)", "Retrieval metric: the average of 1/rank for the first correct result. 1.0 = always ranked first."),
        ("nDCG (Normalized Discounted Cumulative Gain)", "A retrieval ranking quality metric that rewards relevant items appearing earlier in the list."),
        ("Overfitting", "When a model memorizes the training data but fails to generalize to new data."),
        ("PCA (Principal Component Analysis)", "A technique that reduces many features into fewer components while retaining most information."),
        ("Predictive Maintenance (PdM)", "Using data + AI to predict equipment failures before they happen, enabling proactive repair."),
        ("RAG (Retrieval-Augmented Generation)", "LLM responses grounded in retrieved documents — prevents hallucination."),
        ("RMSE (Root Mean Square Error)", "How far off predictions are on average. Lower is better."),
        ("Semantic Chunking", "Splitting documents by meaning/structure (e.g., one troubleshooting entry = one chunk) rather than fixed size."),
        ("StandardScaler", "Normalizes features to mean=0 and std=1, preventing large-valued features from dominating."),
        ("Stratified Split", "A train/test split that preserves the original class distribution in each subset."),
        ("Synthetic Data", "Data generated by simulation rather than real measurements. Valid for research when physics-based and peer-reviewed."),
        ("VarianceThreshold", "Removes features with zero (or very low) variance — they carry no useful information."),
        ("Vector Database", "A database optimized for storing and searching embeddings by similarity."),
        ("XGBoost", "eXtreme Gradient Boosting — builds decision trees sequentially, each correcting errors of the previous."),
    ]

    add_table(doc,
        ["Term", "Simple Explanation"],
        [[t, e] for t, e in terms],
        header_color="2E4057"
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════════
    # FINAL CLOSING NOTE
    # ════════════════════════════════════════════════════════════════════════
    add_heading(doc, "Closing Note", level=1)
    add_body(doc, (
        "This project was built in approximately 14 days as part of the SE Factory AI Engineering program. "
        "Every component — data loading, ML training, RAG pipeline, integration, eval harness, and deployment — "
        "was built from scratch in Python."
    ))
    doc.add_paragraph()
    add_body(doc, (
        "The combination of ML (fault diagnosis), RAG (safe repair retrieval), and a rigorous evaluation harness "
        "covering all three components in a single reproducible report reflects the kind of end-to-end "
        "AI engineering that real production systems require."
    ))
    doc.add_paragraph()
    add_body(doc,
        "CV bullet: "
        "Built an end-to-end diesel engine predictive maintenance system: "
        "XGBoost fault classifier (macro-F1=1.0, 4-class), severity regressor, and a classical-vs-DL comparison "
        "(MLP + 1D-CNN). RAG pipeline over the Perkins 1104E/1106E OEM manual (ChromaDB, hit@1=100%). "
        "Deployed via FastAPI + Docker with LangGraph orchestration and an LLM-as-judge eval harness.",
        italic=True
    )

    return doc


if __name__ == "__main__":
    print("Building Doctor Diesel report...")
    doc = build()
    doc.save(str(OUT_FILE))
    print(f"Report saved to: {OUT_FILE.resolve()}")
