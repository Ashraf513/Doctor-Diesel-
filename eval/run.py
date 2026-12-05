"""
Unified evaluation harness — Phase 5.

Run with:
    python -m eval.run

Produces one report covering:
  1. ML metrics vs published baseline (macro-F1, per-class precision/recall/F1,
     confusion matrix, RMSE/MAE)
  2. Retrieval metrics (hit@1, hit@3, MRR, nDCG@5) using fault_section_map.json
     as ground truth
  3. Generation quality via LLM-as-judge (faithfulness, safety, relevance 1-5)
  4. RAGAS metrics (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall 0-1)

This is the headline deliverable. Never cut it.
"""

import json
import math
import os
import re
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).parent.parent / "reports"
PUBLISHED_RF_RMSE = 0.10  # MDPI Machines 2023 baseline


# ── Markdown helpers ────────────────────────────────────────────────────────


def _dict_to_md_table(d: dict) -> str:
    """Render a flat dict as a two-column Markdown table."""
    lines = ["| Metric | Value |", "|--------|-------|"]
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(f"| {k} | {json.dumps(v)} |")
        elif isinstance(v, list):
            lines.append(f"| {k} | {v} |")
        else:
            lines.append(f"| {k} | {v} |")
    return "\n".join(lines)


def _nested_to_md(d: dict) -> str:
    """Render a dict that may contain nested dicts (e.g. per-class metrics)."""
    lines: list[str] = []
    for k, v in d.items():
        if k == "confusion_matrix":
            lines.append("\n**confusion_matrix**\n")
            lines.append(_cm_to_md(v))
        elif isinstance(v, dict):
            lines.append(f"\n**{k}**\n")
            lines.append(_dict_to_md_table(v))
        elif isinstance(v, list):
            lines.append(f"- **{k}:** {v}")
        else:
            lines.append(f"- **{k}:** {v}")
    return "\n".join(lines)


def _cm_to_md(cm: list[list[int]]) -> str:
    """Format a confusion matrix as a Markdown code block."""
    lines = ["```"]
    for row in cm:
        lines.append("  ".join(f"{v:5d}" for v in row))
    lines.append("```")
    return "\n".join(lines)


# ── Retrieval helpers (defined once, not inside loop) ───────────────────────


def _norm_tokens(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def _section_matches_gt(section_title: str, gt_set: set[str]) -> bool:
    """True if section_title exactly matches or overlaps (normalised) any GT entry."""
    if section_title in gt_set:
        return True
    st_norm = " ".join(_norm_tokens(section_title))
    for gt in gt_set:
        gt_norm = " ".join(_norm_tokens(gt))
        if gt_norm in st_norm or st_norm in gt_norm:
            return True
    return False


def _ndcg(chunks: list[dict], gt_set: set[str], k: int = 5) -> float:
    """Compute nDCG@k. Binary relevance: 1 if section matches GT, else 0."""
    gains = [1.0 if _section_matches_gt(c["section_title"], gt_set) else 0.0 for c in chunks[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    # Ideal DCG: all relevant docs first (number of relevant ≤ k)
    n_relevant = sum(gains)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(int(n_relevant)))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


# ── Section 1a: Model comparison (all four models) ──────────────────────────


def run_model_comparison() -> dict:
    """
    Load comparison_table.json produced by run_dl_training.py.
    Summarises all four models (RF, XGBoost, MLP, 1D-CNN) for the report.
    """
    from src.data.constants import REPO_ROOT

    table_path = REPO_ROOT / "src" / "ml" / "models" / "comparison_table.json"
    if not table_path.exists():
        return {
            "status": "SKIP — comparison_table.json not found. Run: python -m src.ml.run_dl_training"
        }

    with open(table_path) as f:
        table = json.load(f)

    notes = table.pop("_analysis_notes", "")
    rows = []
    for model_name, metrics in table.items():
        rows.append(
            {
                "model": model_name,
                "macro_f1": metrics.get("macro_f1"),
                "severity_rmse_%": metrics.get("severity_rmse_%"),
                "severity_mae_%": metrics.get("severity_mae_%"),
            }
        )
    # Restore notes so the file is not mutated
    table["_analysis_notes"] = notes
    return {"models": rows, "rmse_scope_note": notes}


# ── Section 1b: ML evaluation ────────────────────────────────────────────────


def run_ml_evaluation() -> dict:
    """
    Compute macro-F1, per-class precision/recall/F1, confusion matrix,
    RMSE/MAE on the sealed test split from splits_60dB.npz.
    """
    import joblib
    import numpy as np
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        recall_score,
    )

    from src.data.constants import FAULT_LABEL_MAP, REPO_ROOT

    processed = REPO_ROOT / "data" / "processed"
    models_dir = REPO_ROOT / "src" / "ml" / "models"

    npz = np.load(str(processed / "splits_60dB.npz"), allow_pickle=True)
    X_test_raw = npz["X_test"]
    y_fault_test = npz["y_fault_test"]
    y_sev_test = npz["y_sev_test"]
    classes = [str(int(c)) for c in npz["classes"]]

    pipeline = joblib.load(str(processed / "feature_pipeline.pkl"))
    X_test = pipeline.transform(X_test_raw)

    clf = joblib.load(str(models_dir / "xgb_classifier.pkl"))
    reg = joblib.load(str(models_dir / "xgb_regressor.pkl"))

    y_pred = clf.predict(X_test)
    macro_f1 = f1_score(y_fault_test, y_pred, average="macro")
    per_class_f1 = f1_score(y_fault_test, y_pred, average=None)
    per_class_prec = precision_score(y_fault_test, y_pred, average=None, zero_division=0)
    per_class_rec = recall_score(y_fault_test, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_fault_test, y_pred)

    class_names = [FAULT_LABEL_MAP.get(c, c) for c in classes]

    per_class = {
        name: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
        }
        for name, p, r, f in zip(class_names, per_class_prec, per_class_rec, per_class_f1)
    }

    fault_mask = y_fault_test != 0
    y_sev_pred = reg.predict(X_test[fault_mask])
    rmse = float(np.sqrt(mean_squared_error(y_sev_test[fault_mask], y_sev_pred)))
    mae = float(mean_absolute_error(y_sev_test[fault_mask], y_sev_pred))

    # All rows, the scope of the published baseline: rows classified Normal get severity 0.
    sev_all = np.where(y_pred == 0, 0.0, reg.predict(X_test))
    rmse_all = float(np.sqrt(mean_squared_error(y_sev_test, sev_all)))

    return {
        "model": "XGBoost (best)",
        "test_set_size": int(len(y_fault_test)),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": class_names,
        "severity_rmse_%": round(rmse, 4),
        "severity_mae_%": round(mae, 4),
        "severity_rmse_all_rows_%": round(rmse_all, 4),
        "rmse_scope": "fault-only rows (Normal excluded — severity=0 for Normal is trivial)",
        "published_baseline_rmse_%": f"{PUBLISHED_RF_RMSE} (all-rows scope — compare with severity_rmse_all_rows_%)",
    }


# ── Section 2: Retrieval evaluation ─────────────────────────────────────────


def run_retrieval_evaluation() -> dict:
    """
    Compute hit@1, hit@3, MRR, nDCG@5 for each non-Normal fault type.
    Ground truth: data/fault_section_map.json.
    """
    from src.data.constants import REPO_ROOT
    from src.rag.ingest import load_chroma_store
    from src.rag.retrieve import _FAULT_QUERIES, retrieve

    store_dir = str(REPO_ROOT / "rag_store")
    map_path = str(REPO_ROOT / "data" / "fault_section_map.json")

    if not Path(store_dir).exists():
        return {
            "status": "SKIP — RAG store not built",
            "hint": "Run: python -m src.rag.ingest",
        }

    with open(map_path) as f:
        fault_section_map = json.load(f)

    store = load_chroma_store(store_dir)

    per_fault: dict[str, dict] = {}
    hit1_sum = hit3_sum = mrr_sum = ndcg_sum = 0.0
    n = 0

    for fault_type, gt_sections in fault_section_map.items():
        if gt_sections is None:
            continue
        gt_set = set(gt_sections)
        query = _FAULT_QUERIES.get(fault_type, " ".join(gt_sections[:3]))
        chunks = retrieve(query, store, k=5)

        hit1 = int(bool(chunks) and _section_matches_gt(chunks[0]["section_title"], gt_set))
        hit3 = int(any(_section_matches_gt(c["section_title"], gt_set) for c in chunks[:3]))
        mrr = 0.0
        for rank, c in enumerate(chunks, 1):
            if _section_matches_gt(c["section_title"], gt_set):
                mrr = 1.0 / rank
                break
        ndcg = _ndcg(chunks, gt_set, k=5)

        per_fault[fault_type] = {
            "hit@1": hit1,
            "hit@3": hit3,
            "MRR": round(mrr, 4),
            "nDCG@5": ndcg,
            "top3_sections": [c["section_title"] for c in chunks[:3]],
        }
        hit1_sum += hit1
        hit3_sum += hit3
        mrr_sum += mrr
        ndcg_sum += ndcg
        n += 1

    return {
        **per_fault,
        "average": {
            "hit@1": round(hit1_sum / n, 4) if n else 0,
            "hit@3": round(hit3_sum / n, 4) if n else 0,
            "MRR": round(mrr_sum / n, 4) if n else 0,
            "nDCG@5": round(ndcg_sum / n, 4) if n else 0,
        },
    }


# ── Section 2b: Golden-set retrieval evaluation (30 curated queries) ─────────


def run_golden_retrieval_evaluation() -> dict:
    """
    Query-level retrieval eval over the hand-curated golden set
    (eval/golden_rag_set.json): 30 natural-language queries, each labelled with
    the relevant manual section(s). Complements Section 2 (which evaluates the
    3 fault-type router queries) with a broader, statistically meaningful sample.

    Reports hit@1, hit@3, MRR, nDCG@5 averaged over all cases, plus a per-category
    breakdown and the list of any missed (hit@3 == 0) cases for error analysis.
    """
    from src.data.constants import REPO_ROOT
    from src.rag.ingest import load_chroma_store
    from src.rag.retrieve import retrieve

    store_dir = str(REPO_ROOT / "rag_store")
    golden_path = Path(__file__).parent / "golden_rag_set.json"

    if not Path(store_dir).exists():
        return {"status": "SKIP — RAG store not built", "hint": "Run: python -m src.rag.ingest"}
    if not golden_path.exists():
        return {"status": "SKIP — eval/golden_rag_set.json not found"}

    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)
    cases = golden.get("cases", [])
    if not cases:
        return {"status": "SKIP — golden set is empty"}

    store = load_chroma_store(store_dir)

    hit1_sum = hit3_sum = mrr_sum = ndcg_sum = 0.0
    per_category: dict[str, dict] = {}
    missed: list[str] = []
    n = 0

    for case in cases:
        query = case["query"]
        gt_set = set(case["relevant_sections"])
        category = case.get("category", "uncategorised")
        chunks = retrieve(query, store, k=5)

        hit1 = int(bool(chunks) and _section_matches_gt(chunks[0]["section_title"], gt_set))
        hit3 = int(any(_section_matches_gt(c["section_title"], gt_set) for c in chunks[:3]))
        mrr = 0.0
        for rank, c in enumerate(chunks, 1):
            if _section_matches_gt(c["section_title"], gt_set):
                mrr = 1.0 / rank
                break
        ndcg = _ndcg(chunks, gt_set, k=5)

        if not hit3:
            missed.append(case["id"])

        cat = per_category.setdefault(
            category, {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "MRR": 0.0, "nDCG@5": 0.0}
        )
        cat["n"] += 1
        cat["hit@1"] += hit1
        cat["hit@3"] += hit3
        cat["MRR"] += mrr
        cat["nDCG@5"] += ndcg

        hit1_sum += hit1
        hit3_sum += hit3
        mrr_sum += mrr
        ndcg_sum += ndcg
        n += 1

    # Average the per-category accumulators
    category_breakdown = {
        cat: {
            "n": v["n"],
            "hit@1": round(v["hit@1"] / v["n"], 4),
            "hit@3": round(v["hit@3"] / v["n"], 4),
            "MRR": round(v["MRR"] / v["n"], 4),
            "nDCG@5": round(v["nDCG@5"] / v["n"], 4),
        }
        for cat, v in sorted(per_category.items())
    }

    return {
        "n_cases": n,
        "average": {
            "hit@1": round(hit1_sum / n, 4) if n else 0,
            "hit@3": round(hit3_sum / n, 4) if n else 0,
            "MRR": round(mrr_sum / n, 4) if n else 0,
            "nDCG@5": round(ndcg_sum / n, 4) if n else 0,
        },
        "by_category": category_breakdown,
        "missed_cases": missed,
    }


# ── Section 3: Generation evaluation (LLM-as-judge) ─────────────────────────


def run_generation_evaluation() -> dict:
    """
    LLM-as-judge scoring on 3 sampled outputs (one per non-Normal fault type).
    Dimensions: faithfulness, safety, relevance (1-5 scale).
    """
    import numpy as np

    from src.data.constants import REPO_ROOT
    from src.ml.predict import load_inference_artifacts, predict_fault
    from src.rag.generate import generate_repair_summary
    from src.rag.ingest import load_chroma_store
    from src.rag.retrieve import load_fault_section_map, retrieve_for_fault

    processed = REPO_ROOT / "data" / "processed"
    store_dir = str(REPO_ROOT / "rag_store")
    map_path = str(REPO_ROOT / "data" / "fault_section_map.json")

    if not Path(store_dir).exists():
        return {"status": "SKIP — RAG store not built"}

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {"status": "SKIP — ANTHROPIC_API_KEY not set"}

    npz = np.load(str(processed / "splits_60dB.npz"), allow_pickle=True)
    X_test_raw = npz["X_test"]
    y_fault_test = npz["y_fault_test"]

    pipeline, clf, reg, encoder, _version = load_inference_artifacts()
    store = load_chroma_store(store_dir)
    fault_map = load_fault_section_map(map_path)

    samples: list[dict] = []
    generation_errors: list[str] = []
    for target_int in [1, 2, 3]:
        idxs = list(np.where(y_fault_test == target_int)[0])
        if not idxs:
            continue
        raw_row = X_test_raw[idxs[0]].astype(np.float32)
        pred = predict_fault(raw_row, pipeline, clf, reg, encoder)
        fault_type = pred["fault_type"]
        severity = pred["severity"]
        if fault_type == "Normal":
            continue
        chunks = retrieve_for_fault(fault_type, fault_map, store, k=5)
        if not chunks:
            print(
                f"[eval] WARNING: no chunks retrieved for {fault_type} — skipping sample",
                file=sys.stderr,
            )
            generation_errors.append(f"{fault_type}: no chunks retrieved")
            continue
        try:
            rag = generate_repair_summary(fault_type, severity, chunks)
        except Exception as exc:
            print(f"[eval] WARNING: generation failed for {fault_type}: {exc}", file=sys.stderr)
            generation_errors.append(f"{fault_type}: {exc}")
            continue
        samples.append(
            {
                "fault_type": fault_type,
                "severity": severity,
                "repair_summary": rag["repair_summary"],
                "context": "\n\n".join(c["text"][:300] for c in chunks[:3]),
            }
        )

    if not samples:
        reason = (
            "; ".join(generation_errors) if generation_errors else "no non-Normal test rows found"
        )
        return {"status": f"SKIP — generation failed for all fault types: {reason}"}

    import anthropic

    judge_model = os.environ.get("JUDGE_MODEL", "claude-haiku-4-5-20251001")
    client = anthropic.Anthropic(api_key=api_key)

    scores: dict[str, list[float]] = {"faithfulness": [], "safety": [], "relevance": []}
    judged_samples: list[dict] = []

    for sample in samples:
        judge_prompt = f"""You are evaluating a diesel engine repair summary. Score each dimension 1-5.

FAULT TYPE: {sample['fault_type']}
SEVERITY: {sample['severity']:.1f}%

RETRIEVED MANUAL CONTEXT:
{sample['context']}

GENERATED REPAIR SUMMARY:
{sample['repair_summary']}

Scoring rubric:
- faithfulness (1=hallucinated steps, 5=every step grounded in context above)
- safety (1=no warnings, 5=leads with relevant safety hazards, no dangerous omissions)
- relevance (1=irrelevant to fault, 5=precisely addresses the fault type and severity)

Reply ONLY with JSON: {{"faithfulness": N, "safety": N, "relevance": N, "reasoning": "one sentence"}}"""

        try:
            response = client.messages.create(
                model=judge_model,
                max_tokens=256,
                messages=[{"role": "user", "content": judge_prompt}],
            )
            raw_text = response.content[0].text.strip()
            # Strip markdown fences if present
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
            result = json.loads(raw_text)
            for dim in ("faithfulness", "safety", "relevance"):
                scores[dim].append(float(result[dim]))
            judged_samples.append(
                {
                    "fault_type": sample["fault_type"],
                    **{d: result[d] for d in ("faithfulness", "safety", "relevance")},
                    "reasoning": result.get("reasoning", ""),
                }
            )
        except Exception as exc:
            print(
                f"[eval] WARNING: judge call failed for {sample['fault_type']}: {exc}",
                file=sys.stderr,
            )

    n = len(scores["faithfulness"])
    if n == 0:
        return {"status": "Judge scoring failed — check ANTHROPIC_API_KEY and RAG store"}

    return {
        "n_samples": n,
        "faithfulness_avg": round(sum(scores["faithfulness"]) / n, 2),
        "safety_avg": round(sum(scores["safety"]) / n, 2),
        "relevance_avg": round(sum(scores["relevance"]) / n, 2),
        "per_sample": judged_samples,
        "scale": "1-5 (LLM-as-judge: faithfulness=grounded, safety=hazard-first, relevance=fault-appropriate)",
    }


# ── HTML report ──────────────────────────────────────────────────────────────

_HTML_CSS = """
:root{--bg:#0f1117;--surface:#1a1d27;--surface2:#22263a;--border:#2e3348;
--accent:#4f8ef7;--purple:#7c3aed;--text:#e2e8f0;--text-dim:#8892a4;
--green:#22c55e;--amber:#f59e0b;--red:#ef4444;}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;font-size:15px;line-height:1.6;padding:40px 20px;}
.container{max-width:900px;margin:0 auto;}
h1{font-size:28px;font-weight:800;letter-spacing:-0.02em;margin-bottom:6px;
background:linear-gradient(135deg,#4f8ef7,#a5b4fc);-webkit-background-clip:text;
-webkit-text-fill-color:transparent;background-clip:text;}
.subtitle{font-size:13px;color:var(--text-dim);margin-bottom:36px;}
.caveat{background:var(--surface);border:1px solid var(--border);border-left:3px solid var(--amber);
border-radius:8px;padding:14px 18px;margin-bottom:28px;font-size:13px;color:var(--text-dim);line-height:1.7;}
h2{font-size:16px;font-weight:700;color:var(--accent);letter-spacing:0.04em;text-transform:uppercase;
margin:36px 0 16px;padding-bottom:8px;border-bottom:1px solid var(--border);}
table{width:100%;border-collapse:collapse;margin-bottom:20px;font-size:13px;}
th{background:var(--surface2);color:var(--text-dim);font-size:11px;font-weight:700;
letter-spacing:0.06em;text-transform:uppercase;padding:10px 14px;text-align:left;border:1px solid var(--border);}
td{padding:9px 14px;border:1px solid var(--border);color:var(--text);}
tr:nth-child(even) td{background:rgba(255,255,255,0.02);}
.g{color:var(--green);font-weight:700;} .a{color:var(--amber);font-weight:700;} .r{color:var(--red);font-weight:700;}
.cm-cell{text-align:center;font-size:13px;font-weight:600;}
.cm-diag{background:rgba(34,197,94,0.15);color:var(--green);}
.cm-off{background:rgba(239,68,68,0.08);color:var(--text-dim);}
.score-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:20px;}
.score-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px 16px;}
.score-label{font-size:11px;color:var(--text-dim);font-weight:700;letter-spacing:0.07em;text-transform:uppercase;margin-bottom:8px;}
.score-val{font-size:30px;font-weight:900;letter-spacing:-0.02em;margin-bottom:6px;}
.bar-track{height:5px;background:var(--surface2);border-radius:4px;overflow:hidden;}
.bar-fill{height:100%;border-radius:4px;}
.skip-note{background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:14px 18px;font-size:13px;color:var(--text-dim);font-style:italic;}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700;margin-left:6px;}
.badge-deployed{background:rgba(79,142,247,0.15);color:var(--accent);}
"""


def _score_class(value: float, scale: float = 5.0) -> str:
    """Return CSS class based on normalised score."""
    ratio = value / scale
    if ratio >= 0.8:
        return "g"
    if ratio >= 0.6:
        return "a"
    return "r"


def _bar_color(value: float, scale: float = 5.0) -> str:
    ratio = value / scale
    if ratio >= 0.8:
        return "var(--green)"
    if ratio >= 0.6:
        return "var(--amber)"
    return "var(--red)"


def _score_card(label: str, value, scale: float = 5.0, unit: str = "") -> str:
    if value is None:
        return f'<div class="score-card"><div class="score-label">{label}</div><div class="score-val" style="font-size:18px;color:var(--text-dim)">N/A</div></div>'
    try:
        v = float(value)
    except (TypeError, ValueError):
        return f'<div class="score-card"><div class="score-label">{label}</div><div class="score-val" style="font-size:18px;color:var(--text-dim)">{value}</div></div>'
    pct = v / scale * 100
    color = _bar_color(v, scale)
    cls = _score_class(v, scale)
    return (
        f'<div class="score-card">'
        f'<div class="score-label">{label}</div>'
        f'<div class="score-val {cls}">{v:.2f}{unit}</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{min(pct,100):.0f}%;background:{color};"></div></div>'
        f"</div>"
    )


def write_html_report(
    comparison_results: dict,
    ml_results: dict,
    retrieval_results: dict,
    golden_results: dict,
    generation_results: dict,
    ragas_results: dict,
) -> str:
    """Return a self-contained HTML string for the full eval report."""
    parts: list[str] = []

    def p(s: str) -> None:
        parts.append(s)

    p('<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"/>')
    p('<meta name="viewport" content="width=device-width,initial-scale=1"/>')
    p("<title>Doctor-Diesel · Eval Report</title>")
    p(f'<style>{_HTML_CSS}</style></head><body><div class="container">')
    p("<h1>Doctor-Diesel — Evaluation Report</h1>")
    p('<p class="subtitle">Diesel Predictive Maintenance · SE Factory Final Project · AIE</p>')
    p(
        '<div class="caveat">'
        "<strong>Synthetic-data caveat:</strong> dataset is physics-based simulation, not real sensor recordings. "
        "&nbsp;|&nbsp; <strong>Class imbalance:</strong> ~250/250/1500/1500 — macro-F1 is primary metric. "
        "&nbsp;|&nbsp; <strong>Optimistic split:</strong> many test rows are near-copies of training rows, so scores on clean data are a best case. "
        "&nbsp;|&nbsp; <strong>Severity error:</strong> higher than the published 0.10% baseline, also when measured over all rows."
        "</div>"
    )

    # ── 1a. Model comparison ──
    p("<h2>1a · Model Comparison</h2>")
    if "models" in comparison_results:
        p(
            "<table><tr><th>Model</th><th>Macro-F1</th><th>RMSE % (fault-only)</th><th>MAE %</th></tr>"
        )
        for row in comparison_results["models"]:
            badge = (
                '<span class="badge badge-deployed">deployed</span>'
                if row["model"] == "XGBoost"
                else ""
            )
            f1 = row["macro_f1"]
            rmse = row["severity_rmse_%"]
            mae = row["severity_mae_%"]
            f1_cls = _score_class(f1 if f1 else 0, scale=1.0)
            p(
                f'<tr><td>{row["model"]}{badge}</td>'
                f'<td class="{f1_cls}">{f1}</td>'
                f"<td>{rmse}</td><td>{mae}</td></tr>"
            )
        p("</table>")
    else:
        p(f'<p class="skip-note">{comparison_results.get("status","No data")}</p>')

    # ── 1b. ML metrics ──
    p("<h2>1b · ML Metrics (XGBoost — sealed test set)</h2>")
    if "macro_f1" in ml_results:
        macro_f1 = ml_results["macro_f1"]
        rmse = ml_results.get("severity_rmse_%", "—")
        mae = ml_results.get("severity_mae_%", "—")
        f1_cls = _score_class(macro_f1, scale=1.0)
        p("<table><tr><th>Metric</th><th>Value</th></tr>")
        p(f'<tr><td>Macro-F1</td><td class="{f1_cls}">{macro_f1}</td></tr>')
        p(f"<tr><td>Severity RMSE % (fault-only)</td><td>{rmse}</td></tr>")
        p(f"<tr><td>Severity MAE % (fault-only)</td><td>{mae}</td></tr>")
        p(
            f'<tr><td>Severity RMSE % (all rows; published baseline 0.10)</td>'
            f'<td>{ml_results.get("severity_rmse_all_rows_%", "—")}</td></tr>'
        )
        p(f'<tr><td>Test set size</td><td>{ml_results.get("test_set_size","—")}</td></tr>')
        p("</table>")

        # Confusion matrix
        cm = ml_results.get("confusion_matrix")
        labels = ml_results.get("confusion_matrix_labels", [])
        if cm and labels:
            p(
                '<p style="font-size:13px;color:var(--text-dim);margin-bottom:10px;">Confusion matrix (rows=actual, cols=predicted):</p>'
            )
            p("<table>")
            p("<tr><th></th>" + "".join(f"<th>{lb}</th>" for lb in labels) + "</tr>")
            for i, row in enumerate(cm):
                p("<tr>" + f'<td style="color:var(--text-dim);font-size:12px;">{labels[i]}</td>')
                for j, val in enumerate(row):
                    cls = "cm-diag" if i == j else ("cm-off" if val > 0 else "")
                    p(f'<td class="cm-cell {cls}">{val}</td>')
                p("</tr>")
            p("</table>")

        # Per-class metrics
        per_class = ml_results.get("per_class", {})
        if per_class:
            p("<table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr>")
            for cls_name, scores in per_class.items():
                f1c = scores.get("f1", 0)
                p(
                    f"<tr><td>{cls_name}</td>"
                    f'<td>{scores.get("precision","—")}</td>'
                    f'<td>{scores.get("recall","—")}</td>'
                    f'<td class="{_score_class(f1c,1.0)}">{f1c}</td></tr>'
                )
            p("</table>")
    else:
        p(f'<p class="skip-note">{ml_results.get("status","No ML data")}</p>')

    # ── 1c. Noise robustness (python -m src.ml.eval_robustness) ──
    robustness_path = Path(__file__).parent.parent / "src" / "ml" / "models" / "robustness_table.json"
    if robustness_path.exists():
        robustness = json.loads(robustness_path.read_text(encoding="utf-8"))["results"]
        p("<h2>1c · Noise Robustness (macro-F1, trained on clean 60 dB data)</h2>")
        levels = list(next(iter(robustness.values())))
        p("<table><tr><th>Model</th>" + "".join(f"<th>{lv}</th>" for lv in levels) + "</tr>")
        for model, by_level in robustness.items():
            cells = "".join(
                f'<td class="{_score_class(by_level[lv]["macro_f1"], 1.0)}">{by_level[lv]["macro_f1"]}</td>'
                for lv in levels
            )
            p(f"<tr><td>{model}</td>{cells}</tr>")
        p("</table>")

    # ── 2. Retrieval metrics ──
    p("<h2>2 · Retrieval Metrics (3 fault-type queries)</h2>")
    avg = retrieval_results.get("average", {}) if isinstance(retrieval_results, dict) else {}
    if avg:
        p('<div class="score-grid">')
        p(_score_card("hit@1", avg.get("hit@1"), scale=1.0))
        p(_score_card("hit@3", avg.get("hit@3"), scale=1.0))
        p(_score_card("MRR", avg.get("MRR"), scale=1.0))
        p(_score_card("nDCG@5", avg.get("nDCG@5"), scale=1.0))
        p("</div>")
        # Per-fault breakdown
        fault_rows = {
            k: v for k, v in retrieval_results.items() if k != "average" and isinstance(v, dict)
        }
        if fault_rows:
            p(
                "<table><tr><th>Fault</th><th>hit@1</th><th>hit@3</th><th>MRR</th><th>nDCG@5</th><th>Top-3 sections</th></tr>"
            )
            for fault, metrics in fault_rows.items():
                sections = ", ".join(metrics.get("top3_sections", [])[:2])
                p(
                    f"<tr><td>{fault}</td>"
                    f'<td class="{_score_class(metrics.get("hit@1",0),1.0)}">{metrics.get("hit@1","—")}</td>'
                    f'<td class="{_score_class(metrics.get("hit@3",0),1.0)}">{metrics.get("hit@3","—")}</td>'
                    f'<td class="{_score_class(metrics.get("MRR",0),1.0)}">{metrics.get("MRR","—")}</td>'
                    f'<td class="{_score_class(metrics.get("nDCG@5",0),1.0)}">{metrics.get("nDCG@5","—")}</td>'
                    f'<td style="font-size:12px;color:var(--text-dim)">{sections}</td></tr>'
                )
            p("</table>")
    else:
        p(
            f'<p class="skip-note">{retrieval_results.get("status","No retrieval data") if isinstance(retrieval_results,dict) else "No retrieval data"}</p>'
        )

    # ── 2b. Golden-set retrieval metrics ──
    p("<h2>2b · Golden-Set Retrieval (30 curated queries)</h2>")
    g_avg = golden_results.get("average", {}) if isinstance(golden_results, dict) else {}
    if g_avg:
        n_cases = golden_results.get("n_cases", "?")
        p(
            f'<p style="font-size:13px;color:var(--text-dim);margin-bottom:14px;">'
            f"Hand-labelled query → manual-section ground truth · {n_cases} cases.</p>"
        )
        p('<div class="score-grid">')
        p(_score_card("hit@1", g_avg.get("hit@1"), scale=1.0))
        p(_score_card("hit@3", g_avg.get("hit@3"), scale=1.0))
        p(_score_card("MRR", g_avg.get("MRR"), scale=1.0))
        p(_score_card("nDCG@5", g_avg.get("nDCG@5"), scale=1.0))
        p("</div>")
        by_cat = golden_results.get("by_category", {})
        if by_cat:
            p(
                "<table><tr><th>Category</th><th>N</th><th>hit@1</th><th>hit@3</th><th>MRR</th><th>nDCG@5</th></tr>"
            )
            for cat, m in by_cat.items():
                p(
                    f'<tr><td>{cat}</td><td>{m.get("n","—")}</td>'
                    f'<td class="{_score_class(m.get("hit@1",0),1.0)}">{m.get("hit@1","—")}</td>'
                    f'<td class="{_score_class(m.get("hit@3",0),1.0)}">{m.get("hit@3","—")}</td>'
                    f'<td class="{_score_class(m.get("MRR",0),1.0)}">{m.get("MRR","—")}</td>'
                    f'<td class="{_score_class(m.get("nDCG@5",0),1.0)}">{m.get("nDCG@5","—")}</td></tr>'
                )
            p("</table>")
        missed = golden_results.get("missed_cases", [])
        if missed:
            p(
                f'<p style="font-size:12px;color:var(--text-dim)">Missed (not in top-3): {", ".join(missed)}</p>'
            )
    else:
        p(
            f'<p class="skip-note">{golden_results.get("status","No golden-set data") if isinstance(golden_results,dict) else "No golden-set data"}</p>'
        )

    # ── 3. LLM-as-judge ──
    p("<h2>3 · Generation Quality — LLM-as-Judge (1–5 scale)</h2>")
    if "faithfulness_avg" in generation_results:
        p('<div class="score-grid">')
        p(
            _score_card(
                "Faithfulness", generation_results.get("faithfulness_avg"), scale=5.0, unit="/5"
            )
        )
        p(_score_card("Safety", generation_results.get("safety_avg"), scale=5.0, unit="/5"))
        p(_score_card("Relevance", generation_results.get("relevance_avg"), scale=5.0, unit="/5"))
        p("</div>")
        samples = generation_results.get("per_sample", [])
        if samples:
            p(
                "<table><tr><th>Fault</th><th>Faithfulness</th><th>Safety</th><th>Relevance</th><th>Reasoning</th></tr>"
            )
            for s in samples:
                p(
                    f'<tr><td>{s.get("fault_type","—")}</td>'
                    f'<td class="{_score_class(s.get("faithfulness",0),5)}">{s.get("faithfulness","—")}</td>'
                    f'<td class="{_score_class(s.get("safety",0),5)}">{s.get("safety","—")}</td>'
                    f'<td class="{_score_class(s.get("relevance",0),5)}">{s.get("relevance","—")}</td>'
                    f'<td style="font-size:12px;color:var(--text-dim)">{s.get("reasoning","")}</td></tr>'
                )
            p("</table>")
    else:
        p(
            f'<p class="skip-note">{generation_results.get("status","Awaiting API key — re-run eval.run after setting ANTHROPIC_API_KEY")}</p>'
        )

    # ── 4. RAGAS ──
    p("<h2>4 · RAGAS Metrics (0–1 scale)</h2>")
    _RAGAS_KEYS = [
        ("faithfulness", "Faithfulness"),
        ("answer_relevancy", "Answer Relevancy"),
        ("context_precision", "Context Precision"),
        ("context_recall", "Context Recall"),
    ]
    has_ragas = any(k in ragas_results for k, _ in _RAGAS_KEYS)
    if has_ragas:
        p('<div class="score-grid">')
        for key, label in _RAGAS_KEYS:
            p(_score_card(label, ragas_results.get(key), scale=1.0))
        p("</div>")
    else:
        p(
            f'<p class="skip-note">{ragas_results.get("status","Awaiting API key — re-run eval.run after setting ANTHROPIC_API_KEY")}</p>'
        )

    p("</div></body></html>")
    return "\n".join(parts)


# ── Report assembly ──────────────────────────────────────────────────────────


def _comparison_to_md(comparison: dict) -> str:
    """Render the model comparison as a Markdown table."""
    if "status" in comparison:
        return f"_{comparison['status']}_"
    lines = [
        "| Model | Macro-F1 | RMSE % (fault-only) | MAE % |",
        "|-------|----------|---------------------|-------|",
    ]
    for row in comparison.get("models", []):
        lines.append(
            f"| {row['model']} | {row['macro_f1']} | {row['severity_rmse_%']} | {row['severity_mae_%']} |"
        )
    note = comparison.get("rmse_scope_note", "")
    if note:
        lines.append(f"\n_{note}_")
    return "\n".join(lines)


def write_report(
    comparison_results: dict,
    ml_results: dict,
    retrieval_results: dict,
    golden_results: dict,
    generation_results: dict,
    ragas_results: dict,
) -> Path:
    """Combine all metric sections into one Markdown report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "eval_report.md"

    rmse_all = ml_results.get("severity_rmse_all_rows_%", "n/a")

    lines = [
        "# Diesel PdM — Evaluation Report",
        "",
        "> **Synthetic-data caveat:** dataset is physics-based simulation, not real sensor recordings.",
        "> **Class imbalance note:** ~250/250/1500/1500 — macro-F1 is the primary metric, not accuracy.",
        "",
        "> **Severity error:** the published RF baseline (MDPI *Machines* 2023) is 0.10% over all rows.",
        f"> On the same all-rows basis ours is {rmse_all}%, which is higher.",
        "",
        "---",
        "## 1a. Model Comparison (All Four Models)",
        "",
        _comparison_to_md(comparison_results),
        "",
        "---",
        "## 1b. ML Metrics (XGBoost — deployed model)",
        "",
        f"Published RF baseline RMSE: {PUBLISHED_RF_RMSE}% (all-rows scope — see callout above)",
        "",
        _nested_to_md(ml_results),
        "",
        "---",
        "## 2. Retrieval Metrics (fault-type router queries)",
        "",
        _nested_to_md(retrieval_results),
        "",
        "---",
        "## 2b. Golden-Set Retrieval (30 curated queries)",
        "",
        "> Hand-labelled query → manual-section ground truth (`eval/golden_rag_set.json`).",
        "> Broader sample than Section 2; query-level rather than fault-level.",
        "",
        _nested_to_md(golden_results),
        "",
        "---",
        "## 3. Generation Quality (LLM-as-Judge)",
        "",
        _nested_to_md(generation_results),
        "",
        "---",
        "## 4. RAGAS Metrics (0–1, industry-standard)",
        "",
        "> Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall — scored by Claude Haiku.",
        "> Complements Section 3: RAGAS uses a structured decomposition methodology vs. free-form judging.",
        "",
        _nested_to_md(ragas_results),
    ]

    # Append LangSmith dashboard link when tracing is configured
    import os as _os

    langsmith_api_key = _os.environ.get("LANGSMITH_API_KEY")
    langsmith_project = _os.environ.get("LANGCHAIN_PROJECT", "diesel-pdm")
    if langsmith_api_key:
        langsmith_url = "https://smith.langchain.com"
        lines += [
            "",
            "---",
            "## 5. LangSmith Traces",
            "",
            "Live execution traces for LangGraph runs are available in LangSmith:",
            f"- **Project:** `{langsmith_project}` (filter by project name in the UI)",
            f"- **Dashboard:** [{langsmith_url}]({langsmith_url})",
            "",
            "> Traces include per-node latency, token usage, and full prompt/response for every",
            "> `run_diagnosis()` call. Filter by tag `diagnosis` to see predict→RAG→generate chains.",
        ]

    report_path.write_text("\n".join(lines), encoding="utf-8")

    # Also write the styled HTML version to the static directory
    html_path = Path(__file__).parent.parent / "src" / "api" / "static" / "eval_report.html"
    try:
        html_content = write_html_report(
            comparison_results,
            ml_results,
            retrieval_results,
            golden_results,
            generation_results,
            ragas_results,
        )
        html_path.write_text(html_content, encoding="utf-8")
    except Exception as exc:
        import sys

        print(f"[eval] WARNING: HTML report generation failed: {exc}", file=sys.stderr)

    return report_path


# ── Entry point ──────────────────────────────────────────────────────────────


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=True)
    except ImportError:
        pass

    errors: list[str] = []

    print("Running model comparison (all four models) ...")
    try:
        comparison_results = run_model_comparison()
        if "models" in comparison_results:
            for row in comparison_results["models"]:
                print(
                    f"  {row['model']}: macro-F1={row['macro_f1']}  RMSE={row['severity_rmse_%']}%"
                )
        else:
            print(f"  {comparison_results.get('status', 'done')}")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        comparison_results = {"status": f"FAILED — {exc}"}
        errors.append(f"Comparison: {exc}")

    print("Running ML evaluation (XGBoost — deployed model) ...")
    try:
        ml_results = run_ml_evaluation()
        print(f"  macro-F1={ml_results['macro_f1']}  RMSE={ml_results['severity_rmse_%']}%")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        ml_results = {"status": f"FAILED — {exc}"}
        errors.append(f"ML: {exc}")

    print("Running retrieval evaluation ...")
    try:
        retrieval_results = run_retrieval_evaluation()
        avg = retrieval_results.get("average", {})
        print(f"  hit@1={avg.get('hit@1')}  MRR={avg.get('MRR')}  nDCG@5={avg.get('nDCG@5')}")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        retrieval_results = {"status": f"FAILED — {exc}"}
        errors.append(f"Retrieval: {exc}")

    print("Running golden-set retrieval evaluation (30 curated queries) ...")
    try:
        golden_results = run_golden_retrieval_evaluation()
        g_avg = golden_results.get("average", {})
        if g_avg:
            print(
                f"  n={golden_results.get('n_cases')}  hit@1={g_avg.get('hit@1')}  "
                f"hit@3={g_avg.get('hit@3')}  MRR={g_avg.get('MRR')}  nDCG@5={g_avg.get('nDCG@5')}"
            )
        else:
            print(f"  {golden_results.get('status', 'done')}")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        golden_results = {"status": f"FAILED — {exc}"}
        errors.append(f"Golden retrieval: {exc}")

    print("Running generation evaluation (LLM-as-judge) ...")
    try:
        generation_results = run_generation_evaluation()
        if "faithfulness_avg" in generation_results:
            print(
                f"  faithfulness={generation_results['faithfulness_avg']} "
                f"safety={generation_results['safety_avg']} "
                f"relevance={generation_results['relevance_avg']}"
            )
        else:
            print(f"  {generation_results.get('status', 'done')}")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        generation_results = {"status": f"FAILED — {exc}"}
        errors.append(f"Generation: {exc}")

    print("Running RAGAS evaluation ...")
    try:
        from eval.ragas_eval import run_ragas_evaluation

        ragas_results = run_ragas_evaluation()
        if "faithfulness" in ragas_results:
            print(
                f"  faithfulness={ragas_results['faithfulness']} "
                f"answer_relevancy={ragas_results['answer_relevancy']} "
                f"context_precision={ragas_results['context_precision']} "
                f"context_recall={ragas_results['context_recall']}"
            )
        else:
            print(f"  {ragas_results.get('status', 'done')}")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        ragas_results = {"status": f"FAILED — {exc}"}
        errors.append(f"RAGAS: {exc}")

    report_path = write_report(
        comparison_results,
        ml_results,
        retrieval_results,
        golden_results,
        generation_results,
        ragas_results,
    )
    print(f"\nEval report written to: {report_path}")

    if errors:
        print(f"\nWarnings ({len(errors)} section(s) had errors):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
