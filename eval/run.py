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
            lines.append(f"\n**confusion_matrix**\n")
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
    gains = [
        1.0 if _section_matches_gt(c["section_title"], gt_set) else 0.0
        for c in chunks[:k]
    ]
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
        return {"status": "SKIP — comparison_table.json not found. Run: python -m src.ml.run_dl_training"}

    with open(table_path) as f:
        table = json.load(f)

    notes = table.pop("_analysis_notes", "")
    rows = []
    for model_name, metrics in table.items():
        rows.append({
            "model": model_name,
            "macro_f1": metrics.get("macro_f1"),
            "severity_rmse_%": metrics.get("severity_rmse_%"),
            "severity_mae_%": metrics.get("severity_mae_%"),
        })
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

    return {
        "model": "XGBoost (best)",
        "test_set_size": int(len(y_fault_test)),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": class_names,
        "severity_rmse_%": round(rmse, 4),
        "severity_mae_%": round(mae, 4),
        "published_baseline_rmse_%": PUBLISHED_RF_RMSE,
        "beats_baseline": bool(rmse < PUBLISHED_RF_RMSE),
        "rmse_scope_note": (
            "RMSE evaluated on fault-only rows (Normal excluded). "
            "Published baseline includes Normal rows (severity=0), making it easier to beat."
        ),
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

    pipeline, clf, reg, encoder = load_inference_artifacts()
    store = load_chroma_store(store_dir)
    fault_map = load_fault_section_map(map_path)

    samples: list[dict] = []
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
            print(f"[eval] WARNING: no chunks retrieved for {fault_type} — skipping sample", file=sys.stderr)
            continue
        try:
            rag = generate_repair_summary(fault_type, severity, chunks)
        except Exception as exc:
            print(f"[eval] WARNING: generation failed for {fault_type}: {exc}", file=sys.stderr)
            continue
        samples.append({
            "fault_type": fault_type,
            "severity": severity,
            "repair_summary": rag["repair_summary"],
            "context": "\n\n".join(c["text"][:300] for c in chunks[:3]),
        })

    if not samples:
        return {"status": "No non-Normal test rows available"}

    import anthropic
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
                model="claude-sonnet-4-6",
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
            judged_samples.append({
                "fault_type": sample["fault_type"],
                **{d: result[d] for d in ("faithfulness", "safety", "relevance")},
                "reasoning": result.get("reasoning", ""),
            })
        except Exception as exc:
            print(f"[eval] WARNING: judge call failed for {sample['fault_type']}: {exc}", file=sys.stderr)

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
    generation_results: dict,
    ragas_results: dict,
) -> Path:
    """Combine all metric sections into one Markdown report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "eval_report.md"

    lines = [
        "# Diesel PdM — Evaluation Report",
        "",
        "> **Synthetic-data caveat:** dataset is physics-based simulation, not real sensor recordings.",
        "> **Class imbalance note:** ~250/250/1500/1500 — macro-F1 is the primary metric, not accuracy.",
        "",
        "---",
        "## 1a. Model Comparison (All Four Models)",
        "",
        _comparison_to_md(comparison_results),
        "",
        "---",
        "## 1b. ML Metrics (XGBoost — deployed model)",
        "",
        f"Published RF baseline RMSE: {PUBLISHED_RF_RMSE}%  ",
        "_Note: our RMSE is evaluated on fault-only rows (stricter scope — see `rmse_scope_note`)._",
        "",
        _nested_to_md(ml_results),
        "",
        "---",
        "## 2. Retrieval Metrics",
        "",
        _nested_to_md(retrieval_results),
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

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    errors: list[str] = []

    print("Running model comparison (all four models) ...")
    try:
        comparison_results = run_model_comparison()
        if "models" in comparison_results:
            for row in comparison_results["models"]:
                print(f"  {row['model']}: macro-F1={row['macro_f1']}  RMSE={row['severity_rmse_%']}%")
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

    report_path = write_report(comparison_results, ml_results, retrieval_results, generation_results, ragas_results)
    print(f"\nEval report written to: {report_path}")

    if errors:
        print(f"\nWarnings ({len(errors)} section(s) had errors):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
