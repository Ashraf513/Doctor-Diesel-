"""
Unified evaluation harness — Phase 5.

Run with:
    python -m eval.run

Produces one report covering:
  1. ML metrics vs published baseline (macro-F1, per-class, confusion matrix, RMSE/MAE)
  2. Retrieval metrics (hit@1, hit@3, MRR) using fault_section_map.json as ground truth
  3. Generation quality via LLM-as-judge (faithfulness, safety, relevance)

This is the headline deliverable. Never cut it.
"""
import json
import os
import re
from pathlib import Path

REPORT_DIR = Path(__file__).parent.parent / "reports"
PUBLISHED_RF_RMSE = 0.10  # MDPI Machines 2023 baseline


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
        if isinstance(v, dict):
            lines.append(f"\n**{k}**\n")
            lines.append(_dict_to_md_table(v))
        elif isinstance(v, list):
            lines.append(f"- **{k}:** {v}")
        else:
            lines.append(f"- **{k}:** {v}")
    return "\n".join(lines)


def run_ml_evaluation() -> dict:
    """Compute macro-F1, per-class metrics, confusion matrix, RMSE/MAE vs published baseline.
    Uses the sealed test split from splits_60dB.npz.
    """
    import joblib
    import numpy as np
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
    )

    from src.data.constants import FAULT_LABEL_MAP, REPO_ROOT

    processed = REPO_ROOT / "data" / "processed"
    models_dir = REPO_ROOT / "src" / "ml" / "models"

    npz = np.load(str(processed / "splits_60dB.npz"), allow_pickle=True)
    X_test_raw = npz["X_test"]
    y_fault_test = npz["y_fault_test"]
    y_sev_test = npz["y_sev_test"]
    classes = [str(c) for c in npz["classes"]]

    pipeline = joblib.load(str(processed / "feature_pipeline.pkl"))
    X_test = pipeline.transform(X_test_raw)

    clf = joblib.load(str(models_dir / "xgb_classifier.pkl"))
    reg = joblib.load(str(models_dir / "xgb_regressor.pkl"))

    y_pred = clf.predict(X_test)
    macro_f1 = f1_score(y_fault_test, y_pred, average="macro")
    per_class_f1 = f1_score(y_fault_test, y_pred, average=None)
    cm = confusion_matrix(y_fault_test, y_pred)

    class_names = [FAULT_LABEL_MAP.get(c, c) for c in classes]

    fault_mask = y_fault_test != 0
    y_sev_pred = reg.predict(X_test[fault_mask])
    rmse = float(np.sqrt(mean_squared_error(y_sev_test[fault_mask], y_sev_pred)))
    mae = float(mean_absolute_error(y_sev_test[fault_mask], y_sev_pred))

    return {
        "model": "XGBoost (best)",
        "test_set_size": int(len(y_fault_test)),
        "macro_f1": round(float(macro_f1), 4),
        "per_class_f1": {
            name: round(float(f), 4)
            for name, f in zip(class_names, per_class_f1)
        },
        "confusion_matrix": cm.tolist(),
        "severity_rmse_%": round(rmse, 4),
        "severity_mae_%": round(mae, 4),
        "published_baseline_rmse_%": PUBLISHED_RF_RMSE,
        "beats_baseline": bool(rmse < PUBLISHED_RF_RMSE),
    }


def run_retrieval_evaluation() -> dict:
    """
    Compute hit@1, hit@3, MRR for each non-Normal fault type.
    Ground truth: data/fault_section_map.json — sections the retrieved chunks must contain.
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
    hit1_sum = hit3_sum = mrr_sum = 0.0
    n = 0

    for fault_type, gt_sections in fault_section_map.items():
        if gt_sections is None:
            continue
        gt_set = set(gt_sections)
        query = _FAULT_QUERIES.get(fault_type, " ".join(gt_sections[:3]))
        chunks = retrieve(query, store, k=5)

        def _norm(s: str) -> str:
            return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()

        def _is_match(section_title: str) -> bool:
            # Match if: exact OR any GT key words appear in order in section title.
            # Normalisation strips punctuation so "Misfires/Runs" ≈ "Misfires, Runs".
            st_norm = " ".join(_norm(section_title))
            if section_title in gt_set:
                return True
            for gt in gt_set:
                gt_norm = " ".join(_norm(gt))
                if gt_norm in st_norm or st_norm in gt_norm:
                    return True
            return False

        hit1 = int(bool(chunks) and _is_match(chunks[0]["section_title"]))
        hit3 = int(any(_is_match(c["section_title"]) for c in chunks[:3]))
        mrr = 0.0
        for rank, c in enumerate(chunks, 1):
            if _is_match(c["section_title"]):
                mrr = 1.0 / rank
                break

        per_fault[fault_type] = {
            "hit@1": hit1,
            "hit@3": hit3,
            "MRR": round(mrr, 4),
            "top3_sections": [c["section_title"] for c in chunks[:3]],
        }
        hit1_sum += hit1
        hit3_sum += hit3
        mrr_sum += mrr
        n += 1

    return {
        **per_fault,
        "average": {
            "hit@1": round(hit1_sum / n, 4) if n else 0,
            "hit@3": round(hit3_sum / n, 4) if n else 0,
            "MRR": round(mrr_sum / n, 4) if n else 0,
        },
    }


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
        rag = generate_repair_summary(fault_type, severity, chunks)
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
            raw = response.content[0].text.strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            result = json.loads(raw)
            for dim in ("faithfulness", "safety", "relevance"):
                scores[dim].append(float(result[dim]))
            judged_samples.append({
                "fault_type": sample["fault_type"],
                **{d: result[d] for d in ("faithfulness", "safety", "relevance")},
                "reasoning": result.get("reasoning", ""),
            })
        except (json.JSONDecodeError, KeyError, Exception):
            pass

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


def write_report(
    ml_results: dict,
    retrieval_results: dict,
    generation_results: dict,
) -> Path:
    """Combine all three metric sections into one Markdown report."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "eval_report.md"

    lines = [
        "# Diesel PdM — Evaluation Report",
        "",
        "> **Synthetic-data caveat:** dataset is physics-based simulation, not real sensor recordings.",
        "> **Class imbalance note:** ~250/250/1500/1500 — macro-F1 is the primary metric, not accuracy.",
        "",
        "---",
        "## 1. ML Metrics",
        "",
        f"Published RF baseline RMSE: {PUBLISHED_RF_RMSE}%",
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
    ]

    report_path.write_text("\n".join(lines))
    return report_path


def main() -> None:
    ml_results = run_ml_evaluation()
    retrieval_results = run_retrieval_evaluation()
    generation_results = run_generation_evaluation()
    report_path = write_report(ml_results, retrieval_results, generation_results)
    print(f"Eval report written to: {report_path}")


if __name__ == "__main__":
    main()
