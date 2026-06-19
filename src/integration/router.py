"""
Intelligent routing & orchestration for the /assistant endpoint.

One entry point — `run_assistant(text, artifacts)` — that:

1. ROUTES the user's free-text input (LLM-driven, with a deterministic fast path):
   - numbers (a sensor vector) -> the ML pipeline,
   - anything else -> a manual/RAG question.
2. EXECUTES the matching pipeline:
   - sensor data -> classify fault + predict severity, then respond by severity band
     (Normal / Low 1-20% / High >20%) per the product spec,
   - question -> search the Perkins manual (RAG); if it doesn't cover the question,
     fall back to Claude web search (src/rag/web_search.py).
3. FORMATS the result as structured markdown with bold headers and a trailing
   "Sources Used:" section.

Layering: this is the integration layer — it calls src/ml, src/rag, and
src/integration.feature_parse; the api layer calls it. It reads its LLM model from
the environment (CLAUDE_MODEL) to stay independent of src/api.config, matching the
convention in src/rag/generate.py.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from src.integration.diagnose import determine_urgency
from src.integration.feature_parse import deterministic_parse, normalize_features
from src.ml.predict import predict_fault
from src.rag.generate import generate_answer, generate_repair_summary
from src.rag.retrieve import retrieve, retrieve_for_fault
from src.rag.web_search import web_search_answer, web_search_enabled

logger = logging.getLogger("diesel_pdm.integration.router")

_MANUAL_NAME = "Perkins 1104E/1106E Troubleshooting Manual"

# Severity bands (percentages) — this endpoint's user-facing display logic. It is
# deliberately a DIFFERENT axis from determine_urgency()'s paging policy: a fault
# can be display-band "Low" (1-20%) yet urgency "HIGH" (e.g. Compression at 15%),
# which is why the answer surfaces both.
_LOW_MAX = 20.0  # 0 < severity <= 20 -> Low; > 20 -> High


def _min_manual_score() -> float:
    """Minimum top-chunk cosine similarity for a question to count as 'covered'
    by the manual; below it we fall back to web search.

    Heuristic and embedding-model-dependent — tune against real retrieval scores
    from the eval harness (eval/run.py). Overridable via ASSISTANT_MIN_MANUAL_SCORE.
    """
    try:
        return float(os.environ.get("ASSISTANT_MIN_MANUAL_SCORE", "0.3"))
    except ValueError:
        return 0.3


# ── Routing ───────────────────────────────────────────────────────────────────


def route_input(text: str) -> str:
    """Return "sensor_data" or "question" for the given input.

    Deterministic: input that parses cleanly as numbers is sensor data; anything
    else is a question. (Natural-language sensor descriptions therefore route to
    "question" — the realistic case, pasted numbers, is handled here without an
    LLM call or its failure surface.)
    """
    return "sensor_data" if deterministic_parse(text) is not None else "question"


# ── Formatting helpers ──────────────────────────────────────────────────────────


def _format_sources(sources: list[str], kind: str) -> str:
    """Render the trailing 'Sources Used:' section.

    kind: 'manual' (section titles), 'web' (URLs), or 'ml' (no documents).
    """
    if kind == "ml":
        return "**Sources Used:**\n- ML fault classifier & severity regressor"
    if not sources:
        return "**Sources Used:**\n- (none)"
    if kind == "manual":
        items = [f'- {_MANUAL_NAME} — "{s}"' for s in sources]
    else:  # web
        items = [f"- {s}" for s in sources]
    return "**Sources Used:**\n" + "\n".join(items)


def _fmt_pct(severity: float) -> str:
    """Format a severity percentage with up to 2 decimals (trailing zeros trimmed),
    so a small non-zero severity never renders as a misleading '0.0%'."""
    return f"{round(severity, 2):g}%"


# ── Sensor-data path (ML) ───────────────────────────────────────────────────────


def _manual_repair(
    fault_type: str, severity: float, focus: str, artifacts: dict
) -> tuple[str | None, list[str]]:
    """Retrieve manual sections for a fault and generate band-specific guidance.

    Returns (body, sources). body is None when the RAG store/fault map is
    unavailable or nothing was retrieved, so the caller can degrade gracefully.
    """
    store = artifacts.get("store")
    fault_map = artifacts.get("fault_map")
    if store is None or not fault_map:
        return None, []
    chunks = retrieve_for_fault(fault_type, fault_map, store)
    if not chunks:
        return None, []
    result = generate_repair_summary(fault_type, severity, chunks, focus=focus)
    return result["repair_summary"], result["sources"]


def handle_sensor_input(text: str, artifacts: dict) -> dict:
    """Run the ML pipeline on sensor input and format the severity-band response.

    Raises FeatureParseError (bad input -> 422) from normalize_features, and
    EnvironmentError/RuntimeError (-> 503/502) from manual generation.
    """
    raw_row = np.array(normalize_features(text), dtype=np.float32)
    ml = predict_fault(
        raw_row,
        artifacts["pipeline"],
        artifacts["clf"],
        artifacts["reg"],
        artifacts["encoder"],
    )
    fault_type = ml["fault_type"]
    severity = float(ml["severity"])
    confidence = float(ml["confidence"])
    # Paging urgency (NONE/LOW/MEDIUM/HIGH) is a separate axis from the display
    # band: it drives the same alert policy /diagnose uses. Surfaced in the answer
    # and response so a "Low"-band fault that pages HIGH is never silent.
    urgency = "NONE" if fault_type == "Normal" else determine_urgency(severity, fault_type)

    base = {
        "path": "sensor_data",
        "fault_type": fault_type,
        "severity": severity,
        "confidence": confidence,
        "urgency": urgency,
        "used_web_search": False,
        # Internal fields for the endpoint's side-effects (stripped from the response).
        "raw_row": raw_row.tolist(),
        "repair_summary": "",
    }

    # "Normal" is decided by the CLASSIFIER, never by the severity value. A fault
    # the model classified (Compression/Fuel/Intake) is still a fault even at a
    # clamped 0% severity — gating "normal" on `severity <= 0` here would mask it
    # and silently drop the urgency computed above. (severity is clamped >= 0 in
    # predict_fault, so a genuine fault always reports its band + urgency below.)
    if fault_type == "Normal":
        answer = (
            "**Severity Status:** Normal — the engine is operating normally.\n\n"
            "No fault was detected, so no severity is reported.\n\n"
            + _format_sources([], "ml")
        )
        return {**base, "severity_band": "normal", "answer": answer, "sources": []}

    band = "low" if severity <= _LOW_MAX else "high"
    focus = "inspect" if band == "low" else "solve"
    body, sources = _manual_repair(fault_type, severity, focus, artifacts)
    if body is None:
        body = (
            "_Manual repair guidance is unavailable (the troubleshooting manual is "
            "not loaded). The values were classified by the ML model only._"
        )

    pct = _fmt_pct(severity)
    answer = (
        f"**Severity Status:** {band.capitalize()} ({pct} severity) | **Urgency:** {urgency}\n\n"
        f"**Problem:** {fault_type} fault detected at {pct} severity.\n\n"
        f"{body}\n\n"
        + _format_sources(sources, "manual")
    )
    return {
        **base,
        "severity_band": band,
        "answer": answer,
        "sources": sources,
        "repair_summary": body,
    }


# ── Question path (RAG, then web fallback) ───────────────────────────────────────


def handle_question(text: str, artifacts: dict, model: str | None = None) -> dict:
    """Answer a question from the manual; fall back to web search when uncovered.

    Coverage is decided from the retrieval score BEFORE generating, so the
    web-fallback path makes a single LLM call instead of generating a RAG answer
    and discarding it. Raises EnvironmentError/RuntimeError (-> 503/502) from the LLM.
    """
    store = artifacts.get("store")
    chunks = retrieve(text, store) if store is not None else []
    top_score = max((c.get("score", 0.0) for c in chunks), default=0.0)
    covered = bool(chunks) and top_score >= _min_manual_score()

    if covered:
        rag = generate_answer(text, chunks)
        body, sources, kind, used_web = rag["answer"], rag["sources"], "manual", False
    elif web_search_enabled():
        try:
            web = web_search_answer(text, model)
            body, sources, kind, used_web = web["answer"], web["sources"], "web", True
        except (EnvironmentError, RuntimeError) as exc:
            # Web search is an enhancement; if it fails, fall back to the model's
            # own answer (labelled general knowledge) rather than failing the request.
            logger.warning("Web search fallback failed: %s", exc)
            rag = generate_answer(text, chunks)
            body, sources, kind, used_web = rag["answer"], [], "manual", False
    else:
        # No web fallback configured — answer from the model, which labels anything
        # beyond the manual as general knowledge.
        rag = generate_answer(text, chunks)
        body, sources, kind, used_web = rag["answer"], [], "manual", False

    answer = f"{body}\n\n" + _format_sources(sources, kind)
    return {
        "path": "question",
        "fault_type": None,
        "severity": None,
        "severity_band": None,
        "urgency": None,
        "answer": answer,
        "sources": sources,
        "used_web_search": used_web,
    }


# ── Orchestrator ─────────────────────────────────────────────────────────────────


def run_assistant(text: str, artifacts: dict, model: str | None = None) -> dict:
    """Route the input and run the matching pipeline. Returns the response dict."""
    if route_input(text) == "sensor_data":
        return handle_sensor_input(text, artifacts)
    return handle_question(text, artifacts, model)
