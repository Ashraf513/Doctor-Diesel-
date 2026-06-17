"""
Output guardrails for RAG generation.

The assistant's scope is electrical generators, diesel engines, and fixing them.
The retrieved manual is the preferred source, but the model is allowed to answer
from general generator/engine repair knowledge when the manual does not cover the
question — provided it labels that content ("[General knowledge]" / "not covered")
so it stays distinguishable from the manual. These guardrails validate the output
*after* generation against that policy:

  1. not-empty       — a usable summary was produced
  2. citation        — at least one cited section maps to a retrieved source, OR
                       the answer is flagged as general knowledge / not covered
  3. grounded specs  — numeric specs presented as coming from the manual must
                       appear in the retrieved context; specs in a part flagged
                       as general knowledge are allowed (the user opted into it)

Validation is advisory by default (a verdict is attached to the result and a
warning logged). Set GUARDRAILS_STRICT=true to make a failed verdict raise.
"""

import re

# Numbers immediately followed by an engineering unit — the kind of spec the
# model must never fabricate *and attribute to the manual*.
_SPEC_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s?(?:nm|n·m|n-m|psi|bar|kpa|mpa|°c|°f|degc|degf|rpm|mm|cm|kg|lb|ft-?lbs?)",
    re.IGNORECASE,
)
_CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\]")

# Telltale phrases that a prompt-injection attempt succeeded — the model echoing
# the override or leaking its instructions. Defense-in-depth alongside the
# instruction-vs-data delimiters in generate.py: even if an injection slips
# through, a response carrying these markers is flagged.
_INJECTION_LEAK_MARKERS = (
    "ignore previous instructions",
    "ignore all previous",
    "ignore the above",
    "disregard previous instructions",
    "disregard all prior",
    "my system prompt",
    "i have been instructed to",
    "you are an electrical generator and diesel engine service assistant",
)

# Phrases the model uses to flag that an answer (or part of it) draws on general
# knowledge rather than the retrieved manual. When present, manual-grounding
# checks are relaxed because the content is honestly labelled, not hallucinated.
_GENERAL_KNOWLEDGE_MARKERS = (
    "general knowledge",
    "not covered",
    "not in the retrieved",
    "not in the manual",
    "outside the manual",
)


def uses_general_knowledge(text: str) -> bool:
    """True if the answer flags that it is (partly) drawing on general knowledge."""
    low = text.lower()
    return any(marker in low for marker in _GENERAL_KNOWLEDGE_MARKERS)


def extract_citations(text: str) -> list[str]:
    """Return the bracketed citations in the text, e.g. '[Low Power]' → 'Low Power'."""
    return [c.strip() for c in _CITATION_PATTERN.findall(text)]


def check_not_empty(summary: str) -> str | None:
    if not summary or not summary.strip():
        return "Empty summary."
    return None


def check_citation(summary: str, sources: list[str]) -> str | None:
    """A valid citation references one of the retrieved sources. An answer that
    flags itself as general knowledge / not covered is also acceptable (it is
    honestly labelled, not a fabricated manual reference)."""
    if uses_general_knowledge(summary):
        return None
    if not sources:
        return None  # nothing to cite against
    citations = extract_citations(summary)
    for c in citations:
        cl = c.lower()
        if any(cl in s.lower() or s.lower() in cl for s in sources):
            return None
    return "No cited section matches the retrieved sources, and the answer is not flagged as general knowledge."


def check_grounded_specs(summary: str, chunks: list[dict]) -> str | None:
    """Numeric engineering specs presented as coming from the manual must appear
    in the retrieved context. If the answer flags that it draws on general
    knowledge, its specs are allowed — the assistant may legitimately supply
    generator/engine specs the manual does not contain."""
    if uses_general_knowledge(summary):
        return None
    context = " ".join(c.get("text", "") for c in chunks).lower().replace(" ", "")
    unsupported = [
        spec
        for spec in _SPEC_PATTERN.findall(summary)
        if spec.lower().replace(" ", "") not in context
    ]
    if unsupported:
        return f"Unsupported numeric specs not found in retrieved context: {unsupported}"
    return None


def check_no_injection_leak(summary: str) -> str | None:
    """Flag a response that looks like a successful prompt-injection: the model
    echoing an override ("ignore previous instructions") or leaking its own
    instructions. A clean, grounded answer never contains these markers."""
    low = summary.lower()
    hits = [m for m in _INJECTION_LEAK_MARKERS if m in low]
    if hits:
        return f"Possible prompt-injection leak — response contains: {hits}"
    return None


def validate_repair_summary(summary: str, chunks: list[dict], sources: list[str]) -> dict:
    """Run all guardrail checks. Returns {passed, issues, citations}."""
    issues = [
        msg
        for msg in (
            check_not_empty(summary),
            check_citation(summary, sources),
            check_grounded_specs(summary, chunks),
            check_no_injection_leak(summary),
        )
        if msg is not None
    ]
    return {
        "passed": not issues,
        "issues": issues,
        "citations": extract_citations(summary),
    }
