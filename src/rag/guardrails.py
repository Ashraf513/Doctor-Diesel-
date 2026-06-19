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


# Shortest token allowed to count as a citation/source match. Guards against a
# 1–2 character citation (e.g. "[a]") spuriously matching an unrelated source.
_MIN_MATCH_LEN = 3


def _norm(text: str) -> str:
    """Lower-case and collapse internal whitespace for tolerant comparison."""
    return " ".join(text.lower().split())


def citation_matches_source(citation: str, sources: list[str]) -> bool:
    """True when a bracketed citation references one of the retrieved sources.

    A real citation embeds the section title inside a longer string, e.g.
    'Perkins 1104E/1106E Troubleshooting Manual — "Low Power"' cites the source
    "Low Power". Matching is therefore substring-based but length-guarded so a
    trivially short citation cannot match an unrelated source.
    """
    cl = _norm(citation)
    for source in sources:
        sl = _norm(source)
        if not sl:
            continue
        if cl == sl:
            return True
        if len(sl) >= _MIN_MATCH_LEN and sl in cl:
            return True
        if len(cl) >= _MIN_MATCH_LEN and cl in sl:
            return True
    return False


def check_not_empty(summary: str) -> str | None:
    if not summary or not summary.strip():
        return "Empty summary."
    return None


def check_citation(summary: str, sources: list[str]) -> str | None:
    """A valid citation references one of the retrieved sources.

    The general-knowledge allowance is scoped to the LINE that opts in: a citation
    on a line NOT flagged as general knowledge that matches no retrieved source is
    a fabricated manual reference and fails — even if other lines are labelled
    general knowledge (a label elsewhere must not license a bogus citation here).
    A wholly general-knowledge answer needs no manual citation.
    """
    if not sources:
        return None  # nothing to cite against
    fabricated: list[str] = []
    has_valid_citation = False
    for line in summary.splitlines():
        if uses_general_knowledge(line):
            continue  # this line honestly opts out of manual grounding
        for citation in extract_citations(line):
            if citation_matches_source(citation, sources):
                has_valid_citation = True
            else:
                fabricated.append(citation)
    if fabricated:
        return f"Cited sections do not match the retrieved sources: {fabricated}"
    if not has_valid_citation and not uses_general_knowledge(summary):
        return "No cited section matches the retrieved sources, and the answer is not flagged as general knowledge."
    return None


def check_grounded_specs(summary: str, chunks: list[dict]) -> str | None:
    """Numeric engineering specs presented as coming from the manual must appear
    in the retrieved context.

    The general-knowledge allowance is scoped per LINE: a spec on a line flagged
    as general knowledge is permitted (the assistant may legitimately supply specs
    the manual lacks), but a spec on a manual-grounded line must appear in the
    retrieved context — a general-knowledge label on a different line cannot
    license a fabricated, manual-attributed spec.
    """
    context = " ".join(c.get("text", "") for c in chunks).lower().replace(" ", "")
    unsupported: list[str] = []
    for line in summary.splitlines():
        if uses_general_knowledge(line):
            continue
        unsupported.extend(
            spec
            for spec in _SPEC_PATTERN.findall(line)
            if spec.lower().replace(" ", "") not in context
        )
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
