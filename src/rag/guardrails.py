"""
Output guardrails for RAG generation.

Enforces the cardinal rule — "never invent steps, specs, or warnings not in the
retrieved context" — by validating the model's output *after* generation:

  1. not-empty       — a usable summary was produced
  2. citation        — at least one cited section maps to a retrieved source
                       (or the model explicitly says the manual does not cover it)
  3. grounded specs  — every numeric spec (torque/pressure/etc.) in the answer
                       also appears in the retrieved context; otherwise it is a
                       likely hallucination

Validation is advisory by default (a verdict is attached to the result and a
warning logged). Set GUARDRAILS_STRICT=true to make a failed verdict raise.
"""
import re

# Numbers immediately followed by an engineering unit — the kind of spec the
# model must never fabricate (the prompt explicitly forbids inventing torque specs).
_SPEC_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s?(?:nm|n·m|n-m|psi|bar|kpa|mpa|°c|°f|degc|degf|rpm|mm|cm|kg|lb|ft-?lbs?)",
    re.IGNORECASE,
)
_CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\]")


def extract_citations(text: str) -> list[str]:
    """Return the bracketed citations in the text, e.g. '[Low Power]' → 'Low Power'."""
    return [c.strip() for c in _CITATION_PATTERN.findall(text)]


def check_not_empty(summary: str) -> str | None:
    if not summary or not summary.strip():
        return "Empty summary."
    return None


def check_citation(summary: str, sources: list[str]) -> str | None:
    """A valid citation references one of the retrieved sources. An explicit
    'not covered' statement is acceptable (no fabrication occurred)."""
    if "not covered" in summary.lower():
        return None
    if not sources:
        return None  # nothing to cite against
    citations = extract_citations(summary)
    for c in citations:
        cl = c.lower()
        if any(cl in s.lower() or s.lower() in cl for s in sources):
            return None
    return "No cited section matches the retrieved sources."


def check_grounded_specs(summary: str, chunks: list[dict]) -> str | None:
    """Every numeric engineering spec in the summary must appear in the context."""
    context = " ".join(c.get("text", "") for c in chunks).lower().replace(" ", "")
    unsupported = [
        spec for spec in _SPEC_PATTERN.findall(summary)
        if spec.lower().replace(" ", "") not in context
    ]
    if unsupported:
        return f"Unsupported numeric specs not found in retrieved context: {unsupported}"
    return None


def validate_repair_summary(summary: str, chunks: list[dict], sources: list[str]) -> dict:
    """Run all guardrail checks. Returns {passed, issues, citations}."""
    issues = [
        msg for msg in (
            check_not_empty(summary),
            check_citation(summary, sources),
            check_grounded_specs(summary, chunks),
        )
        if msg is not None
    ]
    return {
        "passed": not issues,
        "issues": issues,
        "citations": extract_citations(summary),
    }
