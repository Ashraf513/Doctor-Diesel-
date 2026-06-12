"""
RAG generation — Phase 3.
Calls Claude API with retrieved manual chunks → grounded, cited, safety-first summaries.
Cardinal rule: never invent steps not present in the retrieved context.
"""
import os


def build_repair_prompt(
    fault_type: str,
    severity: float,
    chunks: list[dict],
) -> str:
    """Construct the grounded-generation prompt from fault context + retrieved chunks."""
    chunk_text = "\n\n".join(
        f"[Section: {c.get('section_title', 'Unknown')}]\n{c['text']}"
        for c in chunks
    )
    return f"""You are a diesel engine service assistant.
A fault has been detected: {fault_type} at {severity:.1f}% severity.

Use ONLY the manual sections below to provide repair guidance.
- Lead with any relevant SAFETY WARNINGS from the manual.
- List the repair steps exactly as described in the retrieved sections.
- Cite the section title in brackets after each step, e.g. [Low Power].
- If the manual does not cover a step, say "Not covered in retrieved sections."
- Do NOT invent torque specs, procedures, or warnings not in the text below.

Retrieved manual sections:
{chunk_text}

Provide a concise, safety-first repair summary:"""


_DEFAULT_MODEL = "claude-sonnet-4-6"


def generate_repair_summary(
    fault_type: str,
    severity: float,
    retrieved_chunks: list[dict],
    model: str | None = None,
) -> dict:
    """
    Call Claude API with retrieved context → grounded, cited repair summary.
    Returns {repair_summary, sources}.
    Raises ValueError if no chunks are provided — calling the model with zero
    context would violate the cardinal rule (no invented steps).
    """
    if not retrieved_chunks:
        raise ValueError(
            f"No manual sections retrieved for fault '{fault_type}' — "
            "cannot generate a grounded repair summary without context. "
            "Check that the RAG store is built and the fault_section_map is populated."
        )

    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set — add it to .env")

    resolved_model = model or os.environ.get("CLAUDE_MODEL", _DEFAULT_MODEL)
    client = anthropic.Anthropic(api_key=api_key)
    prompt = build_repair_prompt(fault_type, severity, retrieved_chunks)

    try:
        response = client.messages.create(
            model=resolved_model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.RateLimitError as exc:
        raise RuntimeError(f"Anthropic rate limit exceeded — retry after backoff: {exc}") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f"Anthropic API error (status {exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Anthropic API connection failed: {exc}") from exc

    if not response.content:
        raise RuntimeError("Anthropic API returned empty content — no repair summary generated")

    repair_summary = response.content[0].text
    sources = sorted({c.get("section_title", "Unknown") for c in retrieved_chunks})

    return {
        "repair_summary": repair_summary,
        "sources": sources,
    }
