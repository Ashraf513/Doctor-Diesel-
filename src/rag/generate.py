"""
RAG generation — Phase 3.
Calls an LLM with retrieved manual chunks → grounded, cited, safety-first summaries.
Cardinal rule: never invent steps not present in the retrieved context.

Multi-provider fallback: Anthropic is the primary provider. If a secondary
provider is configured (OPENAI_API_KEY) it is used automatically when Anthropic
fails (rate limit, outage, auth error), so a single provider outage does not take
the diagnosis loop down. The same grounded prompt is sent to every provider, so
the cardinal rule and scope guardrails are preserved regardless of who answers.
"""
import logging
import os

logger = logging.getLogger("diesel_pdm.rag.generate")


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
    return f"""You are a diesel engine and generator service assistant.
Your scope is STRICTLY LIMITED to technical questions about diesel engines,
generators, and their maintenance or repair.
- If a request is outside this scope (general conversation, non-technical
  topics, coding, opinions, anything unrelated to diesel/generator repair),
  do NOT answer it. Briefly state you can only help with diesel engine and
  generator technical and repair questions, and stop.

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


def build_qa_prompt(question: str, chunks: list[dict]) -> str:
    """Construct a grounded prompt for an open field question (not fault-triggered).

    Same cardinal rule as build_repair_prompt: the answer must come ONLY from the
    retrieved Perkins manual sections. The model may not supplement with general
    knowledge — if the manual does not cover the question it must say so. This keeps
    every answer the assistant gives traceable to the source PDF.
    """
    chunk_text = "\n\n".join(
        f"[Section: {c.get('section_title', 'Unknown')}]\n{c['text']}"
        for c in chunks
    ) or "(no manual sections matched this question)"
    return f"""You are a diesel engine and generator service assistant.
Your scope is STRICTLY LIMITED to technical questions about diesel engines,
generators, and their maintenance, operation, or repair.
- If the question is outside this scope (general conversation, non-technical
  topics, coding, opinions, anything unrelated to diesel/generator repair),
  do NOT answer it. Briefly reply that you can only help with diesel engine
  and generator technical and repair questions, and stop.

Answer the question below for a field technician, using ONLY the manual sections
provided.
- Lead with any relevant SAFETY WARNINGS from the manual.
- Use ONLY information found in the retrieved manual sections below.
- Cite the section title in brackets after each step, e.g. [Low Power].
- If the retrieved manual sections do not contain the answer, reply exactly:
  "This is not covered in the retrieved manual sections." and stop.
- Do NOT use outside knowledge. Do NOT invent torque specs, part numbers,
  procedures, or warnings that are not present in the text below.

Retrieved manual sections:
{chunk_text}

Question: {question}

Provide a concise, safety-first answer grounded only in the sections above:"""


_DEFAULT_MODEL = "claude-sonnet-4-6"
_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


# ── Provider implementations ──────────────────────────────────────────────────

def _generate_with_anthropic(prompt: str, model: str | None = None) -> str:
    """Call the Anthropic API. Raises RuntimeError on any API failure."""
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set")

    resolved_model = model or os.environ.get("CLAUDE_MODEL", _DEFAULT_MODEL)
    client = anthropic.Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model=resolved_model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.RateLimitError as exc:
        raise RuntimeError(f"Anthropic rate limit exceeded: {exc}") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f"Anthropic API error (status {exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Anthropic API connection failed: {exc}") from exc

    if not response.content:
        raise RuntimeError("Anthropic API returned empty content")
    return response.content[0].text


def _generate_with_openai(prompt: str, model: str | None = None) -> str:
    """Call the OpenAI API (fallback). Raises RuntimeError on any API failure.

    The `model` arg (a Claude model id) is ignored; OpenAI uses OPENAI_MODEL.
    """
    import openai

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set")

    resolved_model = os.environ.get("OPENAI_MODEL", _DEFAULT_OPENAI_MODEL)
    client = openai.OpenAI(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=resolved_model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # noqa: BLE001 — normalise every openai error to RuntimeError
        raise RuntimeError(f"OpenAI API error: {exc}") from exc

    if not response.choices or not response.choices[0].message.content:
        raise RuntimeError("OpenAI API returned empty content")
    return response.choices[0].message.content


def _provider_chain() -> list[tuple]:
    """Ordered list of (name, fn) providers that have credentials configured.

    Anthropic is primary; OpenAI is the fallback. Only providers with an API key
    present are included, so the chain reflects what is actually usable.
    """
    chain: list[tuple] = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        chain.append(("anthropic", _generate_with_anthropic))
    if os.environ.get("OPENAI_API_KEY"):
        chain.append(("openai", _generate_with_openai))
    return chain


def _complete(prompt: str, model: str | None = None) -> tuple[str, str]:
    """Run the prompt through the provider chain. Returns (text, provider_name).

    Raises EnvironmentError if no provider is configured, RuntimeError if every
    configured provider fails.
    """
    providers = _provider_chain()
    if not providers:
        raise EnvironmentError("ANTHROPIC_API_KEY not set — add it to .env")

    last_error: Exception | None = None
    for name, fn in providers:
        try:
            return fn(prompt, model), name
        except Exception as exc:  # noqa: BLE001 — try the next provider
            last_error = exc
            logger.warning("LLM provider '%s' failed, trying next: %s", name, exc)

    raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")


# ── Public entry points ───────────────────────────────────────────────────────

def generate_repair_summary(
    fault_type: str,
    severity: float,
    retrieved_chunks: list[dict],
    model: str | None = None,
) -> dict:
    """
    Call an LLM with retrieved context → grounded, cited repair summary.
    Returns {repair_summary, sources, provider}.

    Raises:
      - ValueError       if no chunks are provided (would violate the cardinal rule)
      - EnvironmentError if no provider is configured at all
      - RuntimeError     if every configured provider fails
    """
    if not retrieved_chunks:
        raise ValueError(
            f"No manual sections retrieved for fault '{fault_type}' — "
            "cannot generate a grounded repair summary without context. "
            "Check that the RAG store is built and the fault_section_map is populated."
        )

    prompt = build_repair_prompt(fault_type, severity, retrieved_chunks)
    sources = sorted({c.get("section_title", "Unknown") for c in retrieved_chunks})
    text, provider = _complete(prompt, model)

    from src.rag.guardrails import validate_repair_summary
    verdict = validate_repair_summary(text, retrieved_chunks, sources)
    if not verdict["passed"]:
        logger.warning("Repair summary failed guardrails: %s", verdict["issues"])
        if os.environ.get("GUARDRAILS_STRICT", "false").lower() == "true":
            raise ValueError(f"Repair summary failed guardrails: {verdict['issues']}")

    return {
        "repair_summary": text,
        "sources": sources,
        "provider": provider,
        "guardrail": verdict,
    }


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    model: str | None = None,
) -> dict:
    """
    Answer a free-text field question, grounded ONLY in retrieved manual chunks and
    scoped to diesel/generator technical & repair topics.
    Returns {answer, sources, provider, guardrail}.

    Like generate_repair_summary, the answer is held to the cardinal rule (PDF-only):
    when the manual does not cover the question the model says so rather than drawing
    on outside knowledge. The output is run through the same guardrails as the repair
    summary — citation + grounded-numeric-spec checks — and GUARDRAILS_STRICT=true
    turns a failed verdict into a hard error.
    """
    prompt = build_qa_prompt(question, retrieved_chunks)
    sources = sorted({c.get("section_title", "Unknown") for c in retrieved_chunks})
    text, provider = _complete(prompt, model)

    from src.rag.guardrails import validate_repair_summary
    verdict = validate_repair_summary(text, retrieved_chunks, sources)
    if not verdict["passed"]:
        logger.warning("Answer failed guardrails: %s", verdict["issues"])
        if os.environ.get("GUARDRAILS_STRICT", "false").lower() == "true":
            raise ValueError(f"Answer failed guardrails: {verdict['issues']}")

    return {"answer": text, "sources": sources, "provider": provider, "guardrail": verdict}
