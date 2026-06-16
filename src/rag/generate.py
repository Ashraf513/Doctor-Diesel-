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

# Fallback manual name when a chunk's metadata has no explicit source. The real
# source travels with each chunk (set at ingest time), so this is only used for
# chunks built without it (e.g. some tests).
_DEFAULT_MANUAL = "Perkins 1104E/1106E Troubleshooting Manual"


def _format_chunks(chunks: list[dict]) -> str:
    """Render retrieved chunks with their manual name + exact section, so the
    model can cite the precise source of every grounded statement."""
    return "\n\n".join(
        f"[Manual: {c.get('source') or _DEFAULT_MANUAL} | "
        f"Section: {c.get('section_title', 'Unknown')}]\n{c['text']}"
        for c in chunks
    )


# Shared citation policy. Manual-grounded statements name the manual AND the
# exact section (credibility); anything the manual does not cover is allowed but
# must be labelled "[General knowledge]" so it stays distinguishable — we never
# invent a website or attribute external knowledge to a specific source.
_CITATION_RULES = """- Lead with any relevant SAFETY WARNINGS.
- Prefer the retrieved manual sections. When a statement comes from the manual,
  cite BOTH the manual and the exact section it came from, in brackets, e.g.
  [Perkins 1104E/1106E Troubleshooting Manual — "Low Power"]. This tells the
  technician exactly where to verify it.
- If the manual does not cover something, you MAY add accurate general
  electrical-generator/engine repair guidance, but prefix that part with
  "[General knowledge]" so it is clearly distinguished from the manual. Do not
  attribute general knowledge to a specific website or invent a source URL.
- Never fabricate a torque spec, part number, or warning and present it as
  coming from the manual. Any figure not in the sections below must be labelled
  [General knowledge] or omitted."""


def build_repair_prompt(
    fault_type: str,
    severity: float,
    chunks: list[dict],
) -> str:
    """Construct the grounded-generation prompt from fault context + retrieved chunks."""
    chunk_text = _format_chunks(chunks)
    return f"""You are an electrical generator and diesel engine service assistant
for field technicians. Your scope is technical questions about electrical
generators, diesel engines, and their maintenance, operation, and repair.
- Answer any question within this scope, drawing on your general expertise when
  needed.
- Only refuse requests that are clearly OUTSIDE this scope (general chit-chat,
  opinions, coding, or anything unrelated to generators/engines and fixing them).
  For those, briefly say you can only help with electrical generator and engine
  repair questions, and stop.

A fault has been detected: {fault_type} at {severity:.1f}% severity.

Provide repair guidance, prioritising the manual sections below.
{_CITATION_RULES}

Retrieved manual sections:
{chunk_text}

Provide a concise, safety-first repair summary:"""


def build_qa_prompt(question: str, chunks: list[dict]) -> str:
    """Construct a prompt for an open field question (not fault-triggered).

    Scope is electrical generators, diesel engines, and fixing/maintaining them.
    The retrieved Perkins manual sections are the preferred source and are cited
    when used; when the manual does not cover the question the model may answer
    from general electrical-generator/engine repair knowledge, clearly labelled
    so it stays distinguishable from the manual. Only truly off-topic requests
    (chit-chat, opinions, coding, unrelated subjects) are refused.
    """
    chunk_text = _format_chunks(chunks) or "(no manual sections matched this question)"
    return f"""You are an electrical generator and diesel engine service assistant
for field technicians. Your scope is technical questions about electrical
generators, diesel engines, and their maintenance, operation, and repair.
- Answer any question within this scope, drawing on your general expertise when
  needed.
- Only refuse requests that are clearly OUTSIDE this scope (general chit-chat,
  opinions, coding, or anything unrelated to generators/engines and fixing them).
  For those, briefly say you can only help with electrical generator and engine
  repair questions, and stop.

Answer the question below for a field technician.
{_CITATION_RULES}

Retrieved manual sections:
{chunk_text}

Question: {question}

Provide a concise, safety-first answer:"""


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
