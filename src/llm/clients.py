"""
Central LLM transport configuration — audit C-4.

Every Anthropic / OpenAI client in the service is built here so that a request
timeout and a bounded retry policy are applied consistently. The provider SDKs
default to a very long timeout (Anthropic's is 600 s); without an explicit cap a
single hung upstream call pins a worker thread for up to ten minutes and, under
load, can exhaust the thread pool and take the whole API down.

Both knobs are environment-overridable so they can be tuned per deployment
without code changes:

    LLM_TIMEOUT_S    per-request timeout in seconds (default 30)
    LLM_MAX_RETRIES  SDK-level retries with exponential backoff (default 2)

The factories call ``anthropic.Anthropic`` / ``openai.OpenAI`` on the imported
module, so existing tests that ``patch("anthropic.Anthropic")`` /
``patch("openai.OpenAI")`` keep intercepting construction unchanged.
"""

from __future__ import annotations

import os
from typing import Any

_DEFAULT_TIMEOUT_S = 30.0
_DEFAULT_MAX_RETRIES = 2


def llm_timeout_s() -> float:
    """Per-request timeout in seconds (LLM_TIMEOUT_S, default 30)."""
    try:
        return float(os.environ.get("LLM_TIMEOUT_S", _DEFAULT_TIMEOUT_S))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_S


def llm_max_retries() -> int:
    """Bounded SDK retry count (LLM_MAX_RETRIES, default 2)."""
    try:
        return int(os.environ.get("LLM_MAX_RETRIES", _DEFAULT_MAX_RETRIES))
    except (TypeError, ValueError):
        return _DEFAULT_MAX_RETRIES


def anthropic_client(api_key: str | None = None, **overrides: Any):
    """Build an Anthropic client with the shared timeout + retry policy.

    `api_key` is optional; when omitted the SDK reads ANTHROPIC_API_KEY from the
    environment. Any keyword in `overrides` wins over the defaults.
    """
    import anthropic

    kwargs: dict[str, Any] = {"timeout": llm_timeout_s(), "max_retries": llm_max_retries()}
    if api_key is not None:
        kwargs["api_key"] = api_key
    kwargs.update(overrides)
    return anthropic.Anthropic(**kwargs)


def openai_client(api_key: str | None = None, **overrides: Any):
    """Build an OpenAI client with the shared timeout + retry policy.

    `api_key` is optional; when omitted the SDK reads OPENAI_API_KEY from the
    environment. Any keyword in `overrides` wins over the defaults.
    """
    import openai

    kwargs: dict[str, Any] = {"timeout": llm_timeout_s(), "max_retries": llm_max_retries()}
    if api_key is not None:
        kwargs["api_key"] = api_key
    kwargs.update(overrides)
    return openai.OpenAI(**kwargs)
