"""Tests for the Anthropic web-search fallback (src.rag.web_search).

These lock the response-parsing contract (citation + result-block shapes), the
pause_turn continuation loop, and the error→exception mapping. They mock the
anthropic SDK; the live `web_search_20260209` tool shape still needs one real-key
smoke test before production use.
"""

import types
from unittest.mock import MagicMock

import pytest

from src.rag import web_search


def _text_block(text, urls=None):
    citations = [types.SimpleNamespace(url=u, title=u) for u in (urls or [])]
    return types.SimpleNamespace(type="text", text=text, citations=citations)


def _result_block(urls):
    items = [types.SimpleNamespace(url=u, title=u) for u in urls]
    return types.SimpleNamespace(type="web_search_tool_result", content=items)


def _response(content, stop_reason="end_turn"):
    return types.SimpleNamespace(content=content, stop_reason=stop_reason)


def _fake_anthropic(*, responses=None, create_side_effect=None):
    """Build a stand-in `anthropic` module with real exception classes."""

    class AuthenticationError(Exception):
        def __init__(self, status_code=401, message="bad key"):
            self.status_code, self.message = status_code, message

    class PermissionDeniedError(AuthenticationError):
        pass

    class RateLimitError(Exception):
        pass

    class APIStatusError(Exception):
        def __init__(self, status_code=500, message="boom"):
            self.status_code, self.message = status_code, message

    class APIConnectionError(Exception):
        pass

    client = MagicMock()
    if create_side_effect is not None:
        client.messages.create.side_effect = create_side_effect
    elif responses is not None:
        client.messages.create.side_effect = list(responses)
    # else: caller sets client.messages.create.side_effect afterwards via ._client

    return types.SimpleNamespace(
        Anthropic=MagicMock(return_value=client),
        AuthenticationError=AuthenticationError,
        PermissionDeniedError=PermissionDeniedError,
        RateLimitError=RateLimitError,
        APIStatusError=APIStatusError,
        APIConnectionError=APIConnectionError,
        _client=client,
    )


# ── _collect_urls ───────────────────────────────────────────────────────────


def test_collect_urls_from_citations_and_result_blocks():
    content = [
        _result_block(["https://b.example/spec"]),
        _text_block("answer", urls=["https://a.example/page", "https://b.example/spec"]),
    ]
    # Order preserved, duplicates removed.
    assert web_search._collect_urls(content) == [
        "https://b.example/spec",
        "https://a.example/page",
    ]


def test_collect_urls_empty():
    assert web_search._collect_urls([_text_block("no citations")]) == []


# ── web_search_answer ─────────────────────────────────────────────────────────


def test_web_search_answer_returns_text_and_sources(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    fake = _fake_anthropic(
        responses=[_response([_result_block(["https://x.example"]), _text_block("Use a 30Nm torque.")])]
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(__import__("sys").modules, "anthropic", fake)
        out = web_search.web_search_answer("torque spec?")
    assert "30Nm" in out["answer"]
    assert out["sources"] == ["https://x.example"]


def test_web_search_answer_follows_pause_turn(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    paused = _response([types.SimpleNamespace(type="server_tool_use")], stop_reason="pause_turn")
    done = _response([_text_block("Final answer.", urls=["https://y.example"])])
    fake = _fake_anthropic(responses=[paused, done])
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(__import__("sys").modules, "anthropic", fake)
        out = web_search.web_search_answer("q")
    assert out["answer"] == "Final answer."
    assert fake._client.messages.create.call_count == 2


def test_web_search_answer_empty_text_raises_runtime(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    fake = _fake_anthropic(responses=[_response([_result_block(["https://z.example"])])])
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(__import__("sys").modules, "anthropic", fake)
        with pytest.raises(RuntimeError):
            web_search.web_search_answer("q")


def test_web_search_answer_missing_key_raises_environment(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        web_search.web_search_answer("q")


def test_web_search_answer_auth_error_maps_to_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    fake = _fake_anthropic()
    fake._client.messages.create.side_effect = fake.AuthenticationError(403, "rejected")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(__import__("sys").modules, "anthropic", fake)
        with pytest.raises(EnvironmentError):
            web_search.web_search_answer("q")


def test_web_search_answer_rate_limit_maps_to_runtime(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    fake = _fake_anthropic()
    fake._client.messages.create.side_effect = fake.RateLimitError("slow down")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(__import__("sys").modules, "anthropic", fake)
        with pytest.raises(RuntimeError):
            web_search.web_search_answer("q")


# ── feature flag ──────────────────────────────────────────────────────────────


def test_web_search_enabled_flag(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    assert web_search.web_search_enabled() is True
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "false")
    assert web_search.web_search_enabled() is False
