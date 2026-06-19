"""Agent layer tests — tool wrappers, trace parsing, and the /agent/ask endpoint.

All LLM calls are mocked; nothing here needs a real API key or hits the network.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

# The API lifespan validates required env vars on startup; provide a dummy key so
# TestClient can start without a real Anthropic credential.
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test")

from fastapi.testclient import TestClient  # noqa: E402

import src.api.main as api_main  # noqa: E402
from src.agent import tools as agent_tools  # noqa: E402
from src.agent.graph import run_agent  # noqa: E402
from src.api.auth import get_current_user  # noqa: E402

_MOCK_USER = {"user_id": 1, "username": "testuser", "role": "engineer"}


# ── Tool wrappers ─────────────────────────────────────────────────────────────


def test_build_tools_exposes_expected_tools():
    tools = agent_tools.build_tools({})
    assert set(tools) == set(agent_tools.TOOL_SPECS)


def test_search_manual_wraps_retrieve():
    fake_chunks = [
        {"section_title": "Low Power", "text": "x" * 600, "score": 0.9, "source": "Perkins"}
    ]
    arts = {"store": MagicMock()}
    tools = agent_tools.build_tools(arts)
    with patch("src.rag.retrieve.retrieve", return_value=fake_chunks) as m:
        out = tools["search_manual"]("loss of power", k=3)
    m.assert_called_once()
    assert out[0]["section_title"] == "Low Power"
    assert len(out[0]["excerpt"]) <= 400  # excerpt is truncated


def test_assess_urgency_normal_is_none():
    tools = agent_tools.build_tools({})
    assert tools["assess_urgency"](0.0, "Normal") == {"urgency": "NONE"}


def test_tool_missing_artifacts_raises():
    tools = agent_tools.build_tools({})  # no store
    with pytest.raises(RuntimeError, match="missing required artifacts"):
        tools["search_manual"]("anything")


# ── Trace parsing ─────────────────────────────────────────────────────────────


def test_run_agent_parses_answer_sources_and_tools():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    messages = [
        HumanMessage(content="why won't it start?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "search_manual", "args": {"query": "start"}, "id": "1"}],
        ),
        ToolMessage(
            content='[{"section_title": "Engine Cranks but Will Not Start", "excerpt": "...", "score": 0.9}]',
            tool_call_id="1",
        ),
        AIMessage(content="Check the fuel supply [Engine Cranks but Will Not Start]."),
    ]
    fake_agent = MagicMock()
    fake_agent.invoke.return_value = {"messages": messages}

    result = run_agent(fake_agent, "why won't it start?")
    assert "fuel supply" in result["answer"]
    assert result["tools_used"] == ["search_manual"]
    assert "Engine Cranks but Will Not Start" in result["sources"]


def test_run_agent_passes_recursion_limit(monkeypatch):
    """The ReAct loop is invoked with an explicit recursion cap (audit H-2)."""
    from src.agent.graph import _DEFAULT_RECURSION_LIMIT

    fake_agent = MagicMock()
    fake_agent.invoke.return_value = {"messages": []}

    run_agent(fake_agent, "any question")
    _args, kwargs = fake_agent.invoke.call_args
    assert kwargs["config"]["recursion_limit"] == _DEFAULT_RECURSION_LIMIT

    monkeypatch.setenv("AGENT_RECURSION_LIMIT", "3")
    run_agent(fake_agent, "any question")
    _args, kwargs = fake_agent.invoke.call_args
    assert kwargs["config"]["recursion_limit"] == 3


# ── Endpoint ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def client():
    mock_artifacts = (
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {"model_name": "test", "clf_hash": "abc123ef", "reg_hash": "def456ab"},
    )
    api_main.app.dependency_overrides[get_current_user] = lambda: _MOCK_USER
    with patch("src.api.main.load_inference_artifacts", return_value=mock_artifacts):
        with TestClient(api_main.app) as c:
            yield c
    api_main.app.dependency_overrides.clear()


def test_agent_ask_disabled_returns_404(client, monkeypatch):
    monkeypatch.setattr(api_main._settings, "agent_enabled", False)
    r = client.post("/agent/ask", json={"question": "loss of power"})
    assert r.status_code == 404


def test_agent_ask_enabled_returns_answer(client, monkeypatch):
    monkeypatch.setattr(api_main._settings, "agent_enabled", True)
    api_main._artifacts["agent"] = MagicMock()
    fake = {
        "answer": "Check compression.",
        "sources": ["Engine Misfires"],
        "tools_used": ["search_manual"],
    }
    try:
        with patch("src.agent.graph.run_agent", return_value=fake):
            r = client.post("/agent/ask", json={"question": "rough running"})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] == "Check compression."
        assert body["tools_used"] == ["search_manual"]
        assert body["sources"] == ["Engine Misfires"]
    finally:
        api_main._artifacts.pop("agent", None)
