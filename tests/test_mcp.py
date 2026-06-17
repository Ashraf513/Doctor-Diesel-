"""MCP server tests — tool catalogue + server construction. No real artifacts."""

from unittest.mock import MagicMock

from src.agent.tools import TOOL_SPECS
from src.mcp import server as mcp_server


def test_tool_defs_match_specs():
    defs = mcp_server.tool_defs()
    assert [d.name for d in defs] == list(TOOL_SPECS)
    for d in defs:
        assert d.description
        assert d.inputSchema["type"] == "object"
        assert "properties" in d.inputSchema


def test_build_server_constructs_without_disk_io():
    arts = {
        "store": MagicMock(),
        "fault_map": {},
        "pipeline": MagicMock(),
        "clf": MagicMock(),
        "reg": MagicMock(),
        "encoder": MagicMock(),
    }
    server = mcp_server.build_server(artifacts=arts)
    assert server.name == mcp_server.SERVER_NAME


def test_search_manual_tool_returns_json_serializable():
    import json
    from unittest.mock import patch

    from src.agent.tools import build_tools

    fake_chunks = [
        {"section_title": "Low Power", "text": "y" * 100, "score": 0.8, "source": "Perkins"}
    ]
    tools = build_tools({"store": MagicMock()})
    with patch("src.rag.retrieve.retrieve", return_value=fake_chunks):
        result = tools["search_manual"]("low power")
    # MCP serialises tool results with json.dumps — must not raise.
    json.dumps(result)
