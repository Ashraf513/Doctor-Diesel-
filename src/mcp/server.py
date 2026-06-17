"""
Standalone stdio MCP server — exposes the Doctor-Diesel tools over the Model
Context Protocol so clients like Claude Desktop, Cursor, or Claude Code can call
them directly.

It advertises and serves exactly the same tools as the in-process LangGraph agent
(src/agent/tools.py): search_manual, lookup_fault_repair, diagnose_from_sensors,
assess_urgency. The tool logic is shared — this module only adapts it to MCP.

Run:
    python -m src.mcp.server         # speaks MCP over stdio

Register in claude_desktop_config.json:
    {
      "mcpServers": {
        "doctor-diesel": {
          "command": "python",
          "args": ["-m", "src.mcp.server"],
          "cwd": "<path to Doctor-Diesel--main>",
          "env": {"ANTHROPIC_API_KEY": "sk-...", "PYTHONPATH": "<same path>"}
        }
      }
    }
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import mcp.types as types

from mcp.server import Server
from src.agent.tools import TOOL_SPECS, build_tools
from src.data.constants import REPO_ROOT

logger = logging.getLogger("diesel_pdm.mcp")

SERVER_NAME = "doctor-diesel"


def _load_artifacts() -> dict:
    """Load ML + RAG artifacts from disk for the MCP process (mirrors the API lifespan)."""
    from src.ml.predict import load_inference_artifacts

    pipeline, clf, reg, encoder, version_info = load_inference_artifacts()
    artifacts: dict = {
        "pipeline": pipeline,
        "clf": clf,
        "reg": reg,
        "encoder": encoder,
        "version_info": version_info,
    }

    store_dir = os.environ.get("RAG_STORE_DIR", str(REPO_ROOT / "rag_store"))
    map_path = os.environ.get("FAULT_MAP_PATH", str(REPO_ROOT / "data" / "fault_section_map.json"))
    if Path(store_dir).exists():
        from src.rag.ingest import load_chroma_store
        from src.rag.retrieve import load_fault_section_map

        artifacts["store"] = load_chroma_store(store_dir)
        artifacts["fault_map"] = load_fault_section_map(map_path)
    else:
        logger.warning("RAG store not found at %s — manual-search tools will error.", store_dir)
    return artifacts


def tool_defs() -> list[types.Tool]:
    """The MCP tool catalogue, built from the shared TOOL_SPECS (testable, no I/O)."""
    return [
        types.Tool(name=name, description=spec["description"], inputSchema=spec["input_schema"])
        for name, spec in TOOL_SPECS.items()
    ]


def build_server(artifacts: dict | None = None) -> Server:
    """Build the MCP server. Pass pre-loaded artifacts (tests); otherwise load from disk."""
    if artifacts is None:
        artifacts = _load_artifacts()
    tools_map = build_tools(artifacts)
    server: Server = Server(SERVER_NAME)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return tool_defs()

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        if name not in tools_map:
            raise ValueError(f"Unknown tool: {name}")
        result = tools_map[name](**(arguments or {}))
        return [types.TextContent(type="text", text=json.dumps(result, default=str))]

    return server


async def _run() -> None:
    from mcp.server.stdio import stdio_server

    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    import asyncio

    asyncio.run(_run())


if __name__ == "__main__":
    main()
