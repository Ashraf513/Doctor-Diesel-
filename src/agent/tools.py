"""
Shared agent tools — the single source of truth for the tool functions exposed
to BOTH the LangGraph ReAct agent (src/agent/graph.py) and the stdio MCP server
(src/mcp/server.py).

These are thin wrappers over the existing components — nothing here re-implements
retrieval, diagnosis, or generation:

  search_manual         → src.rag.retrieve.retrieve
  lookup_fault_repair   → src.rag.retrieve.retrieve_for_fault + src.rag.generate.generate_repair_summary
  diagnose_from_sensors → src.integration.diagnose.diagnose
  assess_urgency        → src.integration.diagnose.determine_urgency

`build_tools(artifacts)` binds each callable to the already-loaded artifacts
(RAG store + fault map, ML pipeline/clf/reg/encoder), mirroring how the supervisor
threads pre-loaded artifacts through its nodes. Every tool returns JSON-safe Python
types so the same callable works for a LangChain StructuredTool and an MCP call.

TOOL_SPECS holds the name → {description, input_schema} metadata in one place, so
the agent and the MCP server advertise identical tools.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.data.constants import N_FEATURES

# Upper bound on the model-supplied `k` for search_manual (over-fetch guard).
_MAX_SEARCH_K = 20

# Single source of truth for tool metadata. The LangGraph agent uses
# description; the MCP server uses both description and input_schema.
TOOL_SPECS: dict[str, dict] = {
    "search_manual": {
        "description": (
            "Search the Perkins 1104E/1106E troubleshooting manual for sections "
            "relevant to a free-text query. Returns up to k chunks, each with the "
            "section title, a text excerpt, and a relevance score (0-1). Use this "
            "to ground answers to open technical questions before replying."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Free-text technical query"},
                "k": {
                    "type": "integer",
                    "description": "Max sections to return (default 5)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    "lookup_fault_repair": {
        "description": (
            "Given a known fault type (Compression, Fuel, or Intake) and its "
            "severity percentage, retrieve the matching manual sections and return "
            "a grounded, cited, safety-first repair summary plus its sources."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "fault_type": {
                    "type": "string",
                    "enum": ["Compression", "Fuel", "Intake", "Normal"],
                    "description": "Diagnosed fault type",
                },
                "severity": {
                    "type": "number",
                    "description": "Fault severity percentage (0-100)",
                    "default": 0.0,
                },
            },
            "required": ["fault_type"],
        },
    },
    "diagnose_from_sensors": {
        "description": (
            f"Run the full ML->RAG diagnosis on a raw engine sensor vector of "
            f"exactly {N_FEATURES} floats. Returns fault_type, confidence, "
            f"severity, urgency, repair_summary, and sources."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "raw_row": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": f"Exactly {N_FEATURES} raw sensor features",
                },
            },
            "required": ["raw_row"],
        },
    },
    "assess_urgency": {
        "description": (
            "Map a severity percentage and fault type to an urgency level "
            "(HIGH / MEDIUM / LOW / NONE) using the service's paging policy."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "severity": {"type": "number", "description": "Severity percentage (0-100)"},
                "fault_type": {"type": "string", "description": "Fault type (Normal yields NONE)"},
            },
            "required": ["severity", "fault_type"],
        },
    },
}


def _need(artifacts: dict, *keys: str) -> None:
    """Raise a clear error if a tool is invoked without the artifacts it needs."""
    missing = [k for k in keys if artifacts.get(k) is None]
    if missing:
        raise RuntimeError(
            f"Agent tools missing required artifacts: {missing}. "
            "Ensure the RAG store is built and ML models are loaded."
        )


def build_tools(artifacts: dict) -> dict[str, Callable]:
    """Return {tool_name: callable} bound to the given loaded artifacts.

    artifacts keys used: store, fault_map (RAG); pipeline, clf, reg, encoder (ML).
    """

    def search_manual(query: str, k: int = 5) -> list[dict]:
        _need(artifacts, "store")
        from src.rag.retrieve import retrieve

        # Clamp k: the model (or an MCP client) supplies it, so bound it to keep a
        # single tool call from over-fetching the whole store and ballooning tokens.
        try:
            k = max(1, min(int(k), _MAX_SEARCH_K))
        except (TypeError, ValueError):
            k = 5
        chunks = retrieve(query, artifacts["store"], k=k)
        return [
            {
                "section_title": c["section_title"],
                "excerpt": c["text"][:400].strip(),
                "score": c["score"],
            }
            for c in chunks
        ]

    def lookup_fault_repair(fault_type: str, severity: float = 0.0) -> dict:
        if fault_type == "Normal":
            return {"repair_summary": "No fault — engine operating normally.", "sources": []}
        _need(artifacts, "store", "fault_map")
        from src.rag.generate import generate_repair_summary
        from src.rag.retrieve import retrieve_for_fault

        chunks = retrieve_for_fault(fault_type, artifacts["fault_map"], artifacts["store"], k=5)
        if not chunks:
            return {
                "repair_summary": f"No manual sections found for fault '{fault_type}'.",
                "sources": [],
            }
        result = generate_repair_summary(fault_type, severity, chunks)
        return {"repair_summary": result["repair_summary"], "sources": result["sources"]}

    def diagnose_from_sensors(raw_row: list[float]) -> dict:
        _need(artifacts, "pipeline", "clf", "reg", "encoder")
        from src.integration.diagnose import diagnose

        row = np.asarray(raw_row, dtype=np.float32)
        if row.shape[0] != N_FEATURES:
            raise ValueError(f"raw_row must have exactly {N_FEATURES} features, got {row.shape[0]}")
        result = diagnose(row, artifacts=artifacts)
        # Drop the verbose retrieved_chunks for a compact tool result.
        return {k: v for k, v in result.items() if k != "retrieved_chunks"}

    def assess_urgency(severity: float, fault_type: str) -> dict:
        from src.integration.diagnose import determine_urgency

        if fault_type == "Normal":
            return {"urgency": "NONE"}
        return {"urgency": determine_urgency(severity, fault_type)}

    return {
        "search_manual": search_manual,
        "lookup_fault_repair": lookup_fault_repair,
        "diagnose_from_sensors": diagnose_from_sensors,
        "assess_urgency": assess_urgency,
    }
