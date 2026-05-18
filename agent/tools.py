"""
agent/tools.py
Defines the five tools available to the LogSense ReAct agent
and dispatches tool calls to the LogStore.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from retrieval.store import LogStore


# ── Tool JSON-schema definitions (Ollama tool-calling format) ─────────────────

TOOL_DEFINITIONS: List[Dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_logs",
            "description": (
                "Semantically search the ingested logs for a given query. "
                "Use this to find relevant log entries, error messages, or tracebacks. "
                "Optionally restrict to a specific source."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The natural-language search query.",
                    },
                    "source": {
                        "type": "string",
                        "enum": ["django", "celery", "docker", "redis", "all"],
                        "description": "Log source to search. Use 'all' to search everywhere.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_by_level",
            "description": (
                "Retrieve log entries filtered by severity level. "
                "Use this to list all ERROR, WARNING, or INFO messages, "
                "optionally from a specific source."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "string",
                        "enum": ["ERROR", "WARNING", "INFO", "DEBUG"],
                        "description": "Severity level to filter on.",
                    },
                    "source": {
                        "type": "string",
                        "enum": ["django", "celery", "docker", "redis", "all"],
                        "description": "Log source to filter. Use 'all' for all sources.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of entries to return (default 15).",
                    },
                },
                "required": ["level"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_errors",
            "description": (
                "Count log entries grouped by severity level. "
                "Use this to get an overview of how many ERRORs, WARNINGs, etc. exist, "
                "optionally for a specific source."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "enum": ["django", "celery", "docker", "redis", "all"],
                        "description": "Log source to count. Use 'all' for totals across all sources.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recent_logs",
            "description": (
                "Retrieve the most recently ingested log entries. "
                "Use this to get a quick overview of what happened recently, "
                "optionally filtered by source."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "enum": ["django", "celery", "docker", "redis", "all"],
                        "description": "Log source to fetch from. Use 'all' for all sources.",
                    },
                    "n": {
                        "type": "integer",
                        "description": "Number of recent entries to return (default 8).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_chunk_by_id",
            "description": (
                "Retrieve the full text of a specific log chunk by its ID. "
                "Use this when you have a chunk_id from a previous search result "
                "and want to read the full traceback or event text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_id": {
                        "type": "string",
                        "description": "The chunk ID returned by a previous tool call.",
                    },
                },
                "required": ["chunk_id"],
            },
        },
    },
]


# ── Tool dispatcher ────────────────────────────────────────────────────────────

def execute_tool(name: str, args: Dict[str, Any], store: LogStore) -> Any:
    """Route a tool call to the appropriate LogStore method."""

    if name == "search_logs":
        results = store.search(
            query  = args.get("query", ""),
            source = args.get("source"),
            top_k  = int(args.get("top_k", 5)),
        )
        return _format_search_results(results)

    elif name == "filter_by_level":
        results = store.filter_by_level(
            level  = args.get("level", "ERROR"),
            source = args.get("source"),
            limit  = int(args.get("limit", 15)),
        )
        return _format_search_results(results)

    elif name == "count_errors":
        source = args.get("source")
        if source == "all" or not source:
            # Aggregate across all sources
            totals: Dict[str, int] = {}
            for src in ("django", "celery", "docker", "redis"):
                counts = store.count_by_level(src)
                for lvl, cnt in counts.items():
                    totals[lvl] = totals.get(lvl, 0) + cnt
            per_source = {
                src: store.count_by_level(src)
                for src in ("django", "celery", "docker", "redis")
            }
            return {"totals": totals, "per_source": per_source}
        else:
            return store.count_by_level(source)

    elif name == "get_recent_logs":
        results = store.get_recent(
            source = args.get("source"),
            n      = int(args.get("n", 8)),
        )
        return _format_search_results(results)

    elif name == "get_chunk_by_id":
        chunk = store.get_by_id(args.get("chunk_id", ""))
        return chunk if chunk else {"error": "Chunk not found"}

    else:
        return {"error": f"Unknown tool: {name}"}


def _format_search_results(results: List[Dict]) -> Dict:
    """Make results LLM-friendly: trim long text, keep key fields."""
    formatted = []
    for r in results:
        formatted.append({
            "id":        r.get("id", ""),
            "source":    r.get("source", ""),
            "level":     r.get("level", ""),
            "timestamp": r.get("timestamp", ""),
            "text":      r.get("text", "")[:800],   # cap at 800 chars
            "score":     r.get("score", 0),
        })
    return {"count": len(formatted), "results": formatted}
