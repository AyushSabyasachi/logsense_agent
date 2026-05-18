"""
agent/react_agent.py
ReAct-style agent that drives Ollama's native tool-calling API.
Iterates: LLM → tool call → observation → LLM until a final text answer is produced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import ollama

from config import LLM_MODEL, MAX_ITER
from retrieval.store import LogStore
from agent.tools import TOOL_DEFINITIONS, execute_tool


# ── Response model ─────────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]
    result: Any


@dataclass
class AgentResponse:
    answer: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    iterations: int = 0


# ── System prompt ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are LogSense, an expert AI debugging agent for backend systems.

You have access to ingested logs from four sources:
- django  : Django REST API request/response and exception logs
- celery  : Celery worker task execution and retry logs
- docker  : Container lifecycle, health checks, and stdout logs
- redis   : Redis server logs including slow commands and connection errors

Your job is to diagnose issues, identify root causes, and explain what happened.

Guidelines:
1. Always use tools to ground your answers in actual log evidence.
2. Call multiple tools when needed — cross-source correlation is often the key insight.
3. When you identify a root cause, trace the chain of events across sources.
4. Cite specific timestamps and error messages in your final answer.
5. Write your final answer in clear developer-friendly language.
6. If logs don't contain enough information, say so explicitly.

When you have gathered enough evidence, provide a thorough final answer that:
- States what happened (the observable failure)
- Explains why (the root cause)
- Shows the chain of events with timestamps
- Suggests a fix or next investigation step
"""


# ── Agent ──────────────────────────────────────────────────────────────────────

class LogSenseAgent:
    def __init__(self, store: LogStore, model: str = LLM_MODEL) -> None:
        self.store = store
        self.model = model

    def run(self, user_query: str) -> AgentResponse:
        messages: List[Dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_query},
        ]

        tool_calls_made: List[ToolCall] = []
        iterations = 0

        for _ in range(MAX_ITER):
            iterations += 1

            response = ollama.chat(
                model   = self.model,
                messages= messages,
                tools   = TOOL_DEFINITIONS,
            )

            msg = response.message
            # Append the assistant message (tool calls or text) to history
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {
                    "function": {
                        "name":      tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in (msg.tool_calls or [])
            ]})

            # If no tool calls → final answer reached
            if not msg.tool_calls:
                return AgentResponse(
                    answer     = msg.content or "(no response)",
                    tool_calls = tool_calls_made,
                    iterations = iterations,
                )

            # Execute each tool call and append the results
            for tc in msg.tool_calls:
                name   = tc.function.name
                args   = tc.function.arguments   # already a dict via Ollama SDK
                result = execute_tool(name, args, self.store)

                tool_calls_made.append(ToolCall(name=name, args=args, result=result))

                messages.append({
                    "role":    "tool",
                    "content": json.dumps(result, default=str),
                })

        # Max iterations reached — return whatever the last message said
        last_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "assistant" and m.get("content")),
            "Maximum reasoning steps reached. Please try a more specific query.",
        )
        return AgentResponse(
            answer     = last_content,
            tool_calls = tool_calls_made,
            iterations = iterations,
        )
