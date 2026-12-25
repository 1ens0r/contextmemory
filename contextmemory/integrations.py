"""Zero-dependency plug-and-play integrations for agent frameworks & editors.

Provides drop-in helpers for:
* OpenAI / Ollama / Anthropic-style function calling (:func:`openai_tools`,
  :func:`handle_tool_call`)
* System-prompt / RAG context injection (:func:`memory_context`)
* MCP client JSON config generation (:func:`mcp_config_snippet`) for Claude
  Code, Cursor, OpenCode, Windsurf, and Cline.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .api import MemoryClient
from .engine.memory import format_evidence
from .eval.protocol import Session, Turn


def openai_tools() -> list[dict[str, Any]]:
    """OpenAI/Ollama-compatible function-calling tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": "memory",
                "description": "Save a durable fact or preference to long-term memory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "The fact or message to remember.",
                        },
                        "subject": {"type": "string"},
                        "predicate": {"type": "string"},
                        "object": {"type": "string"},
                    },
                    "required": ["content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "recall",
                "description": "Retrieve relevant memories for a query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 6},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "profile",
                "description": "Fetch durable static and recent dynamic user facts.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "timeline",
                "description": "Show how a subject/predicate fact evolved over time.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "predicate": {"type": "string"},
                    },
                    "required": ["subject", "predicate"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "forget",
                "description": "Remove a memory cell by its numeric id.",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                },
            },
        },
    ]


def handle_tool_call(
    client: MemoryClient,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> str:
    """Execute one ContextMemory tool call against ``client``."""
    args = arguments or {}
    if name == "memory":
        content = str(args.get("content", "")).strip()
        if not content:
            return "error: content is required"
        subject = str(args.get("subject", "") or "").strip()
        predicate = str(args.get("predicate", "") or "").strip()
        obj = str(args.get("object", "") or "").strip()
        if subject and predicate:
            cid = client.add(
                content, subject=subject, predicate=predicate, object=obj
            )
            return f"stored memory [{cid}] ({subject}/{predicate})"
        rep = client.session(
            Session(
                session_id=f"tool-{int(datetime.now(UTC).timestamp() * 1000)}",
                timestamp=datetime.now(UTC),
                turns=[Turn(role="user", content=content)],
            )
        )
        return (
            f"stored {rep.cells} cell(s) "
            f"({rep.new_cells} new, {rep.dup_cells} duplicate)"
        )

    if name == "recall":
        query = str(args.get("query", "")).strip()
        top_k = max(1, min(32, int(args.get("top_k", 6))))
        report = client.recall(query, top_k=top_k)
        if not report.hits:
            return "no memories found"
        return "\n".join(f"- [{h.cell_id}] {h.text}" for h in report.hits)

    if name == "profile":
        prof = client.profile()
        lines: list[str] = ["static (durable):"]
        lines.extend(f"- [{h.cell_id}] {h.text}" for h in prof.static_facts[:10])
        lines.append("dynamic (recent):")
        lines.extend(f"- [{h.cell_id}] {h.text}" for h in prof.dynamic_facts[:10])
        return "profile is empty" if len(lines) == 2 else "\n".join(lines)

    if name == "timeline":
        subj = str(args.get("subject", "")).strip()
        pred = str(args.get("predicate", "")).strip()
        if not subj or not pred:
            return "timeline requires subject and predicate"
        chain = client.timeline(subj, pred)
        if not chain:
            return f"no history for {subj}/{pred}"
        proj = client.projection(subj, pred)
        active_id = proj.active_cell if proj else 0
        lines = [f"{subj}/{pred} ({len(chain)} versions):"]
        for h in chain:
            tag = "current" if h.cell_id == active_id else "past"
            lines.append(f"- [{h.cell_id} | {tag}] {h.text}")
        return "\n".join(lines)

    if name == "forget":
        try:
            mid = int(args.get("id", 0))
        except (TypeError, ValueError):
            return "forget requires an integer id"
        if mid <= 0:
            return "forget requires a positive id"
        return (
            f"forgot memory {mid}"
            if client.forget(mid)
            else f"memory {mid} not found"
        )

    raise ValueError(f"unknown ContextMemory tool: {name}")


def memory_context(
    client: MemoryClient,
    query: str,
    *,
    top_k: int = 6,
    token_budget: int = 512,
    question_date: datetime | None = None,
) -> str:
    """Return a compact ``<memory>`` block ready to inject into any prompt."""
    report = client.recall(
        query,
        question_date=question_date,
        top_k=top_k,
        token_budget=token_budget,
    )
    if not report.pack or not report.pack.items:
        return ""
    body = format_evidence(report.pack)
    return f"<memory>\n{body}\n</memory>"


def mcp_config_snippet(
    container: str = "brain",
    project_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a drop-in ``mcpServers`` JSON snippet for MCP clients."""
    if project_path is not None:
        args = [
            "run",
            "--project",
            str(Path(project_path).resolve()),
            "contextmemory",
            "mcp",
            "--container",
            container,
        ]
        command = "uv"
    else:
        command = "contextmemory"
        args = ["mcp", "--container", container]
    return {
        "mcpServers": {
            "contextmemory": {
                "command": command,
                "args": args,
            }
        }
    }


__all__ = [
    "handle_tool_call",
    "mcp_config_snippet",
    "memory_context",
    "openai_tools",
]
