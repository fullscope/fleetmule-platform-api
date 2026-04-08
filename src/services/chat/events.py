"""ChatEvent — the unit of data streamed over SSE from the chat endpoint."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


class ChatEvent(BaseModel):
    """A single server-sent event from the chat streaming endpoint.

    Types:
        delta      — a text chunk from the LLM (data.text: str)
        tool_call  — the orchestrator is calling a tool (data.name, data.args)
        tool_result— a tool returned (data.name, data.result)
        done       — final event, carries message_id + usage stats
        error      — an error occurred (data.message: str — user-facing)
    """

    type: Literal["delta", "tool_call", "tool_result", "done", "error"]
    data: dict[str, Any]
