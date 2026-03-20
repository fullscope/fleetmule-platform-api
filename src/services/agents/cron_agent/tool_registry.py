"""Registry mapping tool name strings to actual async functions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolDefinition:
    name: str
    description: str
    function: Callable
    category: str  # "data" | "output"


TOOL_REGISTRY: dict[str, ToolDefinition] = {}


def register_tool(name: str, description: str, category: str = "data"):
    """Decorator to register a tool function."""

    def wrapper(fn: Callable) -> Callable:
        TOOL_REGISTRY[name] = ToolDefinition(
            name=name, description=description, function=fn, category=category
        )
        return fn

    return wrapper


def get_tools_by_names(names: list[str]) -> list[Callable]:
    """Resolve tool name strings to actual functions."""
    tools = []
    for name in names:
        if name not in TOOL_REGISTRY:
            raise ValueError(f"Unknown tool: {name}")
        tools.append(TOOL_REGISTRY[name].function)
    return tools


def get_available_tools() -> list[dict[str, Any]]:
    """Return metadata for all available tools (for API response)."""
    return [
        {"name": t.name, "description": t.description, "category": t.category}
        for t in TOOL_REGISTRY.values()
    ]
