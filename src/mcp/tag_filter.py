"""Declarative tag-based tool visibility for FastMCP.

``TagFilter`` is a composable Transform: it hides every tool by default and
then re-reveals the ones that match ``allow_tags`` (exact) or start with
one of the ``allow_tag_prefixes``. If neither is set, no filtering happens.

Strict mode (``strict=True``) raises :class:`UnknownTagError` at apply time
when an entry in ``allow_tags`` does not match any registered tool — a
fail-fast guard against typos in configured tag names. Prefixes are not
validated (they are patterns, not exact tags).
"""

from __future__ import annotations

import asyncio
import concurrent.futures

import structlog
from fastmcp import FastMCP
from fastmcp.server.transforms import Transform, Visibility

logger = structlog.get_logger(__name__)


def _list_tools_sync(server: FastMCP) -> list:
    """Return ``server.list_tools()`` synchronously.

    Always drives the coroutine on a fresh loop inside a worker thread so
    the caller's default event loop is never modified or closed — the
    method is called at import time from sync contexts and must not
    disturb any loop the caller may later create.
    """

    def _run_in_thread() -> list:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(server.list_tools())
        finally:
            loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run_in_thread).result()


class UnknownTagError(ValueError):
    """Raised when a configured tag does not match any registered MCP tool."""


class TagFilter(Transform):
    """Hide every tool, then re-reveal those matching ``allow_tags`` / prefixes.

    Parameters
    ----------
    allow_tags:
        Exact allowlist. Empty set means "no exact allowlist".
    allow_tag_prefixes:
        Prefix allowlist. Any tool with at least one tag starting with one
        of these prefixes is exposed. Combined with ``allow_tags`` via OR.
    strict:
        When True, apply-time typos in ``allow_tags`` raise
        :class:`UnknownTagError` instead of logging a warning.
    """

    def __init__(
        self,
        *,
        allow_tags: set[str] | None = None,
        allow_tag_prefixes: set[str] | None = None,
        strict: bool = False,
    ) -> None:
        self.allow_tags: set[str] = set(allow_tags or set())
        self.allow_tag_prefixes: set[str] = set(allow_tag_prefixes or set())
        self.strict = strict

    def apply_to_server(self, server: FastMCP) -> None:
        """Validate configured tags against *server*, then install transforms.

        Call *after* every tool has been registered, so the existence check
        sees the complete tool registry.
        """
        self._validate_tags(server)
        self._install_transforms(server)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_all_tool_tags(self, server: FastMCP) -> set[str]:
        """Return the union of all tags across every registered tool.

        Uses the public ``list_tools()`` API rather than reaching into
        ``local_provider._components`` so it also works for servers built
        via ``FastMCP.from_fastapi(...)``, which stores tools in an
        ``OpenAPIProvider`` instead. Introspection failures degrade to
        an empty set so callers do not crash at import time.
        """
        try:
            tools = _list_tools_sync(server)
        except Exception:
            logger.warning(
                "mcp.tagfilter.provider_introspection_failed",
                reason="list_tools() failed; skipping tag validation",
            )
            return set()
        return {tag for tool in tools if tool.tags for tag in tool.tags}

    def _validate_tags(self, server: FastMCP) -> None:
        all_tool_tags = self._collect_all_tool_tags(server)
        if not all_tool_tags:
            # No tools registered yet or introspection unavailable — skip.
            return
        unknown = self.allow_tags - all_tool_tags
        if not unknown:
            return

        msg = (
            f"TagFilter: the following configured tags match no registered tool: "
            f"{unknown!r}. Check for typos."
        )
        if self.strict:
            raise UnknownTagError(msg)
        logger.warning("mcp.tagfilter.unknown_tags", unknown_tags=unknown)

    def _collect_prefix_matched_tags(self, server: FastMCP) -> set[str]:
        """Return every registered tool tag that matches an allowed prefix.

        The result feeds a ``Visibility(True, tags=...)`` transform, so the
        existing exact-match transform can also express prefix allowlists
        without a FastMCP-internals change.
        """
        return {
            tag
            for tag in self._collect_all_tool_tags(server)
            if any(tag.startswith(p) for p in self.allow_tag_prefixes)
        }

    def _install_transforms(self, server: FastMCP) -> None:
        has_allowlist = bool(self.allow_tags) or bool(self.allow_tag_prefixes)
        if not has_allowlist:
            return

        # Prefix-matched tags are collected before adding any Visibility
        # transform: server.list_tools() respects installed transforms, so
        # collecting after "hide everything" would see an empty tool list.
        prefix_matched: set[str] = set()
        if self.allow_tag_prefixes:
            prefix_matched = self._collect_prefix_matched_tags(server)
            if not prefix_matched:
                logger.warning(
                    "mcp.tagfilter.no_prefix_matched_tags",
                    prefixes=sorted(self.allow_tag_prefixes),
                    reason="No registered tool tags match any allowed prefix",
                )

        server.add_transform(Visibility(False, match_all=True))
        if self.allow_tags:
            server.add_transform(Visibility(True, tags=self.allow_tags))
        if prefix_matched:
            server.add_transform(Visibility(True, tags=prefix_matched))
