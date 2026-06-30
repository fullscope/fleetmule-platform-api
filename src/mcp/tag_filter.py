"""TagFilter Transform — declarative tag-based tool visibility for FastMCP.

Replaces the ad-hoc ``_mcp_server.disable(tags=...)`` call with a composable,
testable Transform that can be wired to settings-driven allow/deny lists.

Semantics (in priority order):
  1. Denylist wins over allowlist: a tag in ``deny_tags`` always hides the
     component, even if it is also present in ``allow_tags``.
  2. If an allowlist is provided (non-empty ``allow_tags``) OR if
     ``allow_tag_prefixes`` is non-empty, only components whose tags intersect
     the allowlist or match any allowed prefix are visible — all others are
     hidden.
  3. If no allowlist and no prefix list is provided, components are visible by
     default unless a deny-tag matches.

Prefix-aware allowlist (``allow_tag_prefixes``):
  Used to expose only tools whose tags start with a given prefix, e.g.
  ``allow_tag_prefixes={"agent:"}`` exposes any tool tagged ``agent:hiring``,
  ``agent:fleet``, etc. without enumerating each domain.  This is the mechanism
  used by the production MCP server wiring (A1 change) to limit exposure to
  ``agent:*``-tagged tools only.

Strict mode (``MCP_TAGFILTER_STRICT``):
  When ``strict=True``, :func:`apply_to_server` verifies that every configured
  tag in ``deny_tags`` and ``allow_tags`` matches at least one registered tool.
  An unmatched tag raises :class:`UnknownTagError` (fail-fast on typos).
  When ``strict=False`` (default) it logs a warning instead.
  Note: ``allow_tag_prefixes`` are NOT validated in strict mode (they are
  prefix patterns, not exact tags).
"""

from __future__ import annotations

import asyncio
import concurrent.futures

import structlog
from fastmcp import FastMCP
from fastmcp.server.transforms import Transform, Visibility

logger = structlog.get_logger(__name__)


def _list_tools_sync(server: FastMCP) -> list:
    """Run ``server.list_tools()`` synchronously without touching the caller's event loop.

    ``apply_to_server()`` is called at import time and from synchronous
    contexts (no running loop).  However, test harnesses and some embedding
    patterns may have a loop running or may expect the current-thread's default
    event loop to remain intact after the call.

    To avoid both scenarios we always spin up a *dedicated* event loop inside a
    worker thread.  This guarantees:

    * No conflict with a running loop on the caller's thread.
    * The main-thread's default event loop policy is never modified or closed,
      so code that subsequently calls ``asyncio.get_event_loop()`` still works.
    """

    def _run_in_thread() -> list:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(server.list_tools())
        finally:
            loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_in_thread)
        return future.result()


class UnknownTagError(ValueError):
    """Raised when a configured tag does not match any registered MCP tool."""


class TagFilter(Transform):
    """Composable Transform that applies allowlist and denylist tag filtering.

    Parameters
    ----------
    deny_tags:
        Components whose tags intersect this set are hidden.  Takes priority
        over ``allow_tags`` and ``allow_tag_prefixes``.  Equivalent to the
        previous ``server.disable(tags=deny_tags)`` call.
    allow_tags:
        When non-empty, only components whose tags intersect this set are
        visible (denylist still takes precedence).  An empty set means
        "no allowlist — default to visible".
    allow_tag_prefixes:
        When non-empty, any component whose tags include at least one tag that
        starts with any of these prefixes is visible.  Combined with
        ``allow_tags`` using OR logic.  Example: ``{"agent:"}`` exposes all
        tools tagged ``agent:hiring``, ``agent:fleet``, etc.
    strict:
        When ``True``, :meth:`apply_to_server` fails if any configured tag
        in ``deny_tags``/``allow_tags`` has zero matching tools.  When
        ``False`` (default), a warning is logged instead.

    Examples
    --------
    Preserve existing behaviour (hide tools tagged ``mcp_exclude``):

    .. code-block:: python

        tag_filter = TagFilter(deny_tags={"mcp_exclude"})
        tag_filter.apply_to_server(server)

    Allowlist-only (only expose tools tagged ``mcp_public``):

    .. code-block:: python

        tag_filter = TagFilter(allow_tags={"mcp_public"})
        tag_filter.apply_to_server(server)

    Agent-prefix allowlist (expose only agent:* tools — production wiring):

    .. code-block:: python

        tag_filter = TagFilter(allow_tag_prefixes={"agent:"})
        tag_filter.apply_to_server(server)
    """

    def __init__(
        self,
        *,
        deny_tags: set[str] | None = None,
        allow_tags: set[str] | None = None,
        allow_tag_prefixes: set[str] | None = None,
        strict: bool = False,
    ) -> None:
        self.deny_tags: set[str] = set(deny_tags or set())
        self.allow_tags: set[str] = set(allow_tags or set())
        self.allow_tag_prefixes: set[str] = set(allow_tag_prefixes or set())
        self.strict = strict

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply_to_server(self, server: FastMCP) -> None:
        """Validate tags against registered tools, then install transforms.

        Must be called *after* all tools have been registered on *server* so
        that the tag-existence check has a complete view of the tool registry.

        Parameters
        ----------
        server:
            The ``FastMCP`` instance to configure.

        Raises
        ------
        UnknownTagError
            If ``strict=True`` and any configured tag has no matching tool.
        """
        self._validate_tags(server)
        self._install_transforms(server)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_all_tool_tags(self, server: FastMCP) -> set[str]:
        """Synchronously collect the union of all tool tags from *server*.

        Uses the public async ``server.list_tools()`` API so that it works for
        both decorator-registered servers and ``FastMCP.from_fastapi(...)``
        servers (which store tools in an ``OpenAPIProvider``, not
        ``local_provider._components``).

        The coroutine is driven to completion synchronously via
        ``_list_tools_sync()``.  On failure the method returns an empty set and
        logs ``mcp.tagfilter.provider_introspection_failed`` so that callers
        degrade gracefully rather than crashing at import time.
        """
        all_tags: set[str] = set()
        try:
            tools = _list_tools_sync(server)
            for tool in tools:
                if tool.tags:
                    all_tags.update(tool.tags)
        except Exception:
            logger.warning(
                "mcp.tagfilter.provider_introspection_failed",
                reason="list_tools() failed; skipping tag validation",
            )
        return all_tags

    def _validate_tags(self, server: FastMCP) -> None:
        """Warn (or raise) if any configured exact tag matches zero tools."""
        all_tool_tags = self._collect_all_tool_tags(server)
        if not all_tool_tags:
            # No tools registered yet or introspection not possible — skip.
            return

        # Only validate exact tags (deny_tags + allow_tags), not prefixes.
        configured_tags = self.deny_tags | self.allow_tags
        unknown = configured_tags - all_tool_tags
        if not unknown:
            return

        msg = (
            f"TagFilter: the following configured tags match no registered tool: "
            f"{unknown!r}. Check for typos."
        )
        if self.strict:
            raise UnknownTagError(msg)
        logger.warning("mcp.tagfilter.unknown_tags", unknown_tags=unknown)

    def _tag_matches_any_prefix(self, tag: str) -> bool:
        """Return True if *tag* starts with any of the allowed prefixes."""
        return any(tag.startswith(prefix) for prefix in self.allow_tag_prefixes)

    def _collect_prefix_matched_tags(self, server: FastMCP) -> set[str]:
        """Collect all tool tags from *server* that match any allowed prefix.

        Used to build a concrete allow-set from the prefix patterns so that
        the existing Visibility(tags=...) transform mechanism can be reused
        without changes to FastMCP internals.
        """
        all_tags = self._collect_all_tool_tags(server)
        return {t for t in all_tags if self._tag_matches_any_prefix(t)}

    def _install_transforms(self, server: FastMCP) -> None:
        """Add ``Visibility`` transforms to the server.

        Transform order (later transforms override earlier ones in FastMCP):
          1. If allowlist (exact or prefix) is set: disable everything, then
             re-enable components matching exact allow_tags or allow_tag_prefixes.
          2. Disable deny_tags (always applied; overrides step 1 re-enables).

        Important: prefix-matched tags must be collected BEFORE any Visibility
        transform is added to the server.  ``server.list_tools()`` (used by
        ``_collect_prefix_matched_tags`` → ``_collect_all_tool_tags``) respects
        installed transforms, so adding ``Visibility(False, match_all=True)``
        first would cause a second ``list_tools()`` call to return an empty list.
        """
        has_allowlist = bool(self.allow_tags) or bool(self.allow_tag_prefixes)

        # Pre-compute prefix-matched tags before any transforms are installed so
        # that server.list_tools() still returns the full unfiltered tool list.
        prefix_matched: set[str] = set()
        if has_allowlist and self.allow_tag_prefixes:
            prefix_matched = self._collect_prefix_matched_tags(server)
            if not prefix_matched:
                logger.warning(
                    "mcp.tagfilter.no_prefix_matched_tags",
                    prefixes=sorted(self.allow_tag_prefixes),
                    reason="No registered tool tags match any allowed prefix",
                )

        if has_allowlist:
            # Step 1a: hide everything.
            server.add_transform(Visibility(False, match_all=True))

            # Step 1b: reveal components that carry an exact allow-tag.
            if self.allow_tags:
                server.add_transform(Visibility(True, tags=self.allow_tags))

            # Step 1c: reveal components that carry a prefix-matched tag.
            if prefix_matched:
                server.add_transform(Visibility(True, tags=prefix_matched))

        if self.deny_tags:
            # Step 2: deny-tags are hidden regardless of allowlist.
            server.add_transform(Visibility(False, tags=self.deny_tags))
