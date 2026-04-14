"""TagFilter Transform — declarative tag-based tool visibility for FastMCP.

Replaces the ad-hoc ``_mcp_server.disable(tags=...)`` call with a composable,
testable Transform that can be wired to settings-driven allow/deny lists.

Semantics (in priority order):
  1. Denylist wins over allowlist: a tag in ``deny_tags`` always hides the
     component, even if it is also present in ``allow_tags``.
  2. If an allowlist is provided (non-empty ``allow_tags``), only components
     whose tags intersect the allowlist are visible — all others are hidden.
  3. If no allowlist is provided, components are visible by default unless a
     deny-tag matches.

Strict mode (``MCP_TAGFILTER_STRICT``):
  When ``strict=True``, :func:`apply_to_server` verifies that every configured
  tag in ``deny_tags`` and ``allow_tags`` matches at least one registered tool.
  An unmatched tag raises :class:`UnknownTagError` (fail-fast on typos).
  When ``strict=False`` (default) it logs a warning instead.
"""

from __future__ import annotations

import structlog
from fastmcp import FastMCP
from fastmcp.server.transforms import Transform, Visibility

logger = structlog.get_logger(__name__)


class UnknownTagError(ValueError):
    """Raised when a configured tag does not match any registered MCP tool."""


class TagFilter(Transform):
    """Composable Transform that applies allowlist and denylist tag filtering.

    Parameters
    ----------
    deny_tags:
        Components whose tags intersect this set are hidden.  Takes priority
        over ``allow_tags``.  Equivalent to the previous
        ``server.disable(tags=deny_tags)`` call.
    allow_tags:
        When non-empty, only components whose tags intersect this set are
        visible (denylist still takes precedence).  An empty set means
        "no allowlist — default to visible".
    strict:
        When ``True``, :meth:`apply_to_server` fails if any configured tag
        has zero matching tools.  When ``False`` (default), a warning is
        logged instead.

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
    """

    def __init__(
        self,
        *,
        deny_tags: set[str] | None = None,
        allow_tags: set[str] | None = None,
        strict: bool = False,
    ) -> None:
        self.deny_tags: set[str] = set(deny_tags or set())
        self.allow_tags: set[str] = set(allow_tags or set())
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

        FastMCP's ``list_tools()`` is async, but the tool objects are stored
        synchronously on the local provider's ``_components`` dict and are
        accessible without an event loop.  We reach into the provider to avoid
        spinning up an async context just for validation.
        """
        all_tags: set[str] = set()
        try:
            provider = server.local_provider
            # _components keys are "tool:<name>@[version]"; values are Tool objects.
            components = provider._components  # type: ignore[attr-defined]
            for component in components.values():
                if component.tags:
                    all_tags.update(component.tags)
        except AttributeError:
            # If FastMCP internals change, fall back gracefully.
            logger.warning(
                "mcp.tagfilter.provider_introspection_failed",
                reason="Cannot access local_provider._components; skipping tag validation",
            )
        return all_tags

    def _validate_tags(self, server: FastMCP) -> None:
        """Warn (or raise) if any configured tag matches zero tools."""
        all_tool_tags = self._collect_all_tool_tags(server)
        if not all_tool_tags:
            # No tools registered yet or introspection not possible — skip.
            return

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

    def _install_transforms(self, server: FastMCP) -> None:
        """Add ``Visibility`` transforms to the server.

        Transform order (later transforms override earlier ones in FastMCP):
          1. If allowlist is set: disable everything, then re-enable allowlist.
          2. Disable deny_tags (always applied; overrides step 1 re-enables).
        """
        if self.allow_tags:
            # Step 1a: hide everything.
            server.add_transform(Visibility(False, match_all=True))
            # Step 1b: reveal components that carry an allow-tag.
            server.add_transform(Visibility(True, tags=self.allow_tags))

        if self.deny_tags:
            # Step 2: deny-tags are hidden regardless of allowlist.
            server.add_transform(Visibility(False, tags=self.deny_tags))
