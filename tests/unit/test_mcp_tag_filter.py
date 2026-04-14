"""Unit tests for the TagFilter Transform (P5.7).

Covers:
  - Denylist-only: tagged tools are hidden, untagged visible.
  - Allowlist-only: only allowlisted tools are visible.
  - Overlap precedence: deny wins over allow.
  - Unknown-tag strict mode: raises UnknownTagError.
  - Unknown-tag non-strict mode: logs warning, does not raise.
  - Before/after parity: same deny_tags as legacy .disable(tags=...) yields
    identical exposed tool set.
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from fastmcp import FastMCP

from src.mcp.tag_filter import TagFilter, UnknownTagError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_server(name: str = "test") -> FastMCP:
    """Return a fresh FastMCP server with a standard tool set.

    Tools:
      - tool_public (tags: {"public"})
      - tool_hidden (tags: {"mcp_exclude"})
      - tool_overlap (tags: {"public", "mcp_exclude"})
      - tool_untagged (no tags)
    """
    server = FastMCP(name)

    @server.tool(tags={"public"})
    def tool_public(x: int) -> int:
        return x

    @server.tool(tags={"mcp_exclude"})
    def tool_hidden(x: int) -> int:
        return x

    @server.tool(tags={"public", "mcp_exclude"})
    def tool_overlap(x: int) -> int:
        return x

    @server.tool()
    def tool_untagged(x: int) -> int:
        return x

    return server


def _tool_names(server: FastMCP) -> set[str]:
    """Synchronously fetch the set of visible tool names from *server*."""
    return {t.name for t in asyncio.get_event_loop().run_until_complete(server.list_tools())}


# ---------------------------------------------------------------------------
# Denylist tests
# ---------------------------------------------------------------------------


class TestTagFilterDenylist:
    def test_deny_mcp_exclude_hides_tagged_tools(self):
        server = _build_server("deny-1")
        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(server)
        visible = _tool_names(server)
        assert "tool_hidden" not in visible
        assert "tool_overlap" not in visible

    def test_deny_mcp_exclude_keeps_untagged_tools(self):
        server = _build_server("deny-2")
        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(server)
        visible = _tool_names(server)
        assert "tool_public" in visible
        assert "tool_untagged" in visible

    def test_deny_empty_set_does_not_hide_anything(self):
        server = _build_server("deny-3")
        TagFilter(deny_tags=set()).apply_to_server(server)
        visible = _tool_names(server)
        assert visible == {"tool_public", "tool_hidden", "tool_overlap", "tool_untagged"}

    def test_deny_multiple_tags_hides_union(self):
        server = FastMCP("deny-4")

        @server.tool(tags={"alpha"})
        def ta(x: int) -> int:
            return x

        @server.tool(tags={"beta"})
        def tb(x: int) -> int:
            return x

        @server.tool(tags={"gamma"})
        def tc(x: int) -> int:
            return x

        TagFilter(deny_tags={"alpha", "beta"}).apply_to_server(server)
        visible = _tool_names(server)
        assert visible == {"tc"}


# ---------------------------------------------------------------------------
# Allowlist tests
# ---------------------------------------------------------------------------


class TestTagFilterAllowlist:
    def test_allow_public_shows_only_public(self):
        server = _build_server("allow-1")
        TagFilter(allow_tags={"public"}).apply_to_server(server)
        visible = _tool_names(server)
        # tool_overlap also carries "public" so it should appear
        assert "tool_public" in visible
        assert "tool_overlap" in visible

    def test_allow_public_hides_unallowed_tools(self):
        server = _build_server("allow-2")
        TagFilter(allow_tags={"public"}).apply_to_server(server)
        visible = _tool_names(server)
        assert "tool_hidden" not in visible
        assert "tool_untagged" not in visible

    def test_allow_empty_set_shows_everything(self):
        """Empty allow_tags means no allowlist — all tools remain visible."""
        server = _build_server("allow-3")
        TagFilter(allow_tags=set()).apply_to_server(server)
        visible = _tool_names(server)
        assert visible == {"tool_public", "tool_hidden", "tool_overlap", "tool_untagged"}


# ---------------------------------------------------------------------------
# Overlap precedence: deny beats allow
# ---------------------------------------------------------------------------


class TestTagFilterOverlapPrecedence:
    def test_deny_wins_over_allow_for_overlap_tool(self):
        """A tool with both an allow-tag and a deny-tag must be hidden."""
        server = _build_server("overlap-1")
        TagFilter(
            deny_tags={"mcp_exclude"},
            allow_tags={"public"},
        ).apply_to_server(server)
        visible = _tool_names(server)
        # tool_overlap has {"public", "mcp_exclude"}: deny must win
        assert "tool_overlap" not in visible

    def test_deny_allow_combo_correct_set(self):
        server = _build_server("overlap-2")
        TagFilter(
            deny_tags={"mcp_exclude"},
            allow_tags={"public"},
        ).apply_to_server(server)
        visible = _tool_names(server)
        # Only tool_public survives (public + not denied)
        assert visible == {"tool_public"}


# ---------------------------------------------------------------------------
# Unknown tag / strict mode
# ---------------------------------------------------------------------------


class TestTagFilterStrictMode:
    def test_strict_true_raises_on_unknown_deny_tag(self):
        server = FastMCP("strict-1")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        with pytest.raises(UnknownTagError, match="typo_deny"):
            TagFilter(deny_tags={"typo_deny"}, strict=True).apply_to_server(server)

    def test_strict_true_raises_on_unknown_allow_tag(self):
        server = FastMCP("strict-2")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        with pytest.raises(UnknownTagError, match="typo_allow"):
            TagFilter(allow_tags={"typo_allow"}, strict=True).apply_to_server(server)

    def test_strict_false_does_not_raise_on_unknown_tag(self):
        server = FastMCP("strict-3")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        # Must not raise — should only log a warning
        TagFilter(deny_tags={"nonexistent_tag"}, strict=False).apply_to_server(server)

    def test_strict_false_logs_warning_on_unknown_tag(self, caplog):
        server = FastMCP("strict-4")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        with caplog.at_level(logging.WARNING):
            TagFilter(deny_tags={"nonexistent_tag"}, strict=False).apply_to_server(server)

        assert any("nonexistent_tag" in record.message for record in caplog.records) or any(
            "nonexistent_tag" in str(record.__dict__) for record in caplog.records
        )

    def test_strict_true_does_not_raise_when_all_tags_known(self):
        server = FastMCP("strict-5")

        @server.tool(tags={"mcp_exclude"})
        def hidden(x: int) -> int:
            return x

        # Should not raise — tag exists
        TagFilter(deny_tags={"mcp_exclude"}, strict=True).apply_to_server(server)


# ---------------------------------------------------------------------------
# Before/after parity: TagFilter(deny_tags={"mcp_exclude"}) must expose the
# same tool set as the legacy _mcp_server.disable(tags={"mcp_exclude"}).
# ---------------------------------------------------------------------------


class TestTagFilterBeforeAfterParity:
    def test_parity_with_legacy_disable_call(self):
        """Both paths must produce an identical exposed-tool set."""
        # --- Legacy path ---
        legacy_server = _build_server("legacy")
        legacy_server.disable(tags={"mcp_exclude"})
        legacy_visible = _tool_names(legacy_server)

        # --- New TagFilter path ---
        new_server = _build_server("new")
        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(new_server)
        new_visible = _tool_names(new_server)

        assert new_visible == legacy_visible, (
            f"Tool sets diverged!\n"
            f"  legacy .disable(): {legacy_visible}\n"
            f"  TagFilter:         {new_visible}"
        )

    def test_parity_hidden_tools_match(self):
        """Verify the hidden set is identical too (not just the visible set)."""
        all_tools = {"tool_public", "tool_hidden", "tool_overlap", "tool_untagged"}

        legacy_server = _build_server("legacy2")
        legacy_server.disable(tags={"mcp_exclude"})
        legacy_hidden = all_tools - _tool_names(legacy_server)

        new_server = _build_server("new2")
        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(new_server)
        new_hidden = all_tools - _tool_names(new_server)

        assert new_hidden == legacy_hidden, (
            f"Hidden sets diverged!\n"
            f"  legacy: {legacy_hidden}\n"
            f"  new:    {new_hidden}"
        )
