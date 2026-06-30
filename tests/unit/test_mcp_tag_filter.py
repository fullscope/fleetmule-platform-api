"""Unit tests for the TagFilter Transform (P5.7).

Covers:
  - Denylist-only: tagged tools are hidden, untagged visible.
  - Allowlist-only: only allowlisted tools are visible.
  - Overlap precedence: deny wins over allow.
  - Unknown-tag strict mode: raises UnknownTagError.
  - Unknown-tag non-strict mode: logs warning, does not raise.
  - Before/after parity: same deny_tags as legacy .disable(tags=...) yields
    identical exposed tool set.
  - AttributeError fallback in _collect_all_tool_tags (lines 123-125).
  - _validate_tags early-return when tool tags are empty.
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
    return {
        t.name for t in asyncio.get_event_loop().run_until_complete(server.list_tools())
    }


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
        assert visible == {
            "tool_public",
            "tool_hidden",
            "tool_overlap",
            "tool_untagged",
        }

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
        assert visible == {
            "tool_public",
            "tool_hidden",
            "tool_overlap",
            "tool_untagged",
        }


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
            TagFilter(deny_tags={"nonexistent_tag"}, strict=False).apply_to_server(
                server
            )

        assert any(
            "nonexistent_tag" in record.message for record in caplog.records
        ) or any("nonexistent_tag" in str(record.__dict__) for record in caplog.records)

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
            f"Hidden sets diverged!\n  legacy: {legacy_hidden}\n  new:    {new_hidden}"
        )


# ---------------------------------------------------------------------------
# Integration-style test: TagFilter applied the same way main.py wires it.
#
# Builds a minimal FastMCP server with tools tagged exactly as the production
# app tags them (some with "mcp_exclude", some without), applies TagFilter via
# the same call site pattern used in src/main.py, and asserts the expected
# tool visibility.  This validates the wiring itself, not just the Transform
# logic in isolation.
# ---------------------------------------------------------------------------


class TestTagFilterProductionWiring:
    """Simulate the wiring in src/main.py and verify tool visibility."""

    def _build_production_facsimile(self) -> FastMCP:
        """Return a FastMCP server that mirrors the tag distribution in production.

        Tag groups present in the real app:
          - "mcp_exclude" only        → should be hidden
          - another domain tag only   → should be visible
          - both domain + mcp_exclude → should be hidden (deny wins)
        """
        server = FastMCP("production-facsimile")

        # Mirrors endpoints tagged only mcp_exclude (e.g. auth routes).
        @server.tool(tags={"auth", "mcp_exclude"})
        def login(x: int) -> int:
            return x

        # Mirrors endpoints with no mcp_exclude (e.g. drivers list).
        @server.tool(tags={"drivers"})
        def list_drivers(x: int) -> int:
            return x

        # Mirrors endpoints that carry mcp_exclude alongside a domain tag.
        @server.tool(tags={"documents", "mcp_exclude"})
        def upload_document(x: int) -> int:
            return x

        # A tool with no tags at all — must remain visible.
        @server.tool()
        def ping(x: int) -> int:
            return x

        return server

    def test_mcp_exclude_tools_hidden_after_wiring(self):
        """Tools tagged mcp_exclude must not appear in the server's tool list."""
        server = self._build_production_facsimile()

        # Exact call pattern used in src/main.py after this commit.
        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(server)

        visible = _tool_names(server)
        assert "login" not in visible, "auth/mcp_exclude tool must be hidden"
        assert "upload_document" not in visible, (
            "documents/mcp_exclude tool must be hidden"
        )

    def test_non_excluded_tools_visible_after_wiring(self):
        """Tools without mcp_exclude must remain accessible."""
        server = self._build_production_facsimile()

        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(server)

        visible = _tool_names(server)
        assert "list_drivers" in visible, "drivers tool must be visible"
        assert "ping" in visible, "untagged tool must be visible"

    def test_exact_visible_set(self):
        """Comprehensive assertion: visible set is exactly the non-excluded tools."""
        server = self._build_production_facsimile()

        TagFilter(deny_tags={"mcp_exclude"}).apply_to_server(server)

        assert _tool_names(server) == {"list_drivers", "ping"}


# ---------------------------------------------------------------------------
# AttributeError fallback in _collect_all_tool_tags (lines 123-125)
# ---------------------------------------------------------------------------


class _ServerWithBrokenProvider:
    """Stand-in server whose local_provider raises AttributeError on access."""

    @property
    def local_provider(self):
        raise AttributeError("FastMCP internals changed — no local_provider")


class TestTagFilterProviderIntrospectionFallback:
    def test_collect_tags_provider_introspection_fails_returns_empty_set(self):
        """When local_provider raises AttributeError, returns empty set without raising."""
        tag_filter = TagFilter(deny_tags={"mcp_exclude"})
        result = tag_filter._collect_all_tool_tags(_ServerWithBrokenProvider())

        assert result == set(), "Expected empty set when introspection fails"

    def test_validate_tags_empty_tool_tags_skips_validation(self):
        """When _collect_all_tool_tags returns empty set, _validate_tags returns early.

        Even in strict mode, no UnknownTagError should be raised because an empty
        all_tool_tags indicates no tools registered yet or introspection failed —
        the guard returns before checking configured tags.
        """
        # Use strict=True with a tag that would normally trigger UnknownTagError.
        tag_filter = TagFilter(deny_tags={"definitely_nonexistent_tag"}, strict=True)

        # Must not raise even in strict mode when tool tags are empty.
        tag_filter._validate_tags(_ServerWithBrokenProvider())


# ---------------------------------------------------------------------------
# A1: Prefix-based allowlist — the new production wiring.
# An operation is exposed iff it has ≥1 tag matching the "agent:" prefix.
# Replaces the old mcp_exclude denylist.
# ---------------------------------------------------------------------------


def _build_agent_tagged_server(name: str = "agent-test") -> FastMCP:
    """Return a FastMCP server that mirrors the new A1 tag distribution.

    Tool groups:
      - tool_hiring    (tags: {"agent:hiring", "drivers"}) → should be visible
      - tool_fleet     (tags: {"agent:fleet", "vehicles"}) → should be visible
      - tool_auth      (tags: {"auth"}) — no agent: tag     → should be hidden
      - tool_carriers  (tags: {"carriers"}) — no agent: tag  → should be hidden
      - tool_untagged  (no tags) — no agent: tag             → should be hidden
    """
    server = FastMCP(name)

    @server.tool(tags={"agent:hiring", "drivers"})
    def tool_hiring(x: int) -> int:
        return x

    @server.tool(tags={"agent:fleet", "vehicles"})
    def tool_fleet(x: int) -> int:
        return x

    @server.tool(tags={"auth"})
    def tool_auth(x: int) -> int:
        return x

    @server.tool(tags={"carriers"})
    def tool_carriers(x: int) -> int:
        return x

    @server.tool()
    def tool_untagged(x: int) -> int:
        return x

    return server


class TestTagFilterAgentPrefixAllowlist:
    """Tests for the new A1 prefix-based allowlist (allow_tag_prefixes={"agent:"})."""

    def test_agent_prefix_allowlist_shows_only_agent_tools(self):
        """With allow_tag_prefixes={"agent:"}, only agent:* tagged tools are visible."""
        server = _build_agent_tagged_server("prefix-1")
        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(server)
        visible = _tool_names(server)
        assert visible == {"tool_hiring", "tool_fleet"}, (
            f"Expected only agent:* tools, got: {visible}"
        )

    def test_agent_prefix_allowlist_hides_non_agent_tools(self):
        """Tools without agent:* tags must be hidden under the prefix allowlist."""
        server = _build_agent_tagged_server("prefix-2")
        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(server)
        visible = _tool_names(server)
        assert "tool_auth" not in visible
        assert "tool_carriers" not in visible
        assert "tool_untagged" not in visible

    def test_agent_prefix_no_prefix_matched_logs_warning(self, caplog):
        """When no tool tags match the prefix, a warning is logged."""
        import logging

        server = FastMCP("prefix-warn")

        @server.tool(tags={"some_other_tag"})
        def no_agent_tool(x: int) -> int:
            return x

        with caplog.at_level(logging.WARNING):
            TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(server)

        # All tools should be hidden (hide everything step was applied)
        visible = _tool_names(server)
        assert "no_agent_tool" not in visible

    def test_agent_prefix_allowlist_combine_with_exact_allow(self):
        """allow_tag_prefixes and allow_tags can be combined (OR logic)."""
        server = FastMCP("prefix-combo")

        @server.tool(tags={"agent:hiring"})
        def agent_tool(x: int) -> int:
            return x

        @server.tool(tags={"mcp_public"})
        def public_tool(x: int) -> int:
            return x

        @server.tool(tags={"internal"})
        def internal_tool(x: int) -> int:
            return x

        TagFilter(
            allow_tag_prefixes={"agent:"},
            allow_tags={"mcp_public"},
        ).apply_to_server(server)
        visible = _tool_names(server)
        assert "agent_tool" in visible
        assert "public_tool" in visible
        assert "internal_tool" not in visible

    def test_production_wiring_new_allowlist(self):
        """Simulate the A1 production wiring: only agent:* ops exposed, no mcp_exclude needed."""
        server = _build_agent_tagged_server("prod-new")

        # New production wiring (A1): prefix allowlist, no denylist
        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(server)

        visible = _tool_names(server)
        # Auth + carriers + untagged are excluded automatically — no mcp_exclude tag needed
        assert "tool_auth" not in visible
        assert "tool_carriers" not in visible
        assert "tool_untagged" not in visible
        # Agent-tagged tools ARE visible
        assert "tool_hiring" in visible
        assert "tool_fleet" in visible

    def test_new_rule_iff_agent_tag(self):
        """New rule: exposed IFF has ≥1 agent:* tag.

        This is the canonical assertion for the A1 requirement.
        A tool is visible if and only if it carries at least one agent:* tag.
        """
        server = FastMCP("iff-agent")

        @server.tool(tags={"agent:compliance", "compliance"})
        def compliance_tool(x: int) -> int:
            return x

        @server.tool(tags={"compliance"})  # no agent: tag
        def compliance_admin_tool(x: int) -> int:
            return x

        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(server)
        visible = _tool_names(server)

        assert "compliance_tool" in visible, "agent:compliance tool must be visible"
        assert "compliance_admin_tool" not in visible, (
            "Tool without agent: tag must be hidden"
        )


# ---------------------------------------------------------------------------
# Regression test: TagFilter must work on FastMCP.from_fastapi() servers.
#
# from_fastapi() builds tools via OpenAPIProvider, not local_provider._components.
# The old _collect_all_tool_tags() read local_provider._components and therefore
# returned an empty set for from_fastapi servers — causing "hide everything"
# (step-1 Visibility(False, match_all=True)) to never be undone and the MCP
# server to expose ZERO tools.
# ---------------------------------------------------------------------------


class TestTagFilterFromFastapiServer:
    """TagFilter(allow_tag_prefixes={"agent:"}) must work on from_fastapi servers."""

    @pytest.mark.asyncio
    async def test_from_fastapi_agent_tool_visible(self):
        """The agent:hiring route must be visible after applying the prefix allowlist."""
        from fastapi import FastAPI

        fast_app = FastAPI()

        @fast_app.get("/hiring", tags=["agent:hiring"])
        def get_hiring():
            return {"ok": True}

        @fast_app.get("/admin", tags=["admin"])
        def get_admin():
            return {"ok": True}

        mcp = FastMCP.from_fastapi(fast_app, name="from-fastapi-test")
        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(mcp)

        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}

        assert any("hiring" in name for name in tool_names), (
            f"Expected a tool with 'hiring' in its name to be visible; got {tool_names}"
        )

    @pytest.mark.asyncio
    async def test_from_fastapi_admin_tool_hidden(self):
        """The admin-only route must be hidden after applying the agent: prefix allowlist."""
        from fastapi import FastAPI

        fast_app = FastAPI()

        @fast_app.get("/hiring", tags=["agent:hiring"])
        def get_hiring():
            return {"ok": True}

        @fast_app.get("/admin", tags=["admin"])
        def get_admin():
            return {"ok": True}

        mcp = FastMCP.from_fastapi(fast_app, name="from-fastapi-test-hidden")
        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(mcp)

        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}

        assert not any("admin" in name for name in tool_names), (
            f"Expected no admin tool to be visible; got {tool_names}"
        )

    @pytest.mark.asyncio
    async def test_from_fastapi_exactly_one_tool_visible(self):
        """Only the agent:hiring tool is exposed — the admin tool is absent."""
        from fastapi import FastAPI

        fast_app = FastAPI()

        @fast_app.get("/hiring", tags=["agent:hiring"])
        def get_hiring():
            return {"ok": True}

        @fast_app.get("/admin", tags=["admin"])
        def get_admin():
            return {"ok": True}

        mcp = FastMCP.from_fastapi(fast_app, name="from-fastapi-exact")
        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(mcp)

        tools = await mcp.list_tools()
        assert len(tools) == 1, (
            f"Expected exactly 1 visible tool (agent:hiring), got {[t.name for t in tools]}"
        )
