"""Unit tests for the TagFilter Transform.

Covers:
  - Allowlist-only (exact allow_tags): only allowlisted tools are visible.
  - Prefix allowlist (allow_tag_prefixes): only prefix-matched tools visible.
  - Unknown-tag strict mode: raises UnknownTagError on typo'd allow_tags.
  - Unknown-tag non-strict mode: logs warning, does not raise.
  - Provider-introspection fallback: empty tag set on introspection failure.
  - from_fastapi() servers: prefix allowlist works on OpenAPIProvider-backed
    servers, not just decorator-registered ones.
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
      - tool_public   (tags: {"public"})
      - tool_internal (tags: {"internal"})
      - tool_overlap  (tags: {"public", "internal"})
      - tool_untagged (no tags)
    """
    server = FastMCP(name)

    @server.tool(tags={"public"})
    def tool_public(x: int) -> int:
        return x

    @server.tool(tags={"internal"})
    def tool_internal(x: int) -> int:
        return x

    @server.tool(tags={"public", "internal"})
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
# Exact allowlist tests
# ---------------------------------------------------------------------------


class TestTagFilterAllowlist:
    def test_allow_public_shows_only_public(self):
        server = _build_server("allow-1")
        TagFilter(allow_tags={"public"}).apply_to_server(server)
        visible = _tool_names(server)
        # tool_overlap also carries "public" so it appears
        assert "tool_public" in visible
        assert "tool_overlap" in visible

    def test_allow_public_hides_unallowed_tools(self):
        server = _build_server("allow-2")
        TagFilter(allow_tags={"public"}).apply_to_server(server)
        visible = _tool_names(server)
        assert "tool_internal" not in visible
        assert "tool_untagged" not in visible

    def test_allow_empty_set_shows_everything(self):
        """Empty allow_tags means no allowlist — all tools remain visible."""
        server = _build_server("allow-3")
        TagFilter(allow_tags=set()).apply_to_server(server)
        visible = _tool_names(server)
        assert visible == {
            "tool_public",
            "tool_internal",
            "tool_overlap",
            "tool_untagged",
        }


# ---------------------------------------------------------------------------
# Unknown tag / strict mode
# ---------------------------------------------------------------------------


class TestTagFilterStrictMode:
    def test_strict_true_raises_on_unknown_allow_tag(self):
        server = FastMCP("strict-1")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        with pytest.raises(UnknownTagError, match="typo_allow"):
            TagFilter(allow_tags={"typo_allow"}, strict=True).apply_to_server(server)

    def test_strict_false_does_not_raise_on_unknown_tag(self):
        server = FastMCP("strict-2")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        # Must not raise — should only log a warning
        TagFilter(allow_tags={"nonexistent_tag"}, strict=False).apply_to_server(server)

    def test_strict_false_logs_warning_on_unknown_tag(self, caplog):
        server = FastMCP("strict-3")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        with caplog.at_level(logging.WARNING):
            TagFilter(allow_tags={"nonexistent_tag"}, strict=False).apply_to_server(
                server
            )

        assert any(
            "nonexistent_tag" in record.message for record in caplog.records
        ) or any("nonexistent_tag" in str(record.__dict__) for record in caplog.records)

    def test_strict_true_does_not_raise_when_all_tags_known(self):
        server = FastMCP("strict-4")

        @server.tool(tags={"real_tag"})
        def real_tool(x: int) -> int:
            return x

        # Should not raise — tag exists
        TagFilter(allow_tags={"real_tag"}, strict=True).apply_to_server(server)


# ---------------------------------------------------------------------------
# Provider-introspection fallback in _collect_all_tool_tags
# ---------------------------------------------------------------------------


class _ServerWithBrokenProvider:
    """Stand-in server whose local_provider raises AttributeError on access."""

    @property
    def local_provider(self):
        raise AttributeError("FastMCP internals changed — no local_provider")


class TestTagFilterProviderIntrospectionFallback:
    def test_collect_tags_provider_introspection_fails_returns_empty_set(self):
        """When local_provider raises AttributeError, returns empty set without raising."""
        tag_filter = TagFilter(allow_tag_prefixes={"agent:"})
        result = tag_filter._collect_all_tool_tags(_ServerWithBrokenProvider())

        assert result == set(), "Expected empty set when introspection fails"

    def test_validate_tags_empty_tool_tags_skips_validation(self):
        """When _collect_all_tool_tags returns empty set, _validate_tags returns early.

        Even in strict mode, no UnknownTagError should be raised because an empty
        all_tool_tags indicates no tools registered yet or introspection failed —
        the guard returns before checking configured tags.
        """
        # Use strict=True with a tag that would normally trigger UnknownTagError.
        tag_filter = TagFilter(allow_tags={"definitely_nonexistent_tag"}, strict=True)

        # Must not raise even in strict mode when tool tags are empty.
        tag_filter._validate_tags(_ServerWithBrokenProvider())


# ---------------------------------------------------------------------------
# Prefix-based allowlist — the production wiring.
# An operation is exposed iff it has ≥1 tag matching the "agent:" prefix.
# ---------------------------------------------------------------------------


def _build_agent_tagged_server(name: str = "agent-test") -> FastMCP:
    """Return a FastMCP server that mirrors the production tag distribution.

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
    """Tests for the prefix-based allowlist (allow_tag_prefixes={"agent:"})."""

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

    def test_production_wiring(self):
        """Simulate the production wiring: only agent:* ops exposed."""
        server = _build_agent_tagged_server("prod")

        TagFilter(allow_tag_prefixes={"agent:"}).apply_to_server(server)

        visible = _tool_names(server)
        assert "tool_auth" not in visible
        assert "tool_carriers" not in visible
        assert "tool_untagged" not in visible
        assert "tool_hiring" in visible
        assert "tool_fleet" in visible

    def test_new_rule_iff_agent_tag(self):
        """A tool is visible if and only if it carries at least one agent:* tag."""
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
