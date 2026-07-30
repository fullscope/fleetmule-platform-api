"""Unit tests for the MCP bare-mount-path ASGI rewrite shim.

Covers the scope rewrite that lets ``{MCP_PATH}`` (no trailing slash) be
served in-process instead of via a 307 redirect to ``{MCP_PATH}/`` — see the
module docstring in ``src/mcp/bare_path_shim.py`` for the full root-cause
narrative (production "Session not found" 404s immediately after a session
is created, traced to a redirect hop that some caller doesn't faithfully
replay).
"""

from __future__ import annotations

from typing import Any

from src.mcp.bare_path_shim import MCPBarePathShim


class _RecordingApp:
    """Minimal ASGI app that records the scope it was called with."""

    def __init__(self) -> None:
        self.called: bool = False
        self.scope: dict[str, Any] | None = None

    async def __call__(self, scope, receive, send) -> None:
        self.called = True
        self.scope = scope
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})


async def _noop_receive():
    return {}


class _CollectingSend:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict) -> None:
        self.events.append(event)

    @property
    def status(self) -> int | None:
        for e in self.events:
            if e.get("type") == "http.response.start":
                return e["status"]
        return None


def _make_scope(
    *,
    path: str = "/mcp",
    scope_type: str = "http",
    root_path: str = "",
    raw_path: bytes | None = b"/mcp",
    session_id: str | None = "abc123",
    method: str = "POST",
) -> dict[str, Any]:
    headers: list[tuple[bytes, bytes]] = []
    if session_id is not None:
        headers.append((b"mcp-session-id", session_id.encode()))
    scope: dict[str, Any] = {
        "type": scope_type,
        "method": method,
        "path": path,
        "root_path": root_path,
        "headers": headers,
    }
    if raw_path is not None:
        scope["raw_path"] = raw_path
    return scope


class TestMCPBarePathShim:
    async def test_rewrites_path_with_trailing_slash(self):
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp")

        await shim(scope, _noop_receive, _CollectingSend())

        assert app.called is True
        assert app.scope is not None
        assert app.scope["path"] == "/mcp/"

    async def test_rewrites_raw_path_with_trailing_slash(self):
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", raw_path=b"/mcp")

        await shim(scope, _noop_receive, _CollectingSend())

        assert app.scope["raw_path"] == b"/mcp/"

    async def test_missing_raw_path_is_not_added(self):
        """Some ASGI servers omit raw_path — the shim must not invent one."""
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", raw_path=None)

        await shim(scope, _noop_receive, _CollectingSend())

        assert "raw_path" not in app.scope

    def test_root_path_extended_so_inner_router_sees_root(self):
        """get_route_path(scope) must resolve to '/' for FastMCP's inner route."""
        from starlette._utils import get_route_path

        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", root_path="")

        # Reproduce the rewrite synchronously (mirrors __call__ body) to
        # assert on the exact scope Starlette's own Mount would produce for
        # an already-slashed request — the whole point of the shim.
        rewritten = dict(scope)
        rewritten["path"] = scope["path"] + "/"
        rewritten["root_path"] = scope.get("root_path", "") + shim._mount_path

        assert get_route_path(rewritten) == "/"

    async def test_preserves_session_id_header(self):
        """The exact header that was dropping across the 307 must survive."""
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", session_id="the-session-id")

        await shim(scope, _noop_receive, _CollectingSend())

        headers = dict(app.scope["headers"])
        assert headers[b"mcp-session-id"] == b"the-session-id"

    async def test_preserves_method_and_original_scope_keys(self):
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", method="POST")

        await shim(scope, _noop_receive, _CollectingSend())

        assert app.scope["method"] == "POST"
        assert app.scope["type"] == "http"

    async def test_does_not_mutate_original_scope(self):
        """Callers (Starlette's router) may reuse the original scope dict."""
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp")

        await shim(scope, _noop_receive, _CollectingSend())

        assert scope["path"] == "/mcp"

    async def test_root_path_with_existing_prefix_is_extended_not_replaced(self):
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", root_path="/api-gw-stage")

        await shim(scope, _noop_receive, _CollectingSend())

        assert app.scope["root_path"] == "/api-gw-stage/mcp"

    async def test_mount_path_trailing_slash_is_stripped_like_starlette_mount(self):
        """Mirrors Mount.__init__'s ``self.path = path.rstrip('/')``."""
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp/")

        assert shim._mount_path == "/mcp"

    async def test_non_http_scope_passed_through_unchanged(self):
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp", scope_type="lifespan")

        await shim(scope, _noop_receive, _CollectingSend())

        assert app.called is True
        assert app.scope["path"] == "/mcp"  # unchanged — no rewrite applied

    async def test_response_forwarded_to_send(self):
        app = _RecordingApp()
        shim = MCPBarePathShim(app, "/mcp")
        scope = _make_scope(path="/mcp")
        send = _CollectingSend()

        await shim(scope, _noop_receive, send)

        assert send.status == 200
