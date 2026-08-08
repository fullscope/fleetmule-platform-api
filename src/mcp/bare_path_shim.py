"""Serve the MCP endpoint at its bare mount path without a 307 redirect.

Root cause (CloudWatch, prod, single-ECS-task, 18+ occurrences/2h)
--------------------------------------------------------------------
FastMCP's ``http_app(path="/")`` registers exactly one Starlette ``Route``
for the Streamable HTTP endpoint, matched against ``"/"`` *relative to the
mount*.  That app is mounted in ``main.py`` via
``app.mount(settings.MCP_PATH, ...)`` (e.g. ``settings.MCP_PATH == "/mcp"``).

Starlette's ``Mount`` only matches paths of the form ``"{mount_path}/..."``
(its compiled regex is ``self.path + "/{path:path}"``) — it does **not**
match the bare path ``"/mcp"`` with no trailing slash at all.  So a request
to the bare path falls through to ``Router.redirect_slashes`` (the FastAPI
app's default) and gets a genuine HTTP ``307`` to ``"/mcp/"``.

That's normally transparent — a compliant client resends the same
method/headers/body to the ``Location`` — but we observed a recurring
pattern in production logs: ``initialize`` succeeds at ``POST /mcp/`` (session
created), the very next call goes to ``POST /mcp`` (no slash), 307s, and the
retried ``POST /mcp/`` comes back ``404 Session not found`` even though the
session manager's ``_server_instances`` dict definitely still holds that
session (proven by a subsequent GET/POST on the same session succeeding
~400ms later). This means some caller in the fleet does not faithfully
replay the ``Mcp-Session-Id`` header (or the request altogether) across that
307 hop.

We cannot fix the client. We also cannot disable ``redirect_slashes``
globally on the FastAPI app — that flag is shared by every route including
the ones the frontend depends on (see the big warning comment on the
``FastAPI()`` constructor in ``main.py``).

Instead, this module adds an **internal ASGI rewrite** for the exact bare
mount path: instead of returning a 307 and making the client come back, we
rewrite the ASGI scope in-process to look exactly like the already-slashed
request (same transformation ``Mount`` would have applied) and dispatch
directly into the *same* wrapped MCP ASGI app instance used by the `Mount` —
same ``StreamableHTTPSessionManager``, same in-memory session dict, zero
network round trips, and no window for a header to be dropped in transit.
"""

from __future__ import annotations

from typing import Any

_Scope = dict[str, Any]


class MCPBarePathShim:
    """ASGI callable that serves ``{mount_path}`` (no trailing slash) inline.

    Wrap the same ASGI app object passed to ``app.mount(mount_path, app)``
    and register this shim as an additional ``starlette.routing.Route`` for
    the literal ``mount_path`` (methods=None so the wrapped app decides which
    HTTP methods are valid, mirroring ``Mount``'s hands-off behaviour).

    The scope rewrite mirrors exactly what ``starlette.routing.Mount.matches``
    computes for a request to ``"{mount_path}/"``:

    - ``path`` gets a trailing ``"/"`` appended (and ``raw_path`` likewise),
      so the inner app's own router sees the same route path it would for a
      "properly slashed" request.
    - ``root_path`` is extended by ``mount_path`` so ``get_route_path()``
      (``path[len(root_path):]``) resolves to ``"/"`` inside the wrapped app,
      matching FastMCP's single registered route.

    Non-HTTP scopes (websocket / lifespan) are forwarded unchanged — this
    shim is only ever registered against HTTP methods, but the guard keeps it
    safe if reused elsewhere.
    """

    def __init__(self, app: Any, mount_path: str) -> None:
        self._app = app
        # Mount.__init__ does ``self.path = path.rstrip("/")`` — mirror that
        # so our computed root_path matches exactly what Mount would set.
        self._mount_path = mount_path.rstrip("/")

    async def __call__(self, scope: _Scope, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        rewritten: _Scope = dict(scope)
        rewritten["path"] = scope["path"] + "/"
        raw_path = scope.get("raw_path")
        if raw_path is not None:
            rewritten["raw_path"] = raw_path + b"/"
        rewritten["root_path"] = scope.get("root_path", "") + self._mount_path

        await self._app(rewritten, receive, send)
