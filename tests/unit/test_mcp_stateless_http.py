"""Unit tests for stateless Streamable HTTP on the MCP sub-app.

Covers:
  - Stateless mode issues no ``Mcp-Session-Id``, so no state is pinned to the
    process that served the request (the property that lets a connector
    survive a deploy).
  - Stateful mode still issues one, so the assertion above is not vacuous.
  - A tool call with no session works stateless and is refused stateful — the
    post-deploy position, and the regression this change removes.
  - A session ID issued before the cutover is ignored rather than rejected,
    which is what makes deploying this invisible to connected clients.
  - GET and DELETE are refused the way the transport spec allows, so a client
    meets a documented 405 rather than a hang.
  - The protocol's own client library completes initialize/list/call against
    the server with no session ID, which is the assumption underneath all of
    the hand-rolled assertions here.
  - The mounted app in ``src.main`` is actually in this mode; the tests above
    build their own server and would not notice if it stopped being.
  - The session→client binding middleware cannot engage without a session ID,
    and does not engage on the request shape Streamable HTTP actually sends
    even when one is present.
"""

from __future__ import annotations

import asyncio
import json
from unittest import mock

import httpx
import httpx2
import pytest
from fastmcp import FastMCP
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from src.mcp.session_binding import (
    InMemorySessionClientStore,
    MCPSessionClientBindingMiddleware,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "1.0"},
    },
}

# Any absolute URL works: the client factory below routes it straight into the
# ASGI app, so nothing is resolved or dialled.
_IN_PROCESS_URL = "http://mcp.invalid"

_JSON_SSE_HEADERS = [
    (b"content-type", b"application/json"),
    (b"accept", b"application/json, text/event-stream"),
]

_CALL_BODY = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {"name": "echo", "arguments": {"value": "hello"}},
}


def _build_app(*, stateless: bool):
    """An MCP ASGI app with one tool, in the requested transport mode."""
    server = FastMCP("stateless-test")

    @server.tool(tags={"agent:test"})
    def echo(value: str) -> str:
        return value

    return server.http_app(path="/", stateless_http=stateless)


async def _call(
    app,
    method: str,
    headers: list[tuple[bytes, bytes]],
    body: bytes = b"",
) -> tuple[int, dict[bytes, bytes], bytes]:
    """Drive one request through the app; return status, headers and body."""
    status = 0
    response_headers: dict[bytes, bytes] = {}
    chunks: list[bytes] = []
    request_sent = False
    # A JSON-RPC response comes back as an SSE stream, and sse-starlette polls
    # ``receive`` for a disconnect while it writes. Returning one early aborts
    # the stream before the result lands, so hold it back until the body ends.
    complete = asyncio.Event()

    async def receive():
        nonlocal request_sent
        if request_sent:
            await complete.wait()
            return {"type": "http.disconnect"}
        request_sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
            response_headers.update({k.lower(): v for k, v in message["headers"]})
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                complete.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": "/",
        "raw_path": b"/",
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 443),
    }

    async with app.router.lifespan_context(app):
        await app(scope, receive, send)
    return status, response_headers, b"".join(chunks)


async def _post(app, payload: dict) -> tuple[dict[bytes, bytes], bytes]:
    """POST one JSON-RPC message; return response headers and body."""
    _, headers, body = await _call(
        app, "POST", _JSON_SSE_HEADERS, json.dumps(payload).encode()
    )
    return headers, body


async def _initialize(app) -> dict[bytes, bytes]:
    """Drive one ``initialize`` through the app; return its response headers."""
    headers, _ = await _post(app, _INIT_BODY)
    return headers


# ---------------------------------------------------------------------------
# Transport mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stateless_issues_no_session_id():
    """No session ID means no per-process state for a deploy to strand."""
    headers = await _initialize(_build_app(stateless=True))
    assert b"mcp-session-id" not in headers


@pytest.mark.asyncio
async def test_stateful_issues_a_session_id():
    """Guards the test above: the header IS emitted when sessions are on."""
    headers = await _initialize(_build_app(stateless=False))
    assert b"mcp-session-id" in headers


@pytest.mark.asyncio
async def test_stateless_tool_call_needs_no_prior_session():
    """The property that survives a deploy: a call carries its own context.

    No ``initialize`` runs first and no session ID is presented, which is the
    position every client is in after the task that served it goes away.
    """
    _, body = await _post(_build_app(stateless=True), _CALL_BODY)
    assert b"hello" in body
    assert b'"error"' not in body


@pytest.mark.asyncio
async def test_stateful_tool_call_without_a_session_is_rejected():
    """The bug this change removes, reproduced.

    Same call, same absent session, sessions on: the server refuses it. That
    is what a connector meets when the task holding its session is replaced,
    and it cannot recover in-session — it has to re-initialize.
    """
    _, body = await _post(_build_app(stateless=False), _CALL_BODY)
    assert b"Missing session ID" in body
    assert b"hello" not in body


@pytest.mark.asyncio
async def test_a_session_id_left_over_from_before_the_cutover_is_ignored():
    """The rollout itself: clients are mid-session when this deploys.

    Their next call still carries the ID the old process issued. Ignoring it
    is what makes the cutover invisible; rejecting it would hand every
    connected user the same failure this change exists to remove.
    """
    headers = _JSON_SSE_HEADERS + [(b"mcp-session-id", b"issued-before-the-deploy")]
    status, _, body = await _call(
        _build_app(stateless=True), "POST", headers, json.dumps(_CALL_BODY).encode()
    )
    assert status == 200
    assert b"hello" in body


# ---------------------------------------------------------------------------
# Client-facing method contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stateless_refuses_the_sse_stream_and_session_delete():
    """Both refusals are the ones the spec names, so clients stay on the
    happy path.

    A GET opens a stream for server-initiated messages and a DELETE ends a
    session; neither exists without sessions. The transport spec lets a
    server answer both with 405 — "does not offer an SSE stream at this
    endpoint" and "does not allow clients to terminate sessions" — which is
    what a client is written to handle. Anything else (a hang, a 500, a
    stream that never delivers) would surface as a broken connector.
    """
    app = _build_app(stateless=True)

    get_status, _, _ = await _call(app, "GET", [(b"accept", b"text/event-stream")])
    assert get_status == 405, "GET should be declined, not answered with a stream"

    delete_status, _, _ = await _call(app, "DELETE", _JSON_SSE_HEADERS)
    assert delete_status == 405, "DELETE should be declined, not treated as a session"


# ---------------------------------------------------------------------------
# Reference protocol client
# ---------------------------------------------------------------------------


async def _run_reference_client(app):
    """Run initialize/list/call through the protocol's own client.

    Returns the listed tools, the call result and every ``mcp-session-id``
    response header seen on the wire.
    """
    # mcp 2.x talks httpx2 and no longer hands back a ``get_session_id``
    # callable, so the statelessness signal is read off the wire instead: a
    # stateful server would answer ``initialize`` with an ``mcp-session-id``.
    session_headers: list[str] = []

    async def _record_session_header(response: httpx2.Response) -> None:
        if "mcp-session-id" in response.headers:
            session_headers.append(response.headers["mcp-session-id"])

    http_client = httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app),
        base_url=_IN_PROCESS_URL,
        event_hooks={"response": [_record_session_header]},
    )

    async with app.router.lifespan_context(app):
        async with http_client:
            async with streamable_http_client(
                f"{_IN_PROCESS_URL}/", http_client=http_client
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    result = await session.call_tool("echo", {"value": "hello"})

    return listed, result, session_headers


@pytest.mark.asyncio
async def test_the_reference_client_completes_a_whole_session_without_one():
    """Everything above asserts on bytes this module assembles by hand.

    This hands the job to the protocol's own client — initialize, list, call
    — so what gets checked is "a spec-compliant client works against this
    server", not "the server emitted the bytes we happened to expect". The
    missing session ID is the point: the client has to be content without
    one, which is the assumption the whole change rests on.

    Driven over an in-process ASGI transport rather than a real socket, so
    there is no port to collide with and no server thread to race.
    """
    listed, result, session_headers = await _run_reference_client(
        _build_app(stateless=True)
    )

    assert [tool.name for tool in listed.tools] == ["echo"]
    assert result.content[0].text == "hello"
    assert session_headers == []


@pytest.mark.asyncio
async def test_the_wire_level_session_check_fails_for_a_stateful_app():
    """Negative control: the header-based assertion above is not vacuous.

    The reference client reads statelessness off the wire now that mcp 2.x has
    no ``get_session_id``. Pointing the same harness at a stateful app must
    surface an ``mcp-session-id``; if it did not, ``session_headers == []``
    would pass for any server and prove nothing.
    """
    listed, result, session_headers = await _run_reference_client(
        _build_app(stateless=False)
    )

    assert [tool.name for tool in listed.tools] == ["echo"]
    assert result.content[0].text == "hello"
    assert session_headers, "stateful app should issue an mcp-session-id header"


# ---------------------------------------------------------------------------
# Production wiring
# ---------------------------------------------------------------------------


def test_the_mounted_mcp_app_is_stateless():
    """Pins the real app, not a locally built one.

    Every other test here constructs its own server, so all of them stay
    green if ``src.main`` stops passing ``stateless_http``. FastMCP drops GET
    from the endpoint's methods in stateless mode — no sessions means no
    server-initiated stream to offer — so its absence is the observable
    signature of the mode the deploy fix depends on.

    That signature is FastMCP's chosen mechanism, not a protocol guarantee, so
    an upgrade could refuse the GET some other way and turn this red without
    anything being wrong. The behavioural check lives in
    ``test_notification_stream_is_declined_through_the_whole_stack``; treat
    that one as the contract and this one as the cheaper, sharper signal.
    """
    from src.main import _mcp_http_app

    # ``http_app(path="/")`` puts the Streamable HTTP endpoint at the root of
    # the sub-app; the OAuth routes alongside it live on their own paths.
    endpoints = [
        route
        for route in _mcp_http_app.routes
        if getattr(route, "path", None) == "/" and getattr(route, "methods", None)
    ]
    assert len(endpoints) == 1, f"expected one MCP endpoint route, got {endpoints}"
    assert "GET" not in endpoints[0].methods


@pytest.mark.asyncio
@pytest.mark.parametrize("trailing_slash", [False, True])
async def test_notification_stream_is_declined_through_the_whole_stack(trailing_slash):
    """The 405 has to survive everything wrapped around the endpoint.

    A client reaches the endpoint through the rate limiter, origin, aud, bot
    auth and binding layers, and — on the bare path, with no trailing slash —
    through the shim that dispatches inline instead of redirecting. Asserting
    the route's methods only proves the innermost app's opinion; this drives
    a real GET through the mounted stack and checks nothing upstream turns
    the refusal into a hang, a 500, or an open stream.
    """
    from src.main import app as fastapi_app
    from src.settings import get_settings

    # Follow the configured mount point rather than hard-coding it, so moving
    # MCP_PATH re-points this test instead of breaking it.
    mount = get_settings().MCP_PATH.rstrip("/")
    path = f"{mount}/" if trailing_slash else mount

    status: dict[str, int] = {}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            status["code"] = message["status"]

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"accept", b"text/event-stream"), (b"host", b"testserver")],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 443),
    }

    # The stack ends in usage tracking, which under ``enforce`` fires a
    # fire-and-forget task that writes a row. Whether that happens depends on
    # ambient env, and neither outcome belongs in a test about status codes,
    # so stub the recorder rather than let the assertion below sit downstream
    # of a background DB write.
    with mock.patch(
        "src.mcp.usage_tracking_middleware.record_usage", autospec=True
    ) as recorded:
        await asyncio.wait_for(fastapi_app(scope, receive, send), timeout=10)

    assert status.get("code") == 405
    # Guards the stub itself: if the middleware stops calling this, the patch
    # is silently protecting nothing and the next reader should know.
    assert recorded.called


# ---------------------------------------------------------------------------
# Interaction with the P5.5 binding middleware
# ---------------------------------------------------------------------------


async def _probe_binding(headers: list[tuple[bytes, bytes]], path: str) -> int:
    """Run one request through the binding middleware; return the status.

    The store is pre-seeded so session ``sess-1`` is bound to carrier 1, and
    the middleware runs in ``enforce`` — the configuration most likely to
    reject. Anything that returns 200 was therefore not inspected at all.
    """

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    store = InMemorySessionClientStore()
    await store.set("sess-1", 1, 3600)
    middleware = MCPSessionClientBindingMiddleware(
        inner, mode="enforce", store=store, session_ttl_seconds=3600
    )

    status: dict[str, int] = {}

    async def send(message):
        if message["type"] == "http.response.start":
            status["code"] = message["status"]

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    await middleware(
        {"type": "http", "path": path, "headers": headers, "method": "POST"},
        receive,
        send,
    )
    return status["code"]


@pytest.mark.asyncio
async def test_binding_rejects_the_shape_it_was_written_for():
    """Baseline: an explicit cross-tenant client_id header is still a 403."""
    status = await _probe_binding(
        [(b"mcp-session-id", b"sess-1"), (b"x-fleetmule-client-id", b"999")],
        "/carriers/999/drivers",
    )
    assert status == 403


@pytest.mark.asyncio
async def test_binding_ignores_the_shape_streamable_http_sends():
    """A JSON-RPC call carries the carrier in its body, which this never reads.

    Pins the reason the middleware is not a prerequisite for stateless mode:
    it already passes this shape through, bound session and ``enforce``
    notwithstanding. If a future change makes this return 403, the binding
    became load-bearing and the stateless rollout needs re-examining.
    """
    status = await _probe_binding(
        [(b"mcp-session-id", b"sess-1"), (b"content-type", b"application/json")],
        "/mcp",
    )
    assert status == 200


@pytest.mark.asyncio
async def test_binding_is_transparent_without_a_session_id():
    """Stateless issues no session ID, so the middleware never inspects."""
    status = await _probe_binding(
        [(b"x-fleetmule-client-id", b"999"), (b"content-type", b"application/json")],
        "/carriers/999/drivers",
    )
    assert status == 200
