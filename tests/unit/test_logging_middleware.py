"""Unit tests for src/middleware/logging_middleware.py."""

from __future__ import annotations

import logging
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from fastapi import FastAPI, Request

_MODULE = "src.middleware.logging_middleware"


# ---------------------------------------------------------------------------
# ASGI helpers
# ---------------------------------------------------------------------------


def _make_http_scope(
    path: str = "/api/v1/drivers",
    method: str = "GET",
    client: tuple[str, int] | None = ("10.0.0.1", 12345),
    headers: list[tuple[bytes, bytes]] | None = None,
) -> dict[str, Any]:
    return {
        "type": "http",
        "method": method,
        "path": path,
        "client": client,
        "headers": headers or [],
    }


def _make_websocket_scope(path: str = "/ws") -> dict[str, Any]:
    return {
        "type": "websocket",
        "path": path,
        "headers": [],
    }


def _make_lifespan_scope() -> dict[str, Any]:
    return {"type": "lifespan"}


async def _noop_receive() -> dict:
    return {}


class _CollectingSend:
    """Captures all ASGI send events."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict) -> None:
        self.events.append(event)

    @property
    def response_start(self) -> dict | None:
        for ev in self.events:
            if ev.get("type") == "http.response.start":
                return ev
        return None


def _make_fake_app(status: int = 200) -> Any:
    """Return an async ASGI callable that sends a response.start + body."""

    async def _app(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    return _app


def _make_raising_app(exc: Exception | None = None) -> Any:
    """Return an async ASGI callable that raises after emitting response.start."""
    if exc is None:
        exc = RuntimeError("inner app error")
    captured = exc

    async def _app(scope, receive, send) -> None:
        raise captured

    return _app


# ---------------------------------------------------------------------------
# TestRequestIDMiddleware
# ---------------------------------------------------------------------------


class TestRequestIDMiddleware:
    """Tests for RequestIDMiddleware."""

    async def test_generates_uuid_when_no_header(self):
        """When no X-Request-ID header is present, a UUID4 is generated."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        collecting_send = _CollectingSend()
        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)

        scope = _make_http_scope(headers=[])

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, collecting_send)

        # bind_contextvars should have been called with a request_id
        mock_bind.assert_called_once()
        call_kwargs = mock_bind.call_args[1]
        assert "request_id" in call_kwargs
        rid = call_kwargs["request_id"]
        # UUID4 format: 8-4-4-4-12 hex chars
        assert len(rid) == 36
        assert rid.count("-") == 4

    async def test_uses_existing_request_id_header(self):
        """Uses the X-Request-ID header value from the request when present."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        collecting_send = _CollectingSend()
        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)

        existing_id = "my-custom-request-id-abc"
        scope = _make_http_scope(
            headers=[(b"x-request-id", existing_id.encode("latin-1"))]
        )

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, collecting_send)

        mock_bind.assert_called_once_with(request_id=existing_id)

    async def test_adds_request_id_to_response_headers(self):
        """X-Request-ID header is appended to the http.response.start message."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        collecting_send = _CollectingSend()
        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)

        existing_id = "response-id-xyz"
        scope = _make_http_scope(
            headers=[(b"x-request-id", existing_id.encode("latin-1"))]
        )

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars"),
        ):
            await middleware(scope, _noop_receive, collecting_send)

        response_start = collecting_send.response_start
        assert response_start is not None
        resp_headers = dict(response_start.get("headers", []))
        assert b"x-request-id" in resp_headers
        assert resp_headers[b"x-request-id"] == existing_id.encode("latin-1")

    async def test_passes_through_non_http_scope(self):
        """Lifespan scope is forwarded to inner app without any modification."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        inner = AsyncMock()
        middleware = RequestIDMiddleware(inner)

        scope = _make_lifespan_scope()

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars") as mock_clear,
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, AsyncMock())

        # Inner app called as-is; no contextvars operations
        inner.assert_awaited_once()
        mock_clear.assert_not_called()
        mock_bind.assert_not_called()

    async def test_binds_to_structlog_contextvars(self):
        """structlog.contextvars.bind_contextvars is called with request_id."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)
        scope = _make_http_scope(headers=[])

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_bind.assert_called_once()
        assert "request_id" in mock_bind.call_args[1]

    async def test_clears_contextvars_before_binding(self):
        """structlog.contextvars.clear_contextvars is called before bind."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)
        scope = _make_http_scope(headers=[])

        call_order: list[str] = []

        with (
            patch(
                f"{_MODULE}.structlog.contextvars.clear_contextvars",
                side_effect=lambda: call_order.append("clear"),
            ),
            patch(
                f"{_MODULE}.structlog.contextvars.bind_contextvars",
                side_effect=lambda **kw: call_order.append("bind"),
            ),
        ):
            await middleware(scope, _noop_receive, _CollectingSend())

        assert call_order[0] == "clear", "clear must be called before bind"
        assert call_order[1] == "bind"


# ---------------------------------------------------------------------------
# TestAccessLogMiddleware
# ---------------------------------------------------------------------------


class TestAccessLogMiddleware:
    """Tests for AccessLogMiddleware."""

    async def test_passes_through_non_http_scope(self):
        """WebSocket scope passes through to inner app with no logging."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = AsyncMock()
        middleware = AccessLogMiddleware(inner)
        scope = _make_websocket_scope()

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, AsyncMock())

        inner.assert_awaited_once()
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_skips_health_path(self):
        """Requests to /health are forwarded without any access logging."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/health")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_logs_info_for_2xx(self):
        """access_logger.info is called for a 200 response."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/drivers", method="GET")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.info.assert_called_once()
        args, kwargs = mock_logger.info.call_args
        assert args[0] == "http_request"
        assert kwargs["status_code"] == 200
        assert kwargs["method"] == "GET"
        assert kwargs["path"] == "/api/v1/drivers"
        mock_logger.warning.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_logs_warning_for_4xx(self):
        """access_logger.warning is called for a 404 response."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(404)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/missing")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.warning.assert_called_once()
        _, kwargs = mock_logger.warning.call_args
        assert kwargs["status_code"] == 404
        mock_logger.info.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_logs_error_for_5xx(self):
        """access_logger.error is called for a 500 response."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(500)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/crash")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.error.assert_called_once()
        _, kwargs = mock_logger.error.call_args
        assert kwargs["status_code"] == 500
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()

    async def test_logs_error_on_exception(self):
        """When inner app raises, status_code defaults to 500, error is logged, exception re-raised."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        exc = RuntimeError("boom")
        inner = _make_raising_app(exc)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/boom")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            with pytest.raises(RuntimeError, match="boom"):
                await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.error.assert_called_once()
        _, kwargs = mock_logger.error.call_args
        assert kwargs["status_code"] == 500

    async def test_captures_status_from_response(self):
        """status_code is extracted from the http.response.start message sent by the inner app."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(201)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/drivers", method="POST")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.info.assert_called_once()
        _, kwargs = mock_logger.info.call_args
        assert kwargs["status_code"] == 201

    async def test_extracts_client_ip_from_scope(self):
        """client_ip is extracted from scope['client']."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(client=("192.168.5.10", 9999))

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        _, kwargs = mock_logger.info.call_args
        assert kwargs["client_ip"] == "192.168.5.10"

    async def test_client_ip_unknown_when_no_client(self):
        """client_ip is 'unknown' when scope has no 'client' key."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(client=None)

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        _, kwargs = mock_logger.info.call_args
        assert kwargs["client_ip"] == "unknown"


# ---------------------------------------------------------------------------
# Credential redaction
# ---------------------------------------------------------------------------


class TestRedactPath:
    """Several public surfaces authenticate with a token in the URL path.

    That is the intended access-control model — a roadside inspector opening a
    binder has no account to sign into. It does mean the raw path is a live
    credential, so logging it verbatim writes working links into the log store,
    readable by anyone with log access until they expire.
    """

    def test_a_binder_token_is_replaced_but_the_route_survives(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path(
                "/api/v1/public/binder/0YhKToMinDwtkTD3zP6XJNQSHssrbjhJ/documents/1/files/1"
            )
            == "/api/v1/public/binder/<redacted>/documents/1/files/1"
        )

    def test_binder_sub_surfaces_are_covered(self):
        from src.middleware.logging_middleware import redact_path

        for suffix in ("", "/cover", "/pdf", "/qr.png", "/logo"):
            assert (
                redact_path(f"/api/v1/public/binder/sekret{suffix}")
                == f"/api/v1/public/binder/<redacted>{suffix}"
            )

    def test_an_application_token_is_replaced(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/apply/sekret/application/employment")
            == "/api/v1/public/apply/<redacted>/application/employment"
        )

    def test_a_signer_token_is_replaced_and_the_agreement_id_is_not(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/sign/agr-uuid-123/sekret")
            == "/api/v1/public/sign/agr-uuid-123/<redacted>"
        )

    def test_the_package_signing_route_redacts_the_token_not_the_package(self):
        """The longer prefix has to win, or this redacts the wrong segment."""
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/sign/package/pkg-uuid-9/sekret")
            == "/api/v1/public/sign/package/pkg-uuid-9/<redacted>"
        )

    def test_ordinary_paths_are_untouched(self):
        from src.middleware.logging_middleware import redact_path

        for path in (
            "/api/v1/carriers/3/binder/vehicles/7",
            "/api/v1/drivers",
            "/health",
            "/",
        ):
            assert redact_path(path) == path

    def test_a_truncated_public_path_does_not_blow_up(self):
        from src.middleware.logging_middleware import redact_path

        assert redact_path("/api/v1/public/binder") == "/api/v1/public/binder"
        assert redact_path("/api/v1/public/sign/only-one") == (
            "/api/v1/public/sign/only-one"
        )

    def test_a_trailing_slash_is_preserved(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/binder/sekret/")
            == "/api/v1/public/binder/<redacted>/"
        )

    def test_a_portal_login_grant_is_replaced(self):
        """The grant sets a carrier's portal password, so a logged one is a
        working way to do that until it is used or expires."""
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/portal-login/sekret")
            == "/api/v1/public/portal-login/<redacted>"
        )

    def test_the_application_start_route_redacts_the_token_not_start(self):
        """The longer prefix has to win, or ``start`` is redacted and the
        carrier token beside it is logged."""
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/apply/start/sekret")
            == "/api/v1/public/apply/start/<redacted>"
        )

    def test_a_webhook_token_is_replaced(self):
        """A telematics webhook token never expires, and its route is hit on
        every event the provider sends."""
        from src.middleware.logging_middleware import redact_path

        for provider in ("motive", "samsara"):
            assert (
                redact_path(f"/api/v1/webhooks/{provider}/sekret")
                == f"/api/v1/webhooks/{provider}/<redacted>"
            )


def _api_routes() -> list[Any]:
    from fastapi.routing import APIRoute

    from src.main import app

    return [route for route in app.routes if isinstance(route, APIRoute)]


_PATH_PARAMETER = re.compile(r"\{([^}:]+)(?::[^}]*)?\}")

#: Path parameters that are a bearer credential.  A name cannot say so on its
#: own — ``token`` is one and ``template_key`` is not — so each is classified
#: here.  Both lists are checked against the app's routes, so every name in them
#: has to live on a router that is always mounted; one behind an ``_IN_CORE``
#: flag needs the same treatment as ``_CONDITIONALLY_MOUNTED`` below.
_CREDENTIAL_PARAMETERS = frozenset({"token", "carrier_token", "signer_token"})

#: Path parameters named like a credential that are not one.
_NOT_CREDENTIALS = frozenset({"template_key"})

_CREDENTIAL_LIKE = re.compile(r"(token|secret|grant|code|key|password|signature)$")

#: Rules whose routes are mounted only when the pinned fleetmule-core provides
#: them, keyed by the flag in ``src.api.v1.api`` that decides it.  Against an
#: older core the route is absent while its rule is still right to keep.
_CONDITIONALLY_MOUNTED = {
    ("api", "v1", "public", "portal-login"): "_PORTAL_LOGIN_IN_CORE"
}


def _stale_rules(route_paths: list[str], mounted: dict[str, bool]) -> list[str]:
    """Rules matching none of ``route_paths``, apart from an unmounted one."""
    from src.middleware.logging_middleware import _SECRET_PATH_SEGMENTS

    segments = [path.strip("/").split("/") for path in route_paths]
    return [
        "/".join(prefix)
        for prefix, _ in _SECRET_PATH_SEGMENTS
        if mounted.get(_CONDITIONALLY_MOUNTED.get(prefix, ""), True)
        and not any(tuple(parts[: len(prefix)]) == prefix for parts in segments)
    ]


class TestEveryTokenRouteIsRedacted:
    """``_SECRET_PATH_SEGMENTS`` is a list kept by hand beside the routes it
    protects, and a route added without an entry logs its credential with
    nothing failing.  So these walk the app's own routes: a path parameter named
    like a credential has to be classified, every credential must come out
    redacted, nothing else may, and every entry must still match a route."""

    def test_every_credential_like_parameter_is_classified(self):
        names = {
            name
            for route in _api_routes()
            for name in _PATH_PARAMETER.findall(route.path)
        }
        unclassified = (
            {name for name in names if _CREDENTIAL_LIKE.search(name)}
            - _CREDENTIAL_PARAMETERS
            - _NOT_CREDENTIALS
        )

        assert not unclassified, (
            f"path parameters named like a credential, classified as neither: "
            f"{sorted(unclassified)}"
        )
        stale = (_CREDENTIAL_PARAMETERS | _NOT_CREDENTIALS) - names
        assert not stale, f"classified parameters no route has: {sorted(stale)}"

    def test_every_token_path_parameter_is_redacted(self):
        from src.middleware.logging_middleware import redact_path

        token_routes = [
            route.path
            for route in _api_routes()
            if _CREDENTIAL_PARAMETERS & set(_PATH_PARAMETER.findall(route.path))
        ]
        assert token_routes, "no route with a credential path parameter was found"

        leaked = []
        for path in token_routes:
            concrete = _PATH_PARAMETER.sub(
                lambda m: "SEKRET" if m.group(1) in _CREDENTIAL_PARAMETERS else "1",
                path,
            )
            if "SEKRET" in redact_path(concrete):
                leaked.append(path)

        assert not leaked, f"routes logging their token unredacted: {leaked}"

    def test_nothing_but_a_credential_is_redacted(self):
        """A rule redacting the wrong segment logs a static route as though a
        token had been hit, which is the one thing redaction may not cost."""
        from src.middleware.logging_middleware import redact_path

        over_redacted = []
        routes = _api_routes()
        for route in routes:
            template = route.path.strip("/").split("/")
            concrete = [
                f"v{i}" if _PATH_PARAMETER.fullmatch(segment) else segment
                for i, segment in enumerate(template)
            ]
            logged = redact_path("/" + "/".join(concrete)).strip("/").split("/")
            over_redacted += [
                f"{route.path} at {template[i]!r}"
                for i, segment in enumerate(logged)
                if segment == "<redacted>"
                and (
                    (match := _PATH_PARAMETER.fullmatch(template[i])) is None
                    or match.group(1) not in _CREDENTIAL_PARAMETERS
                )
            ]

        assert routes, "no route was found to check"
        assert not over_redacted, f"redacted, but not a credential: {over_redacted}"

    def test_the_application_config_route_is_logged_as_it_is(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/apply/config") == "/api/v1/public/apply/config"
        )

    def test_every_rule_still_names_a_route(self):
        import src.api.v1.api as api

        mounted = {flag: getattr(api, flag) for flag in _CONDITIONALLY_MOUNTED.values()}
        stale = _stale_rules([route.path for route in _api_routes()], mounted)

        assert not stale, f"redaction rules matching no route: {stale}"

    def test_a_rule_for_an_unmounted_router_is_not_stale(self):
        """Against a core without the portal-login service its routes are
        absent, and the rule for them is still right to keep."""
        paths = [
            route.path
            for route in _api_routes()
            if not route.path.startswith("/api/v1/public/portal-login")
        ]

        assert _stale_rules(paths, {"_PORTAL_LOGIN_IN_CORE": False}) == []
        assert _stale_rules(paths, {"_PORTAL_LOGIN_IN_CORE": True}) == [
            "api/v1/public/portal-login"
        ]

    def test_every_conditional_rule_is_a_rule_and_its_flag_exists(self):
        import src.api.v1.api as api
        from src.middleware.logging_middleware import _SECRET_PATH_SEGMENTS

        prefixes = {prefix for prefix, _ in _SECRET_PATH_SEGMENTS}
        for prefix, flag in _CONDITIONALLY_MOUNTED.items():
            assert prefix in prefixes, prefix
            assert isinstance(getattr(api, flag), bool), flag


class TestPathsLibrariesLogAreRedacted:
    """uvicorn and slowapi log the request path again through loggers of their
    own, past ``AccessLogMiddleware``: uvicorn's access line to stdout, slowapi's
    rate-limit warning to Logfire as well.  Importing the app — which is how
    ``setup_global_logging`` runs, here and in production — has to leave both
    loggers redacting it."""

    _LIBRARIES = ("uvicorn.access", "slowapi")

    @pytest.fixture
    def logged(self):
        messages: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                messages.append(record.getMessage())

        capture = _Capture()
        loggers = [logging.getLogger(name) for name in self._LIBRARIES]
        levels = [logger.level for logger in loggers]
        for logger in loggers:
            logger.addHandler(capture)
            logger.setLevel(logging.INFO)
        yield messages
        for logger, level in zip(loggers, levels, strict=True):
            logger.removeHandler(capture)
            logger.setLevel(level)

    def test_importing_the_app_installs_the_filter_on_both(self):
        import src.main  # noqa: F401
        from src.middleware.logging_middleware import RedactLoggedPaths

        for name in self._LIBRARIES:
            filters = logging.getLogger(name).filters
            assert any(isinstance(f, RedactLoggedPaths) for f in filters), name

    async def test_a_rate_limited_signing_link_logs_no_token(self, logged):
        from httpx import ASGITransport, AsyncClient
        from slowapi import Limiter, _rate_limit_exceeded_handler
        from slowapi.errors import RateLimitExceeded

        import src.main  # noqa: F401

        # ``Request`` is imported at module scope: with postponed annotations
        # FastAPI resolves it from the module, and a local import would turn
        # ``request`` into a required query parameter.
        limiter = Limiter(key_func=lambda request: "203.0.113.9")
        app = FastAPI()
        app.state.limiter = limiter
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

        @app.get("/api/v1/public/sign/{agreement_uuid}/{signer_token}/preview-pdf")
        @limiter.limit("1/minute")
        async def preview(
            request: Request, agreement_uuid: str, signer_token: str
        ) -> dict:
            return {}

        path = "/api/v1/public/sign/agr-1/SEKRET/preview-pdf"
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get(path)).status_code == 200
            assert (await client.get(path)).status_code == 429

        assert [m for m in logged if "exceeded at endpoint" in m] == [
            "ratelimit 1 per 1 minute (203.0.113.9) exceeded at endpoint: "
            "/api/v1/public/sign/agr-1/<redacted>/preview-pdf"
        ]

    def test_the_uvicorn_access_line_logs_no_token_and_no_query(self, logged):
        """Built the way uvicorn's h11 protocol logs a response."""
        from uvicorn.protocols.utils import get_path_with_query_string

        import src.main  # noqa: F401

        scope = {
            "path": "/api/v1/webhooks/motive/SEKRET",
            "query_string": b"secret=SEKRET",
        }
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d',
            "203.0.113.9:4431",
            "POST",
            get_path_with_query_string(scope),
            "1.1",
            200,
        )

        assert logged == [
            '203.0.113.9:4431 - "POST /api/v1/webhooks/motive/<redacted>?<redacted> '
            'HTTP/1.1" 200'
        ]

    def test_an_ordinary_path_is_logged_as_it_is(self, logged):
        import src.main  # noqa: F401

        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d',
            "203.0.113.9:4431",
            "GET",
            "/api/v1/drivers",
            "1.1",
            200,
        )

        assert logged == ['203.0.113.9:4431 - "GET /api/v1/drivers HTTP/1.1" 200']
