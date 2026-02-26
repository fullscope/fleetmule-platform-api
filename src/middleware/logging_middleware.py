import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.settings import settings

access_logger = structlog.get_logger(settings.LOG_ACCESS_LOGGER_NAME)


class RequestIDMiddleware:
    """
    Pure ASGI middleware that assigns a unique request ID to each request.

    - Reads X-Request-ID from incoming headers, or generates a UUID4.
    - Binds request_id to structlog contextvars (available to ALL logs in that request).
    - Adds X-Request-ID to the response headers.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        request_id = headers.get(b"x-request-id", b"").decode("latin-1") or str(
            uuid.uuid4()
        )

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                resp_headers = list(message.get("headers", []))
                resp_headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = resp_headers
            await send(message)

        await self.app(scope, receive, send_with_request_id)


class AccessLogMiddleware:
    """
    Pure ASGI middleware that logs HTTP request/response details via structlog.

    - Captures method, path, status_code, duration_ms, client_ip, user_agent.
    - Skips /health to reduce noise from load balancer probes.
    - Log level: INFO for 2xx/3xx, WARNING for 4xx, ERROR for 5xx.
    - request_id is auto-included via structlog contextvars (set by RequestIDMiddleware).
    """

    SKIP_PATHS: set[str] = {"/health"}

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path in self.SKIP_PATHS:
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "")
        client = scope.get("client")
        client_ip = client[0] if client else "unknown"

        headers = dict(scope.get("headers", []))
        user_agent = headers.get(b"user-agent", b"").decode("latin-1", errors="replace")

        start_time = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            status_code = 500
            raise
        finally:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

            log_data = {
                "method": method,
                "path": path,
                "status_code": status_code,
                "duration_ms": duration_ms,
                "client_ip": client_ip,
                "user_agent": user_agent,
            }

            if status_code >= 500:
                access_logger.error("http_request", **log_data)
            elif status_code >= 400:
                access_logger.warning("http_request", **log_data)
            else:
                access_logger.info("http_request", **log_data)
