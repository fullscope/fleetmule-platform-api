import logging
import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.settings import settings

access_logger = structlog.get_logger(settings.LOG_ACCESS_LOGGER_NAME)

#: What replaces a credential in a logged path.  Kept visible rather than
#: dropped so a log line still reads as the route it was.
_REDACTED = "<redacted>"

#: Path prefixes whose URL carries a bearer credential, and which segment after
#: the prefix that credential is.
#:
#: Several surfaces authenticate with an unguessable token *in the path* — that
#: is the whole access-control model for a binder link handed to a roadside
#: inspector, an application link emailed to a driver applicant, an e-signature
#: link sent to a signer and a portal sign-in grant, and it is how a telematics
#: provider's webhook finds its integration.  Logging the raw path therefore
#: writes a working credential into the log store in plaintext, where it stays
#: valid until the link expires — a webhook token never does — and is readable
#: by anyone with log access.  The route shape is what makes a log line useful;
#: the secret is not.  ``TestEveryTokenRouteIsRedacted`` walks the app's routes:
#: a path parameter named like a credential has to be classified as one or not,
#: every credential has to come out redacted, and nothing else may.
#:
#: Longest prefix first — ``sign/package`` has to be tested before ``sign`` and
#: ``apply/start`` before ``apply``, or the shorter rule redacts the segment
#: beside the credential and leaves the credential.  A rule with no offset names
#: a static route under a credential prefix, ``apply/config``, and wins the same
#: way: otherwise its literal segment is logged as though it were a token.
_SECRET_PATH_SEGMENTS: tuple[tuple[tuple[str, ...], int | None], ...] = (
    (("api", "v1", "public", "binder"), 0),
    (("api", "v1", "public", "invites"), 0),
    (("api", "v1", "invites"), 0),
    (("api", "v1", "public", "apply", "start"), 0),
    (("api", "v1", "public", "apply", "config"), None),
    (("api", "v1", "public", "apply"), 0),
    (("api", "v1", "public", "portal-login"), 0),
    (("api", "v1", "public", "uploads"), 0),
    (("api", "v1", "public", "sign", "package"), 1),
    (("api", "v1", "public", "sign"), 1),
    (("api", "v1", "webhooks", "motive"), 0),
    (("api", "v1", "webhooks", "quest"), 0),
    (("api", "v1", "webhooks", "samsara"), 0),
)


def redact_path(path: str) -> str:
    """A logged path with any URL-borne credential replaced.

    Structural only: the route, the method and the trailing segments survive, so
    ``/api/v1/public/binder/<redacted>/documents/1/files/1`` still tells you
    which surface was hit and how long it took.  Nothing else about the request
    is altered — this is about what lands in the log, not what the app does.
    """
    segments = path.split("/")
    # A leading "/" gives an empty first element; drop it for indexing and put
    # it back by joining the original list.
    parts = [s for s in segments if s]

    for prefix, offset in _SECRET_PATH_SEGMENTS:
        if tuple(parts[: len(prefix)]) != prefix:
            continue
        if offset is None:
            return path
        index = len(prefix) + offset
        if index >= len(parts):
            # The prefix matched but the credential segment is not there — a
            # bare ``/api/v1/public/binder``. Nothing to redact.
            return path
        parts[index] = _REDACTED
        leading = "/" if path.startswith("/") else ""
        trailing = "/" if path.endswith("/") and len(path) > 1 else ""
        return leading + "/".join(parts) + trailing

    return path


class RedactLoggedPaths(logging.Filter):
    """Redact a request path a library writes through its own logger.

    ``AccessLogMiddleware`` redacts the path it logs, but two libraries log the
    same path again: uvicorn's access line, which goes to stdout, and slowapi's
    rate-limit warning, which also reaches Logfire.  Both pass the path as a
    %-format argument, so every string argument that is a path goes through
    :func:`redact_path` here.  Its query string is withheld as well — a webhook's
    ``?secret=`` and an OAuth callback's ``code`` travel there, and the access
    middleware never logs one.

    Installed on the logger, not a handler, so every handler sees the redacted
    record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(_redact_logged_path(arg) for arg in record.args)
        return True


def _redact_logged_path(arg: object) -> object:
    if not isinstance(arg, str) or not arg.startswith("/"):
        return arg
    path, query_mark, _ = arg.partition("?")
    return redact_path(path) + (f"?{_REDACTED}" if query_mark else "")


#: Loggers that write a request path of their own, outside AccessLogMiddleware.
_PATH_LOGGING_LIBRARIES = ("uvicorn.access", "slowapi")
_LOGGED_PATH_REDACTION = RedactLoggedPaths()


def redact_library_paths() -> None:
    """Install :class:`RedactLoggedPaths` on every library logger that logs a path.

    Safe to call more than once: the filter is one shared instance, and
    ``addFilter`` does not add it twice.  uvicorn configures its loggers before
    it imports the app, and a later ``dictConfig`` replaces handlers but keeps
    filters, so installing it during app start-up sticks.
    """
    for name in _PATH_LOGGING_LIBRARIES:
        logging.getLogger(name).addFilter(_LOGGED_PATH_REDACTION)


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
                "path": redact_path(path),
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
