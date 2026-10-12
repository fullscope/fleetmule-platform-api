"""Refuse request bodies over a size limit before anything reads them.

Starlette parses a multipart body, spooling every part, before a route runs,
and several routes then read the file whole; nothing in front of the API (ALB,
no WAF) bounds a request's size. So a 200 MB upload was buffered in full on a
one-worker task before being refused, and a JSON body had no limit at all
(ENG-1041). Routes still apply their own, smaller limits; this is the ceiling.
"""

from __future__ import annotations

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_DETAIL = "Request body too large"


class _BodyTooLarge(HTTPException):
    """Raised out of ``receive`` by the read that crosses the limit.

    An ``HTTPException`` so FastAPI's body parsing re-raises it as is (any other
    exception there becomes a 400) and, inside a route, its handler answers 413.
    Outside FastAPI's handling it unwinds to ``BodySizeLimitMiddleware``.
    """

    def __init__(self) -> None:
        super().__init__(status_code=413, detail=_DETAIL)


class BodySizeLimitMiddleware:
    """413 for a body over *max_bytes*, declared or streamed.

    A declared ``Content-Length`` over the limit is answered before the app
    runs. A body sent without one (chunked) is counted as it is read, and the
    read that crosses the limit raises out of ``receive``. Whatever reads the
    body (a route, or the agent-policy and agent-input middlewares, which drain
    it outside FastAPI's exception handling), the exception unwinds to here and
    the 413 is sent directly, unless the response has already started. So it
    must be added after every middleware that reads a body.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length")
        if (
            declared is not None
            and declared.isdigit()
            and int(declared) > self.max_bytes
        ):
            response = JSONResponse({"detail": _DETAIL}, status_code=413)
            await response(scope, receive, send)
            return

        received = 0
        exceeded = False
        started = False

        async def counting_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            pass
        except Exception:
            # A route that caught the read error and failed some other way
            # still answers 413: the request was refused for its size.
            if not exceeded or started:
                raise
        if exceeded and not started:
            response = JSONResponse({"detail": _DETAIL}, status_code=413)
            await response(scope, receive, send)
