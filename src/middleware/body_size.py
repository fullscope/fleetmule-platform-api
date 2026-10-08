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


class BodySizeLimitMiddleware:
    """413 for a body over *max_bytes*, declared or streamed.

    A declared ``Content-Length`` over the limit is answered before the app
    runs. A body sent without one (chunked) is counted as it is read, and the
    read that crosses the limit raises a 413 inside the request, where
    FastAPI's exception handling turns it into the response.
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

        async def counting_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(status_code=413, detail=_DETAIL)
            return message

        await self.app(scope, counting_receive, send)
