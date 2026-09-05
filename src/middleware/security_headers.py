"""Middleware that injects standard security response headers.

These headers provide defense-in-depth against common web attacks:
- MIME-type sniffing (nosniff)
- Clickjacking (X-Frame-Options)
- Referrer leakage (Referrer-Policy)
- Feature abuse (Permissions-Policy)

They are *defaults*, not overrides.  A route that has already set one of these
headers has made a more specific decision than this middleware can, and gets to
keep it — see ``_apply``.

HSTS is intentionally omitted — it should be set at the reverse proxy
/ load balancer layer (ALB / CloudFront) to avoid issues during local
development over plain HTTP.
"""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Headers added to every HTTP response that has not set them itself.  Kept as
# raw bytes for zero-copy injection into the ASGI response message.
_SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
]

_CSP = b"content-security-policy"
_XFO = b"x-frame-options"
_FRAME_ANCESTORS = b"frame-ancestors"


def _apply(resp_headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    """Fill in the defaults this response has not already answered for itself.

    Two rules, both of which exist because the old unconditional ``extend``
    could not express "this route knows better":

    **A header the response already set wins.**  Appending a second copy does
    not override the first — it produces ``nosniff, nosniff`` at best, and at
    worst a contradictory pair a browser resolves by picking the strictest
    reading.  A route that set the header meant it.

    **``frame-ancestors`` displaces ``X-Frame-Options``.**  XFO cannot name a
    *different* origin — ``ALLOW-FROM`` is dead and unimplemented — so a
    response that must be framed by our own web app has no XFO value available
    to it and has to say so in CSP instead.  Browsers ignore XFO when CSP
    specifies ``frame-ancestors``; this makes that precedence explicit rather
    than leaving a ``DENY`` on the wire that only works because clients are
    expected to disregard it.
    """
    present = {name.lower() for name, _ in resp_headers}
    delegates_framing = any(
        name.lower() == _CSP and _FRAME_ANCESTORS in value.lower()
        for name, value in resp_headers
    )

    for name, value in _SECURITY_HEADERS:
        if name in present:
            continue
        if name == _XFO and delegates_framing:
            continue
        resp_headers.append((name, value))

    return resp_headers


class SecurityHeadersMiddleware:
    """Pure ASGI middleware that adds security headers to all HTTP responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = _apply(list(message.get("headers", [])))
            await send(message)

        await self.app(scope, receive, send_with_security_headers)
