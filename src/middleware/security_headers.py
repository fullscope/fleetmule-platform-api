"""Middleware that injects standard security response headers.

These headers provide defense-in-depth against common web attacks:
- MIME-type sniffing (nosniff)
- Clickjacking (X-Frame-Options)
- Referrer leakage (Referrer-Policy)
- Feature abuse (Permissions-Policy)

HSTS is intentionally omitted — it should be set at the reverse proxy
/ load balancer layer (ALB / CloudFront) to avoid issues during local
development over plain HTTP.
"""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Headers appended to every HTTP response.  Kept as raw bytes for
# zero-copy injection into the ASGI response message.
_SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
]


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
                resp_headers = list(message.get("headers", []))
                resp_headers.extend(_SECURITY_HEADERS)
                message["headers"] = resp_headers
            await send(message)

        await self.app(scope, receive, send_with_security_headers)
