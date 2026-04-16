"""RBAC v2 per-request cache lifecycle middleware (RBV2.4).

This ASGI middleware calls
:func:`~fleetmule_core.rbac.cache.clear_request_cache` at request START and in
a ``finally`` block AFTER the response is sent.  The double-clear pattern
prevents stale permission decisions from leaking across requests when asyncio
workers reuse task/context state (e.g. in Celery or uvicorn with a small
thread-pool).

Wire-up (``src/main.py``)::

    from src.middleware.rbac_cache import RBACCacheMiddleware
    app.add_middleware(RBACCacheMiddleware)
"""

import structlog
from fleetmule_core.rbac.cache import clear_request_cache
from starlette.types import ASGIApp, Receive, Scope, Send

log = structlog.get_logger()


class RBACCacheMiddleware:
    """ASGI middleware that owns the per-request RBAC permission-cache lifecycle.

    On every HTTP/WebSocket scope the middleware:

    1. Calls :func:`clear_request_cache` **before** the request is handled —
       this initialises a fresh ``{}`` dict in the ContextVar so that the
       first permission check for this request has an empty (but non-None)
       cache.
    2. Awaits the downstream app (routes + dependencies) normally.
    3. Calls :func:`clear_request_cache` again in a ``finally`` block —
       this resets the ContextVar back to ``{}`` so that any task reuse in
       the same asyncio context cannot observe the previous request's cached
       decisions.

    Non-HTTP scopes (``lifespan``) are passed through unchanged.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Clear before — bound the cache to this request only.
        clear_request_cache()
        try:
            await self.app(scope, receive, send)
        finally:
            # Clear after — prevent cross-request contamination on worker reuse.
            clear_request_cache()
