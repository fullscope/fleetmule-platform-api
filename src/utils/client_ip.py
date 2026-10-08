"""The client address of a request, as the trusted proxies reported it.

``ProxyHeadersMiddleware`` (``main.py``) rewrites ``scope["client"]`` from
``X-Forwarded-For``, walking it from the right and stopping at the first
address that is not a trusted proxy. Reading the header itself skips that walk:
its first entry is whatever the client wrote, so a limit keyed on it or a log
recording it holds the address the caller chose. Read this instead.
"""

from __future__ import annotations

from typing import Any


def scope_client_ip(scope: dict[str, Any]) -> str | None:
    """The proxy-resolved client address, or ``None`` when the scope has none."""
    client = scope.get("client")
    if client and isinstance(client, list | tuple):
        return str(client[0])
    return None
