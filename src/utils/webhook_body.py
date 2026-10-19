"""Reading a webhook's JSON body without turning a bad one into a 500.

A provider's body is whatever reached the route: after signature checks it is
usually the provider's, but a malformed one — truncated, not UTF-8, a JSON
array where an object belongs, ``"data": null`` — raised out of ``json.loads``
or the first ``.get`` and answered 500. Some providers count 500s against the
subscription (Samsara disables a webhook after repeated failures), and none of
them can do anything with one.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Request


def json_object(raw: bytes | str) -> dict[str, Any]:
    """*raw* parsed as a JSON object, or a 400.

    ``ValueError`` covers both malformed JSON and bytes that are not UTF-8
    (``UnicodeDecodeError`` is a ``ValueError``); catching only
    ``JSONDecodeError`` let the second through.
    """
    try:
        value = json.loads(raw)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from None
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="JSON object required")
    return value


def as_dict(value: object) -> dict[str, Any]:
    """*value* when it is an object, else ``{}`` — for nested fields read with ``.get``."""
    return value if isinstance(value, dict) else {}


def webhook_body_limit(setting: str):
    """A router dependency refusing a body larger than ``settings.<setting>``.

    Webhook routes read the whole body into memory, and some store it (the
    Samsara ledger keeps the parsed payload). The declared length is refused
    up front; a body sent without one, or longer than it declared, is read up
    to the limit and refused there. What was read is kept on the request, so
    the route's own ``request.body()`` / ``request.form()`` get it.
    """
    from src.settings import get_settings

    async def _limit(request: Request) -> None:
        max_bytes = getattr(get_settings(), setting)
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > max_bytes:
            raise HTTPException(status_code=413, detail="Payload too large")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > max_bytes:
                raise HTTPException(status_code=413, detail="Payload too large")
        # Starlette serves body(), json() and form() from ``_body`` once set.
        request._body = bytes(body)

    return _limit
