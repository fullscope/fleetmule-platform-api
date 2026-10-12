"""Refuse, from an agent, the body fields a route says an agent may not send.

A route declares them with ``server_owned=`` on ``agent_action(...)`` (see
``src/api/agent_action.py``): the hiring step statuses, an archived or
terminated ``status``, ``send_sms`` on the application links. The agent tool
manifest stops *offering* those fields; this is the other half, because a model
holding an old schema, a hallucinated field, or a prompt that says "set the
status to terminated" will send one anyway, and a 200 that quietly did it is
the failure this exists to prevent.

An agent-originated call is one that carries the bot key (``X-Bot-Api-Key``) —
the Tier-2 REST tools, the headless runners and the MCP proxy's in-process
calls, the same test ``agent_policy`` and ``get_request_source`` apply. A
person's bearer token is never touched, so the web app keeps sending every
field it sends today. A wrong key is passed straight on to the authentication
that refuses it.

The refusal is a 422 in FastAPI's own validation shape, so the REST client that
already summarises those summarises this one, and the message names the field
and says what to do instead::

    {"detail": [{"type": "agent_input_not_allowed",
                 "loc": ["body", "application_status"],
                 "msg": "application_status cannot be set by an agent: ...",
                 "input": "submitted"}]}

Pure ASGI and cheap on the common path: no header, no work; a bot-key write to a
route with no declaration costs one lookup in a precomputed table.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from fastapi.routing import APIRoute
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.agent_action import declared_server_owned
from src.settings import get_settings
from src.utils.secret_compare import secrets_equal

logger = structlog.get_logger(__name__)

__all__ = ["AgentInputMiddleware", "refused_fields"]

_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def refused_fields(
    body: Any, server_owned: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """The FastAPI-shaped errors for each declared field *body* sends.

    A field forbidden outright is refused whenever the key is present, null
    included: ``"contract_status": null`` on a PATCH clears the column, which is
    as much a write as any other value. A field forbidden for certain values is
    refused only when it carries one, compared case-insensitively because the
    enums are.
    """
    if not isinstance(body, dict):
        return []
    errors: list[dict[str, Any]] = []
    for name, spec in server_owned.items():
        if name not in body:
            continue
        value = body[name]
        values = spec.get("values")
        if values is not None:
            forbidden = {str(v).lower() for v in values}
            if not (isinstance(value, str) and value.lower() in forbidden):
                continue
            message = f"{name} cannot be set to {value!r} by an agent: {spec['reason']}"
        else:
            message = f"{name} cannot be set by an agent: {spec['reason']}"
        errors.append(
            {
                "type": "agent_input_not_allowed",
                "loc": ["body", name],
                "msg": message,
                "input": value,
            }
        )
    return errors


class AgentInputMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._declared: list[tuple[APIRoute, dict[str, dict[str, Any]]]] | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") not in _BODY_METHODS
            or not _is_json(scope)
        ):
            await self.app(scope, receive, send)
            return
        bot_key = Headers(scope=scope).get("x-bot-api-key")
        if not bot_key:
            await self.app(scope, receive, send)
            return
        declared = self._declarations(scope)
        match = _match(scope, declared)
        if match is None or not _is_the_bot_key(bot_key):
            await self.app(scope, receive, send)
            return
        route, server_owned = match

        body = await _read_body(receive)
        if body is None:
            return  # the client went away before sending the whole request
        replay = _replaying(body, receive)

        errors = refused_fields(_parse(body), server_owned)
        if not errors:
            await self.app(scope, replay, send)
            return

        logger.info(
            "agent_input_refused",
            operation_id=route.operation_id,
            fields=[e["loc"][-1] for e in errors],
        )
        response = JSONResponse(status_code=422, content={"detail": errors})
        await response(scope, replay, send)

    def _declarations(
        self, scope: Scope
    ) -> list[tuple[APIRoute, dict[str, dict[str, Any]]]]:
        """The routes that declare server-owned fields, found once per process."""
        if self._declared is None:
            app = scope.get("app")
            self._declared = [
                (route, owned)
                for route in getattr(app, "routes", ())
                if isinstance(route, APIRoute)
                and (owned := declared_server_owned(route.openapi_extra))
            ]
        return self._declared


def _is_json(scope: Scope) -> bool:
    content_type = Headers(scope=scope).get("content-type", "")
    return "json" in content_type.lower()


def _is_the_bot_key(presented: str) -> bool:
    return secrets_equal(presented, get_settings().BOT_API_KEY.get_secret_value())


def _match(
    scope: Scope, declared: list[tuple[APIRoute, dict[str, dict[str, Any]]]]
) -> tuple[APIRoute, dict[str, dict[str, Any]]] | None:
    for route, owned in declared:
        match, _ = route.matches(scope)
        if match is Match.FULL:
            return route, owned
    return None


def _parse(body: bytes) -> Any:
    try:
        return json.loads(body) if body else None
    except (ValueError, UnicodeDecodeError):
        return None  # the route's own validation answers a malformed body


async def _read_body(receive: Receive) -> bytes | None:
    chunks: list[bytes] = []
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            return b"".join(chunks)


def _replaying(body: bytes, receive: Receive) -> Receive:
    delivered = False

    async def replay() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay
