"""The policy gate for a write an agent sends over REST.

The Tier-2 REST tools, every headless run and the MCP proxy's in-process calls
reach the routes with the bot key (``X-Bot-Api-Key`` plus the user it acts as,
``api/deps.py`` Path 2). Nothing in RBAC separates that from the user clicking,
so this is where the carrier's autonomy policy has its say — before the route
runs, and only on the requests an agent makes:

* a mutating method, carrying the bot key, on a route that declares which
  action it is (``src/api/agent_action.py``);
* for a carrier the platform has switched governance on for.

Everything else goes straight through: a person's bearer token, a read, a
route that declares no side effect, a carrier off the allowlist and — the day
this deploys — every request, because the platform flag is off. Those checks
read no body and run no query, and they run first.

A governed request is described to ``fleetmule_core``'s gate and answered:

* **proceed** — sent on to the route. When the policy recorded it (an action
  Molly may take on her own), the row is settled from the response.
* **held** for a person, **deferred** until quiet hours end, or **recorded
  only** — 409 with the gate's detail, and the route does not run.
* **refused** — 403, or 413 for a body too large to hold for approval.

Who is asking: the acting user, except when that is Molly's service identity —
then the human named in ``X-Fleetmule-Requested-By``, if they are an active
member of the carrier (``_requester``). The header is ignored from anyone else.

A request this cannot attribute — a wrong key, a user that does not resolve —
also goes through, to the authentication that refuses it today.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi.routing import APIRoute
from fleetmule_core.db.session import get_db
from fleetmule_core.models.document import normalize_entity_type
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.services.agent_actions import gate, service
from sqlmodel import select
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.agent_action import NO_SIDE_EFFECT, declared_action, governed_carriers
from src.api.deps import _resolve_user_by_surface
from src.events.types import AgentEventType
from src.mcp.bot_auth_middleware import ALLOWED_SURFACES
from src.services.agent_actions.realtime import publish_from_app
from src.settings import get_settings
from src.utils.secret_compare import secrets_equal

logger = structlog.get_logger(__name__)

__all__ = ["AgentPolicyMiddleware"]

_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: Path parameters that name the carrier directly.
_CARRIER_PARAMS = ("carrier_id", "client_id")

#: A route nested under a conversation rather than a carrier takes the
#: conversation's carrier — looked up only once governance is known to be on.
_CONVERSATION_PARAM = "conversation_id"

#: Path parameters that are scope, not the record a request is about.
_SCOPE_PARAMS = frozenset({*_CARRIER_PARAMS})

#: How much of a response is kept to settle an action the gate let through.
_RESPONSE_CAPTURE_BYTES = 64 * 1024

_REFUSED_STATUS = {gate.POLICY_DENIED: 403, gate.TOO_LARGE: 413}


class AgentPolicyMiddleware:
    """Pure ASGI, so a request it does not govern is not buffered or copied."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        governed = _governed_route(scope)
        if governed is None:
            await self.app(scope, receive, send)
            return
        await self._govern(scope, receive, send, *governed)

    async def _govern(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        route: APIRoute,
        path_params: dict[str, Any],
        action_type: str,
        allowlist: frozenset[int],
    ) -> None:
        body = await _read_body(receive)
        if body is None:
            return  # the client went away before sending the whole request
        replay = _replaying(body, receive)
        headers = Headers(scope=scope)

        permission_key = _permission_key(route)
        async with _session(scope) as db:
            user = await _acting_user(db, headers)
            carrier_id = await _carrier_id(db, path_params)
            requester = (
                await _requester(db, user, carrier_id, headers)
                if user is not None
                and carrier_id is not None
                and carrier_id in allowlist
                else user
            )
            if (
                user is None
                or requester is None
                or carrier_id is None
                or carrier_id not in allowlist
                or not await _may_request(db, requester, carrier_id, permission_key)
            ):
                result = None
            else:
                entity_type, entity_id = _entity(path_params)
                result = await gate.gate_agent_request(
                    db,
                    carrier_id=carrier_id,
                    action_type=action_type,
                    request=gate.AgentRequest(
                        method=scope["method"],
                        path=scope["path"],
                        query=scope.get("query_string", b"").decode("latin-1"),
                        content_type=headers.get("content-type"),
                        body=body,
                    ),
                    acting_user=user,
                    source_kind=gate.coerce_source_kind(
                        headers.get("x-fleetmule-agent-source")
                    ),
                    summary=_summary(route, entity_type, entity_id),
                    requested_by_user_id=requester.id,
                    # A ``candidate_id`` route is about a drivers row, filed as
                    # ``driver`` (ENG-947); the summary keeps the route's word.
                    entity_type=(
                        normalize_entity_type(entity_type) if entity_type else None
                    ),
                    entity_id=entity_id,
                    permission_key=permission_key,
                )
                # Read before the commit, which may expire the row.
                action_id = result.action.id if result.action is not None else None
                detail = result.detail()
                await db.commit()

        if result is None:
            await self.app(scope, replay, send)
            return

        if action_id is not None or result.verdict is not gate.GateVerdict.proceed:
            # Not for a carrier whose policy is off: nothing was decided there,
            # and every one of its writes would log this.
            logger.info(
                "agent_policy_decided",
                operation_id=route.operation_id,
                action_type=action_type,
                carrier_id=carrier_id,
                verdict=result.verdict.value,
                reason=detail.get("reason"),
                action_id=action_id,
            )
        if detail.get("code") == gate.APPROVAL_REQUIRED and action_id is not None:
            # Past the commit, so a browser refetching on it finds the proposal.
            await publish_from_app(
                scope.get("app"),
                AgentEventType.ACTION_PROPOSED,
                carrier_id=carrier_id,
                action_id=action_id,
                status=detail["status"],
            )
        if result.verdict is gate.GateVerdict.proceed:
            if action_id is None:
                await self.app(scope, replay, send)
            else:
                await self._run_and_settle(scope, replay, send, carrier_id, action_id)
            return

        status_code = _REFUSED_STATUS.get(detail["code"], 409)
        response = JSONResponse(status_code=status_code, content={"detail": detail})
        await response(scope, replay, send)

    async def _run_and_settle(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        carrier_id: int,
        action_id: int,
    ) -> None:
        """Send an allowed request on, then record how it went on its row."""
        status_code: int | None = None
        captured = bytearray()

        async def capturing_send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                room = _RESPONSE_CAPTURE_BYTES - len(captured)
                if room > 0:
                    captured.extend(message.get("body", b"")[:room])
            await send(message)

        try:
            await self.app(scope, receive, capturing_send)
        finally:
            await _settle(scope, carrier_id, action_id, status_code, bytes(captured))


def _governed_route(
    scope: Scope,
) -> tuple[APIRoute, dict[str, Any], str, frozenset[int]] | None:
    """The route, its path parameters, declared action and allowlist — or ``None``.

    ``None`` means the request is not one to govern. Every check here is free:
    no body is read and no query runs, and the platform flag is checked before
    anything else, so a deploy with governance off pays one settings lookup per
    bot-key write.
    """
    if scope["type"] != "http" or scope.get("method") not in _MUTATING_METHODS:
        return None
    headers = Headers(scope=scope)
    bot_key = headers.get("x-bot-api-key")
    if not bot_key:
        return None
    allowlist = governed_carriers()
    if not allowlist:
        return None
    matched = _match(scope)
    if matched is None:
        return None
    route, path_params = matched
    action_type = declared_action(route.openapi_extra)
    if action_type is None or action_type == NO_SIDE_EFFECT:
        return None
    carrier_id = _carrier_in_path(path_params)
    if carrier_id is None and _CONVERSATION_PARAM not in path_params:
        return None  # not carrier-scoped: there is no carrier policy to consult
    if carrier_id is not None and carrier_id not in allowlist:
        return None
    expected = get_settings().BOT_API_KEY.get_secret_value()
    if not secrets_equal(bot_key, expected):
        return None
    return route, path_params, action_type, allowlist


def _match(scope: Scope) -> tuple[APIRoute, dict[str, Any]] | None:
    app = scope.get("app")
    for route in getattr(app, "routes", ()):
        if not isinstance(route, APIRoute):
            continue
        match, child_scope = route.matches(scope)
        if match is Match.FULL:
            return route, dict(child_scope.get("path_params", {}))
    return None


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _carrier_in_path(path_params: dict[str, Any]) -> int | None:
    for name in _CARRIER_PARAMS:
        if name in path_params:
            return _as_int(path_params[name])
    return None


async def _carrier_id(db: Any, path_params: dict[str, Any]) -> int | None:
    carrier_id = _carrier_in_path(path_params)
    if carrier_id is not None:
        return carrier_id
    conversation_id = _as_int(path_params.get(_CONVERSATION_PARAM))
    if conversation_id is None:
        return None
    conversation = await db.get(UcConversation, conversation_id)
    return conversation.carrier_id if conversation is not None else None


def _entity(path_params: dict[str, Any]) -> tuple[str | None, int | None]:
    """The record the request is about: the innermost ``*_id`` in its path."""
    for name in reversed(list(path_params)):
        if name.endswith("_id") and name not in _SCOPE_PARAMS:
            entity_id = _as_int(path_params[name])
            if entity_id is not None:
                return name.removesuffix("_id"), entity_id
    return None, None


def _summary(route: APIRoute, entity_type: str | None, entity_id: int | None) -> str:
    """What the approver is asked about, from the route's own description."""
    first_line = (route.description or "").strip().splitlines()
    text = (route.summary or (first_line[0] if first_line else "")).strip()
    text = text.rstrip(".") or (route.name or "").replace("_", " ").capitalize()
    if entity_type is not None:
        text = f"{text} ({entity_type.replace('_', ' ')} {entity_id})"
    return text


def _permission_key(route: APIRoute) -> str | None:
    """The carrier permission the route enforces, if it declares one."""
    pending = list(route.dependant.dependencies)
    while pending:
        dependency = pending.pop(0)
        key = getattr(dependency.call, "permission_key", None)
        if isinstance(key, str):
            return key
        pending.extend(dependency.dependencies)
    return None


async def _may_request(
    db: Any, requester: Any, carrier_id: int, permission_key: str | None
) -> bool:
    """Whether the person asking holds the permission the route enforces.

    Asked before anything is held. A request the person could not make is the
    route's to refuse, with the 403 it answers today; held instead, it would
    reach an approver who does hold the permission, and the approval would carry
    out as them what RBAC refused the person asking.

    *requester* is the acting user, except for an unattended run acting as Molly
    (see :func:`_requester`): her own permissions are deliberately thin, so the
    question there is the human the run is for.
    """
    if permission_key is None:
        return True
    return await has_carrier_permission(db, requester, carrier_id, permission_key)


def _requested_by(headers: Headers) -> int | None:
    value = headers.get("x-fleetmule-requested-by")
    return _as_int(value) if value and value.isdigit() else None


def _is_molly(user: Any) -> bool:
    """Whether *user* is the Molly service identity, matched the way core finds her.

    The flag **and** the address, as ``get_molly_user`` reads them: a person's
    account created with her address must never be taken for her, since being
    her is what lets a request name somebody else as its requester. ``False`` at
    a ``fleetmule-core`` pin that predates the identity service.
    """
    if getattr(user, "is_service", False) is not True:
        return False
    try:
        from fleetmule_core.services.agent_identity_service import (  # noqa: PLC0415
            MOLLY_SERVICE_EMAIL,
        )
    except ModuleNotFoundError:
        return False
    return user.email == MOLLY_SERVICE_EMAIL


async def _requester(db: Any, user: Any, carrier_id: int, headers: Headers) -> Any:
    """The user a governed request is held on behalf of.

    ``X-Fleetmule-Requested-By`` is a header the bot key's holder writes, so it
    is **never** taken on its word. It is honoured only when the acting user is
    Molly's service identity — an unattended run, acting as herself for the
    person who owns the automation — and then only for a named user who is
    active, is a person (not a service account) and is a member of *this*
    carrier. Anything else is ignored and the acting user is the requester, so
    naming somebody else can neither borrow their permissions nor attribute a
    proposal to them.

    That is what keeps the permission check meaningful. Molly lacks the Tier-B
    permissions (``settings.manage``, ``hiring.manage``…), so checked as herself
    every such write would be a 403 rather than a proposal; checked as the
    owner, it is held, and the approver's own RBAC governs the replay either
    way. Nothing here lends anyone authority: the row is proposed, not run.
    """
    named_id = _requested_by(headers)
    if named_id is None or named_id == user.id or not _is_molly(user):
        return user
    named = await db.get(User, named_id)
    if (
        named is None
        or not named.is_active
        or getattr(named, "is_service", False) is True
        or not await _is_member(db, named_id, carrier_id)
    ):
        logger.warning(
            "agent_policy_requester_ignored",
            carrier_id=carrier_id,
            requested_by_user_id=named_id,
        )
        return user
    return named


async def _is_member(db: Any, user_id: int, carrier_id: int) -> bool:
    row = await db.exec(
        select(UserCarrierRole.id)
        .where(
            UserCarrierRole.user_id == user_id,
            UserCarrierRole.carrier_id == carrier_id,
        )
        .limit(1)
    )
    return row.first() is not None


async def _acting_user(db: Any, headers: Headers) -> Any | None:
    """The user the bot key acts as, resolved the way ``api/deps.py`` Path 2 does."""
    settings = get_settings()
    user_ref = headers.get("x-fleetmule-user-id")
    if not user_ref and settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED:
        user_ref = headers.get("x-telegram-user-id")
    surface = headers.get("x-fleetmule-surface") or "tgbot_legacy"
    if not user_ref or surface not in ALLOWED_SURFACES:
        return None
    user = await _resolve_user_by_surface(db, user_ref, surface)
    return user if user is not None and user.is_active else None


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
    """A ``receive`` that hands the route the body this middleware already read."""
    delivered = False

    async def replay() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


@asynccontextmanager
async def _session(scope: Scope) -> AsyncIterator[Any]:
    """A session from the provider the routes use, override included."""
    app = scope.get("app")
    overrides = getattr(app, "dependency_overrides", {})
    provider = overrides.get(get_db, get_db)
    sessions = provider()
    try:
        yield await sessions.__anext__()
    finally:
        await sessions.aclose()


async def _settle(
    scope: Scope,
    carrier_id: int,
    action_id: int,
    status_code: int | None,
    body: bytes,
) -> None:
    """Record the outcome of an allowed request, then publish it.

    Never raises past the response.
    """
    succeeded = status_code is not None and 200 <= status_code < 300
    try:
        async with _session(scope) as db:
            action = await service.get_action(
                db, carrier_id=carrier_id, action_id=action_id
            )
            action = await service.record_outcome(
                db,
                action=action,
                succeeded=succeeded,
                result=(
                    service.bounded_result(status_code, body)
                    if status_code is not None
                    else None
                ),
                error=(
                    None
                    if succeeded
                    else f"HTTP {status_code}"
                    if status_code is not None
                    else "The route raised before responding."
                ),
            )
            settled = action.status.value
    except Exception:
        # The response has gone; a row left ``executing`` is settled as
        # interrupted by the sweep instead, which publishes it then.
        logger.exception("agent_policy_settle_failed", action_id=action_id)
        return
    # Past the commit, so a browser refetching on it finds the outcome — the
    # event a run the worker carries out publishes too.
    await publish_from_app(
        scope.get("app"),
        AgentEventType.ACTION_EXECUTED,
        carrier_id=carrier_id,
        action_id=action_id,
        status=settled,
    )
