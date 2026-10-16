import asyncio
import json

import jwt
import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from redis.asyncio import Redis
from sqlmodel import select

from src.events.types import AgentEventType, UcEventType
from src.services.unifiedchat_service.ws_channel_visibility import ChannelVisibility
from src.settings import get_settings

logger = structlog.get_logger(__name__)
router = APIRouter()

# All event channels the frontend should receive. An agent-action event carries
# ``carrier_id``, so the same visibility rule applies to it.
_CHANNELS = [e.value for e in UcEventType] + [e.value for e in AgentEventType]

#: Channels whose events are one person's: each reaches the user its payload
#: names in ``user_id``, and nobody else at the carrier. A digest is that
#: person's alone, down to which records it lists.
_PERSONAL_CHANNELS = frozenset({AgentEventType.DIGEST_READY.value})

#: How often an open socket re-reads its user's carrier membership.
SCOPE_REFRESH_SECONDS = 60


async def _resolve_ws_user(
    websocket: WebSocket, token: str
) -> tuple[User | None, set[int], bool]:
    """
    Validate JWT and resolve the user's UnifiedChat event scope.

    Returns ``(user, member_carrier_ids, include_null)``:
        - ``member_carrier_ids`` — carriers the user holds a
          ``user_carrier_roles`` row in.  Required for every user;
          ``super_admin``/``admin`` get no implicit bypass.
        - ``include_null`` — whether the user may also receive events
          whose carrier_id is None (platform primary inbox).  Only
          ``super_admin``/``admin`` get this.

    Returns ``(None, set(), False)`` on auth failure.
    """
    settings = get_settings()
    secret = settings.SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()

    try:
        payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])
        # Only an access token: the same key signs the MFA step-up token
        # issued after the password alone, and reset and connector tokens.
        if payload.get("type") != "access":
            raise ValueError("not an access token")
        user_id = int(payload["sub"])
    except Exception:
        logger.debug("ws_auth_failed", exc_info=True)
        return None, set(), False

    return await _load_scope(websocket, user_id)


async def _load_scope(
    websocket: WebSocket, user_id: int
) -> tuple[User | None, set[int], bool]:
    """The user's current scope, or ``(None, set(), False)`` if they may not have one.

    Read at connect and again every :data:`SCOPE_REFRESH_SECONDS`: HTTP
    re-checks membership on every request, and a socket left on the connect-time
    answer kept streaming a carrier's events to someone removed from it, or
    deactivated, until the browser closed.
    """
    session_factory = websocket.app.state.unifiedchat_db_session
    async with session_factory() as db:
        user = await User.find(db, id=user_id)
        if not user or not user.is_active:
            return None, set(), False

        include_null = user.role in (
            SystemRoleEnum.super_admin,
            SystemRoleEnum.admin,
        )
        # Soft-deleted carriers excluded, as get_carrier_ids does for HTTP.
        result = await db.exec(
            select(UserCarrierRole.carrier_id)
            .join(Client, Client.id == UserCarrierRole.carrier_id)
            .where(UserCarrierRole.user_id == user.id, Client.deleted_at.is_(None))
        )
        return user, set(result.all()), include_null


def _event_visible_to(
    data: dict,
    member_carrier_ids: set[int],
    include_null: bool,
    *,
    channel: str,
    user_id: int,
) -> bool:
    """Apply UcScope-style visibility to a UC pub/sub event payload.

    Visibility rules:
        - ``audience_carrier_ids`` is a list (set by call routing): the
          user sees the event iff at least one listed carrier is in
          ``member_carrier_ids``.  An *empty* audience list marks an
          admin-only event — visible only when ``include_null`` is True.
        - Otherwise, the legacy ``carrier_id`` field controls visibility:
            * ``carrier_id`` is non-null → visible iff in membership.
            * ``carrier_id`` is null (platform primary inbox event) →
              visible iff ``include_null``.
        - An event on a channel in :data:`_PERSONAL_CHANNELS` must also name
          this user in ``user_id``; carrier membership alone is not enough.

    Under this policy admins/super_admins do NOT receive events for
    carriers they have no ``user_carrier_roles`` row in; only their
    member carriers plus the platform primary inbox.
    """
    if channel in _PERSONAL_CHANNELS and data.get("user_id") != user_id:
        return False
    event_audience = data.get("audience_carrier_ids")
    if isinstance(event_audience, list):
        if not event_audience:
            return include_null
        return bool(set(event_audience) & member_carrier_ids)
    event_carrier = data.get("carrier_id")
    if event_carrier is None:
        return include_null
    return event_carrier in member_carrier_ids


@router.websocket("")
async def inbox_ws(websocket: WebSocket):
    """
    WebSocket endpoint that bridges Redis pub/sub events to the browser.

    Auth: the client sends a JWT token as the first message after connecting.
    Events are filtered by the user's role-based carrier scope.
    """
    await websocket.accept()

    # --- Authenticate via first message ---
    try:
        raw = await asyncio.wait_for(websocket.receive_text(), timeout=10)
        auth_payload = json.loads(raw)
        token = auth_payload.get("token")
        if not token:
            await websocket.close(code=4001, reason="Missing token")
            return
    except (TimeoutError, json.JSONDecodeError, KeyError):
        await websocket.close(code=4001, reason="Auth timeout or invalid payload")
        return

    user, member_carrier_ids, include_null = await _resolve_ws_user(websocket, token)
    if not user:
        await websocket.close(code=4003, reason="Invalid token")
        return

    logger.info(
        "ws_connected",
        user_id=user.id,
        carrier_scope=sorted(member_carrier_ids),
        include_null=include_null,
    )

    # Read by the reader on every event, replaced by the refresher.
    scope = {"carrier_ids": member_carrier_ids, "include_null": include_null}
    # Per-role channel access, within the carrier scope above.
    visibility = ChannelVisibility(websocket.app.state.unifiedchat_db_session, user)

    # --- Subscribe to Redis pub/sub ---
    redis: Redis = websocket.app.state.unifiedchat_redis
    pubsub = redis.pubsub()
    await pubsub.subscribe(*_CHANNELS)

    async def _reader():
        """Forward Redis pub/sub messages to the WebSocket client."""
        try:
            async for msg in pubsub.listen():
                if msg["type"] != "message":
                    continue
                try:
                    data = json.loads(msg["data"])
                except (json.JSONDecodeError, TypeError):
                    continue

                # Only forward events the user's UC scope allows — every
                # user (admins included) must hold an explicit carrier
                # membership for non-NULL carrier events.  Platform
                # primary inbox events (carrier_id=None) are restricted
                # to ``include_null=True`` (admin/super_admin).  See
                # ``_event_visible_to`` for the full rules.
                channel = (
                    msg["channel"]
                    if isinstance(msg["channel"], str)
                    else msg["channel"].decode()
                )
                if not _event_visible_to(
                    data,
                    scope["carrier_ids"],
                    scope["include_null"],
                    channel=channel,
                    user_id=user.id,
                ):
                    continue
                if not await visibility.allows(channel, data):
                    continue

                event = {"event": channel, "data": data}
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.error("ws_reader_error", exc_info=True)

    async def _pinger():
        """Send periodic pings to keep the connection alive."""
        try:
            while True:
                await asyncio.sleep(25)
                await websocket.send_json({"event": "ping"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("ws_pinger_error", error=str(exc))

    async def _scope_refresher():
        """Re-read membership; close the socket once the user may not hold one.

        A failed read keeps the last scope and tries again next tick, rather
        than ending the refresh and leaving that scope in place for good.
        """
        while True:
            await asyncio.sleep(SCOPE_REFRESH_SECONDS)
            try:
                current, carrier_ids, null_ok = await _load_scope(websocket, user.id)
            except Exception:
                logger.error("ws_scope_refresh_error", user_id=user.id, exc_info=True)
                continue
            if current is None:
                logger.info("ws_closed_user_inactive", user_id=user.id)
                try:
                    await websocket.close(code=4003, reason="Access revoked")
                except Exception:
                    logger.debug("ws_close_after_revoke_failed", exc_info=True)
                return
            scope["carrier_ids"] = carrier_ids
            scope["include_null"] = null_ok

    reader_task = asyncio.create_task(_reader())
    pinger_task = asyncio.create_task(_pinger())
    refresh_task = asyncio.create_task(_scope_refresher())

    try:
        # Keep connection open — wait for client disconnect
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        reader_task.cancel()
        pinger_task.cancel()
        refresh_task.cancel()
        await pubsub.unsubscribe(*_CHANNELS)
        await pubsub.close()
        logger.info("ws_disconnected", user_id=user.id)
