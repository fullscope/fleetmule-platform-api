import asyncio
import json

import jwt
import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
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
        user_id = int(payload["sub"])
    except Exception:
        logger.debug("ws_auth_failed", exc_info=True)
        return None, set(), False

    # Get a DB session from the app's unifiedchat session factory
    session_factory = websocket.app.state.unifiedchat_db_session
    async with session_factory() as db:
        user = await User.find(db, id=user_id)
        if not user or not user.is_active:
            return None, set(), False

        include_null = user.role in (
            SystemRoleEnum.super_admin,
            SystemRoleEnum.admin,
        )
        result = await db.exec(
            select(UserCarrierRole.carrier_id).where(UserCarrierRole.user_id == user.id)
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
                    member_carrier_ids,
                    include_null,
                    channel=channel,
                    user_id=user.id,
                ):
                    continue
                if not await visibility.allows(channel, data):
                    continue

                event = {"event": channel, "data": data}
                await websocket.send_json(event)
        except WebSocketDisconnect:
            return
        except Exception:
            logger.error("ws_reader_error", exc_info=True)
        # The subscription is gone (Redis dropped it, or it ended) while the
        # browser is still here; left open, the pinger keeps the socket alive
        # and the tab silently stops updating. Closing as a server error makes
        # the client reconnect and refetch. Shutdown cancels this task instead
        # and never gets here.
        logger.warning("ws_reader_ended", user_id=user.id)
        try:
            await websocket.close(code=1011, reason="Event stream ended")
        except Exception:
            logger.debug("ws_close_after_reader_end_failed", exc_info=True)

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

    reader_task = asyncio.create_task(_reader())
    pinger_task = asyncio.create_task(_pinger())

    try:
        # Keep connection open — wait for client disconnect
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        reader_task.cancel()
        pinger_task.cancel()
        await pubsub.unsubscribe(*_CHANNELS)
        await pubsub.close()
        logger.info("ws_disconnected", user_id=user.id)
