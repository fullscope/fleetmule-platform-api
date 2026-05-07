import asyncio
import json

import jwt
import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from redis.asyncio import Redis
from sqlmodel import select

from src.events.types import UcEventType
from src.settings import get_settings

logger = structlog.get_logger(__name__)
router = APIRouter()

# All event channels the frontend should receive
_CHANNELS = [e.value for e in UcEventType]


async def _resolve_ws_user(
    websocket: WebSocket, token: str
) -> tuple[User | None, list[int] | None]:
    """
    Validate JWT and resolve the user + their accessible carrier_ids.

    Returns (user, carrier_ids) where carrier_ids is None for super_admin/admin
    (see every carrier's events) or the list of carriers the user is a member
    of. Returns (None, []) on auth failure.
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
        return None, []

    # Get a DB session from the app's unifiedchat session factory
    session_factory = websocket.app.state.unifiedchat_db_session
    async with session_factory() as db:
        user = await User.find(db, id=user_id)
        if not user or not user.is_active:
            return None, []

        if user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            return user, None

        result = await db.exec(
            select(UserCarrierRole.carrier_id).where(UserCarrierRole.user_id == user.id)
        )
        carrier_ids = list(result.all())
        return user, carrier_ids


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

    user, carrier_ids = await _resolve_ws_user(websocket, token)
    if not user:
        await websocket.close(code=4003, reason="Invalid token")
        return

    logger.info(
        "ws_connected",
        user_id=user.id,
        carrier_scope=carrier_ids,
    )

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

                # Only forward events for carriers the user is a member of.
                # Guest contacts have carrier_id=None — forward those too,
                # since they originate from shared inboxes the user already
                # has access to (e.g. an inbound message from an unknown
                # number on the platform primary inbox).
                # carrier_ids=None means admin: forward every event.
                #
                # ``audience_carrier_ids`` overrides the default rule for
                # call events that route by contact-to-carrier match: empty
                # list = admin-only, non-empty = admin + listed carriers.
                # When the field is absent the legacy carrier_id rule
                # applies (so non-call events on shared inboxes still
                # broadcast as before).
                event_carrier = data.get("carrier_id")
                event_audience = data.get("audience_carrier_ids")
                if carrier_ids is not None:
                    if isinstance(event_audience, list):
                        if not (set(event_audience) & set(carrier_ids)):
                            continue
                    elif event_carrier is not None and event_carrier not in carrier_ids:
                        continue

                event = {
                    "event": msg["channel"]
                    if isinstance(msg["channel"], str)
                    else msg["channel"].decode(),
                    "data": data,
                }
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
