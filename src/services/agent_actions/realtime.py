"""Where the API publishes agent-action events from: a request, or a worker.

The channels are ``src.events.types.AgentEventType``; the payload and the
publishing are ``fleetmule_core.services.agent_actions.events``'. This finds the
Redis client for the caller's context. Everything here is for code running
after a change has committed, and none of it raises.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog

from src.api.agent_action import APPROVAL_SURFACES_IN_CORE
from src.events.types import AgentEventType
from src.settings import settings

logger = structlog.get_logger(__name__)


async def publish(
    redis: Any,
    event_type: AgentEventType,
    *,
    carrier_id: int,
    action_id: int,
    status: str,
) -> None:
    """Publish one event on *redis*; nothing without a client or core's events."""
    if redis is None or not APPROVAL_SURFACES_IN_CORE:
        return
    from fleetmule_core.services.agent_actions.events import (  # noqa: PLC0415
        AgentEventType as CoreEventType,
    )
    from fleetmule_core.services.agent_actions.events import (  # noqa: PLC0415
        publish_agent_event,
    )

    try:
        channel = CoreEventType(event_type.value)
    except ValueError:
        # The two enums are held equal by a test; this is that test failing live.
        logger.error("agent_event_channel_unknown_to_core", event_type=event_type.value)
        return
    await publish_agent_event(
        redis, channel, carrier_id=carrier_id, action_id=action_id, status=status
    )


async def publish_from_app(
    app: Any,
    event_type: AgentEventType,
    *,
    carrier_id: int,
    action_id: int,
    status: str,
) -> None:
    """Publish on the app's shared Redis client, the one its socket listens through.

    Without UnifiedChat there is no such client and no socket to tell.
    """
    redis = getattr(getattr(app, "state", None), "unifiedchat_redis", None)
    await publish(
        redis, event_type, carrier_id=carrier_id, action_id=action_id, status=status
    )


@asynccontextmanager
async def worker_publisher() -> AsyncIterator[Any | None]:
    """A Redis client for one worker task, closed afterwards; ``None`` without Redis."""
    if not settings.REDIS_URL:
        yield None
        return
    from redis.asyncio import Redis  # noqa: PLC0415

    redis = Redis.from_url(settings.REDIS_URL)
    try:
        yield redis
    finally:
        await redis.aclose()
