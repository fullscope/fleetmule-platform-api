import json

import structlog

from src.events.dispatcher import UcEventContext

logger = structlog.get_logger(__name__)


async def on_realtime_event(payload: dict, ctx: UcEventContext):
    """Publish event to Redis pub/sub so WebSocket clients receive it."""
    await ctx.redis.publish(ctx.event_type.value, json.dumps(payload))
    logger.debug(
        "realtime_event_published",
        channel=ctx.event_type.value,
        carrier_id=payload.get("carrier_id"),
    )
