import json

import structlog

from src.unifiedchat.events.dispatcher import EventContext

logger = structlog.get_logger(__name__)


async def on_realtime_event(payload: dict, ctx: EventContext):
    """Publish event to Redis pub/sub so WebSocket clients receive it."""
    await ctx.redis.publish(ctx.event_type.value, json.dumps(payload))
    logger.debug(
        "realtime_event_published",
        channel=ctx.event_type.value,
        account_id=payload.get("account_id"),
    )
