import structlog

from src.unifiedchat.events.dispatcher import EventContext

logger = structlog.get_logger(__name__)


async def on_webhook_event(payload: dict, ctx: EventContext):
    """Deliver event to external webhook subscribers."""
    logger.debug(
        "webhook_event",
        account_id=payload.get("account_id"),
        event_type=ctx.event_type.value,
    )
    # TODO: look up webhook subscriptions and POST payloads
    # Access DB via: async with ctx.db_session_factory() as db: ...
