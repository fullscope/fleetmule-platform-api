import structlog

from src.unifiedchat.events.dispatcher import EventContext

logger = structlog.get_logger(__name__)


async def on_notification_event(payload: dict, ctx: EventContext):
    """Notify assigned agents of new messages/conversations."""
    logger.debug(
        "notification_event",
        account_id=payload.get("account_id"),
        event_type=ctx.event_type.value,
    )
    # TODO: send push/desktop notifications to assigned agents
    # Access Celery via: ctx.celery.send_task(...)
