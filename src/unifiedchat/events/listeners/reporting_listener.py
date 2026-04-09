import structlog

from src.unifiedchat.events.dispatcher import EventContext

logger = structlog.get_logger(__name__)


async def on_reporting_event(payload: dict, ctx: EventContext):
    """Record analytics events for reporting."""
    logger.debug(
        "reporting_event",
        account_id=payload.get("account_id"),
        event_type=ctx.event_type.value,
    )
    # TODO: persist analytics data for reporting dashboards
    # Access DB via: async with ctx.db_session_factory() as db: ...
