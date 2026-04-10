import structlog

from src.unifiedchat.events.dispatcher import EventContext

logger = structlog.get_logger(__name__)


async def on_automation_event(payload: dict, ctx: EventContext):
    """Evaluate automation rules for the account and execute matching actions."""
    logger.info(
        "automation_rule_check",
        account_id=payload.get("account_id"),
        event_type=ctx.event_type.value,
    )
    # TODO: query UcAutomationRule for matching rules and execute actions
    # Access DB via: async with ctx.db_session_factory() as db: ...
