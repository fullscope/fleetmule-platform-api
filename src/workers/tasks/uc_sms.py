"""Celery task: process Twilio SMS webhook events."""

import structlog
from fleetmule_core.integrations.sms.base import SmsTerminalError

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.uc_sms.process_sms_event",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt, SmsTerminalError),
)
def process_sms_event(payload: dict):
    """Celery task: process a Twilio SMS webhook event."""
    run_async(_process_sms_event_async(payload))


async def _process_sms_event_async(payload: dict):
    to_number = payload.get("To")
    from_number = payload.get("From")
    message_sid = payload.get("MessageSid")

    logger.info(
        "sms_task_started",
        message_sid=message_sid,
        from_=from_number,
        to=to_number,
    )

    if not from_number:
        logger.error("sms_task_missing_from", message_sid=message_sid)
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.sms.incoming import SmsIncomingMessageService
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        inbox = await _find_inbox_for_number(db, to_number)
        if not inbox:
            logger.info(
                "sms_ignored_no_inbox",
                to=to_number,
                message_sid=message_sid,
            )
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = SmsIncomingMessageService(
                db=db,
                inbox=inbox,
                dispatcher=dispatcher,
            )
            await service.process(payload)
            logger.info("sms_task_completed", message_sid=message_sid)
        finally:
            await redis.aclose()


async def _find_inbox_for_number(db, to_number: str | None):
    """Resolve the UcInbox whose phone_number matches Twilio's To field."""
    from fleetmule_core.integrations.sms.base import BaseSmsService
    from fleetmule_core.models.uc_inbox import UcInbox
    from sqlmodel import select

    from src.services.unifiedchat_service.inbox_identifiers import first_inbox_where

    if to_number:
        formatted = BaseSmsService.format_phone_number(to_number)
        inbox = await first_inbox_where(db, UcInbox.phone_number == formatted)
        if inbox:
            return inbox

        # Fallback: match on the raw number as stored (in case the inbox
        # was created without E.164 formatting).
        inbox = await first_inbox_where(db, UcInbox.phone_number == to_number)
        if inbox:
            return inbox

    # Last-resort fallback: first inbox with a phone_number set.
    result = await db.exec(select(UcInbox).where(UcInbox.phone_number.is_not(None)))
    return result.first()
