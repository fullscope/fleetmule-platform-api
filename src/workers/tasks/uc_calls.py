"""Celery tasks: process Twilio voice webhook events."""

import structlog

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.uc_calls.process_incoming_call",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_incoming_call(payload: dict):
    run_async(_process_incoming_call_async(payload))


@app.task(
    name="src.workers.tasks.uc_calls.process_call_status",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_call_status(payload: dict):
    run_async(_process_call_status_async(payload))


@app.task(
    name="src.workers.tasks.uc_calls.process_call_recording",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_call_recording(payload: dict):
    run_async(_process_call_recording_async(payload))


async def _process_incoming_call_async(payload: dict):
    to_number = payload.get("To")
    from_number = payload.get("From")
    call_sid = payload.get("CallSid")

    logger.info(
        "call_incoming_task_started",
        call_sid=call_sid,
        from_=from_number,
        to=to_number,
    )

    if not from_number:
        logger.error("call_incoming_missing_from", call_sid=call_sid)
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.calls.incoming import CallIncomingService
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        inbox = await _find_inbox_for_number(db, to_number)
        if not inbox:
            logger.info(
                "call_incoming_no_inbox",
                to=to_number,
                call_sid=call_sid,
            )
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = CallIncomingService(db=db, inbox=inbox, dispatcher=dispatcher)
            await service.process(payload)
            logger.info("call_incoming_task_completed", call_sid=call_sid)
        finally:
            await redis.aclose()


async def _process_call_status_async(payload: dict):
    call_sid = payload.get("CallSid")
    call_status = payload.get("CallStatus")

    logger.info(
        "call_status_task_started",
        call_sid=call_sid,
        call_status=call_status,
    )

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.calls.status import CallStatusService
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = CallStatusService(db=db, dispatcher=dispatcher)
            await service.process(payload)
            logger.info("call_status_task_completed", call_sid=call_sid)
        finally:
            await redis.aclose()


async def _process_call_recording_async(payload: dict):
    """Attach the voicemail recording URL to the call message."""
    call_sid = payload.get("CallSid")
    recording_url = payload.get("RecordingUrl")
    recording_duration = payload.get("RecordingDuration")

    if not call_sid or not recording_url:
        return

    from fleetmule_core.models.uc_message import UcMessage
    from sqlmodel import select

    async with get_async_db_with_factory() as (db, _):
        result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
        message = result.first()
        if not message:
            logger.info("call_recording_no_message", call_sid=call_sid)
            return

        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["recording_url"] = recording_url
        try:
            data["recording_duration"] = (
                int(recording_duration) if recording_duration else None
            )
        except (TypeError, ValueError):
            data["recording_duration"] = None
        attrs["data"] = data
        message.content_attributes = attrs
        await message.save(db)
        logger.info(
            "call_recording_attached",
            call_sid=call_sid,
            message_id=message.id,
        )


async def _find_inbox_for_number(db, to_number: str | None):
    """Resolve the UcInbox whose phone_number matches Twilio's To field."""
    from fleetmule_core.integrations.sms.base import BaseSmsService
    from fleetmule_core.models.uc_inbox import UcInbox
    from sqlmodel import select

    if to_number:
        formatted = BaseSmsService.format_phone_number(to_number)
        result = await db.exec(select(UcInbox).where(UcInbox.phone_number == formatted))
        inbox = result.first()
        if inbox:
            return inbox

        result = await db.exec(select(UcInbox).where(UcInbox.phone_number == to_number))
        inbox = result.first()
        if inbox:
            return inbox

    result = await db.exec(select(UcInbox).where(UcInbox.phone_number.is_not(None)))
    return result.first()
