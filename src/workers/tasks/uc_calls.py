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


@app.task(
    name="src.workers.tasks.uc_calls.process_call_recording_url",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_call_recording_url(payload: dict):
    run_async(_process_call_recording_url_async(payload))


@app.task(
    name="src.workers.tasks.uc_calls.process_call_transcription",
    soft_time_limit=600,
    time_limit=900,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_call_transcription(payload: dict):
    run_async(_process_call_transcription_async(payload))


@app.task(
    name="src.workers.tasks.uc_calls.process_call_transcript_completed",
    soft_time_limit=300,
    time_limit=600,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_call_transcript_completed(payload: dict):
    run_async(_process_call_transcript_completed_async(payload))


@app.task(
    name="src.workers.tasks.uc_calls.process_call_summary",
    soft_time_limit=300,
    time_limit=600,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_call_summary(payload: dict):
    run_async(_process_call_summary_async(payload))


@app.task(
    name="src.workers.tasks.uc_calls.process_ringcentral_call_transcription",
    soft_time_limit=600,
    time_limit=900,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_ringcentral_call_transcription(payload: dict):
    run_async(_process_ringcentral_call_transcription_async(payload))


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


async def _announce_message_updated(session_factory, message) -> None:
    """Dispatch MESSAGE_UPDATED for a call message whose attributes changed.

    Carries ``content_attributes``, which is what an open thread renders from
    and what the conversation analysis listener takes as new content.
    """
    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.events.types import UcEventType
    from src.settings import settings

    redis = Redis.from_url(settings.REDIS_URL)
    try:
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)
        await dispatcher.dispatch(
            UcEventType.MESSAGE_UPDATED,
            {
                "carrier_id": message.carrier_id,
                "inbox_id": message.inbox_id,
                "channel_type": message.channel_type,
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "status": message.status,
                "content_attributes": message.content_attributes,
                "event": UcEventType.MESSAGE_UPDATED.value,
            },
        )
    finally:
        await redis.aclose()


async def _process_call_recording_async(payload: dict):
    """Attach the voicemail recording URL to the call message.

    Marks the call ``voicemail`` — ``recording_url`` alone does not say it,
    since RingCentral keeps its call recordings in the same field — and
    announces the update: the inbox analysis listens to a voicemail when it
    runs, and nothing else would start a run for a call that was already
    analysed while it rang.
    """
    call_sid = payload.get("CallSid")
    recording_url = payload.get("RecordingUrl")
    recording_duration = payload.get("RecordingDuration")

    if not call_sid or not recording_url:
        return

    from fleetmule_core.models.uc_message import UcMessage
    from sqlmodel import select

    from src.services.unifiedchat_service.message_attributes import (
        reread_for_update,
    )

    async with get_async_db_with_factory() as (db, session_factory):
        result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
        message = result.first()
        if not message:
            logger.info("call_recording_no_message", call_sid=call_sid)
            return

        await reread_for_update(db, message)
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["recording_url"] = recording_url
        data["voicemail"] = True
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
        await _announce_message_updated(session_factory, message)


async def _process_call_recording_url_async(payload: dict):
    """Persist the dial-recording URL on the call's message and notify clients.

    Mirrors ``_process_call_recording_async`` (which handles voicemail), but
    writes to the ``call_recording_url`` / ``call_recording_duration`` fields
    so the dial recording is kept distinct from voicemail audio. Also auto-
    enqueues ``process_call_transcription`` once a Voice Intelligence-eligible
    recording SID is attached, so the transcript is ready by the time an
    operator opens the call bubble. The AI summary is **not** triggered here;
    it runs on-demand when the operator opens the Call Summary tab.
    """
    call_sid = payload.get("CallSid")
    recording_url = payload.get("RecordingUrl")
    recording_sid = payload.get("RecordingSid")
    recording_duration = payload.get("RecordingDuration")

    if not call_sid or not recording_url:
        return

    from fleetmule_core.models.uc_message import UcMessage
    from sqlalchemy.orm.attributes import flag_modified
    from sqlmodel import select

    from src.services.unifiedchat_service.message_attributes import (
        reread_for_update,
    )

    async with get_async_db_with_factory() as (db, session_factory):
        result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
        message = result.first()
        if not message:
            logger.info("call_recording_url_no_message", call_sid=call_sid)
            return

        await reread_for_update(db, message)
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        # Twilio retries this callback and replays it on redelivery. Each
        # transcript is a paid Voice Intelligence job, so one recording is
        # sent once: again only when the recording is a different one, or
        # when its last attempt failed.
        transcript = data.get("transcript") or {}
        already_requested = (
            bool(recording_sid)
            and data.get("call_recording_sid") == recording_sid
            and transcript.get("status") in ("processing", "ready")
        )
        data["call_recording_url"] = recording_url
        # recording_sid is needed by Twilio Voice Intelligence to reference
        # the audio without re-uploading; the URL is kept for direct playback.
        if recording_sid:
            data["call_recording_sid"] = recording_sid
        try:
            data["call_recording_duration"] = (
                int(recording_duration) if recording_duration else None
            )
        except (TypeError, ValueError):
            data["call_recording_duration"] = None
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(db)

        await _announce_message_updated(session_factory, message)

        logger.info(
            "call_recording_url_attached",
            call_sid=call_sid,
            message_id=message.id,
        )

        # Auto-kick transcription so the dialogue is ready by the time an
        # operator opens the call. Requires the Voice Intelligence-eligible
        # ``RecordingSid`` — without it ``CallTranscriptionService`` would
        # immediately mark the transcript failed. The summary is *not*
        # auto-run; it fires on-demand when the operator opens the Call
        # Summary tab.
        if recording_sid and not already_requested:
            app.send_task(
                "src.workers.tasks.uc_calls.process_call_transcription",
                args=[{"CallSid": call_sid}],
            )
            logger.info(
                "call_transcription_auto_enqueued",
                call_sid=call_sid,
                message_id=message.id,
            )


async def _process_call_transcription_async(payload: dict):
    call_sid = payload.get("CallSid")

    logger.info("call_transcript_task_started", call_sid=call_sid)

    if not call_sid:
        logger.info("call_transcript_task_skipped", call_sid=call_sid)
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.calls.transcription import (
        CallTranscriptionService,
    )
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = CallTranscriptionService(db=db, dispatcher=dispatcher)
            await service.process(payload)
            logger.info("call_transcript_task_completed", call_sid=call_sid)
        finally:
            await redis.aclose()


async def _process_call_transcript_completed_async(payload: dict):
    """Persist the dialogue from a finished Voice Intelligence transcript."""
    transcript_sid = payload.get("TranscriptSid") or payload.get("transcript_sid")
    call_sid = payload.get("CustomerKey") or payload.get("customer_key")

    logger.info(
        "call_transcript_completed_task_started",
        call_sid=call_sid,
        transcript_sid=transcript_sid,
    )

    if not transcript_sid:
        logger.info("call_transcript_completed_task_skipped_no_sid")
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.calls.transcription import (
        CallTranscriptCompletedService,
    )
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = CallTranscriptCompletedService(db=db, dispatcher=dispatcher)
            await service.process(payload)
            logger.info(
                "call_transcript_completed_task_done",
                call_sid=call_sid,
                transcript_sid=transcript_sid,
            )
        finally:
            await redis.aclose()


async def _process_call_summary_async(payload: dict):
    """Generate the AI summary for a call whose transcript is already ready."""
    call_sid = payload.get("CallSid")

    logger.info("call_summary_task_started", call_sid=call_sid)

    if not call_sid:
        logger.info("call_summary_task_skipped", call_sid=call_sid)
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.calls.summary_service import (
        CallSummaryService,
    )
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = CallSummaryService(db=db, dispatcher=dispatcher)
            await service.process(payload)
            logger.info("call_summary_task_completed", call_sid=call_sid)
        finally:
            await redis.aclose()


async def _process_ringcentral_call_transcription_async(payload: dict):
    """Transcribe a RingCentral recording with Gemini and persist the dialogue.

    RingCentral has no out-of-band Voice Intelligence equivalent, so unlike
    the Twilio path (which kicks off VI and waits for a completion webhook)
    this task runs the whole transcription inline. The inbox is resolved from
    the call message so the RC provider can mint the OAuth token needed to
    download the recording audio.
    """
    call_sid = payload.get("CallSid") or payload.get("session_id")

    logger.info("rc_call_transcript_task_started", call_sid=call_sid)

    if not call_sid:
        logger.info("rc_call_transcript_task_skipped", call_sid=call_sid)
        return

    from fleetmule_core.models.uc_inbox import UcInbox
    from fleetmule_core.models.uc_message import UcMessage
    from redis.asyncio import Redis
    from sqlmodel import select

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.ringcentral_calls.transcription import (
        RingCentralTranscriptionService,
    )
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
        message = result.first()
        if not message:
            logger.info("rc_call_transcript_task_no_message", call_sid=call_sid)
            return
        inbox = await UcInbox.find(db, message.inbox_id) if message.inbox_id else None
        if inbox is None:
            logger.info("rc_call_transcript_task_no_inbox", call_sid=call_sid)
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = RingCentralTranscriptionService(
                db=db, inbox=inbox, dispatcher=dispatcher
            )
            await service.process(payload)
            logger.info("rc_call_transcript_task_completed", call_sid=call_sid)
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

        inbox = await first_inbox_where(db, UcInbox.phone_number == to_number)
        if inbox:
            return inbox

    result = await db.exec(select(UcInbox).where(UcInbox.phone_number.is_not(None)))
    return result.first()
