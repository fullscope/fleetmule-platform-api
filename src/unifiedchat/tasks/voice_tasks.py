import structlog

logger = structlog.get_logger(__name__)


def process_voice_call(payload: dict):
    """Celery task: process an inbound Twilio voice call."""
    from src.unifiedchat.tasks import run_async

    run_async(_process_voice_call_async(payload))


async def _process_voice_call_async(payload: dict):
    to_number = payload.get("To", "")

    logger.info(
        "voice_call_task_started",
        from_number=payload.get("From"),
        to_number=to_number,
        call_sid=payload.get("CallSid"),
    )

    if not to_number:
        logger.error("voice_call_task_no_to_number")
        return

    from redis.asyncio import Redis
    from sqlmodel import select

    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.models.channels.phone import ChannelPhone
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.voice.inbound_call_builder import InboundCallBuilder
    from src.unifiedchat.tasks import task_db_session

    async with task_db_session() as (db, session_factory):
        # Find channel by to_number
        result = await db.exec(
            select(ChannelPhone).where(ChannelPhone.phone_number == to_number)
        )
        channel = result.first()

        if channel:
            inbox = await UcInbox.find(db, channel.inbox_id)
        else:
            inbox = None

        # Auto-create inbox if not found
        if not inbox:
            inbox_result = await db.exec(
                select(UcInbox).where(UcInbox.phone_number == to_number)
            )
            inbox = inbox_result.first()
            if not inbox:
                inbox = UcInbox(
                    name="Phone",
                    phone_number=to_number,
                    lock_to_single_conversation=True,
                )
                await inbox.save(db)
                logger.info("phone_inbox_auto_created", inbox_id=inbox.id)

        # Auto-create channel if not found
        if not channel:
            channel = ChannelPhone(
                phone_number=to_number,
                inbox_id=inbox.id,
            )
            await channel.save(db)
            logger.info(
                "phone_channel_auto_created",
                channel_id=channel.id,
                phone_number=to_number,
            )

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        builder = InboundCallBuilder(
            db=db, channel=channel, inbox=inbox, dispatcher=dispatcher
        )
        await builder.process(
            call_sid=payload.get("CallSid", ""),
            from_number=payload.get("From", ""),
            to_number=to_number,
            conference_sid=payload.get("ConferenceSid"),
        )
        logger.info("voice_call_task_completed", call_sid=payload.get("CallSid"))

        await redis.aclose()


def process_voice_status_update(payload: dict):
    """Celery task: process a Twilio voice call status update."""
    from src.unifiedchat.tasks import run_async

    run_async(_process_voice_status_async(payload))


async def _process_voice_status_async(payload: dict):
    logger.info(
        "voice_status_task_started",
        call_sid=payload.get("CallSid"),
        call_status=payload.get("CallStatus"),
    )
    from redis.asyncio import Redis

    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.services.voice.status_update_service import StatusUpdateService
    from src.unifiedchat.tasks import task_db_session

    async with task_db_session() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        service = StatusUpdateService(db=db, dispatcher=dispatcher)
        await service.process(payload)
        logger.info("voice_status_task_completed", call_sid=payload.get("CallSid"))

        await redis.aclose()
