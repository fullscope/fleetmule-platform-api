import structlog

logger = structlog.get_logger(__name__)


def process_twilio_sms(payload: dict):
    """Celery task: process an inbound Twilio SMS."""
    from src.unifiedchat.tasks import run_async

    run_async(_process_twilio_sms_async(payload))


async def _process_twilio_sms_async(payload: dict):
    to_number = payload.get("To", "")

    logger.info(
        "twilio_sms_task_started",
        from_number=payload.get("From"),
        to_number=to_number,
        sid=payload.get("MessageSid"),
    )

    if not to_number:
        logger.error("twilio_sms_task_no_to_number")
        return

    from redis.asyncio import Redis
    from sqlmodel import select

    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.models.channels.phone import ChannelPhone
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.twilio.incoming_message_service import (
        TwilioIncomingMessageService,
    )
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
                select(UcInbox).where(UcInbox.channel_type == "phone")
            )
            inbox = inbox_result.first()
            if not inbox:
                inbox = UcInbox(
                    name="Phone",
                    channel_type="phone",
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

        service = TwilioIncomingMessageService(
            db=db, channel=channel, inbox=inbox, dispatcher=dispatcher
        )
        await service.process(payload)
        logger.info("twilio_sms_task_completed", sid=payload.get("MessageSid"))

        await redis.aclose()
