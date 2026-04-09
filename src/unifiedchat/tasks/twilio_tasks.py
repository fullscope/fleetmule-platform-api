import asyncio

import structlog

logger = structlog.get_logger(__name__)


def process_twilio_sms(payload: dict):
    """Celery task: process an inbound Twilio SMS."""
    asyncio.get_event_loop().run_until_complete(_process_twilio_sms_async(payload))


async def _process_twilio_sms_async(payload: dict):
    logger.info(
        "twilio_sms_task_started",
        from_number=payload.get("From"),
        sid=payload.get("MessageSid"),
    )
    from redis.asyncio import Redis
    from sqlmodel import select

    from src.db.session import AsyncSessionPool
    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.models.channels.twilio_sms import ChannelTwilioSms
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.twilio.incoming_message_service import (
        TwilioIncomingMessageService,
    )

    to_number = payload.get("To", "")

    async with AsyncSessionPool() as db:
        result = await db.exec(
            select(ChannelTwilioSms).where(ChannelTwilioSms.phone_number == to_number)
        )
        channel = result.first()
        if not channel:
            logger.error("twilio_task_channel_not_found", to_number=to_number)
            return

        inbox = await UcInbox.find(db, channel.inbox_id)
        if not inbox:
            logger.error("twilio_task_inbox_not_found", inbox_id=channel.inbox_id)
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=AsyncSessionPool, celery=None
        )
        register_listeners(dispatcher)

        service = TwilioIncomingMessageService(
            db=db, channel=channel, inbox=inbox, dispatcher=dispatcher
        )
        await service.process(payload)
        logger.info(
            "twilio_sms_task_completed", sid=payload.get("MessageSid")
        )

        await redis.aclose()
