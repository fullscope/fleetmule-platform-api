import asyncio

import structlog

logger = structlog.get_logger(__name__)


def process_inbound_email(payload: dict):
    """Celery task: process an inbound email from AgentMail."""
    asyncio.get_event_loop().run_until_complete(_process_inbound_email_async(payload))


async def _process_inbound_email_async(payload: dict):
    to_addresses = payload.get("to_addresses") or []
    to_address = to_addresses[0] if to_addresses else ""

    logger.info("email_task_started", to_address=to_address)

    if not to_address:
        logger.error("email_task_no_to_address")
        return

    from redis.asyncio import Redis

    from src.db.session import AsyncSessionPool
    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.models.channels.email import ChannelEmail
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.email.incoming_email_service import (
        IncomingEmailService,
    )

    async with AsyncSessionPool() as db:
        from sqlmodel import select

        result = await db.exec(
            select(ChannelEmail).where(ChannelEmail.email == to_address)
        )
        channel = result.first()

        if channel:
            inbox = await UcInbox.find(db, channel.inbox_id)
        else:
            inbox = None

        if not inbox:
            inbox_result = await db.exec(
                select(UcInbox).where(UcInbox.channel_type == "email")
            )
            inbox = inbox_result.first()
            if not inbox:
                inbox = UcInbox(name="Email", channel_type="email")
                await inbox.save(db)
                logger.info("email_inbox_auto_created", inbox_id=inbox.id)

        if not channel:
            channel = ChannelEmail(
                email=to_address,
                agentmail_mailbox_id=payload.get("mailbox_id"),
                inbox_id=inbox.id,
            )
            await channel.save(db)
            logger.info(
                "email_channel_auto_created",
                channel_id=channel.id,
                email=to_address,
            )

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=AsyncSessionPool, celery=None
        )
        register_listeners(dispatcher)

        service = IncomingEmailService(
            db=db, channel=channel, inbox=inbox, dispatcher=dispatcher
        )
        await service.process(payload)
        logger.info("email_task_completed", to_address=to_address)

        await redis.aclose()
