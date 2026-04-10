import asyncio

import structlog

logger = structlog.get_logger(__name__)


def _normalize_payload(raw: dict) -> dict:
    """Normalize an AgentMail webhook payload to a canonical dict.

    AgentMail ``message.received`` webhooks deliver the ``Message`` object
    whose field names (``from``, ``to``, ``text``, ``html``, ``inbox_id``,
    ``message_id``, ``in_reply_to``, ``cc``, ``attachments``, ``thread_id``)
    differ from the legacy field names the downstream services were
    originally coded against.  This function bridges both formats so the
    rest of the pipeline can use a single shape.
    """
    # ``from`` → ``from_address``
    from_raw = raw.get("from") or raw.get("from_address") or ""
    # AgentMail may send "Display Name <addr>" — extract the bare address
    if "<" in from_raw and ">" in from_raw:
        from_address = from_raw.split("<", 1)[1].rstrip(">").strip()
    else:
        from_address = from_raw.strip()

    # ``to`` → ``to_addresses`` (always a list)
    to_raw = raw.get("to") or raw.get("to_addresses") or []
    if isinstance(to_raw, str):
        to_addresses = [to_raw]
    else:
        to_addresses = list(to_raw)

    # ``cc``
    cc_raw = raw.get("cc") or raw.get("cc_addresses") or []
    if isinstance(cc_raw, str):
        cc_addresses = [cc_raw]
    else:
        cc_addresses = list(cc_raw)

    return {
        "inbox_id": raw.get("inbox_id") or raw.get("mailbox_id") or "",
        "from_address": from_address,
        "to_addresses": to_addresses,
        "cc_addresses": cc_addresses,
        "message_id": raw.get("message_id") or "",
        "thread_id": raw.get("thread_id") or "",
        "subject": raw.get("subject") or "",
        "body_text": raw.get("text") or raw.get("body_text") or "",
        "body_html": raw.get("html") or raw.get("body_html") or "",
        "in_reply_to": raw.get("in_reply_to"),
        "attachments": raw.get("attachments") or [],
    }


def process_inbound_email(payload: dict):
    """Celery task: process an inbound email from AgentMail."""
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_process_inbound_email_async(payload))
    finally:
        loop.close()


async def _process_inbound_email_async(raw_payload: dict):
    payload = _normalize_payload(raw_payload)
    to_addresses = payload["to_addresses"]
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
                agentmail_mailbox_id=payload.get("inbox_id"),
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
