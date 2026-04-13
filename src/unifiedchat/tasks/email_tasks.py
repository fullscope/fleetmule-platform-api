import structlog

logger = structlog.get_logger(__name__)


def _extract_email(raw: str) -> str:
    """Extract bare email from 'Display Name <addr>' format."""
    if "<" in raw and ">" in raw:
        return raw.split("<", 1)[1].rstrip(">").strip()
    return raw.strip()


def _normalize_payload(raw: dict) -> dict:
    """Normalize an AgentMail webhook payload to a canonical dict.

    AgentMail ``message.received`` webhooks deliver a top-level envelope
    with ``event_type``, ``message`` (nested object), and ``thread``
    (nested object).  This function extracts the message fields and maps
    them to the canonical shape the downstream services expect.
    """
    # Extract the nested message object; fall back to raw dict for
    # backwards compatibility if someone sends a flat payload.
    msg = raw.get("message") or raw

    # ``from_`` / ``from`` → ``from_address``
    from_raw = msg.get("from_") or msg.get("from") or msg.get("from_address") or ""
    from_address = _extract_email(from_raw)

    # ``to`` → ``to_addresses`` (always a list of bare addresses)
    to_raw = msg.get("to") or msg.get("to_addresses") or []
    if isinstance(to_raw, str):
        to_addresses = [_extract_email(to_raw)]
    else:
        to_addresses = [_extract_email(addr) for addr in to_raw]

    # ``cc`` (always a list of bare addresses)
    cc_raw = msg.get("cc") or msg.get("cc_addresses") or []
    if isinstance(cc_raw, str):
        cc_addresses = [_extract_email(cc_raw)]
    else:
        cc_addresses = [_extract_email(addr) for addr in cc_raw]

    return {
        "inbox_id": msg.get("inbox_id") or msg.get("mailbox_id") or "",
        "from_address": from_address,
        "to_addresses": to_addresses,
        "cc_addresses": cc_addresses,
        "message_id": msg.get("message_id") or "",
        "thread_id": msg.get("thread_id") or "",
        "subject": msg.get("subject") or "",
        "body_text": msg.get("text") or msg.get("body_text") or "",
        "body_html": msg.get("html") or msg.get("body_html") or "",
        "in_reply_to": msg.get("in_reply_to"),
        "attachments": msg.get("attachments") or [],
    }


def process_inbound_email(payload: dict):
    """Celery task: process an inbound email from AgentMail."""
    from src.unifiedchat.tasks import run_async

    run_async(_process_inbound_email_async(payload))


async def _process_inbound_email_async(raw_payload: dict):
    payload = _normalize_payload(raw_payload)
    to_addresses = payload["to_addresses"]
    to_address = to_addresses[0] if to_addresses else ""

    logger.info("email_task_started", to_address=to_address)

    if not to_address:
        logger.error("email_task_no_to_address")
        return

    from redis.asyncio import Redis
    from sqlmodel import select

    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.email.incoming_email_service import (
        IncomingEmailService,
    )
    from src.unifiedchat.tasks import task_db_session

    async with task_db_session() as (db, session_factory):
        # Look up inbox by matching email address
        inbox_result = await db.exec(select(UcInbox).where(UcInbox.email == to_address))
        inbox = inbox_result.first()

        if not inbox:
            logger.info(
                "email_ignored_no_inbox",
                to_address=to_address,
            )
            return

        # Auto-populate agentmail_mailbox_id if not yet set
        agentmail_id = payload.get("inbox_id")
        if agentmail_id and not inbox.agentmail_mailbox_id:
            inbox.agentmail_mailbox_id = agentmail_id
            await inbox.save(db)

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher)
        await service.process(payload)
        logger.info("email_task_completed", to_address=to_address)

        await redis.aclose()
