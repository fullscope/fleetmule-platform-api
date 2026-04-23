"""Celery task: process inbound emails from AgentMail webhooks."""

import structlog

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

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
        "body_url": msg.get("body_url") or "",
        "preview": msg.get("preview") or "",
        "in_reply_to": msg.get("in_reply_to"),
        "attachments": msg.get("attachments") or [],
    }


@app.task(
    name="src.workers.tasks.uc_email.process_inbound_email",
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
)
def process_inbound_email(payload: dict):
    """Celery task: process an inbound email from AgentMail."""
    run_async(_process_inbound_email_async(payload))


async def _fetch_body_from_url(body_url: str) -> tuple[str, str]:
    """Fetch email body text/html from AgentMail's presigned body_url.

    Returns ``(body_text, body_html)``.
    """
    import httpx

    try:
        async with httpx.AsyncClient(timeout=15.0) as http:
            resp = await http.get(body_url)
            if resp.status_code != 200:
                logger.warning("email_body_url_failed", status=resp.status_code)
                return "", ""
            data = resp.json()
            return data.get("text", "") or "", data.get("html", "") or ""
    except Exception:
        logger.warning("email_body_url_error", exc_info=True)
        return "", ""


async def _process_inbound_email_async(raw_payload: dict):
    payload = _normalize_payload(raw_payload)
    to_addresses = payload["to_addresses"]
    to_address = to_addresses[0] if to_addresses else ""

    logger.info("email_task_started", to_address=to_address)

    # Fetch body from body_url when inline body is missing
    if (
        not payload["body_text"]
        and not payload["body_html"]
        and payload.get("body_url")
    ):
        body_text, body_html = await _fetch_body_from_url(payload["body_url"])
        payload["body_text"] = body_text
        payload["body_html"] = body_html

    # Use preview as final fallback for body_text
    if not payload["body_text"] and not payload["body_html"] and payload.get("preview"):
        payload["body_text"] = payload["preview"]

    if not to_address:
        logger.error("email_task_no_to_address")
        return

    from fleetmule_core.models.uc_inbox import UcInbox
    from redis.asyncio import Redis
    from sqlmodel import select

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.email.incoming import IncomingEmailService
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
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
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            service = IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher)
            await service.process(payload)
            logger.info("email_task_completed", to_address=to_address)
        finally:
            await redis.aclose()
