"""Celery task: process inbound emails from AgentMail and Resend webhooks."""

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
        "provider": "agentmail",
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


def _normalize_resend_attachments(items: list | None) -> list[dict]:
    """Map Resend inbound attachment metadata to the proxy's canonical shape.

    Resend's ``EmailAttachment`` objects key the identifier as ``id``; the
    shared attachment proxy looks attachments up by ``attachment_id``, so we
    rename the field here (and only here) to keep the proxy provider-agnostic.
    """
    out: list[dict] = []
    for a in items or []:
        if not isinstance(a, dict):
            continue
        out.append(
            {
                "attachment_id": a.get("id") or a.get("attachment_id") or "",
                "filename": a.get("filename") or "attachment",
                "content_type": a.get("content_type") or "application/octet-stream",
                "size": a.get("size"),
                "content_disposition": a.get("content_disposition"),
                "content_id": a.get("content_id"),
            }
        )
    return out


def _normalize_resend_payload(raw: dict) -> dict:
    """Normalize a Resend ``email.received`` webhook payload.

    The webhook delivers only metadata under ``data`` (``id``/``email_id``,
    ``message_id`` and envelope fields) — the body, headers and attachments
    are NOT included and must be fetched from the Receiving API afterwards
    (see :func:`_enrich_resend_payload`). Any inline body/attachment fields
    that happen to be present are still honored for forward-compatibility.
    Mapped to the same canonical shape the downstream services expect, plus
    ``resend_email_id`` so the message can be tied back to Resend's inbound
    store and the attachment proxy can resolve download URLs later.
    """
    data = raw.get("data") or raw

    from_raw = data.get("from") or ""
    from_address = _extract_email(from_raw)

    to_raw = data.get("to") or []
    if isinstance(to_raw, str):
        to_addresses = [_extract_email(to_raw)]
    else:
        to_addresses = [_extract_email(addr) for addr in to_raw]

    cc_raw = data.get("cc") or []
    if isinstance(cc_raw, str):
        cc_addresses = [_extract_email(cc_raw)]
    else:
        cc_addresses = [_extract_email(addr) for addr in cc_raw]

    headers = data.get("headers") or {}
    in_reply_to = (
        data.get("in_reply_to")
        or headers.get("in-reply-to")
        or headers.get("In-Reply-To")
    )

    return {
        "provider": "resend",
        "inbox_id": "",  # Resend has no per-inbox mailbox id concept
        # Webhook docs reference ``event.data.email_id``; older/typed payloads
        # use ``id``. Accept either so content can be fetched downstream.
        "resend_email_id": data.get("email_id") or data.get("id") or "",
        "from_address": from_address,
        "to_addresses": to_addresses,
        "cc_addresses": cc_addresses,
        # Prefer the RFC Message-ID header for threading parity with AgentMail;
        # fall back to Resend's own email id.
        "message_id": data.get("message_id")
        or data.get("email_id")
        or data.get("id")
        or "",
        "thread_id": "",
        "subject": data.get("subject") or "",
        "body_text": data.get("text") or "",
        "body_html": data.get("html") or "",
        "body_url": "",
        "preview": "",
        "in_reply_to": in_reply_to,
        "attachments": _normalize_resend_attachments(data.get("attachments")),
    }


@app.task(
    name="src.workers.tasks.uc_email.process_inbound_email",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_inbound_email(payload: dict, provider: str = "agentmail"):
    """Celery task: process an inbound email from AgentMail or Resend."""
    run_async(_process_inbound_email_async(payload, provider))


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


def _enrich_resend_payload(payload: dict) -> None:
    """Fill a Resend inbound payload's body/attachments from the Receiving API.

    Resend's ``email.received`` webhook contains only metadata, so the message
    body, headers and attachment list are fetched here via the email id. Only
    fields the webhook omitted are filled — any inline values are left intact.
    No-ops (so inbound processing still succeeds) when there is no email id or
    the provider is disabled (mock mode in tests).
    """
    email_id = payload.get("resend_email_id")
    if not email_id:
        return

    from src.services.unifiedchat_service.providers import get_resend_email_service

    email = get_resend_email_service().fetch_received_email(email_id)
    if not email:
        return

    if not payload.get("body_text") and email.get("text"):
        payload["body_text"] = email.get("text") or ""
    if not payload.get("body_html") and email.get("html"):
        payload["body_html"] = email.get("html") or ""
    if not payload.get("subject") and email.get("subject"):
        payload["subject"] = email.get("subject") or ""
    if not payload.get("from_address") and email.get("from"):
        payload["from_address"] = _extract_email(email.get("from") or "")
    if not payload.get("to_addresses") and email.get("to"):
        payload["to_addresses"] = [_extract_email(a) for a in email.get("to") or []]
    if not payload.get("cc_addresses") and email.get("cc"):
        payload["cc_addresses"] = [_extract_email(a) for a in email.get("cc") or []]

    headers = email.get("headers") or {}
    if not payload.get("in_reply_to"):
        payload["in_reply_to"] = headers.get("in-reply-to") or headers.get(
            "In-Reply-To"
        )
    # Prefer the RFC Message-ID for threading parity with AgentMail.
    if email.get("message_id"):
        payload["message_id"] = email.get("message_id")
    if not payload.get("attachments") and email.get("attachments"):
        payload["attachments"] = _normalize_resend_attachments(email.get("attachments"))


async def _process_inbound_email_async(raw_payload: dict, provider: str = "agentmail"):
    if provider == "resend":
        payload = _normalize_resend_payload(raw_payload)
        # The webhook carries only metadata; fetch body + attachments now.
        _enrich_resend_payload(payload)
    else:
        payload = _normalize_payload(raw_payload)
    to_addresses = payload["to_addresses"]
    to_address = to_addresses[0] if to_addresses else ""

    logger.info("email_task_started", to_address=to_address)

    # OSCAR "Request Vehicle List (HUT)" replies are addressed to a per-carrier
    # ``+hut-<carrierId>-<sig>`` tag and carry the vehicle-list CSV. Route those
    # to permit ingestion and stop here — they are system emails, not carrier
    # conversations, and the tagged address won't match any UnifiedChat inbox.
    from src.services.permit_hut_service import maybe_route_hut_email

    if maybe_route_hut_email(payload):
        logger.info("email_task_routed_to_permit_hut", to_address=to_address)
        return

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
        # PEV employer replies arrive at the shared molly@ inbox (which is also
        # the UnifiedChat inbox). Correlate by AgentMail thread id and, on a
        # match, capture the reply + open a follow-up task for the requesting
        # recruiter, then stop — these are compliance replies, not carrier
        # conversations, so they must not leak into UnifiedChat.
        from fleetmule_core.services.pev_service import pev_service

        pev_response = await pev_service.handle_inbound_reply(
            db,
            thread_id=payload.get("thread_id") or None,
            in_reply_to=payload.get("in_reply_to"),
            recipients=(payload.get("to_addresses") or [])
            + (payload.get("cc_addresses") or []),
            from_email=payload.get("from_address") or None,
            subject=payload.get("subject") or None,
            body_text=payload.get("body_text") or None,
            body_html=payload.get("body_html") or None,
            message_id=payload.get("message_id") or None,
        )
        if pev_response is not None:
            logger.info(
                "email_task_routed_to_pev_reply",
                to_address=to_address,
                pev_request_id=pev_response.pev_request_id,
                pev_response_id=pev_response.id,
            )
            return

        # Look up inbox by matching email address
        inbox_result = await db.exec(select(UcInbox).where(UcInbox.email == to_address))
        inbox = inbox_result.first()

        if not inbox:
            logger.info(
                "email_ignored_no_inbox",
                to_address=to_address,
            )
            return

        # Only AgentMail carries a per-inbox mailbox id; persist it so the
        # attachment proxy can call AgentMail later. Resend has no equivalent,
        # so leave the stored id untouched on Resend deliveries.
        agentmail_id = payload.get("inbox_id")
        if provider != "resend" and agentmail_id:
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
