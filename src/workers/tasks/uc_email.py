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


def _address_list(raw) -> list[str]:
    """Bare addresses from a header value that is a list, a string or absent."""
    if not raw:
        return []
    if isinstance(raw, str):
        return [_extract_email(raw)]
    return [_extract_email(addr) for addr in raw if isinstance(addr, str)]


# Headers a receiving server stamps with the mailbox it delivered to. They name
# a recipient that neither ``To`` nor ``Cc`` does — the Bcc'd one.
_ENVELOPE_HEADERS = ("delivered-to", "x-original-to", "envelope-to")


def _envelope_recipients(headers) -> list[str]:
    if not isinstance(headers, dict):
        return []
    found: list[str] = []
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() in _ENVELOPE_HEADERS:
            found.extend(_address_list(value))
    return found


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

    # ``to`` / ``cc`` / ``bcc`` → lists of bare addresses
    to_addresses = _address_list(msg.get("to") or msg.get("to_addresses"))
    cc_addresses = _address_list(msg.get("cc") or msg.get("cc_addresses"))
    headers = msg.get("headers") or {}

    return {
        "provider": "agentmail",
        "inbox_id": msg.get("inbox_id") or msg.get("mailbox_id") or "",
        "from_address": from_address,
        "to_addresses": to_addresses,
        "cc_addresses": cc_addresses,
        "bcc_addresses": _address_list(msg.get("bcc")),
        "envelope_recipients": _envelope_recipients(headers),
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

    to_addresses = _address_list(data.get("to"))
    cc_addresses = _address_list(data.get("cc"))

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
        "bcc_addresses": _address_list(data.get("bcc")),
        "envelope_recipients": _envelope_recipients(headers),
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
    if not payload.get("bcc_addresses") and email.get("bcc"):
        payload["bcc_addresses"] = _address_list(email.get("bcc"))

    headers = email.get("headers") or {}
    if not payload.get("envelope_recipients"):
        payload["envelope_recipients"] = _envelope_recipients(headers)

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

    # A Bcc'd copy names its recipient in no ``To``; only mail addressed to
    # nobody at all is unroutable.
    if not to_address and not any(
        payload.get(key)
        for key in ("cc_addresses", "bcc_addresses", "envelope_recipients", "inbox_id")
    ):
        logger.error("email_task_no_to_address")
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.compliance_inbound import (
        capture_compliance_reply,
    )
    from src.services.unifiedchat_service.email.incoming import IncomingEmailService
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        # Capture PEV / insurance replies onto their compliance record. Shared
        # with the IMAP poller, which reaches carrier inboxes this webhook
        # never sees — see ``services.unifiedchat_service.compliance_inbound``.
        outcome = await capture_compliance_reply(db, payload)
        if outcome.stop:
            return

        inboxes = await _find_recipient_inboxes(db, payload, provider)
        if not inboxes:
            # Mail to an address no inbox holds — most often one whose inbox
            # was deleted while the address still receives. Named by domain
            # only: the full address is a person's.
            logger.warning(
                "email_ignored_no_inbox",
                recipient_domains=sorted(
                    {a.rpartition("@")[2] for a in _recipients(payload) if "@" in a}
                ),
            )
            return

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)

        try:
            # Each inbox the message reached gets it once; each one's own
            # Message-ID check makes a retry of the whole task safe.
            for inbox in inboxes:
                service = IncomingEmailService(
                    db=db, inbox=inbox, dispatcher=dispatcher
                )
                await service.process(payload)
            logger.info(
                "email_task_completed",
                to_address=to_address,
                inbox_ids=[inbox.id for inbox in inboxes],
            )
        finally:
            await redis.aclose()


def _recipients(payload: dict) -> list[str]:
    """Every address the message was delivered to, lower-cased, in order.

    ``To`` first, then ``Cc``, ``Bcc`` and the receiving server's own record of
    the mailbox — a Bcc'd recipient is named nowhere else. Fleetmule's shared
    compliance mailboxes are left out: mail reaching them is answered through
    the record it correlates to, never filed into an inbox (see
    ``compliance_inbound``).
    """
    from fleetmule_core.services.compliance_inbox import is_compliance_inbox_address

    found: list[str] = []
    for key in ("to_addresses", "cc_addresses", "bcc_addresses", "envelope_recipients"):
        for address in payload.get(key) or []:
            if not isinstance(address, str):
                continue
            address = address.strip().lower()
            if (
                address
                and address not in found
                and not is_compliance_inbox_address(address)
            ):
                found.append(address)
    return found


async def _find_recipient_inboxes(db, payload: dict, provider: str) -> list:
    """The inboxes this message was delivered to, in the order they were named.

    Addresses compare case-insensitively: mail clients keep whatever case the
    sender typed. An AgentMail delivery also names the mailbox it arrived in,
    which identifies the inbox even when the address is in no header — so that
    inbox comes first. Its id is stamped on the matched inbox when the inbox
    is known by that address and has none yet, for the attachment proxy.
    """
    from fleetmule_core.models.uc_inbox import UcInbox
    from fleetmule_core.services.compliance_inbox import is_compliance_inbox_address
    from sqlalchemy import func
    from sqlmodel import select

    addresses = _recipients(payload)
    agentmail_id = payload.get("inbox_id") if provider != "resend" else ""

    inboxes: list[UcInbox] = []
    if agentmail_id:
        result = await db.exec(
            select(UcInbox)
            .where(UcInbox.agentmail_mailbox_id == agentmail_id)
            .order_by(UcInbox.id)
        )
        mailbox_inbox = result.first()
        if mailbox_inbox is not None and not is_compliance_inbox_address(
            mailbox_inbox.email
        ):
            inboxes.append(mailbox_inbox)

    if addresses:
        result = await db.exec(
            select(UcInbox)
            .where(func.lower(UcInbox.email).in_(addresses))
            .order_by(UcInbox.id)
        )
        by_address: dict[str, list[UcInbox]] = {}
        for inbox in result.all():
            by_address.setdefault((inbox.email or "").lower(), []).append(inbox)
        for address in addresses:
            matches = by_address.get(address) or []
            if len(matches) > 1:
                logger.warning(
                    "email_inbox_address_ambiguous",
                    inbox_ids=[inbox.id for inbox in matches],
                )
            if matches and matches[0] not in inboxes:
                inboxes.append(matches[0])

    if agentmail_id and not any(
        inbox.agentmail_mailbox_id == agentmail_id for inbox in inboxes
    ):
        # Only AgentMail carries a per-inbox mailbox id; persist it so the
        # attachment proxy can call AgentMail later. AgentMail names a mailbox
        # by its address, so the inbox holding that address is the one.
        owner = next(
            (
                inbox
                for inbox in inboxes
                if (inbox.email or "").lower() == str(agentmail_id).lower()
            ),
            inboxes[0] if len(inboxes) == 1 else None,
        )
        if owner is not None:
            owner.agentmail_mailbox_id = agentmail_id
            await owner.save(db)

    return inboxes
