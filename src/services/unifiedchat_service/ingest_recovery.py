"""Finish inbound messages that were stored but never announced or billed.

A stored message owing steps (``ingest_completion.PENDING_KEY``) is normally
finished by the provider's next delivery of it. Not every provider delivers
again: RingCentral SMS is handled inside its webhook, and a Celery task that
spent its retries is not run again. :func:`pending_message_ids` finds what was
left behind and :func:`resume_ingest` finishes it through the same channel
service a redelivery goes through, rebuilt from the marker's ``resume`` entry.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import MessageType, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.ingest_completion import (
    PENDING_KEY,
    abandon_ingest,
    owes_steps,
    resume_context,
)

logger = structlog.get_logger(__name__)

#: A younger message may still be in the hands of the delivery that stored it.
RESUME_MIN_AGE = timedelta(minutes=2)
#: Past this, what finishing sets off — a toast, triage, an AI reply — answers a
#: stale message, so an older one is left as it is, unannounced and unbilled.
#: It also bounds the sweep's cost: every inbound message inside the window has
#: its ``content_attributes`` read on every run.
RESUME_MAX_AGE = timedelta(hours=2)
#: Messages finished per sweep; the rest wait for the next one.
RESUME_BATCH = 200


async def pending_message_ids(
    db: AsyncSession, *, now: datetime, limit: int = RESUME_BATCH
) -> list[int]:
    """Inbound messages still owing steps, stored within the resume window.

    Oldest first. ``uc_messages.created_at`` has no index, so the window is
    turned into an id range first: walking the primary key back from the
    newest row to the first one older than the window reads the window's
    rows, and the second query then scans the primary key from there, where
    filtering on ``created_at`` alone would read the table. That
    rests on ids following ``created_at``, which holds while every writer
    stamps a message as it inserts it; one written with a past ``created_at``
    would hide the pending rows below it from the sweep.
    """
    newest_allowed = now - RESUME_MIN_AGE
    oldest_allowed = now - RESUME_MAX_AGE
    floor = (
        await db.exec(
            select(UcMessage.id)
            .where(UcMessage.created_at < oldest_allowed)
            .order_by(UcMessage.id.desc())
            .limit(1)
        )
    ).first()
    stmt = (
        select(UcMessage.id)
        .where(
            UcMessage.message_type == MessageType.incoming,
            UcMessage.created_at >= oldest_allowed,
            UcMessage.created_at < newest_allowed,
            UcMessage.content_attributes[PENDING_KEY].as_string().is_not(None),
        )
        .order_by(UcMessage.id)
        .limit(limit)
    )
    if floor is not None:
        stmt = stmt.where(UcMessage.id > floor)
    return list((await db.exec(stmt)).all())


async def resume_ingest(
    db: AsyncSession, message_id: int, dispatcher: UcEventDispatcher
) -> bool:
    """Finish ``message_id``'s owed steps; False when there was nothing to do.

    The channel service's own redelivery handling does the work, under the
    same row lock, so of this and a provider redelivering at the same moment
    only one performs each step. A message that can never be finished — no
    resumer for its kind, or its inbox, conversation or contact gone — stops
    owing its steps, or it would hold a place in every sweep's batch until it
    aged out. A failure while finishing leaves them owed for the next sweep.
    """
    message = await db.get(UcMessage, message_id)
    if message is None or not owes_steps(message):
        return False
    resume = resume_context(message)
    kind = (resume or {}).get("kind")
    if kind not in _RESUMERS:
        await _abandon(db, message, reason="unknown_kind")
        return False
    record_inbox = await db.get(UcInbox, message.inbox_id)
    conversation = await db.get(UcConversation, message.conversation_id)
    contact = (
        await db.get(UcContact, message.contact_id) if message.contact_id else None
    )
    gone = [
        name
        for name, row in (
            ("inbox", record_inbox),
            ("conversation", conversation),
            ("contact", contact),
        )
        if row is None
    ]
    if gone:
        await _abandon(db, message, reason="unresolvable", gone=gone)
        return False
    # The inbox the delivery arrived on owns the provider credentials and
    # decides billing; deleted since, the record inbox stands in for it.
    transport_id = resume.get("transport_inbox_id")
    transport = (await db.get(UcInbox, transport_id) if transport_id else None) or (
        record_inbox
    )
    await _RESUMERS[kind](db, dispatcher, message, contact, record_inbox, transport)
    logger.info("uc_ingest_resumed", message_id=message_id, kind=kind)
    return True


async def _abandon(
    db: AsyncSession, message: UcMessage, *, reason: str, gone: list[str] | None = None
) -> None:
    ids = {
        "message_id": message.id,
        "inbox_id": message.inbox_id,
        "conversation_id": message.conversation_id,
        "contact_id": message.contact_id,
    }
    if await abandon_ingest(db, ids["message_id"]):
        logger.warning("uc_ingest_resume_abandoned", reason=reason, gone=gone, **ids)


async def _twilio_sms(db, dispatcher, message, contact, record_inbox, transport):
    from src.services.unifiedchat_service.sms.incoming import (
        SmsIncomingMessageService,
    )

    service = SmsIncomingMessageService(db=db, inbox=transport, dispatcher=dispatcher)
    from_phone = resume_context(message)["from_phone"]
    await service._redelivered(message, contact, record_inbox, from_phone)


async def _rc_sms(db, dispatcher, message, contact, record_inbox, transport):
    from src.services.unifiedchat_service.ringcentral_sms.incoming import (
        RingCentralSmsIncomingService,
    )

    service = RingCentralSmsIncomingService(
        db=db, inbox=transport, dispatcher=dispatcher
    )
    from_phone = resume_context(message)["from_phone"]
    await service._redelivered(message, contact, record_inbox, from_phone)


async def _telegram(db, dispatcher, message, contact, record_inbox, transport):
    from src.services.unifiedchat_service.telegram.incoming import (
        TelegramIncomingMessageService,
    )

    resume = resume_context(message)
    service = TelegramIncomingMessageService(
        db=db,
        chat_id=resume["chat_id"],
        chat_type=resume["chat_type"],
        chat_title=resume.get("chat_title"),
        inbox=transport,
        dispatcher=dispatcher,
    )
    await service._redelivered(message, contact, record_inbox, resume["sender"])


async def _email(db, dispatcher, message, contact, record_inbox, transport):
    from src.services.unifiedchat_service.email.incoming import IncomingEmailService

    attrs = message.content_attributes or {}
    # What ``_finish`` reads of a delivery, as the stored row recorded it.
    payload = {
        "from_address": resume_context(message)["from_address"],
        "message_id": message.source_id or "",
        "subject": attrs.get("subject") or "",
        "body_text": message.content or "",
        "body_html": attrs.get("body_html") or "",
        "in_reply_to": attrs.get("in_reply_to"),
    }
    service = IncomingEmailService(db=db, inbox=transport, dispatcher=dispatcher)
    await service._redelivered(message, contact, record_inbox, payload)


_RESUMERS = {
    "twilio_sms": _twilio_sms,
    "rc_sms": _rc_sms,
    "telegram": _telegram,
    "email": _email,
}
