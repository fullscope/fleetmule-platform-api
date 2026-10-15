import asyncio

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db, get_uc_dispatcher
from src.api.v1.endpoints.auth import limiter
from src.events.types import UcEventType
from src.settings import get_settings
from src.utils.twilio_sig import (
    resolve_inbox_auth_token,
    sms_sender_auth_token,
    validate_twilio_signature,
)
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()

#: Twilio ``MessageStatus`` → the message's status. Anything not listed —
#: ``queued``, ``accepted``, ``sending``, ``scheduled`` — says nothing the
#: stored "sent" does not already, and is ignored.
_TWILIO_MESSAGE_STATUS = {
    "sent": MessageStatus.sent,
    "delivered": MessageStatus.delivered,
    "read": MessageStatus.read,
    "undelivered": MessageStatus.failed,
    "failed": MessageStatus.failed,
    "canceled": MessageStatus.failed,
}

#: Statuses no later callback changes. Twilio does not order its callbacks,
#: so a late "sent" must not undo a "delivered" or a "failed".
_FINAL_STATUSES = frozenset(
    {MessageStatus.delivered, MessageStatus.read, MessageStatus.failed}
)

#: Twilio answers the send before the row naming its sid is committed, so a
#: report can arrive for a row not yet there. A final one is looked for again
#: after each of these delays (seconds) before being dropped; Twilio is not
#: relied on to redeliver a report answered with an error. A non-final one is
#: dropped at once: the final report that follows it settles the status.
_UNKNOWN_SID_RETRY_DELAYS = (0.25, 0.5, 1.0)


@router.post("")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT_SMS)
async def receive_sms(request: Request, db: AsyncSession = Depends(get_uc_db)):
    """Receive an inbound SMS/MMS from Twilio's messaging webhook.

    Twilio posts application/x-www-form-urlencoded fields: MessageSid, From,
    To, Body, NumMedia, MediaUrl{N}, MediaContentType{N}, FromCity, etc.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    # The token of the inbox the message is delivered to, and no other.
    inbox_token = await resolve_inbox_auth_token(db, payload, number_field="To")
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
        logger.warning("twilio_webhook_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    celery_app.send_task(
        "src.workers.tasks.uc_sms.process_sms_event",
        args=[payload],
    )
    logger.info(
        "twilio_webhook_received",
        message_sid=payload.get("MessageSid"),
        from_=payload.get("From"),
        to=payload.get("To"),
        num_media=payload.get("NumMedia"),
    )
    # Twilio expects 2xx; body ignored.
    return {"ok": True}


@router.post("/status")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT_SMS)
async def sms_status(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
):
    """Twilio's delivery report for an outbound SMS/MMS (its ``StatusCallback``).

    Moves the sent message, found by ``MessageSid``, to delivered or failed,
    recording Twilio's ``ErrorCode`` on a failure.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    # An outbound message's report: ``From`` is the number it was sent from,
    # so its inbox's account is the one Twilio signs with.
    inbox_token = await resolve_inbox_auth_token(db, payload, number_field="From")
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
        logger.warning("twilio_sms_status_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    message_sid = payload.get("MessageSid") or payload.get("SmsSid")
    twilio_status = (payload.get("MessageStatus") or "").lower()
    new_status = _TWILIO_MESSAGE_STATUS.get(twilio_status)
    if not message_sid or new_status is None:
        return {"ok": True}

    message = await _find_sent_sms(db, message_sid)
    if new_status in _FINAL_STATUSES:
        for delay in _UNKNOWN_SID_RETRY_DELAYS:
            if message is not None:
                break
            # End the read's transaction so the wait holds no connection.
            await db.rollback()
            await asyncio.sleep(delay)
            message = await _find_sent_sms(db, message_sid)
    if message is None:
        logger.info(
            "twilio_sms_status_unknown_message",
            message_sid=message_sid,
            message_status=twilio_status,
        )
        return {"ok": True}
    # The signature proves only which account sent the report, and the sid is
    # looked up across every inbox: the message must have gone out through
    # that same account, or one carrier could rewrite another's statuses.
    if not await _sent_by_signer(db, message, inbox_token):
        logger.warning(
            "twilio_sms_status_foreign_message",
            message_id=message.id,
            inbox_id=message.inbox_id,
        )
        return {"ok": True}
    if message.status in _FINAL_STATUSES or message.status == new_status:
        return {"ok": True}

    message.status = new_status
    error_code = payload.get("ErrorCode")
    if error_code:
        attrs = dict(message.content_attributes or {})
        attrs["delivery_error_code"] = error_code
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
    await message.save(db)

    logger.info(
        "twilio_sms_status_recorded",
        message_id=message.id,
        message_sid=message_sid,
        message_status=twilio_status,
        error_code=error_code,
    )
    # No content_attributes: a status flip is not new content, and the
    # listeners that analyse a message skip an update without them.
    await dispatcher.dispatch(
        UcEventType.MESSAGE_UPDATED,
        {
            "carrier_id": message.carrier_id,
            "inbox_id": message.inbox_id,
            "conversation_id": message.conversation_id,
            "message_id": message.id,
            "message_type": message.message_type,
            "status": message.status,
            "event": UcEventType.MESSAGE_UPDATED.value,
        },
    )
    return {"ok": True}


async def _find_sent_sms(db: AsyncSession, message_sid: str) -> UcMessage | None:
    result = await db.exec(
        select(UcMessage)
        .where(
            UcMessage.source_id == message_sid,
            UcMessage.message_type == MessageType.outgoing,
            UcMessage.channel_type == ChannelType.sms,
        )
        .order_by(UcMessage.id)
        .limit(1)
    )
    return result.first()


async def _sent_by_signer(
    db: AsyncSession, message: UcMessage, signer_token: str | None
) -> bool:
    record_inbox = await db.get(UcInbox, message.inbox_id)
    if record_inbox is None:
        return False
    try:
        return await sms_sender_auth_token(db, record_inbox) == signer_token
    except HTTPException:
        return False
