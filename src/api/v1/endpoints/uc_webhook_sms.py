import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db
from src.api.v1.endpoints.auth import limiter
from src.settings import get_settings
from src.utils.twilio_sig import resolve_inbox_auth_token, validate_twilio_signature
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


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
