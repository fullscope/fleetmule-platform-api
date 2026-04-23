import structlog
from fastapi import APIRouter, HTTPException, Request
from twilio.request_validator import RequestValidator

from src.settings import settings
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


def _validate_twilio_signature(
    url: str, form: dict[str, str], signature: str | None
) -> bool:
    """Verify Twilio webhook signature using the Auth Token.

    Returns True when signature is valid or when validation is disabled
    (no auth token configured — development mode).
    """
    token = settings.TWILIO_AUTH_TOKEN.get_secret_value()
    if not token:
        return True
    if not signature:
        return False
    validator = RequestValidator(token)
    return validator.validate(url, form, signature)


@router.post("")
async def receive_sms(request: Request):
    """Receive an inbound SMS/MMS from Twilio's messaging webhook.

    Twilio posts application/x-www-form-urlencoded fields: MessageSid, From,
    To, Body, NumMedia, MediaUrl{N}, MediaContentType{N}, FromCity, etc.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not _validate_twilio_signature(url, payload, signature):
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
