import structlog
from fastapi import APIRouter, Depends, Form

from src.unifiedchat.dependencies import get_uc_celery

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("/callback")
async def receive_sms(
    MessageSid: str = Form(...),
    From: str = Form(...),
    To: str = Form(...),
    Body: str = Form(""),
    NumMedia: int = Form(0),
    MediaUrl0: str | None = Form(None),
    MediaContentType0: str | None = Form(None),
    celery=Depends(get_uc_celery),
):
    """Receive an inbound SMS from Twilio."""
    payload = {
        "MessageSid": MessageSid,
        "From": From,
        "To": To,
        "Body": Body,
        "NumMedia": NumMedia,
    }
    if MediaUrl0:
        payload["MediaUrl0"] = MediaUrl0
    if MediaContentType0:
        payload["MediaContentType0"] = MediaContentType0

    celery.send_task(
        "unifiedchat.process_twilio_sms",
        args=[payload],
    )
    logger.info("twilio_sms_received", from_number=From, sid=MessageSid)

    # Return TwiML empty response
    return "<Response></Response>"
