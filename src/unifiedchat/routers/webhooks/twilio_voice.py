import uuid

import structlog
from fastapi import APIRouter, Depends, Form, Response
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.twiml.voice_response import VoiceResponse

from src.unifiedchat.config import settings
from src.unifiedchat.dependencies import get_uc_celery, get_uc_db

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("/call/{phone}")
async def call_twiml(
    phone: str,
    CallSid: str = Form(...),
    From: str = Form(...),
    To: str = Form(...),
    celery=Depends(get_uc_celery),
):
    """Handle inbound voice call — queue processing task and return TwiML."""
    conference_sid = str(uuid.uuid4())

    logger.info(
        "inbound_voice_call_received",
        phone=phone,
        call_sid=CallSid,
        from_number=From,
    )

    celery.send_task(
        "unifiedchat.process_voice_call",
        args=[
            {
                "CallSid": CallSid,
                "From": From,
                "To": phone,
                "ConferenceSid": conference_sid,
            }
        ],
    )

    # Build TwiML to put caller into a conference room
    resp = VoiceResponse()
    dial = resp.dial()
    dial.conference(
        conference_sid,
        start_conference_on_enter=True,
        end_conference_on_exit=False,
        status_callback=(
            f"{settings.base_url}{settings.url_prefix}"
            f"/webhooks/twilio/voice/conference/{phone}"
        ),
        status_callback_event="start end join leave",
    )

    return Response(content=str(resp), media_type="application/xml")


@router.post("/status/{phone}")
async def status_callback(
    phone: str,
    CallSid: str = Form(...),
    CallStatus: str = Form(...),
    celery=Depends(get_uc_celery),
):
    """Handle Twilio voice call status updates."""
    logger.info(
        "voice_status_callback_received",
        call_sid=CallSid,
        call_status=CallStatus,
    )
    celery.send_task(
        "unifiedchat.process_voice_status",
        args=[{"CallSid": CallSid, "CallStatus": CallStatus}],
    )
    return "<Response></Response>"


@router.post("/conference/{phone}")
async def conference_callback(
    phone: str,
    ConferenceSid: str = Form(""),
    StatusCallbackEvent: str = Form(""),
    db: AsyncSession = Depends(get_uc_db),
):
    """Handle Twilio conference lifecycle events."""
    logger.info(
        "conference_callback_received",
        conference_sid=ConferenceSid,
        event=StatusCallbackEvent,
    )
    from src.unifiedchat.services.voice.conference_manager import ConferenceManager

    manager = ConferenceManager(db=db)
    await manager.handle_event(
        {
            "ConferenceSid": ConferenceSid,
            "StatusCallbackEvent": StatusCallbackEvent,
        }
    )
    return "<Response></Response>"
