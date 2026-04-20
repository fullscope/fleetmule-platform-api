"""Twilio voice webhooks — inbound voice + call status callbacks."""

import structlog
from fastapi import APIRouter, HTTPException, Request, Response
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import VoiceResponse

from src.api.v1.endpoints.twilio_voice import OPERATOR_IDENTITY
from src.settings import settings
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


def _webhook_base() -> str:
    return (settings.TWILIO_VOICE_WEBHOOK_BASE_URL or "").rstrip("/")


def _validate_twilio_signature(
    url: str, form: dict[str, str], signature: str | None
) -> bool:
    token = settings.TWILIO_AUTH_TOKEN
    if not token:
        return True
    if not signature:
        return False
    validator = RequestValidator(token)
    return validator.validate(url, form, signature)


@router.post("/voice")
async def receive_voice(request: Request):
    """Twilio voice URL — called when an inbound call connects.

    Returns TwiML that rings every operator browser currently registered
    with Twilio under the shared `OPERATOR_IDENTITY`. Twilio fans out the
    <Dial><Client> to every connected Device; first to accept wins. If no
    browser answers within the timeout, fall back to voicemail.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not _validate_twilio_signature(url, payload, signature):
        logger.warning("twilio_voice_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    # Only enqueue the inbox-processing task for the initial ring on an
    # inbound call. For outbound (API-initiated) calls, Twilio hits /voice
    # once the callee has already answered — CallStatus is "in-progress".
    # In that case, piggyback the status-update task so the operator's
    # modal flips from "ringing" → "in-progress" immediately, without
    # waiting for the /status callback (which may lag or fail).
    direction = (payload.get("Direction") or "").lower()
    call_status_in = (payload.get("CallStatus") or "").lower()
    if call_status_in == "ringing":
        celery_app.send_task(
            "src.workers.tasks.uc_calls.process_incoming_call",
            args=[payload],
        )
    elif call_status_in == "in-progress" and direction.startswith("outbound"):
        celery_app.send_task(
            "src.workers.tasks.uc_calls.process_call_status",
            args=[payload],
        )
    logger.info(
        "twilio_voice_received",
        call_sid=payload.get("CallSid"),
        call_status=call_status_in,
        direction=direction,
        from_=payload.get("From"),
        to=payload.get("To"),
    )

    base = _webhook_base()
    voicemail_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/voicemail" if base else None
    )

    vr = VoiceResponse()
    dial = vr.dial(
        timeout=25,
        answer_on_bridge=True,
        action=voicemail_action,
    )
    dial.client(OPERATOR_IDENTITY)
    return Response(content=str(vr), media_type="application/xml")


@router.post("/voice/voicemail")
async def voice_voicemail(request: Request):
    """Fallback TwiML invoked when no browser client answered the inbound call.

    Twilio POSTs here via the <Dial action=...> attribute when DialCallStatus
    is not "completed" (i.e., no-answer, busy, failed, or canceled).
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not _validate_twilio_signature(url, payload, signature):
        logger.warning("twilio_voicemail_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    dial_status = (payload.get("DialCallStatus") or "").lower()
    logger.info(
        "twilio_voice_dial_result",
        call_sid=payload.get("CallSid"),
        dial_status=dial_status,
    )

    base = _webhook_base()
    recording_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/recorded" if base else None
    )

    vr = VoiceResponse()
    if dial_status == "completed":
        # The dial succeeded (browser client answered). Just hang up cleanly.
        vr.hangup()
    else:
        vr.say(
            "Sorry, no one is available. Please leave a message after the tone.",
            voice="alice",
        )
        if recording_action:
            vr.record(max_length=120, play_beep=True, action=recording_action)
        else:
            vr.record(max_length=120, play_beep=True)
        vr.hangup()
    return Response(content=str(vr), media_type="application/xml")


@router.post("/voice/recorded")
async def voice_recorded(request: Request):
    """Terminal endpoint for Twilio's <Record action> callback.

    Returns empty TwiML so Twilio hangs up cleanly without re-entering /voice.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not _validate_twilio_signature(url, payload, signature):
        logger.warning("twilio_voice_recorded_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    # Persist the recording URL on the call's message via a status-style task.
    celery_app.send_task(
        "src.workers.tasks.uc_calls.process_call_recording",
        args=[payload],
    )
    logger.info(
        "twilio_voice_recorded",
        call_sid=payload.get("CallSid"),
        recording_url=payload.get("RecordingUrl"),
    )

    vr = VoiceResponse()
    vr.hangup()
    return Response(content=str(vr), media_type="application/xml")


@router.post("/status")
async def call_status(request: Request):
    """Twilio status callback — fires on call lifecycle transitions."""
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not _validate_twilio_signature(url, payload, signature):
        logger.warning("twilio_call_status_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    celery_app.send_task(
        "src.workers.tasks.uc_calls.process_call_status",
        args=[payload],
    )
    logger.info(
        "twilio_call_status_received",
        call_sid=payload.get("CallSid"),
        call_status=payload.get("CallStatus"),
    )
    return {"ok": True}
