"""Twilio voice webhooks — inbound voice + call status callbacks."""

import structlog
from fastapi import APIRouter, HTTPException, Request, Response
from twilio.twiml.voice_response import VoiceResponse

from src.api.v1.endpoints.auth import limiter
from src.api.v1.endpoints.uc_twilio_voice import get_online_operators
from src.settings import get_settings, settings
from src.utils.twilio_sig import validate_twilio_signature
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


def _webhook_base() -> str:
    return (settings.API_BASE_URL or "").rstrip("/")


@router.post("/voice")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def receive_voice(request: Request):
    """Unified Twilio voice URL — configured on the platform TwiML App, so
    both legs of the call flow hit this endpoint:

      - Inbound PSTN call to our number: ``From`` is a phone number → fan
        out to every online operator's Device by emitting one ``<Client>``
        child per presence-set entry. Each leg is independent, so the
        first Device to ``accept()`` wins and the others get ``cancel``
        automatically, while ``reject()`` on any single Device only drops
        that leg.
      - Browser-SDK outbound call: ``From`` is ``client:<identity>`` (the
        operator's Device) and ``To`` is a phone number → dial that PSTN
        number using our configured caller ID.

    Returns TwiML. Signature-validated via Twilio auth token.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not validate_twilio_signature(url, payload, signature):
        logger.warning("twilio_voice_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    direction = (payload.get("Direction") or "").lower()
    call_status_in = (payload.get("CallStatus") or "").lower()
    from_field = payload.get("From") or ""
    to_field = payload.get("To") or ""

    logger.info(
        "twilio_voice_received",
        call_sid=payload.get("CallSid"),
        call_status=call_status_in,
        direction=direction,
        from_=from_field,
        to=to_field,
    )

    base = _webhook_base()
    call_recording_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/call-recorded"
        if base
        else None
    )

    # Browser-SDK outbound: operator Device is placing a call out through
    # our TwiML App. Dial the PSTN number from ``To`` with our caller ID.
    if from_field.startswith("client:"):
        caller_id = settings.unifiedchat.twilio.phone_number or None
        vr = VoiceResponse()
        if not to_field.strip():
            vr.say("Missing destination number.")
            vr.hangup()
        else:
            dial_kwargs = {"caller_id": caller_id, "answer_on_bridge": True}
            if call_recording_action:
                dial_kwargs.update(
                    record="record-from-answer-dual",
                    recording_status_callback=call_recording_action,
                    recording_status_callback_event="completed",
                )
            dial = vr.dial(**dial_kwargs)
            dial.number(to_field)
        return Response(content=str(vr), media_type="application/xml")

    # Otherwise: inbound PSTN (or REST-API outbound where the callee just
    # answered). Enqueue the right background task to update inbox state,
    # then ring the operator browsers.
    #
    # For REST-API outbound calls, Twilio hits /voice once the callee has
    # answered (CallStatus=in-progress). Piggyback the status-update task
    # so the operator modal flips from "ringing" → "in-progress" immediately,
    # without waiting for the /status callback (which may lag or fail).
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

    voicemail_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/voicemail" if base else None
    )
    recording_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/recorded" if base else None
    )

    redis = request.app.state.unifiedchat_redis
    try:
        online = await get_online_operators(redis)
    except Exception as exc:
        # Redis unavailable — degrade to voicemail rather than 500ing on Twilio.
        logger.exception(
            "twilio_voice_presence_lookup_failed",
            call_sid=payload.get("CallSid"),
            error=str(exc),
        )
        online = []

    vr = VoiceResponse()
    if not online:
        # No operator is currently signed in — skip the <Dial> entirely and
        # drop the caller straight into voicemail so they don't sit through a
        # 25 s ring to dead Devices.
        logger.info("twilio_voice_no_operators_online", call_sid=payload.get("CallSid"))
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

    logger.info(
        "twilio_voice_fanout",
        call_sid=payload.get("CallSid"),
        operator_count=len(online),
    )
    dial_kwargs = {
        "timeout": 25,
        "answer_on_bridge": True,
        "action": voicemail_action,
    }
    if call_recording_action:
        dial_kwargs.update(
            record="record-from-answer-dual",
            recording_status_callback=call_recording_action,
            recording_status_callback_event="completed",
        )
    dial = vr.dial(**dial_kwargs)
    for identity in online:
        dial.client(identity)
    return Response(content=str(vr), media_type="application/xml")


@router.post("/voice/voicemail")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def voice_voicemail(request: Request):
    """Fallback TwiML invoked when no browser client answered the inbound call.

    Twilio POSTs here via the <Dial action=...> attribute when DialCallStatus
    is not "completed" (i.e., no-answer, busy, failed, or canceled).
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not validate_twilio_signature(url, payload, signature):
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
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def voice_recorded(request: Request):
    """Terminal endpoint for Twilio's <Record action> callback.

    Returns empty TwiML so Twilio hangs up cleanly without re-entering /voice.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not validate_twilio_signature(url, payload, signature):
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


@router.post("/voice/call-recorded")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def voice_call_recorded(request: Request):
    """Twilio recordingStatusCallback for the dual-channel <Dial> recording.

    Distinct from /voice/recorded (voicemail <Record>) so call audio and
    voicemail audio are not conflated. Enqueues the transcription pipeline
    that downloads the WAV, splits the stereo stream per leg, transcribes
    each, and attaches the result to the call's UcMessage.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not validate_twilio_signature(url, payload, signature):
        logger.warning("twilio_call_recording_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    celery_app.send_task(
        "src.workers.tasks.uc_calls.process_call_recording_url",
        args=[payload],
    )
    logger.info(
        "twilio_call_recording_received",
        call_sid=payload.get("CallSid"),
        recording_sid=payload.get("RecordingSid"),
        recording_url=payload.get("RecordingUrl"),
        recording_duration=payload.get("RecordingDuration"),
        recording_channels=payload.get("RecordingChannels"),
        recording_source=payload.get("RecordingSource"),
        recording_status=payload.get("RecordingStatus"),
    )
    return {"ok": True}


@router.post("/status")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def call_status(request: Request):
    """Twilio status callback — fires on call lifecycle transitions."""
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    if not validate_twilio_signature(url, payload, signature):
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
