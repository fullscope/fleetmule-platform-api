"""Twilio voice webhooks — inbound voice + call status callbacks."""

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.twiml.voice_response import VoiceResponse

from src.api.deps import get_uc_db, get_uc_dispatcher
from src.api.v1.endpoints.auth import limiter
from src.api.v1.endpoints.uc_twilio_voice import (
    get_busy_user_ids,
    get_online_operators,
)
from src.events.types import UcEventType
from src.services.unifiedchat_service.calls.operator_identity import (
    inbox_id_from_identity,
    user_id_from_identity,
)
from src.services.unifiedchat_service.inbox_resolver import (
    find_carrier_ids_with_contact_phone,
    find_inbox_by_phone_number,
    find_inbox_ids_routing_through_primary_voice,
)
from src.settings import get_settings, settings
from src.utils.twilio_sig import (
    resolve_inbox_auth_token,
    resolve_voice_intelligence_auth_token,
    validate_twilio_signature,
)
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


def _webhook_base() -> str:
    return (settings.API_BASE_URL or "").rstrip("/")


async def _stamp_outbound_call_sid(
    db: AsyncSession,
    dispatcher,
    message_id_raw: str | None,
    call_sid: str | None,
    to_phone: str,
) -> None:
    """Bind the freshly-created Twilio CallSid to the pre-created outgoing
    voice_call message and dispatch the first CALL_STATUS_UPDATED with a
    real SID so the operator's modal can flip from "initiated" → "ringing".

    The message was created earlier by ``InitiateCallService`` (no SID at
    that point — the browser SDK is what actually places the call).
    Subsequent /status callbacks look up by ``source_id == call_sid``, so
    stamping it here is what hooks the message into the lifecycle.
    """
    if not message_id_raw or not call_sid:
        return
    try:
        message_id = int(message_id_raw)
    except (TypeError, ValueError):
        logger.warning(
            "twilio_voice_bad_message_id",
            message_id_raw=message_id_raw,
            call_sid=call_sid,
        )
        return

    message = await UcMessage.find(db, message_id)
    if not message:
        logger.warning(
            "twilio_voice_message_not_found",
            message_id=message_id,
            call_sid=call_sid,
        )
        return

    message.source_id = call_sid
    attrs = dict(message.content_attributes or {})
    data = dict(attrs.get("data") or {})
    data["call_sid"] = call_sid
    data["status"] = "ringing"
    attrs["data"] = data
    message.content_attributes = attrs
    flag_modified(message, "content_attributes")
    await message.save(db)

    inbox = await UcInbox.find(db, message.inbox_id) if message.inbox_id else None
    contact = (
        await UcContact.find(db, message.contact_id) if message.contact_id else None
    )

    await dispatcher.dispatch(
        UcEventType.CALL_STATUS_UPDATED,
        {
            "carrier_id": message.carrier_id,
            "inbox_id": message.inbox_id,
            "conversation_id": message.conversation_id,
            "message_id": message.id,
            "event": UcEventType.CALL_STATUS_UPDATED.value,
            "call_sid": call_sid,
            "call_status": "ringing",
            "call_direction": "outbound",
            "from": (inbox.phone_number if inbox else None),
            "to": to_phone,
            "contact_name": contact.name if contact else None,
            "contact_phone": contact.phone_number if contact else None,
            "call_duration": None,
        },
    )


@router.post("/voice")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def receive_voice(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
):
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
    inbox_token = await resolve_inbox_auth_token(db, payload)
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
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
    # The MessageId param is set by the frontend's ``device.connect`` call —
    # we use it to bind the Twilio-assigned CallSid back to the pre-created
    # outgoing message so /status callbacks can find it.
    if from_field.startswith("client:"):
        message_id_raw = payload.get("MessageId")
        call_sid = payload.get("CallSid")
        await _stamp_outbound_call_sid(
            db, dispatcher, message_id_raw, call_sid, to_field
        )

        # Prefer the inbox's own phone number as caller ID (multi-inbox
        # carriers can each own a different number); fall back to the global
        # if we can't resolve the inbox.
        caller_id = settings.unifiedchat.twilio.phone_number or None
        if message_id_raw:
            try:
                message = await UcMessage.find(db, int(message_id_raw))
                if message and message.inbox_id:
                    inbox = await UcInbox.find(db, message.inbox_id)
                    if inbox and inbox.phone_number:
                        caller_id = inbox.phone_number
            except (TypeError, ValueError):
                pass

        vr = VoiceResponse()
        if not to_field.strip():
            vr.say("Missing destination number.")
            vr.hangup()
        else:
            # answer_on_bridge keeps the parent (browser) leg in early-media
            # state until the PSTN child leg actually answers, so the SDK's
            # Call.on("accept") fires on real pickup rather than at TwiML
            # start — that's the signal the modal uses to flip Ringing → In
            # Progress.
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

    # Otherwise: inbound PSTN call. Enqueue the inbound-call task to record
    # the message, then ring the operator browsers.
    if call_status_in == "ringing":
        celery_app.send_task(
            "src.workers.tasks.uc_calls.process_incoming_call",
            args=[payload],
        )

    voicemail_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/voicemail" if base else None
    )
    recording_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/recorded" if base else None
    )

    # Resolve which inbox owns the called number — Twilio's ``<Client>``
    # lookup is scoped to the account that owns this call leg, so the
    # fan-out can only safely include identities the operator's browser
    # registered against that same Twilio account. Multi-account users
    # (super_admin / multi-carrier) hold one Device per inbox; this is
    # how we pick the right one for the leg currently ringing.
    inbox = await find_inbox_by_phone_number(db, to_field)

    redis = request.app.state.unifiedchat_redis
    try:
        online = await get_online_operators(redis)
        busy_user_ids = await get_busy_user_ids(redis)
    except Exception as exc:
        # Redis unavailable — degrade to voicemail rather than 500ing on Twilio.
        logger.exception(
            "twilio_voice_presence_lookup_failed",
            call_sid=payload.get("CallSid"),
            error=str(exc),
        )
        online = []
        busy_user_ids = set()

    # Determine which inbox ids' identities can join this call's fan-out.
    # Default: only the called inbox itself. When the called number belongs
    # to the platform primary inbox we also include carrier inboxes that
    # share the primary's voice transport (use_system_default=True for
    # phone) AND whose carrier has registered the caller as a contact —
    # that's the routing rule that lets a carrier "claim" inbound calls
    # to the shared system number once they know the caller, without
    # leaking unknown-caller traffic to every carrier user.
    allowed_inbox_ids: set[int] = {inbox.id} if inbox is not None else set()
    audience_carrier_ids: list[int] = []
    audience_inbox_ids: list[int] = []
    if inbox is not None and inbox.type == UcInboxType.primary:
        try:
            from_normalized = BaseSmsService.format_phone_number(from_field)
        except Exception:  # noqa: BLE001 — defensive against non-E.164 input
            from_normalized = from_field
        audience_carrier_ids = await find_carrier_ids_with_contact_phone(
            db, from_normalized
        )
        audience_inbox_ids = await find_inbox_ids_routing_through_primary_voice(
            db, audience_carrier_ids
        )
        allowed_inbox_ids.update(audience_inbox_ids)

    # Filter the fan-out to identities that:
    #   1. Were minted for an inbox in the allowed set (so the <Client>
    #      resolves under the right Twilio account and matches our routing
    #      rule), and
    #   2. Belong to a user who isn't already in another call (multi-inbox
    #      concurrency rule — one call at a time per user across inboxes).
    # Identities without an inbox segment are legacy ``operator-{user}-{hex}``
    # tokens minted before multi-Device support; we conservatively skip them
    # here rather than guessing which account they belong to. They expire on
    # the next /tokens refresh.
    available = [
        ident
        for ident in online
        if inbox_id_from_identity(ident) in allowed_inbox_ids
        and user_id_from_identity(ident) not in busy_user_ids
    ]

    # Collapse the fan-out so each operator receives at most one <Client>
    # leg. A user who happens to hold multiple matching Devices — admin
    # with both a primary token and a carrier system-default token, or
    # any user with several open tabs — would otherwise have N parallel
    # legs to the same browser. That's load-bearing in two ways:
    #   (a) reject in one tab leaves the others ringing audibly, and
    #   (b) once a user's legs both reject, Twilio's <Dial> race-cancels
    #       coworkers' still-ringing legs as a side effect.
    # When admin has identities for both the called primary inbox and a
    # carrier system-default inbox, prefer the carrier inbox so the
    # operator rings on the same inbox the conversation will be recorded
    # against (resolve_record_inbox redirects primary→carrier when the
    # contact is claimed).
    audience_inbox_set = set(audience_inbox_ids)

    def _identity_pref(ident: str) -> tuple[int, int]:
        iid = inbox_id_from_identity(ident) or 0
        if iid in audience_inbox_set:
            return (0, iid)  # carrier system-default inbox — preferred
        if inbox is not None and iid == inbox.id:
            return (1, iid)  # the called inbox itself
        return (2, iid)

    deduped: list[str] = []
    seen_users: set[int] = set()
    for ident in sorted(available, key=_identity_pref):
        uid = user_id_from_identity(ident)
        if uid is None or uid in seen_users:
            continue
        seen_users.add(uid)
        deduped.append(ident)
    available = deduped
    # Anyone-busy detection operates on the same allowed pool: if every
    # Device that *could* take this call is locked, decline the call rather
    # than pushing to voicemail.
    inbox_scoped_online = [
        ident for ident in online if inbox_id_from_identity(ident) in allowed_inbox_ids
    ]
    all_busy = bool(inbox_scoped_online) and not available

    vr = VoiceResponse()
    if all_busy:
        # Every signed-in operator is on another call already — tell the
        # caller and hang up, rather than ringing dead Devices for 25s
        # or pushing them straight to voicemail (which would be confusing
        # when there's a human just on a parallel call).
        logger.info(
            "twilio_voice_all_operators_busy",
            call_sid=payload.get("CallSid"),
            inbox_id=(inbox.id if inbox else None),
            inbox_online_count=len(inbox_scoped_online),
            online_count=len(online),
            busy_user_count=len(busy_user_ids),
        )
        vr.say("All operators are busy. Please try again later.", voice="alice")
        vr.hangup()
        return Response(content=str(vr), media_type="application/xml")

    if not available:
        # No operator is currently signed in — skip the <Dial> entirely and
        # drop the caller straight into voicemail so they don't sit through a
        # 25 s ring to dead Devices.
        logger.info(
            "twilio_voice_no_operators_online",
            call_sid=payload.get("CallSid"),
            inbox_id=(inbox.id if inbox else None),
            to=to_field,
        )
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
        operator_count=len(available),
        skipped_busy=len(online) - len(available),
        called_inbox_id=(inbox.id if inbox else None),
        called_inbox_type=(str(inbox.type) if inbox else None),
        audience_carrier_ids=audience_carrier_ids,
        allowed_inbox_ids=sorted(allowed_inbox_ids),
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
    for identity in available:
        dial.client(identity)
    return Response(content=str(vr), media_type="application/xml")


@router.post("/voice/voicemail")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def voice_voicemail(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
):
    """Fallback TwiML invoked when no browser client answered the inbound call.

    Twilio POSTs here via the <Dial action=...> attribute when DialCallStatus
    is not "completed" (i.e., no-answer, busy, failed, or canceled).
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    inbox_token = await resolve_inbox_auth_token(db, payload)
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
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
async def voice_recorded(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
):
    """Terminal endpoint for Twilio's <Record action> callback.

    Returns empty TwiML so Twilio hangs up cleanly without re-entering /voice.
    """
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    inbox_token = await resolve_inbox_auth_token(db, payload)
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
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
async def voice_call_recorded(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
):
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
    inbox_token = await resolve_inbox_auth_token(db, payload)
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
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


@router.post("/voice/transcript-completed")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def voice_transcript_completed(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
):
    """Twilio Voice Intelligence completion callback.

    Voice Intelligence posts a JSON body (not form-encoded), with snake_case
    keys ``event_type`` / ``service_sid`` / ``transcript_sid`` / ``customer_key``.
    We parse the body as JSON, fall back to form-encoded only for the
    legacy/test path, and enqueue a worker that fetches sentences and
    persists the dialogue — no Twilio calls happen inline.
    """
    import json

    body_bytes = await request.body()
    content_type = (request.headers.get("content-type") or "").lower()

    payload: dict[str, str] = {}
    parsed_json: dict | None = None
    if "application/json" in content_type or (
        body_bytes and body_bytes.lstrip().startswith(b"{")
    ):
        try:
            parsed_json = json.loads(body_bytes.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed_json = None
    if parsed_json is not None and isinstance(parsed_json, dict):
        # Stringify scalars so the celery payload (JSON-serialised) and the
        # signature-validation form-equivalent both see consistent values.
        payload = {k: ("" if v is None else str(v)) for k, v in parsed_json.items()}
    else:
        form = await request.form()
        payload = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    # Each inbox (primary + custom) has its own VI service on its owning
    # Twilio account, so the signature for a custom-inbox callback is
    # generated with the carrier's auth token, not the platform's. Reverse
    # lookup the inbox by ``ServiceSid``; ``None`` falls through to the
    # platform token (correct path for the primary inbox's callbacks).
    inbox_token = await resolve_voice_intelligence_auth_token(db, payload)
    # For JSON bodies Twilio appends ``bodySHA256`` to the URL and the
    # validator checks that hash against the raw body string. Pass the
    # raw body when present so the validator can take that path; for
    # form-encoded bodies it ignores the body and validates the params dict.
    sig_body = (
        body_bytes.decode("utf-8", errors="replace")
        if parsed_json is not None
        else None
    )
    if not validate_twilio_signature(
        url, payload, signature, token=inbox_token, body=sig_body
    ):
        logger.warning("twilio_voice_intelligence_invalid_signature", url=url)
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    event_type = payload.get("event_type") or payload.get("EventType")
    transcript_sid = payload.get("transcript_sid") or payload.get("TranscriptSid")
    customer_key = payload.get("customer_key") or payload.get("CustomerKey")

    logger.info(
        "twilio_voice_intelligence_callback",
        event_type=event_type,
        transcript_sid=transcript_sid,
        call_sid=customer_key,
    )

    # Voice Intelligence emits multiple event types per transcript (queued,
    # in_progress, available, etc.). Only the terminal "available" event
    # (and explicit failure events) carry a finished transcript worth
    # fetching — ignore the intermediates so we don't stomp the saved
    # dialogue with empty data on early webhooks.
    terminal_events = {
        "voice_intelligence.transcript.available",
        "voice_intelligence_transcript_available",
        "transcript.available",
        "voice_intelligence.transcript.failed",
        "voice_intelligence_transcript_failed",
        "transcript.failed",
    }
    if event_type and event_type not in terminal_events:
        return {"ok": True, "ignored": True}

    celery_app.send_task(
        "src.workers.tasks.uc_calls.process_call_transcript_completed",
        args=[payload],
    )
    return {"ok": True}


@router.post("/status")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def call_status(
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
):
    """Twilio status callback — fires on call lifecycle transitions."""
    form = await request.form()
    payload: dict[str, str] = {k: str(v) for k, v in form.items()}

    signature = request.headers.get("X-Twilio-Signature")
    url = str(request.url)
    inbox_token = await resolve_inbox_auth_token(db, payload)
    if not validate_twilio_signature(url, payload, signature, token=inbox_token):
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
