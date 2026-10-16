"""Transcription via Twilio Voice Intelligence.

This module has two halves:

1. ``CallTranscriptionService.process`` is invoked when the call recording is
   first persisted (auto-triggered from ``_process_call_recording_url_async``)
   or when an operator hits Retry on the call bubble. It creates a Twilio
   Voice Intelligence transcript that points at the existing dual-channel
   recording, persists a ``transcript.status="processing"`` marker, and
   returns immediately. Twilio does the speech recognition out-of-band.

2. ``CallTranscriptCompletedService.process`` runs after Twilio fires its
   completion webhook. It fetches the per-channel sentences, formats them
   with phone-number speaker labels (channel→participant mapping is
   deterministic from call direction, not voice characteristics), and
   persists the dialogue.

The AI summary is **not** generated here — it's split off into
``CallSummaryService`` (in ``summary_service.py``) and only runs when the
operator opens the Call Summary tab. That keeps Gemini work off the hot
post-call path and lets us bill summaries against actual operator demand.
"""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.base.exceptions import TwilioRestException

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
from src.services.unifiedchat_service.message_attributes import reread_for_update
from src.services.unifiedchat_service.providers.twilio_provider import (
    build_twilio_client_for_inbox,
)
from src.services.unifiedchat_service.usage_tracking import (
    track_call_transcription,
)
from src.settings import settings

logger = structlog.get_logger(__name__)


async def _voice_intelligence_service_sid(db: AsyncSession, inbox: UcInbox) -> str:
    """Resolve the Voice Intelligence service SID for ``inbox``.

    VI services are scoped to the Twilio account that owns the recording,
    so each inbox resolves to a service on its own account:

      - Primary inbox → the platform-account VI service.
      - Custom inbox  → the carrier sub-account's VI service.

    Resolution order:
      1. The inbox's own ``additional_attributes.voice_intelligence_service_sid``
         (provisioned by ``register_voice_intelligence_service`` at boot for
         primary, and by ``provision_voice_for_inbox`` when the admin saves
         a custom inbox).
      2. For the primary inbox only: the env override
         ``APP_UNIFIEDCHAT__TWILIO__VOICE_INTELLIGENCE_SERVICE_SID``. This
         override does NOT apply to custom inboxes — using a platform SID
         against a carrier sub-account 404s.

    Raises ``RuntimeError`` when no SID is resolvable so the caller marks
    the transcript as failed instead of silently doing nothing.
    """
    inbox_sid = (inbox.additional_attributes or {}).get(
        "voice_intelligence_service_sid"
    )
    if inbox_sid:
        return inbox_sid

    from fleetmule_core.models.uc_inbox import UcInboxType

    if inbox.type == UcInboxType.primary:
        env_sid = settings.unifiedchat.twilio.voice_intelligence_service_sid
        if env_sid:
            return env_sid
        raise RuntimeError(
            "Platform Voice Intelligence service SID is not configured — "
            "startup should have created one. Check the uc_initialize logs "
            "for a twilio_voice_intelligence_provision_failed entry, or set "
            "APP_UNIFIEDCHAT__TWILIO__VOICE_INTELLIGENCE_SERVICE_SID to override."
        )

    raise RuntimeError(
        f"Carrier inbox {inbox.id} has no Voice Intelligence service "
        "configured — re-save the inbox in the admin UI to provision one, "
        "or check the inbox_voice_provision logs for the carrier sub-account."
    )


def _completion_callback_url() -> str | None:
    base = (settings.API_BASE_URL or "").rstrip("/")
    if not base:
        return None
    return f"{base}/api/v1/unifiedchat/webhooks/calls/voice/transcript-completed"


@dataclass(frozen=True)
class _Participant:
    """Display identity for one side of a call.

    ``name`` is the human-readable label (contact name for the customer,
    operator name or inbox label for the agent); ``phone`` is the E.164
    phone number we have on file. Either may be empty — the dialogue
    formatter falls back through ``name (phone)`` → ``name`` → ``phone``
    → ``Speaker N``.
    """

    name: str = ""
    phone: str = ""

    @property
    def label(self) -> str:
        if self.name and self.phone:
            return f"{self.name} ({self.phone})"
        return self.name or self.phone


def _track_participant_map(
    *,
    call_direction: str,
    customer: _Participant,
    operator: _Participant,
) -> dict[int, _Participant]:
    """Map track index (0=parent, 1=child) → participant identity.

    Twilio's ``record-from-answer-dual`` writes the parent leg to the left
    channel and the dialed (child) leg to the right channel. Voice
    Intelligence's ``media_channel`` on each sentence preserves that
    ordering, but uses a 1-indexed value (``1``, ``2``) for stereo
    recordings — so the caller normalizes by subtracting the minimum
    observed channel before doing the lookup. Mapping is deterministic
    from call direction; we never have to infer speakers from voice
    characteristics.
    """
    if call_direction == "outbound":
        # parent = operator (browser SDK), dialed = PSTN customer
        return {0: operator, 1: customer}
    # inbound: parent = PSTN customer, dialed = operator
    return {0: customer, 1: operator}


class CallTranscriptionService:
    """Kicks off a Twilio Voice Intelligence transcript for a saved recording.

    Returns as soon as the create call succeeds. The actual transcript text
    arrives later via the completion webhook and is persisted by
    ``CallTranscriptCompletedService``.
    """

    def __init__(self, db: AsyncSession, dispatcher: UcEventDispatcher):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> None:
        call_sid = payload.get("CallSid")
        if not call_sid:
            logger.info("call_transcript_skip_missing_sid")
            return

        message = await self._find_message(call_sid)
        if not message:
            logger.info("call_transcript_no_message", call_sid=call_sid)
            return

        await reread_for_update(self.db, message)
        data = (message.content_attributes or {}).get("data") or {}
        recording_sid = data.get("call_recording_sid")
        if not recording_sid:
            logger.info(
                "call_transcript_no_recording_sid",
                call_sid=call_sid,
                has_recording_url=bool(data.get("call_recording_url")),
            )
            await self._mark_failed(
                call_sid,
                message,
                RuntimeError("No Twilio recording SID is attached to this call yet."),
            )
            return

        # Each transcript is a paid Voice Intelligence job, and the recording
        # callback that queues this task is retried and replayed. A recording
        # already transcribed, or being transcribed, is not sent again unless
        # the operator asks for it (``force``). A transcript from before the
        # recording was noted on it is taken to be of the current recording.
        transcript = data.get("transcript") or {}
        if (
            not payload.get("force")
            and transcript.get("status") in ("processing", "ready")
            and transcript.get("recording_sid", recording_sid) == recording_sid
        ):
            await self.db.commit()
            logger.info(
                "call_transcript_already_requested",
                call_sid=call_sid,
                status=transcript.get("status"),
            )
            return

        # Claimed before Twilio is called, so a second task arriving meanwhile
        # finds it taken.
        processing_attrs = self._build_processing_attrs(message)
        processing_attrs["data"]["transcript"]["recording_sid"] = recording_sid
        message.content_attributes = processing_attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)

        try:
            await self._dispatch_message_updated(message, processing_attrs)

            inbox = (
                await UcInbox.find(self.db, message.inbox_id)
                if message.inbox_id
                else None
            )
            if inbox is None:
                raise RuntimeError(
                    f"Message {message.id} is not bound to an inbox; "
                    "cannot resolve Twilio account for Voice Intelligence."
                )

            # The recording lives on whichever Twilio account actually
            # placed/received the call. A custom carrier inbox flagged
            # ``channel_defaults.phone.use_system_default=True`` runs voice
            # through the platform primary, so the VI client + service SID
            # must come from the transport inbox, not the record inbox.
            transport_inbox = await resolve_transport_inbox(self.db, inbox, "phone")

            client = build_twilio_client_for_inbox(transport_inbox)
            if client is None:
                raise RuntimeError(
                    "Twilio credentials are not configured for this inbox."
                )

            service_sid = await _voice_intelligence_service_sid(
                self.db, transport_inbox
            )

            # Twilio rejects ``participants[]`` when the channel uses
            # ``source_sid`` (it's only valid for ``media_url`` mode), so
            # we don't ship participant labels here. The channel→phone
            # mapping is recomputed deterministically from call_direction +
            # contact/inbox phones in the completion handler when we render
            # the dialogue, so we don't lose the speaker labels — we just
            # don't tell Twilio about them.
            channel_kwargs: dict = {
                "media_properties": {"source_sid": recording_sid},
            }

            # Voice Intelligence delivers completion callbacks at the
            # service level (not per transcript), so we make sure the
            # service's webhook_url points at our endpoint before kicking
            # off the transcript. This is idempotent — Twilio just no-ops
            # if the URL is already correct.
            callback_url = _completion_callback_url()
            if callback_url:
                try:
                    await asyncio.to_thread(
                        client.intelligence.v2.services(service_sid).update,
                        webhook_url=callback_url,
                        webhook_http_method="POST",
                    )
                except TwilioRestException:
                    logger.exception(
                        "voice_intelligence_service_webhook_update_failed",
                        service_sid=service_sid,
                    )

            try:
                vi_transcript = await asyncio.to_thread(
                    client.intelligence.v2.transcripts.create,
                    service_sid=service_sid,
                    channel=channel_kwargs,
                    # ``customer_key`` round-trips on the completion callback
                    # so we can route the webhook back to this CallSid
                    # without storing the transcript SID first.
                    customer_key=call_sid,
                )
            except TwilioRestException as exc:
                logger.exception(
                    "call_transcript_create_failed",
                    call_sid=call_sid,
                    twilio_status=exc.status,
                    twilio_code=exc.code,
                )
                raise

            transcript_sid = getattr(vi_transcript, "sid", None)

            # Persist the Voice Intelligence transcript SID on the message
            # so the completion webhook handler can correlate ack-to-call,
            # and so a manual retry knows there's an in-flight transcript.
            await reread_for_update(self.db, message)
            attrs = dict(message.content_attributes or {})
            data = dict(attrs.get("data") or {})
            transcript = dict(data.get("transcript") or {})
            transcript.update(
                status="processing",
                started_at=datetime.now(UTC).isoformat(),
                provider="twilio_voice_intelligence",
                twilio_transcript_sid=transcript_sid,
            )
            transcript.pop("error", None)
            data["transcript"] = transcript
            attrs["data"] = data
            message.content_attributes = attrs
            flag_modified(message, "content_attributes")
            await message.save(self.db)

            await self._dispatch_message_updated(message, attrs)

            logger.info(
                "call_transcript_kicked_off",
                call_sid=call_sid,
                message_id=message.id,
                twilio_transcript_sid=transcript_sid,
                recording_sid=recording_sid,
            )
        except Exception as exc:
            logger.exception("call_transcript_processing_error", call_sid=call_sid)
            try:
                await self._mark_failed(call_sid, message, exc)
            except Exception:
                logger.exception("call_transcript_mark_failed_error", call_sid=call_sid)
            raise

    async def _find_message(self, call_sid: str) -> UcMessage | None:
        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == call_sid)
        )
        return result.first()

    @staticmethod
    def _call_direction(message: UcMessage) -> str:
        data = (message.content_attributes or {}).get("data") or {}
        return (data.get("call_direction") or "inbound").lower()

    @staticmethod
    async def _participant_identities(
        db: AsyncSession, message: UcMessage, inbox: UcInbox
    ) -> tuple[_Participant, _Participant]:
        """Return ``(customer, operator)`` identities for transcript labels.

        - **Customer** is resolved from the message's bound ``UcContact``
          (if any) for the name, falling back to ``data.contact_phone`` /
          ``data.from`` (inbound) / ``data.to`` (outbound) for the phone.
        - **Operator** name comes from ``message.sender_name`` for outbound
          calls (the user who placed the call), and the inbox label for
          inbound calls (we don't know which operator answered). The
          phone is the inbox's own number.

        Either field may be empty — the dialogue formatter degrades
        gracefully through ``name (phone)`` → ``name`` → ``phone`` →
        ``Speaker N`` so missing metadata never blocks rendering.
        """
        data = (message.content_attributes or {}).get("data") or {}
        direction = (data.get("call_direction") or "inbound").lower()

        contact: UcContact | None = None
        if message.contact_id is not None:
            contact = await UcContact.find(db, message.contact_id)

        customer_name = (contact.name if contact else "") or ""
        customer_phone = (
            (contact.phone_number if contact else "")
            or data.get("contact_phone")
            or (data.get("from") if direction != "outbound" else data.get("to"))
            or ""
        )

        if direction == "outbound":
            operator_name = (message.sender_name or "").strip() or (inbox.name or "")
        else:
            operator_name = (inbox.name or "").strip()
        operator_phone = inbox.phone_number or ""

        return (
            _Participant(name=customer_name, phone=customer_phone),
            _Participant(name=operator_name, phone=operator_phone),
        )

    @staticmethod
    def _build_processing_attrs(message: UcMessage) -> dict:
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        transcript = dict(data.get("transcript") or {})
        transcript["status"] = "processing"
        transcript["started_at"] = datetime.now(UTC).isoformat()
        transcript.pop("error", None)
        data["transcript"] = transcript
        attrs["data"] = data
        return attrs

    async def _mark_failed(
        self, call_sid: str, message: UcMessage, exc: Exception
    ) -> None:
        await reread_for_update(self.db, message)
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        transcript = dict(data.get("transcript") or {})
        transcript.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}"[:500],
            completed_at=datetime.now(UTC).isoformat(),
        )
        data["transcript"] = transcript
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)
        await self._dispatch_message_updated(message, attrs)

    async def _dispatch_message_updated(
        self, message: UcMessage, content_attributes: dict
    ) -> None:
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_UPDATED,
            {
                "carrier_id": message.carrier_id,
                "inbox_id": message.inbox_id,
                "channel_type": message.channel_type,
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "status": message.status,
                "content_attributes": content_attributes,
                "event": UcEventType.MESSAGE_UPDATED.value,
            },
        )


class CallTranscriptCompletedService:
    """Fetches a finished Voice Intelligence transcript and persists it.

    Triggered by the Twilio completion webhook (or a manual reprocess),
    not by the operator. The webhook payload carries either ``CustomerKey``
    (= our CallSid) or ``TranscriptSid``; we use whichever is present to
    locate the message.
    """

    def __init__(self, db: AsyncSession, dispatcher: UcEventDispatcher):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> None:
        # Twilio Voice Intelligence callback fields (form-encoded):
        #   ``TranscriptSid`` (always), ``CustomerKey`` (if we set it),
        #   ``ServiceSid``, ``EventType``.
        transcript_sid = payload.get("TranscriptSid") or payload.get("transcript_sid")
        call_sid = (
            payload.get("CustomerKey")
            or payload.get("customer_key")
            or payload.get("CallSid")
        )

        if not transcript_sid:
            logger.info(
                "call_transcript_completion_missing_sid",
                payload_keys=list(payload.keys()),
            )
            return

        message = None
        if call_sid:
            message = await self._find_by_call_sid(call_sid)
        if message is None:
            message = await self._find_by_transcript_sid(transcript_sid)
        if message is None:
            logger.info(
                "call_transcript_completion_no_message",
                transcript_sid=transcript_sid,
                call_sid=call_sid,
            )
            return

        if call_sid is None:
            call_sid = message.source_id

        try:
            inbox = (
                await UcInbox.find(self.db, message.inbox_id)
                if message.inbox_id
                else None
            )
            if inbox is None:
                raise RuntimeError(
                    f"Message {message.id} has no inbox; cannot resolve Twilio "
                    "account for Voice Intelligence fetch."
                )
            # See note in CallTranscriptionService.process — when the record
            # inbox is a carrier inbox flagged ``use_system_default`` for
            # phone, the transcript was created on the platform account, so
            # we must fetch its sentences with the platform client.
            transport_inbox = await resolve_transport_inbox(self.db, inbox, "phone")
            client = build_twilio_client_for_inbox(transport_inbox)
            if client is None:
                raise RuntimeError(
                    "Twilio credentials are not configured for this inbox."
                )

            sentences = await asyncio.to_thread(
                lambda: list(
                    client.intelligence.v2.transcripts(transcript_sid).sentences.list()
                )
            )

            customer, operator = await CallTranscriptionService._participant_identities(
                self.db, message, inbox
            )
            call_direction = CallTranscriptionService._call_direction(message)
            track_participants = _track_participant_map(
                call_direction=call_direction,
                customer=customer,
                operator=operator,
            )

            dialogue = _format_sentences_with_phone_labels(
                sentences, track_participants=track_participants
            )

            await reread_for_update(self.db, message)
            attrs = dict(message.content_attributes or {})
            data = dict(attrs.get("data") or {})
            transcript = dict(data.get("transcript") or {})
            transcript.update(
                status="ready",
                dialogue=dialogue,
                provider="twilio_voice_intelligence",
                twilio_transcript_sid=transcript_sid,
                completed_at=datetime.now(UTC).isoformat(),
                # Stash the track→participant map so the UI can render
                # speaker chips with name+phone even when the dialogue
                # itself is empty (no-speech case).
                track_participants={
                    str(k): {"name": p.name, "phone": p.phone}
                    for k, p in track_participants.items()
                    if p.label
                },
            )
            transcript.pop("error", None)
            transcript.pop("customer", None)
            transcript.pop("agent", None)
            data["transcript"] = transcript
            attrs["data"] = data
            message.content_attributes = attrs
            flag_modified(message, "content_attributes")
            await message.save(self.db)

            await self._dispatch_message_updated(message, attrs)

            # Usage tracking — duration covers the recording the transcript
            # ran on (uses the call_duration captured by the status webhook).
            # Summary tokens are tracked separately in CallSummaryService when
            # an operator actually requests the AI summary.
            duration_seconds = 0
            try:
                duration_seconds = int(data.get("call_duration") or 0)
            except (TypeError, ValueError):
                duration_seconds = 0
            await track_call_transcription(
                self.db,
                carrier_id=message.carrier_id,
                transport_inbox=inbox,
                duration_seconds=duration_seconds,
                inbox_id=inbox.id,
                call_sid=call_sid,
                user_id=message.sender_id,
                message_id=message.id,
            )

            logger.info(
                "call_transcript_attached",
                call_sid=call_sid,
                message_id=message.id,
                twilio_transcript_sid=transcript_sid,
                dialogue_chars=len(dialogue),
                sentence_count=len(sentences),
            )
        except Exception as exc:
            logger.exception(
                "call_transcript_completion_error",
                call_sid=call_sid,
                transcript_sid=transcript_sid,
            )
            try:
                await self._mark_failed(message, exc)
            except Exception:
                logger.exception(
                    "call_transcript_completion_mark_failed_error",
                    call_sid=call_sid,
                )
            raise

    async def _find_by_call_sid(self, call_sid: str) -> UcMessage | None:
        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == call_sid)
        )
        return result.first()

    async def _find_by_transcript_sid(self, transcript_sid: str) -> UcMessage | None:
        # No indexed column for the transcript SID. Fallback path only —
        # the happy-path lookup is by ``customer_key`` (= CallSid) which
        # round-trips on the VI callback. We use a JSONB path expression
        # so the scan stays in PostgreSQL rather than loading every row.
        from sqlalchemy import cast
        from sqlalchemy.dialects.postgresql import JSONB

        try:
            stmt = select(UcMessage).where(
                cast(UcMessage.content_attributes, JSONB)["data"]["transcript"][
                    "twilio_transcript_sid"
                ].astext
                == transcript_sid
            )
            result = await self.db.exec(stmt)
            return result.first()
        except Exception:
            logger.debug(
                "call_transcript_jsonb_lookup_unsupported",
                transcript_sid=transcript_sid,
            )
            return None

    async def _mark_failed(self, message: UcMessage, exc: Exception) -> None:
        await reread_for_update(self.db, message)
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        transcript = dict(data.get("transcript") or {})
        transcript.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}"[:500],
            completed_at=datetime.now(UTC).isoformat(),
        )
        data["transcript"] = transcript
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)
        await self._dispatch_message_updated(message, attrs)

    async def _dispatch_message_updated(
        self, message: UcMessage, content_attributes: dict
    ) -> None:
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_UPDATED,
            {
                "carrier_id": message.carrier_id,
                "inbox_id": message.inbox_id,
                "channel_type": message.channel_type,
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "status": message.status,
                "content_attributes": content_attributes,
                "event": UcEventType.MESSAGE_UPDATED.value,
            },
        )


def _format_sentences_with_phone_labels(
    sentences, *, track_participants: dict[int, _Participant]
) -> str:
    """Render Voice Intelligence sentences as ``<label>: <text>`` lines.

    The label is ``Name (+phone)`` when both are known, ``Name`` or
    ``+phone`` if only one is, and ``Speaker N`` as a final fallback.
    Sentences are returned per-channel in time order; we re-sort them
    across channels by ``start_time`` so the dialogue reads chronologically,
    then collapse consecutive same-speaker lines so the output reads
    naturally.

    ``track_participants`` is keyed by **track index** (0=parent, 1=child).
    Voice Intelligence's ``media_channel`` is 1-indexed for stereo
    recordings (values are ``1`` and ``2``), so we normalize by subtracting
    the minimum observed channel — that yields 0/1 regardless of whether
    Twilio sends 0/1 or 1/2 in this account/version.
    """

    def _start(s) -> float:
        v = getattr(s, "start_time", None)
        try:
            return float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    ordered = sorted(sentences, key=_start)

    raw_channels: list[int] = []
    for s in ordered:
        ch = getattr(s, "media_channel", None)
        try:
            if ch is not None:
                raw_channels.append(int(ch))
        except (TypeError, ValueError):
            pass
    base = min(raw_channels) if raw_channels else 0

    lines: list[tuple[str, str]] = []
    for s in ordered:
        channel = getattr(s, "media_channel", None)
        text = (getattr(s, "transcript", "") or "").strip()
        if not text:
            continue
        try:
            channel_int = int(channel) if channel is not None else None
        except (TypeError, ValueError):
            channel_int = None
        track = (channel_int - base) if channel_int is not None else None
        participant = track_participants.get(track) if track is not None else None
        label = (participant.label if participant else "") or (
            f"Speaker {channel_int}" if channel_int is not None else "Speaker"
        )
        if lines and lines[-1][0] == label:
            lines[-1] = (label, f"{lines[-1][1]} {text}")
        else:
            lines.append((label, text))

    return "\n".join(f"{label}: {text}" for label, text in lines)
