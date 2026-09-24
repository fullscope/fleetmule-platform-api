"""AI transcription for RingCentral call recordings.

Twilio transcripts come from Voice Intelligence's per-channel sentences
(see ``calls/transcription.py``). RingCentral hands us a single mixed-track
recording with no channel split, so we download the audio and run the same
Gemini audio-transcription helper used nowhere else, normalising the result
into the exact ``transcript`` shape the call bubble modal expects
(``status="ready"`` + ``dialogue``). From there the provider-agnostic
``CallSummaryService`` takes over unchanged.

The lifecycle (processing → ready/failed marker, MESSAGE_UPDATED dispatch,
usage tracking) mirrors ``CallTranscriptionService`` so the frontend treats
both providers identically.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.pev_contact_history import handle_pev_call_transcript
from src.services.unifiedchat_service.calls.audio_transcription import (
    TRANSCRIPTION_MODEL_SPEC,
    transcribe_audio,
)
from src.services.unifiedchat_service.calls.transcription import (
    CallTranscriptionService,
)
from src.services.unifiedchat_service.providers import (
    get_ringcentral_service_for_inbox,
)
from src.services.unifiedchat_service.usage_tracking import track_call_transcription

logger = structlog.get_logger(__name__)


class RingCentralTranscriptionService:
    """Transcribe a saved RingCentral recording with Gemini and persist it.

    Requires ``data.recording_url`` (the RC ``contentUri``) to already be
    attached — set by ``RingCentralRecordingService`` when the recording
    webhook lands. Runs synchronously: by the time ``process`` returns the
    dialogue is persisted and a MESSAGE_UPDATED event has been dispatched.
    """

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, payload: dict[str, Any]) -> None:
        call_sid = payload.get("CallSid") or payload.get("session_id")
        if not call_sid:
            logger.info("rc_call_transcript_skip_missing_sid")
            return

        message = await self._find_message(call_sid)
        if not message:
            logger.info("rc_call_transcript_no_message", call_sid=call_sid)
            return

        data = (message.content_attributes or {}).get("data") or {}
        recording_url = data.get("recording_url")
        if not recording_url:
            logger.info("rc_call_transcript_no_recording_url", call_sid=call_sid)
            await self._mark_failed(
                call_sid,
                message,
                RuntimeError("No RingCentral recording is attached to this call yet."),
            )
            return

        await self._mark_processing(call_sid, message)

        try:
            service = get_ringcentral_service_for_inbox(self.inbox)
            audio = await service.fetch_recording_media(recording_url)

            customer, operator = await CallTranscriptionService._participant_identities(
                self.db, message, self.inbox
            )

            media_type = data.get("recording_content_type") or "audio/mpeg"
            dialogue, usage = await transcribe_audio(
                audio,
                media_type=media_type,
                operator_label=operator.label,
                customer_label=customer.label,
            )

            message = await self._find_message(call_sid) or message
            attrs = dict(message.content_attributes or {})
            data = dict(attrs.get("data") or {})
            transcript = dict(data.get("transcript") or {})
            transcript.update(
                status="ready",
                dialogue=dialogue,
                provider="gemini_audio",
                completed_at=datetime.now(UTC).isoformat(),
                # RC recordings have no channel split, so the track→speaker
                # map is best-effort: we expose the two known participants for
                # the UI's speaker chips even though the dialogue labels are
                # inline. Keyed like the Twilio path (0=customer, 1=operator).
                track_participants={
                    str(idx): {"name": p.name, "phone": p.phone}
                    for idx, p in enumerate((customer, operator))
                    if p.label
                },
            )
            transcript.pop("error", None)
            data["transcript"] = transcript
            attrs["data"] = data
            message.content_attributes = attrs
            flag_modified(message, "content_attributes")
            await message.save(self.db)

            await self._dispatch_message_updated(message, attrs)

            # Same rule as the Twilio path: a PEV call is an employer
            # response, so it raises the recruiter's follow-up task and does
            # not leave its summary on demand.
            await handle_pev_call_transcript(self.db, message)

            duration_seconds = 0
            try:
                duration_seconds = int(data.get("call_duration") or 0)
            except (TypeError, ValueError):
                duration_seconds = 0
            await track_call_transcription(
                self.db,
                carrier_id=message.carrier_id,
                transport_inbox=self.inbox,
                duration_seconds=duration_seconds,
                inbox_id=self.inbox.id,
                call_sid=call_sid,
                user_id=message.sender_id,
                message_id=message.id,
            )

            logger.info(
                "rc_call_transcript_attached",
                call_sid=call_sid,
                message_id=message.id,
                dialogue_chars=len(dialogue),
                model_spec=TRANSCRIPTION_MODEL_SPEC,
            )
        except Exception as exc:
            logger.exception("rc_call_transcript_processing_error", call_sid=call_sid)
            try:
                await self._mark_failed(call_sid, message, exc)
            except Exception:
                logger.exception(
                    "rc_call_transcript_mark_failed_error", call_sid=call_sid
                )
            raise

    async def _find_message(self, call_sid: str) -> UcMessage | None:
        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == call_sid)
        )
        return result.first()

    async def _mark_processing(self, call_sid: str, message: UcMessage) -> None:
        message = await self._find_message(call_sid) or message
        attrs = dict(message.content_attributes or {})
        data = dict(attrs.get("data") or {})
        transcript = dict(data.get("transcript") or {})
        transcript.update(
            status="processing",
            started_at=datetime.now(UTC).isoformat(),
            provider="gemini_audio",
        )
        transcript.pop("error", None)
        data["transcript"] = transcript
        attrs["data"] = data
        message.content_attributes = attrs
        flag_modified(message, "content_attributes")
        await message.save(self.db)
        await self._dispatch_message_updated(message, attrs)

    async def _mark_failed(
        self, call_sid: str, message: UcMessage, exc: Exception
    ) -> None:
        message = await self._find_message(call_sid) or message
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
                "conversation_id": message.conversation_id,
                "message_id": message.id,
                "status": message.status,
                "content_attributes": content_attributes,
                "event": UcEventType.MESSAGE_UPDATED.value,
            },
        )
