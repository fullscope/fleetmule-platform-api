"""On-demand transcription for a saved Twilio dual-channel call recording.

The recording URL is persisted on the call's ``UcMessage`` synchronously by
``process_call_recording_url`` when Twilio fires the recordingStatusCallback.
This service is only invoked when the operator explicitly requests a
transcript: it downloads the WAV, splits the stereo stream into per-leg mono
streams, and sends both as separate inputs to Gemini with explicit role
labels — so speaker assignment is deterministic from call direction rather
than something the model has to infer from voice characteristics.
"""

import asyncio
import io
import wave
from datetime import UTC, datetime

import httpx
import structlog
from fleetmule_core.agents.audio_agent import audio_agent
from fleetmule_core.models.uc_message import UcMessage
from pydantic_ai import BinaryContent
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.calls.recording_auth import (
    resolve_recording_auth,
)
from src.services.unifiedchat_service.calls.summary import summarise_dialogue

logger = structlog.get_logger(__name__)

_DOWNLOAD_TIMEOUT_SECONDS = 60.0
_NO_SPEECH_TOKEN = "NO_SPEECH_DETECTED"


class CallTranscriptionService:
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

        data = (message.content_attributes or {}).get("data") or {}
        recording_url = data.get("call_recording_url")
        if not recording_url:
            logger.info("call_transcript_no_recording", call_sid=call_sid)
            return

        processing_attrs = self._build_processing_attrs(message)

        try:
            await self._dispatch_message_updated(message, processing_attrs)

            wav_bytes = await self._download_recording(recording_url, message)
            call_direction = self._call_direction(message)
            dialogue = await _transcribe_call_dialogue(wav_bytes, call_direction)

            # Generate the AI summary in the same pipeline so the operator
            # gets transcript + summary from a single trigger and a single
            # MESSAGE_UPDATED event. Summary failure is non-fatal — the
            # transcript is still useful on its own, so we persist a
            # ``summary.status="failed"`` marker rather than failing the
            # whole task.
            summary_blob: dict | None
            if dialogue.strip():
                try:
                    summary_blob = await summarise_dialogue(dialogue)
                except Exception as exc:
                    logger.exception("call_summary_inline_failed", call_sid=call_sid)
                    summary_blob = {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                        "completed_at": datetime.now(UTC).isoformat(),
                    }
            else:
                # No speech detected — nothing to summarise.
                summary_blob = None

            # Re-fetch in case CallStatusService mutated content_attributes while
            # we were waiting on Gemini — last write wins on the JSONB blob.
            message = await self._find_message(call_sid) or message
            attrs = dict(message.content_attributes or {})
            data = dict(attrs.get("data") or {})
            transcript = dict(data.get("transcript") or {})
            transcript.update(
                status="ready",
                dialogue=dialogue,
                completed_at=datetime.now(UTC).isoformat(),
            )
            transcript.pop("error", None)
            # Drop the legacy split-by-speaker fields — the new schema is dialogue-only.
            transcript.pop("customer", None)
            transcript.pop("agent", None)
            data["transcript"] = transcript
            if summary_blob is not None:
                data["summary"] = summary_blob
            else:
                # Empty-call case: drop any stale summary from a prior run so
                # the UI doesn't show outdated content.
                data.pop("summary", None)
            attrs["data"] = data
            message.content_attributes = attrs
            # JSONB columns aren't wrapped in MutableDict here, so reassignment is
            # how SQLAlchemy detects the change. flag_modified is belt-and-suspenders
            # in case object-identity comparison decides nothing changed.
            flag_modified(message, "content_attributes")
            await message.save(self.db)

            # Dispatch the attrs we just set, NOT message.content_attributes —
            # session.refresh() after commit can repopulate that field from the DB,
            # and a stale read mid-Gemini call would otherwise mask the new dialogue.
            await self._dispatch_message_updated(message, attrs)
        except Exception as exc:
            logger.exception("call_transcript_processing_error", call_sid=call_sid)
            # Persist failed state so a future page-load can show the error and
            # offer retry. Processing state isn't persisted, so a worker crash
            # leaves the DB at the prior state (no transcript) rather than
            # stuck at "processing" — but a caught exception still needs an
            # explicit failed marker for the UI.
            try:
                await self._mark_failed(call_sid, message, exc)
            except Exception:
                logger.exception("call_transcript_mark_failed_error", call_sid=call_sid)
            raise

        saved_dialogue = (
            (message.content_attributes or {})
            .get("data", {})
            .get("transcript", {})
            .get("dialogue")
        )
        logger.info(
            "call_transcript_attached",
            call_sid=call_sid,
            message_id=message.id,
            dialogue_chars=len(dialogue),
            persisted_dialogue_chars=len(saved_dialogue or ""),
        )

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
    def _build_processing_attrs(message: UcMessage) -> dict:
        """Build a transcript.status=processing attrs dict for live dispatch.

        Intentionally NOT persisted: if the worker dies mid-transcription
        (backend restart, OOM, network blip), a persisted "processing" row
        would be stuck forever and the operator would see "transcripting"
        on every relogin with no way to retry. Keeping processing as an
        ephemeral websocket-only state means a fresh DB read after a crash
        returns the prior state and the operator can re-trigger.
        """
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
        """Persist transcript.status=failed so the UI can show an error and retry.

        Re-fetches the message because Gemini calls take long enough that
        CallStatusService may have written to content_attributes meanwhile.
        On retry, the next successful ``process`` overwrites this row with
        status="ready"; a new failure overwrites it with a fresh error.
        """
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

    async def _download_recording(
        self, recording_url: str, message: UcMessage
    ) -> bytes:
        # Auth must match the Twilio account that owns the recording —
        # custom inboxes use the carrier's sub-account creds, not platform's.
        sid, secret = await resolve_recording_auth(self.db, message)
        url = (
            recording_url if recording_url.endswith(".wav") else f"{recording_url}.wav"
        )
        async with httpx.AsyncClient(timeout=_DOWNLOAD_TIMEOUT_SECONDS) as http:
            resp = await http.get(url, auth=(sid, secret), follow_redirects=True)
            resp.raise_for_status()
            return resp.content


class _NotDualChannel(Exception):
    """Raised when the recording isn't a 2-channel WAV — fall back to single transcription."""


async def _transcribe_call_dialogue(wav_bytes: bytes, call_direction: str) -> str:
    """Transcribe a stereo call recording into interleaved Customer/Agent dialogue.

    Splits the stereo WAV into one mono stream per leg server-side and sends
    both as separate audio inputs to Gemini. Role assignment is decided by
    our code (from ``call_direction`` + Twilio's deterministic channel
    mapping) and embedded in the prompt — Gemini doesn't have to infer who
    is who from voice characteristics, it just transcribes each track and
    interleaves them chronologically.

    Returns the empty string when no speech is detected. Falls back to a
    single-stream transcription if the recording isn't actually stereo
    (e.g. a partial Twilio recording).
    """
    try:
        track_1, track_2 = await asyncio.to_thread(_split_dual_channel_wav, wav_bytes)
    except _NotDualChannel:
        return await _transcribe_single_channel(wav_bytes)

    # record-from-answer-dual: track 1 = parent leg, track 2 = dialed leg.
    # Inbound:  parent = PSTN customer, dialed = fleetmule operator.
    # Outbound: parent = fleetmule operator, dialed = PSTN customer.
    if call_direction == "outbound":
        operator_audio, customer_audio = track_1, track_2
    else:
        customer_audio, operator_audio = track_1, track_2

    # Each audio is one speaker's track; the labels are neutral so role
    # mismatches can't make the displayed transcript wrong. The mapping
    # back to "who is the customer / who is the operator" stays in
    # backend code and isn't shown in the dialogue.
    prompt = (
        "You will receive two mono audio recordings from a single phone call:\n"
        "- The FIRST audio is one party of the call.\n"
        "- The SECOND audio is the other party.\n"
        "Transcribe both, then merge them into one chronological "
        "turn-by-turn dialogue. Use the silences and the relative timing "
        "within each track to order the turns correctly.\n"
        "Each line MUST start with exactly 'Speaker 1:' (for words from the "
        "FIRST audio) or 'Speaker 2:' (for words from the SECOND audio), "
        "followed by what they said. Merge consecutive utterances from the "
        "same speaker into one line. Do NOT include timestamps, audio "
        "labels, JSON, markdown, or any other formatting — only the "
        "dialogue lines.\n"
        f"If neither audio contains audible speech, return exactly "
        f"'{_NO_SPEECH_TOKEN}' and nothing else."
    )

    try:
        result = await audio_agent.run(
            [
                prompt,
                BinaryContent(data=customer_audio, media_type="audio/wav"),
                BinaryContent(data=operator_audio, media_type="audio/wav"),
            ],
            output_type=str,
        )
    except Exception:
        logger.exception("call_dialogue_transcription_failed")
        raise

    text = result.output.strip()
    if text == _NO_SPEECH_TOKEN:
        return ""
    return text


async def _transcribe_single_channel(wav_bytes: bytes) -> str:
    """Last-resort transcription for non-stereo recordings."""
    prompt = (
        "Transcribe this phone call recording as a turn-by-turn dialogue. "
        "Identify two distinct speakers when possible. Each line must "
        "start with 'Speaker 1:' or 'Speaker 2:' followed by what they "
        "said. Merge consecutive utterances from the same speaker into "
        "one line. Return only the dialogue lines.\n"
        f"If no audible speech, return exactly '{_NO_SPEECH_TOKEN}'."
    )
    try:
        result = await audio_agent.run(
            [prompt, BinaryContent(data=wav_bytes, media_type="audio/wav")],
            output_type=str,
        )
    except Exception:
        logger.exception("call_dialogue_transcription_failed")
        raise
    text = result.output.strip()
    if text == _NO_SPEECH_TOKEN:
        return ""
    return text


def _split_dual_channel_wav(wav_bytes: bytes) -> tuple[bytes, bytes]:
    """Split an interleaved stereo PCM WAV into two single-channel WAVs.

    Stdlib-only — Twilio's ``record-from-answer-dual`` produces standard
    RIFF/WAVE containers with linear PCM frames, which the ``wave`` module
    handles natively. Each output WAV preserves the source's sample width
    and frame rate so Gemini sees the same audio quality per channel.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as src:
        params = src.getparams()
        if params.nchannels != 2:
            raise _NotDualChannel(f"expected 2-channel WAV, got {params.nchannels}")
        frames = src.readframes(params.nframes)

    sw = params.sampwidth
    frame_size = sw * 2
    half = len(frames) // 2
    left = bytearray(half)
    right = bytearray(half)
    for i in range(0, len(frames), frame_size):
        dst = (i // frame_size) * sw
        left[dst : dst + sw] = frames[i : i + sw]
        right[dst : dst + sw] = frames[i + sw : i + frame_size]

    def _to_mono_wav(samples: bytes) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(sw)
            out.setframerate(params.framerate)
            out.writeframes(samples)
        return buf.getvalue()

    return _to_mono_wav(bytes(left)), _to_mono_wav(bytes(right))
