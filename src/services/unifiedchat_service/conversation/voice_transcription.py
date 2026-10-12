"""Listen to the voice messages and voicemails an inbox conversation carries.

The conversation analysis reads a thread as text. A Telegram voice note arrives
as the word "Voice message" beside a file reference, and a phone voicemail as a
recording URL on the missed call, so the model was told only that somebody had
said *something* — in any language, however clear — and nothing said so. This
listens to each recording once, stores what was heard on the message, and says
how well it was understood, which is what lets the analysis tell a person about
the ones Molly could not follow instead of passing over them.

The result lives under ``content_attributes["voice_transcription"]`` and is read
back on every later run, so a recording is listened to once however many
analysis passes include it. A result is stored for a failure too: "Molly could
not process this recording" is itself the thing a person needs to know.

One shape, whatever happened::

    {
        "status": "transcribed" | "failed",
        "failure": None | "download" | "too_large" | "model",
        "clarity": None | "clear" | "partial" | "unintelligible" | "no_speech",
        "transcript": str,          # "" when nothing was made out
        "language": str | None,
        "english_summary": str | None,
        "safety_concern": bool,
        "safety_note": str | None,
        "needs_review": bool,       # ``needs_review()``, stored for readers
        "processed_at": str,        # ISO 8601, UTC
        "review_task_id": int,      # added once a review task is raised
    }

The record is served with the message to the web app and to the agent surface,
so it carries nothing about how it was produced — no model or provider name.
``needs_review`` is stored rather than left for each reader to work out from
``status`` and ``clarity``: the web app marks a message "Molly couldn't
understand this" on it, and a second copy of the rule there would drift from
the one that decides whether a review task is raised.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

import httpx
import structlog
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import ContentType, UcMessage
from fleetmule_core.services.llm_errors import is_transient_http
from fleetmule_core.services.llm_models import profile_model
from fleetmule_core.services.usage.llm_usage import (
    llm_usage_from_result,
)
from fleetmule_core.settings import get_settings
from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.calls.recording_auth import (
    is_twilio_media_url,
    resolve_recording_auth,
)
from src.services.unifiedchat_service.conversation.attachment_ingest import (
    fetch_telegram_file_bytes,
)
from src.services.unifiedchat_service.usage_tracking import (
    track_conversation_analysis_tokens,
)

logger = structlog.get_logger(__name__)

__all__ = [
    "TRANSCRIPTION_KEY",
    "VoiceClarity",
    "VoiceTranscriptionOutput",
    "ensure_transcribed",
    "is_review_task_key",
    "needs_review",
    "review_task_key",
    "transcript_text",
    "transcription_of",
    "voice_noun",
    "write_transcription",
]

TRANSCRIPTION_KEY = "voice_transcription"

TRANSCRIPTION_MODEL_SPEC = "gemini-2.5-flash"

#: Largest recording sent to the model. Audio travels inline with the request,
#: and the provider refuses a request much past this; a longer file is recorded
#: as ``too_large`` rather than sent to fail.
MAX_AUDIO_BYTES = 20 * 1024 * 1024

#: Per attempt, so one stuck call cannot spend the analysis task's whole soft
#: time limit. Each result is committed as it lands, so a run that does hit the
#: limit keeps what it heard and the Celery retry continues from there.
MODEL_TIMEOUT_SECONDS = 60

#: A refused or dropped request is tried once more after this long. A timeout
#: is not: a recording that took a minute once will take a minute again, and a
#: second minute is budget the rest of the run needs.
RETRY_DELAY_SECONDS = 2

#: A model that loops can return a transcript far longer than anything said.
MAX_TRANSCRIPT_CHARS = 10_000


class VoiceClarity(StrEnum):
    clear = "clear"
    partial = "partial"
    unintelligible = "unintelligible"
    no_speech = "no_speech"


class VoiceTranscriptionOutput(BaseModel):
    transcript: str = Field(
        description=(
            "What was said, word for word, in the language(s) spoken. Write "
            "[unclear] where a word cannot be made out. Empty when nothing could "
            "be made out."
        )
    )
    language: str | None = Field(
        default=None,
        description=(
            "The language(s) spoken, named in English, e.g. 'Uzbek' or 'Russian "
            "and Uzbek'. Null when you cannot tell."
        ),
    )
    clarity: VoiceClarity = Field(
        description=(
            "'clear' only when you understood essentially all of it and are sure "
            "what the speaker means. 'partial' when you understood some of it but "
            "not enough to be sure what they mean or want. 'unintelligible' when "
            "someone speaks but you could not understand them. 'no_speech' only "
            "when you are sure nobody speaks at all."
        )
    )
    english_summary: str | None = Field(
        default=None,
        description=(
            "One English sentence saying what the speaker means, for 'clear' and "
            "'partial'. Null otherwise. Nothing beyond what you heard."
        ),
    )
    safety_concern: bool = Field(
        description=(
            "True when anything in the recording suggests a possible safety issue, "
            "even if you understood nothing else."
        )
    )
    safety_note: str | None = Field(
        default=None,
        description=(
            "When safety_concern is true, one short English sentence on what you "
            "heard that suggests it. Null otherwise."
        ),
    )


_SYSTEM_PROMPT = (
    "You listen to a voice message or voicemail left for the operations team of "
    "a US trucking carrier — by a driver, a dispatcher, a mechanic or another "
    "staff member, often in a group chat. Speakers may use English, Russian, "
    "Uzbek, Tajik, Farsi, Spanish, or several languages at once.\n\n"
    "Transcribe it and say how well you understood it. Be honest about clarity: "
    "a person listens to anything you mark 'partial' or 'unintelligible', while "
    "a 'clear' message is acted on exactly as you transcribed it. When unsure "
    "between two levels, choose the less confident one. 'unintelligible' covers an "
    "unfamiliar language or dialect, heavy noise, and speech too quiet or cut "
    "off. Use 'no_speech' only for silence, a hang-up or background noise with "
    "no voice in it; if you might have heard a voice, it is 'unintelligible'.\n\n"
    "Separately, decide whether the recording suggests a possible safety issue. "
    "Judge this even when you understood nothing else: words in any language for "
    "a crash or accident, an injury, a hospital or ambulance, police, a fire, a "
    "breakdown on the road, a stuck or blocked truck, a threat or a fight; or "
    "sounds such as sirens, alarms, screaming or crying, or a panicked, "
    "distressed voice. A person checks every flag, so flag on a reasonable "
    "suspicion — but not for ordinary road noise or a calm conversation."
)

_USER_PROMPT = "Transcribe and assess this recording."

_agent_singleton: Agent[None, VoiceTranscriptionOutput] | None = None


def _get_agent() -> Agent[None, VoiceTranscriptionOutput]:
    global _agent_singleton
    if _agent_singleton is not None:
        return _agent_singleton
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    _agent_singleton = Agent(
        profile_model(
            "transcription", provider_keys={"google_api_key": s.GOOGLE_API_KEY}
        ),
        output_type=VoiceTranscriptionOutput,
        system_prompt=_SYSTEM_PROMPT,
    )
    return _agent_singleton


async def _hear(data: bytes, media_type: str) -> tuple[VoiceTranscriptionOutput, dict]:
    """One model call over one recording. Returns ``(output, usage)``."""
    result = await _get_agent().run(
        [_USER_PROMPT, BinaryContent(data=data, media_type=media_type)]
    )
    usage = llm_usage_from_result(result, TRANSCRIPTION_MODEL_SPEC)
    return result.output, {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        # The leg that answered, not the profile's primary.
        "model_spec": usage.model_spec,
        "cost_usd": usage.cost,
    }


def _is_transient(exc: Exception) -> bool:
    """Worth one more try: the provider was busy, broke, or never answered."""
    # Through a fallback chain a failure arrives as a group of the legs' errors.
    return is_transient_http(exc)


async def _hear_with_retry(
    data: bytes, media_type: str
) -> tuple[VoiceTranscriptionOutput, dict]:
    try:
        return await asyncio.wait_for(
            _hear(data, media_type), timeout=MODEL_TIMEOUT_SECONDS
        )
    except SoftTimeLimitExceeded:
        raise
    except Exception as exc:
        if not _is_transient(exc):
            raise
    await asyncio.sleep(RETRY_DELAY_SECONDS)
    return await asyncio.wait_for(
        _hear(data, media_type), timeout=MODEL_TIMEOUT_SECONDS
    )


# ── Which messages carry a recording ────────────────────────────────────────


def _from_a_provider(message: UcMessage) -> bool:
    """Did this message arrive from a provider, rather than being sent by us?

    Ingest leaves ``sender_id`` empty and writes the attributes itself; every
    send path records the sender's — a person's, or the user Molly acts as.
    Only the first kind is listened to. A sent recording is its sender's own
    words, and a sent message's attributes were the sender's to write before
    the send route narrowed them (``SENDER_CONTENT_ATTRIBUTES``), so a
    reference or a record found on an old one is not the platform's.
    """
    return message.sender_id is None


@dataclass(frozen=True)
class _AudioSource:
    """Where one message's recording can be fetched from: one of the three
    locations, with the recording's MIME type when it is known."""

    telegram_file_id: str | None = None
    s3_key: str | None = None
    twilio_recording_url: str | None = None
    mime_type: str | None = None


def _audio_source(message: UcMessage) -> _AudioSource | None:
    """The recording on a message, or None when it carries none we can get.

    Three shapes carry one: a Telegram voice note or audio file (a top-level
    ``telegram_file_id``); MMS audio, which the SMS ingest has already copied
    into our bucket (an ``attachments`` entry with an ``s3_key``); and the
    voicemail left on a missed Twilio call (``data.recording_url``, marked by
    ``data.voicemail``). A call's own recording is not one of them: somebody
    was on that call and heard it, and it has a transcription pipeline of its
    own.

    Only a message a provider sent us qualifies (``_from_a_provider``), so
    nothing is fetched, with the platform's credentials, from a reference a
    sender wrote.
    """
    if not _from_a_provider(message):
        return None
    attrs = message.content_attributes or {}
    if message.content_type == ContentType.voice_call:
        data = attrs.get("data") or {}
        url = str(data.get("recording_url") or "")
        if data.get("voicemail") is True and is_twilio_media_url(url):
            # Twilio serves a recording as WAV unless asked for another format.
            return _AudioSource(twilio_recording_url=url, mime_type="audio/wav")
        return None
    if message.content_type != ContentType.audio:
        return None
    file_id = attrs.get("telegram_file_id")
    if file_id:
        return _AudioSource(
            telegram_file_id=str(file_id), mime_type=attrs.get("mime_type")
        )
    for att in attrs.get("attachments") or []:
        mime = str(att.get("mime_type") or att.get("content_type") or "")
        if att.get("s3_key") and mime.startswith("audio/"):
            return _AudioSource(s3_key=str(att["s3_key"]), mime_type=mime)
    return None


def voice_noun(message: UcMessage) -> str:
    """What to call this message's recording in anything a person reads."""
    if message.content_type == ContentType.voice_call:
        return "voicemail"
    return "voice message"


def transcription_of(message: UcMessage) -> dict | None:
    """The stored result for this message, or None when it was never listened to.

    None, too, for a message somebody sent: the platform writes this record only
    on what a provider sent, so one found on a sent message is not its own.
    """
    if not _from_a_provider(message):
        return None
    record = (message.content_attributes or {}).get(TRANSCRIPTION_KEY)
    return record if isinstance(record, dict) else None


def needs_review(record: dict) -> bool:
    """Should a person listen to this recording?

    Yes for anything short of clearly heard, except a recording with nobody
    speaking in it — unless it still sounded like trouble. Written as the cases
    that do *not* need review, so a status or clarity this function has never
    seen — a newer release writing a value this one does not know — lands on
    the side of telling somebody.
    """
    if record.get("status") != "transcribed":
        return True
    clarity = record.get("clarity")
    if clarity == VoiceClarity.clear:
        return False
    if clarity == VoiceClarity.no_speech:
        return record.get("safety_concern") is True
    return True


_REVIEW_KEY_PREFIX = "voice-review:"


def review_task_key(message_id: int) -> str:
    """``Task.ai_dedup_key`` for "a person should listen to this message"."""
    return f"{_REVIEW_KEY_PREFIX}{message_id}"


def is_review_task_key(key: str | None) -> bool:
    return (key or "").startswith(_REVIEW_KEY_PREFIX)


def transcript_text(record: dict, noun: str = "voice message") -> str:
    """How a recording reads in the analysis transcript."""
    language = record.get("language")
    in_language = f" in {language}" if language else ""
    transcript = record.get("transcript") or ""
    gist = record.get("english_summary")

    if record.get("status") != "transcribed":
        text = (
            f"({noun} Molly could not process — it is flagged for a person to "
            "listen to)"
        )
    elif record.get("clarity") == VoiceClarity.no_speech:
        text = f"({noun} with nobody speaking in it)"
    elif not needs_review(record):
        text = f"({noun}{in_language}) {transcript}"
        if gist and (language or "").lower() != "english":
            text += f"\n(English gist: {gist})"
    else:
        heard = f' Molly made out: "{transcript}".' if transcript else ""
        gist_line = f" Possible meaning: {gist}" if gist else ""
        text = (
            f"({noun}{in_language} Molly could not understand clearly — it is "
            f"flagged for a person to listen to.{heard}{gist_line})"
        )
    if record.get("safety_concern"):
        note = record.get("safety_note") or "no detail given"
        text += f"\n[POSSIBLE SAFETY CONCERN in this {noun}: {note}]"
    return text


# ── Listening ───────────────────────────────────────────────────────────────


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _failed(failure: str) -> dict:
    record = {
        "status": "failed",
        "failure": failure,
        "clarity": None,
        "transcript": "",
        "language": None,
        "english_summary": None,
        "safety_concern": False,
        "safety_note": None,
        "processed_at": _now(),
    }
    record["needs_review"] = needs_review(record)
    return record


def _record_from(output: VoiceTranscriptionOutput) -> dict:
    transcript = (output.transcript or "").strip()
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        transcript = transcript[:MAX_TRANSCRIPT_CHARS] + "…"
    clarity = output.clarity
    # A verdict that contradicts the transcript is settled on the side a person
    # gets asked about: "understood all of it" with nothing written down, and
    # "nobody speaks" with words written down, both read as unintelligible.
    if (clarity == VoiceClarity.clear and not transcript) or (
        clarity == VoiceClarity.no_speech and transcript
    ):
        clarity = VoiceClarity.unintelligible
    understood = clarity in (VoiceClarity.clear, VoiceClarity.partial)
    safety = bool(output.safety_concern)
    record = {
        "status": "transcribed",
        "failure": None,
        "clarity": clarity.value,
        "transcript": transcript,
        "language": (output.language or "").strip() or None,
        "english_summary": (
            (output.english_summary or "").strip() or None if understood else None
        ),
        "safety_concern": safety,
        "safety_note": (output.safety_note or "").strip() or None if safety else None,
        "processed_at": _now(),
    }
    record["needs_review"] = needs_review(record)
    return record


async def _fetch(
    db: AsyncSession, message: UcMessage, source: _AudioSource
) -> bytes | None:
    if source.telegram_file_id:
        content, _mime, _name = await fetch_telegram_file_bytes(
            db, message, source.telegram_file_id
        )
        return content
    if source.s3_key:
        return await get_s3_service().download_object(source.s3_key)
    if source.twilio_recording_url:
        # The playback proxy's credentials: a carrier's recording lives on the
        # carrier's Twilio sub-account, and the platform key cannot read it.
        auth = await resolve_recording_auth(db, message)
        url = source.twilio_recording_url
        url = url if url.endswith(".wav") else f"{url}.wav"
        async with httpx.AsyncClient(timeout=60.0) as http:
            resp = await http.get(url, auth=auth, follow_redirects=True)
        return resp.content if resp.status_code == 200 else None
    return None


async def _listen(
    db: AsyncSession, message: UcMessage, source: _AudioSource
) -> tuple[dict, dict | None]:
    """Listen to one recording. Returns ``(record, usage)``; never raises.

    Except for Celery's soft time limit. Its signal lands in whichever frame is
    running — here, if the call is mid-flight, as ``SoftTimeLimitExceeded``;
    otherwise the worker's loop cancels this task, which ``except Exception``
    does not catch either. Recording either as this message's failure would
    flag a recording nobody finished listening to, and keep the task running.
    """
    try:
        data = await _fetch(db, message, source)
    except SoftTimeLimitExceeded:
        raise
    except Exception as exc:
        logger.warning(
            "voice_transcription_failed",
            message_id=message.id,
            failure="download",
            error=type(exc).__name__,
        )
        return _failed("download"), None
    if not data:
        logger.warning(
            "voice_transcription_failed", message_id=message.id, failure="download"
        )
        return _failed("download"), None
    if len(data) > MAX_AUDIO_BYTES:
        logger.info(
            "voice_transcription_failed",
            message_id=message.id,
            failure="too_large",
            size_bytes=len(data),
        )
        return _failed("too_large"), None

    # Telegram voice notes are OGG Opus and often stored without a MIME type.
    media_type = (source.mime_type or "audio/ogg").split(";")[0].strip()
    try:
        output, usage = await _hear_with_retry(data, media_type)
    except SoftTimeLimitExceeded:
        raise
    except Exception as exc:
        # The type only: a provider error renders the request it refused, and
        # that request is somebody's recording.
        logger.warning(
            "voice_transcription_failed",
            message_id=message.id,
            failure="model",
            error=type(exc).__name__,
            media_type=media_type,
        )
        return _failed("model"), None

    record = _record_from(output)
    # No transcript and no language: what was said is the carrier's data, and
    # the log is not where anyone should go to read it.
    logger.info(
        "voice_transcribed",
        message_id=message.id,
        clarity=record["clarity"],
        safety_concern=record["safety_concern"],
        has_transcript=bool(record["transcript"]),
    )
    return record, usage


async def write_transcription(
    db: AsyncSession, message: UcMessage, record: dict
) -> None:
    """Store *record* on the message and commit, keeping everything else there.

    ``content_attributes`` is one JSON value, so a write replaces all of it.
    The row is re-read first because the value in hand was loaded before a
    model call that can take a minute, and other writers use that time — the
    attachment proxy caching a file path, a second analysis run stamping its
    review.
    """
    await db.refresh(
        message, attribute_names=["content_attributes"], with_for_update=True
    )
    message.content_attributes = {
        **(message.content_attributes or {}),
        TRANSCRIPTION_KEY: record,
    }
    db.add(message)
    await db.commit()


async def ensure_transcribed(
    db: AsyncSession,
    messages: list[UcMessage],
    *,
    carrier_id: int,
    conversation: UcConversation,
    driver_id: int | None,
) -> int:
    """Listen to every recording in *messages* that has no result yet.

    Each result is written onto its message and committed before the next is
    fetched, so a run cut short keeps what it heard. The messages are updated in
    place, so the caller reads the results straight off them. Returns how many
    messages a result was written onto — a failure included, since that changes
    what the message shows as much as a transcript does.

    One at a time rather than concurrently: the results are written through the
    caller's session, which is not safe to share between coroutines, and a run
    rarely holds more than one or two recordings.
    """
    listened = 0
    for message in messages:
        if transcription_of(message) is not None:
            continue
        source = _audio_source(message)
        if source is None:
            continue
        record, usage = await _listen(db, message, source)
        await write_transcription(db, message, record)
        listened += 1
        if usage:
            await _track_usage(
                db,
                usage=usage,
                carrier_id=carrier_id,
                conversation=conversation,
                driver_id=driver_id,
                message_id=message.id,
            )
    return listened


async def _track_usage(
    db: AsyncSession,
    *,
    usage: dict,
    carrier_id: int,
    conversation: UcConversation,
    driver_id: int | None,
    message_id: int | None,
) -> None:
    # Billed with the analysis it feeds, one record per recording, so a
    # carrier's analysis spend includes what it cost to listen.
    try:
        await track_conversation_analysis_tokens(
            db,
            carrier_id=carrier_id,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            model_spec=usage["model_spec"],
            cost_usd=usage.get("cost_usd"),
            inbox_id=conversation.inbox_id,
            conversation_id=conversation.id,
            driver_id=driver_id,
            message_id=message_id,
        )
    except Exception:
        logger.warning(
            "voice_transcription_usage_track_failed",
            message_id=message_id,
            exc_info=True,
        )
