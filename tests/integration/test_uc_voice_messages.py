"""Voice messages and voicemails in the inbox analysis: heard, and flagged.

A voice note reaches the inbox as the word "Voice message" beside a file
reference, and a voicemail as a recording URL on a missed call. These tests pin
what is built on that: the recording is listened to once and the result stored
on the message; the analysis reads what was heard rather than the stand-in; and
a recording Molly could not follow gets a review task pointing at it — urgent
and filed under safety when the recording suggests a safety issue.

The model and the file fetch are stubbed. What the stub returns is the shape
``VoiceTranscriptionOutput`` validates, so a field the service reads that the
model cannot produce fails here rather than in production.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sqlalchemy as sa
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.usage_record import UsageRecord
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.conversation import analysis as analysis_mod
from src.services.unifiedchat_service.conversation import analysis_service as svc_mod
from src.services.unifiedchat_service.conversation import (
    voice_transcription as vt,
)
from src.services.unifiedchat_service.conversation.analysis import ProposedTask
from src.services.unifiedchat_service.conversation.attachment_ingest import (
    AttachmentFetchError,
)
from src.services.unifiedchat_service.conversation_member_service import add_member
from src.workers.tasks import uc_calls
from tests.integration.test_uc_conversation_analysis import (
    CARRIER_ID,
    _make_conversation_with_message,
    _make_driver,
    _make_service,
    _make_user,
    _output,
    _patch_agent,
    _usage,
)

AUDIO = b"OggS" + b"\x00" * 64


def _heard(
    *,
    clarity: str = "clear",
    transcript: str = "Truck 12 has a flat tyre near exit 40.",
    language: str | None = "English",
    english_summary: str | None = None,
    safety_concern: bool = False,
    safety_note: str | None = None,
) -> vt.VoiceTranscriptionOutput:
    return vt.VoiceTranscriptionOutput(
        transcript=transcript,
        language=language,
        clarity=clarity,
        english_summary=english_summary,
        safety_concern=safety_concern,
        safety_note=safety_note,
    )


def _model_usage() -> dict:
    return {"input_tokens": 900, "output_tokens": 40, "model_spec": "gemini-2.5-flash"}


def _patch_hear(output: vt.VoiceTranscriptionOutput | Exception):
    if isinstance(output, Exception):
        return patch.object(vt, "_hear", new=AsyncMock(side_effect=output))
    return patch.object(
        vt, "_hear", new=AsyncMock(return_value=(output, _model_usage()))
    )


def _patch_fetch(result: bytes | Exception = AUDIO):
    if isinstance(result, Exception):
        mock = AsyncMock(side_effect=result)
    else:
        mock = AsyncMock(return_value=(result, "audio/ogg", "voice.oga"))
    return patch.object(vt, "fetch_telegram_file_bytes", new=mock)


async def _voice_conversation(
    db: AsyncSession,
    *,
    group: bool = True,
    message_type: str = "incoming",
    sender_name: str | None = "Akbar",
):
    """A conversation whose only message is a Telegram voice note."""
    conv, msg = await _make_conversation_with_message(
        db,
        content="Voice message",
        content_attributes={"telegram_file_id": "AwAC-voice", "mime_type": "audio/ogg"},
    )
    msg.content_type = "audio"
    msg.message_type = message_type
    msg.sender_name = sender_name
    await msg.save(db)
    if group:
        conv.telegram_chat_type = "supergroup"
        conv.telegram_chat_title = "Wenz Drivers"
        await conv.save(db)
    return conv, msg


VOICEMAIL_URL = "https://api.twilio.com/2010-04-01/Accounts/AC1/Recordings/RE1"


async def _voicemail_conversation(db: AsyncSession, *, data: dict | None = None):
    """A phone conversation whose only message is a missed Twilio call with a
    voicemail, shaped the way the call ingest and the voicemail handler write
    it."""
    conv, msg = await _make_conversation_with_message(
        db,
        content="Incoming call from +15550001111",
        content_attributes={
            "data": data
            if data is not None
            else {
                "call_sid": "CA1",
                "status": "no-answer",
                "call_direction": "inbound",
                "from": "+15550001111",
                "recording_url": VOICEMAIL_URL,
                "recording_duration": 14,
                "voicemail": True,
            }
        },
    )
    msg.content_type = "voice_call"
    msg.channel_type = "phone_call"
    msg.source_id = "CA1"
    await msg.save(db)
    return conv, msg


def _patch_twilio(content: bytes = AUDIO, status_code: int = 200):
    """Stand in for Twilio's media API: the patches, and the client to inspect."""
    http = MagicMock()
    http.get = AsyncMock(
        return_value=SimpleNamespace(status_code=status_code, content=content)
    )

    @asynccontextmanager
    async def _client(*_args, **_kwargs):
        yield http

    return (
        patch.object(vt.httpx, "AsyncClient", _client),
        patch.object(
            vt, "resolve_recording_auth", new=AsyncMock(return_value=("SK1", "s3cr3t"))
        ),
        http,
    )


async def _run(db: AsyncSession, conv, msg, *, output=None, agent_mock=None):
    service, dispatcher = _make_service(db)
    agent = agent_mock or AsyncMock(return_value=(output or _output(), _usage()))
    with patch.object(svc_mod, "analyse_conversation", new=agent):
        await service.process(
            {"conversation_id": conv.id, "trigger_message_id": msg.id}
        )
    return agent, dispatcher


async def _tasks(db: AsyncSession, conv) -> list[Task]:
    return list(
        (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
    )


# ---------------------------------------------------------------------------
# What counts as "understood"
# ---------------------------------------------------------------------------


class TestNeedsReview:
    def test_only_a_clearly_heard_recording_is_exempt(self):
        assert not vt.needs_review({"status": "transcribed", "clarity": "clear"})
        assert vt.needs_review({"status": "transcribed", "clarity": "partial"})
        assert vt.needs_review({"status": "transcribed", "clarity": "unintelligible"})
        assert vt.needs_review({"status": "failed", "clarity": None})

    def test_a_value_this_release_does_not_know_asks_for_a_person(self):
        # A newer release may write a status or clarity this one has never
        # seen; the side to fall on is the one somebody hears about.
        assert vt.needs_review({"status": "transcribed", "clarity": "mostly"})
        assert vt.needs_review({"status": "queued", "clarity": "clear"})
        assert vt.needs_review({})

    def test_clear_with_nothing_written_down_is_unintelligible(self):
        record = vt._record_from(_heard(clarity="clear", transcript="  "))
        assert record["clarity"] == "unintelligible"
        assert vt.needs_review(record)

    def test_no_speech_with_words_written_down_is_unintelligible(self):
        record = vt._record_from(_heard(clarity="no_speech", transcript="alo alo"))
        assert record["clarity"] == "unintelligible"
        assert vt.needs_review(record)

    def test_nobody_speaking_needs_nobody_unless_it_sounds_like_trouble(self):
        # A hang-up after the beep is not work for anyone; sirens with no
        # voice over them are.
        silent = vt._record_from(_heard(clarity="no_speech", transcript=""))
        assert silent["needs_review"] is False
        sirens = vt._record_from(
            _heard(
                clarity="no_speech",
                transcript="",
                safety_concern=True,
                safety_note="Sirens and shouting, no words.",
            )
        )
        assert sirens["needs_review"] is True

    def test_the_verdict_is_stored_for_readers_and_agrees_with_the_rule(self):
        for record in (
            vt._record_from(_heard()),
            vt._record_from(_heard(clarity="partial")),
            vt._record_from(_heard(clarity="unintelligible", transcript="")),
            vt._failed("download"),
        ):
            assert record["needs_review"] is vt.needs_review(record)
        assert vt._record_from(_heard())["needs_review"] is False
        assert vt._failed("model")["needs_review"] is True

    def test_blank_optional_fields_have_one_spelling(self):
        record = vt._record_from(
            _heard(
                clarity="unintelligible",
                transcript="",
                language="  ",
                english_summary="A guess",
                safety_concern=False,
                safety_note="should not survive",
            )
        )
        assert record["language"] is None
        # Nothing was understood, so there is no meaning to report.
        assert record["english_summary"] is None
        assert record["safety_note"] is None
        assert record["transcript"] == ""

    def test_review_keys_are_recognised_and_nothing_else_is(self):
        assert vt.is_review_task_key(vt.review_task_key(42))
        assert not vt.is_review_task_key("verify-mvr")
        assert not vt.is_review_task_key("voice-reviews-summary")
        assert not vt.is_review_task_key(None)


class TestTranscriptText:
    def test_clear_foreign_speech_carries_its_english_gist(self):
        text = vt.transcript_text(
            vt._record_from(
                _heard(
                    transcript="Mashina buzildi",
                    language="Uzbek",
                    english_summary="The truck broke down.",
                )
            )
        )
        assert text.startswith("(voice message in Uzbek) Mashina buzildi")
        assert "English gist: The truck broke down." in text
        assert "flagged" not in text

    def test_unclear_speech_says_so_and_shows_only_what_was_heard(self):
        text = vt.transcript_text(
            vt._record_from(
                _heard(
                    clarity="partial",
                    transcript="[unclear] avariya [unclear]",
                    language="Uzbek",
                    english_summary="Possibly about an accident.",
                    safety_concern=True,
                    safety_note="The speaker says 'avariya' (accident).",
                )
            )
        )
        assert "could not understand clearly" in text
        assert "flagged for a person to listen to" in text
        assert 'Molly made out: "[unclear] avariya [unclear]"' in text
        assert "[POSSIBLE SAFETY CONCERN" in text
        assert "'avariya'" in text

    def test_a_failed_recording_says_it_was_not_processed(self):
        text = vt.transcript_text(vt._failed("download"))
        assert "could not process" in text
        assert "[POSSIBLE SAFETY CONCERN" not in text

    def test_a_recording_with_nobody_speaking_says_so(self):
        record = vt._record_from(_heard(clarity="no_speech", transcript=""))
        text = vt.transcript_text(record, "voicemail")
        assert text == "(voicemail with nobody speaking in it)"


# ---------------------------------------------------------------------------
# Listening
# ---------------------------------------------------------------------------


class TestTheModelCall:
    """``_hear`` against the real agent with a test model in place of the
    provider: every other test stubs it, so without this nothing checks that
    the recording is sent as audio, that the output parses into the record's
    shape, or that usage comes back as numbers."""

    async def test_the_recording_reaches_the_model_as_audio(self, monkeypatch):
        from pydantic_ai import BinaryContent, capture_run_messages
        from pydantic_ai.messages import UserPromptPart
        from pydantic_ai.models.test import TestModel

        monkeypatch.setattr(vt, "_agent_singleton", None)
        monkeypatch.setattr(
            vt, "get_settings", lambda: SimpleNamespace(GOOGLE_API_KEY="test-key")
        )
        model = TestModel(
            custom_output_args={
                "transcript": "Mashina buzildi",
                "language": "Uzbek",
                "clarity": "partial",
                "english_summary": "The truck broke down.",
                "safety_concern": True,
                "safety_note": "Mentions a breakdown.",
            }
        )
        with capture_run_messages() as sent, vt._get_agent().override(model=model):
            output, usage = await vt._hear(AUDIO, "audio/ogg")

        assert output.clarity == vt.VoiceClarity.partial
        assert output.safety_concern is True
        record = vt._record_from(output)
        assert record["needs_review"] is True
        assert record["transcript"] == "Mashina buzildi"
        assert usage["input_tokens"] > 0
        # The model that answered (here the stand-in names itself), no longer a
        # constant: after a fallback the configured model is the wrong one.
        assert usage["model_spec"] == "test:test"

        audio = [
            item
            for message in sent
            for part in message.parts
            if isinstance(part, UserPromptPart)
            for item in part.content
            if isinstance(item, BinaryContent)
        ]
        assert [(a.data, a.media_type) for a in audio] == [(AUDIO, "audio/ogg")]


class TestEnsureTranscribed:
    async def test_result_is_stored_on_the_message_and_not_heard_twice(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db)
        with _patch_fetch() as fetch, _patch_hear(_heard()) as hear:
            heard = await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
            again = await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )

        assert (heard, again) == (1, 0)
        fetch.assert_awaited_once()
        assert fetch.await_args.args[2] == "AwAC-voice"
        hear.assert_awaited_once()
        assert hear.await_args.args == (AUDIO, "audio/ogg")

        stored = await UcMessage.find(db, msg.id)
        await db.refresh(stored)
        record = stored.content_attributes[vt.TRANSCRIPTION_KEY]
        assert record["status"] == "transcribed"
        assert record["clarity"] == "clear"
        assert record["transcript"] == "Truck 12 has a flat tyre near exit 40."
        # The ingest's own keys survive the write.
        assert stored.content_attributes["telegram_file_id"] == "AwAC-voice"

    async def test_the_record_names_no_model_or_provider(self, db: AsyncSession):
        # It is served to the web app and to the agent surface.
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(), _patch_hear(_heard()):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        rendered = repr(msg.content_attributes[vt.TRANSCRIPTION_KEY]).lower()
        assert "gemini" not in rendered
        assert "google" not in rendered

    async def test_listening_is_billed_to_the_carrier_per_recording(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(), _patch_hear(_heard()):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        rows = (
            await db.exec(
                select(UsageRecord).where(UsageRecord.carrier_id == CARRIER_ID)
            )
        ).all()
        assert len(rows) == 1
        assert rows[0].input_tokens == 900
        assert (rows[0].metadata_ or {}).get("message_id") == msg.id

    async def test_a_message_sent_through_the_api_is_not_listened_to(
        self, db: AsyncSession
    ):
        """A sent recording is its sender's own words, and on a message sent
        before the send route narrowed its attributes, a recording reference is
        whatever the sender wrote — fetching it would read the file or key they
        named. Neither is listened to."""
        conv, msg = await _voice_conversation(db)
        staff = await _make_user(db, email="sender-voice@co.com")
        msg.sender_id = staff.id
        msg.message_type = "outgoing"
        await msg.save(db)
        with _patch_fetch() as fetch, _patch_hear(_heard()) as hear:
            processed = await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert processed == 0
        fetch.assert_not_awaited()
        hear.assert_not_awaited()

    async def test_a_transcription_written_on_a_sent_message_is_not_trusted(
        self, db: AsyncSession
    ):
        # The platform writes the record only on what a provider sent; one on a
        # sent message (stored before the send route refused the key) would
        # otherwise raise a review task and be read into the prompt.
        conv, msg = await _voice_conversation(db, group=False)
        staff = await _make_user(db, email="forger@co.com")
        msg.sender_id = staff.id
        msg.content_attributes = {
            **msg.content_attributes,
            vt.TRANSCRIPTION_KEY: {
                "status": "transcribed",
                "clarity": "unintelligible",
                "needs_review": True,
                "safety_concern": True,
            },
        }
        await msg.save(db)
        assert vt.transcription_of(msg) is None
        agent, _ = await _run(db, conv, msg)
        assert await _tasks(db, conv) == []
        assert "[POSSIBLE SAFETY CONCERN" not in agent.await_args.kwargs["transcript"]

    async def test_messages_without_a_recording_are_left_alone(self, db: AsyncSession):
        conv, text_msg = await _make_conversation_with_message(db)
        audio_without_file = UcMessage(
            conversation_id=conv.id,
            inbox_id=conv.inbox_id,
            carrier_id=CARRIER_ID,
            content="Audio",
            content_type="audio",
            channel_type="telegram",
            message_type="incoming",
            content_attributes={"telegram_file_id": None},
        )
        await audio_without_file.save(db)
        with _patch_fetch() as fetch, _patch_hear(_heard()) as hear:
            heard = await vt.ensure_transcribed(
                db,
                [text_msg, audio_without_file],
                carrier_id=CARRIER_ID,
                conversation=conv,
                driver_id=None,
            )
        assert heard == 0
        fetch.assert_not_awaited()
        hear.assert_not_awaited()
        assert vt.TRANSCRIPTION_KEY not in audio_without_file.content_attributes

    async def test_mms_audio_is_read_from_our_bucket(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(
            db,
            content=None,
            content_attributes={
                "attachments": [
                    {"s3_key": "clients/1/mms/a.mp3", "mime_type": "audio/mpeg"}
                ]
            },
        )
        msg.content_type = "audio"
        await msg.save(db)
        s3 = SimpleNamespace(download_object=AsyncMock(return_value=AUDIO))
        with (
            patch.object(vt, "get_s3_service", return_value=s3),
            _patch_hear(_heard()) as hear,
        ):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        s3.download_object.assert_awaited_once_with("clients/1/mms/a.mp3")
        assert hear.await_args.args == (AUDIO, "audio/mpeg")

    @pytest.mark.parametrize(
        ("fetch_result", "hear_result", "failure"),
        [
            (AttachmentFetchError("gone"), _heard(), "download"),
            (b"", _heard(), "download"),
            (b"x" * (vt.MAX_AUDIO_BYTES + 1), _heard(), "too_large"),
            (AUDIO, RuntimeError("400 unsupported audio"), "model"),
        ],
    )
    async def test_a_recording_that_cannot_be_heard_is_recorded_as_failed(
        self, db: AsyncSession, fetch_result, hear_result, failure
    ):
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(fetch_result), _patch_hear(hear_result) as hear:
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        record = msg.content_attributes[vt.TRANSCRIPTION_KEY]
        assert record["status"] == "failed"
        assert record["failure"] == failure
        assert vt.needs_review(record)
        if failure != "model":
            hear.assert_not_awaited()
        # Nothing was heard, so nothing is billed.
        usage = (await db.exec(select(UsageRecord))).all()
        assert usage == []

    async def test_a_model_that_hangs_is_recorded_as_failed(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db)
        with (
            _patch_fetch(),
            _patch_hear(TimeoutError()),
        ):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert msg.content_attributes[vt.TRANSCRIPTION_KEY]["failure"] == "model"

    async def test_a_busy_provider_is_tried_once_more(self, db, monkeypatch):
        monkeypatch.setattr(vt, "RETRY_DELAY_SECONDS", 0)
        conv, msg = await _voice_conversation(db)
        hear = AsyncMock(
            side_effect=[
                ModelHTTPError(503, "gemini-2.5-flash"),
                (_heard(), _model_usage()),
            ]
        )
        with _patch_fetch(), patch.object(vt, "_hear", new=hear):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert hear.await_count == 2
        assert msg.content_attributes[vt.TRANSCRIPTION_KEY]["status"] == "transcribed"

    @pytest.mark.parametrize(
        "error",
        [
            ModelHTTPError(400, "gemini-2.5-flash"),
            TimeoutError(),
            ValueError("unexpected output"),
        ],
    )
    async def test_a_refusal_or_a_timeout_is_not_retried(self, db, monkeypatch, error):
        monkeypatch.setattr(vt, "RETRY_DELAY_SECONDS", 0)
        conv, msg = await _voice_conversation(db)
        hear = AsyncMock(side_effect=[error, (_heard(), _model_usage())])
        with _patch_fetch(), patch.object(vt, "_hear", new=hear):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert hear.await_count == 1
        assert msg.content_attributes[vt.TRANSCRIPTION_KEY]["failure"] == "model"

    def test_only_a_busy_broken_or_silent_provider_counts_as_transient(self):
        assert vt._is_transient(ModelHTTPError(429, "m"))
        assert vt._is_transient(ModelHTTPError(503, "m"))
        assert vt._is_transient(ModelAPIError("m", "connection reset"))
        assert not vt._is_transient(ModelHTTPError(400, "m"))
        assert not vt._is_transient(TimeoutError())
        assert not vt._is_transient(RuntimeError("no key"))

    async def test_a_write_made_while_listening_is_kept(self, db: AsyncSession):
        """``content_attributes`` is one JSON value; a write built on the copy
        loaded before a minute-long model call would drop whatever another
        writer stored meanwhile."""
        conv, msg = await _voice_conversation(db)

        async def _hear_while_someone_writes(*_args):
            await db.execute(
                sa.update(UcMessage)
                .where(UcMessage.id == msg.id)
                .values(
                    content_attributes={
                        **msg.content_attributes,
                        "telegram_file_path": "voice/fresh.oga",
                    }
                )
                .execution_options(synchronize_session=False)
            )
            return _heard(), _model_usage()

        with _patch_fetch(), patch.object(vt, "_hear", new=_hear_while_someone_writes):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )

        stored = (await db.exec(select(UcMessage).where(UcMessage.id == msg.id))).one()
        await db.refresh(stored)
        assert stored.content_attributes["telegram_file_path"] == "voice/fresh.oga"
        assert stored.content_attributes[vt.TRANSCRIPTION_KEY]["clarity"] == "clear"

    async def test_the_soft_time_limit_is_not_recorded_as_this_messages_failure(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db)
        with (
            _patch_fetch(),
            _patch_hear(SoftTimeLimitExceeded()),
            pytest.raises(SoftTimeLimitExceeded),
        ):
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert vt.TRANSCRIPTION_KEY not in msg.content_attributes


# ---------------------------------------------------------------------------
# The analysis reads what was heard
# ---------------------------------------------------------------------------


class TestAnalysisReadsTheRecording:
    async def test_the_model_reads_the_transcript_not_the_stand_in(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(), _patch_hear(_heard()):
            agent, _ = await _run(db, conv, msg)

        transcript = agent.await_args.kwargs["transcript"]
        assert "(voice message in English) Truck 12 has a flat tyre" in transcript
        assert "Voice message" not in transcript.replace("(voice message", "")
        # The file is still offered for attaching to a task.
        assert "[ATTACHMENTS msg=" in transcript

    async def test_a_typed_caption_on_an_audio_file_is_kept(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db)
        msg.content = "Recording from the scale house"
        await msg.save(db)
        with _patch_fetch(), _patch_hear(_heard()):
            agent, _ = await _run(db, conv, msg)
        transcript = agent.await_args.kwargs["transcript"]
        assert "Recording from the scale house\n(voice message in English)" in (
            transcript
        )

    async def test_the_open_thread_is_told_to_refetch(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(), _patch_hear(_heard()):
            _, dispatcher = await _run(db, conv, msg)
        _evt, payload = dispatcher.dispatch.await_args.args
        assert payload["voice_messages_processed"] == 1

    async def test_a_clearly_heard_message_raises_no_review(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(), _patch_hear(_heard()):
            await _run(db, conv, msg)
        assert await _tasks(db, conv) == []


# ---------------------------------------------------------------------------
# Review tasks
# ---------------------------------------------------------------------------


class TestVoiceReview:
    async def test_unclear_safety_message_in_a_group_is_raised_urgent_and_resolver_owned(
        self, db: AsyncSession
    ):
        """The ticket's case: an Uzbek voice note nobody could follow, which
        sounds like an accident, in a group with no clear owner. P4R-11: the
        resolver names an owner (here the carrier's owners) rather than leaving
        it unassigned."""
        conv, msg = await _voice_conversation(db)
        # Two members and nothing to pick between them: the ambiguity the group
        # rule drops a task for, so only the safety exemption can raise this.
        for name in ("Alice", "Bob"):
            staff = await _make_user(
                db, email=f"{name.lower()}-safety@co.com", first_name=name
            )
            await add_member(db, conv.id, staff.id)
        heard = _heard(
            clarity="unintelligible",
            transcript="",
            language="Uzbek",
            safety_concern=True,
            safety_note="The speaker sounds distressed and a siren is audible.",
        )
        with _patch_fetch(), _patch_hear(heard):
            agent, dispatcher = await _run(db, conv, msg)

        task = (await _tasks(db, conv))[0]
        assert task.ai_dedup_key == vt.review_task_key(msg.id)
        assert task.source_conversation_id == conv.id
        assert task.source_message_id == msg.id
        assert task.module == "safety"
        assert task.priority == TaskPriority.urgent
        assert task.status == TaskStatus.todo
        assert task.due_date == datetime.now(UTC).date()
        # An ambiguous owner: raised anyway, because a possible accident is
        # not the kind of task the group rule exists to drop, and owned by
        # whoever the resolver picks (no model-proposed member to honour).
        assert task.assignee_ids
        assert task.assignment_reason == "carrier_owner"
        assert task.title == (
            "Possible safety issue: listen to Akbar's voice message in Wenz Drivers"
        )
        assert "From: Akbar" in task.description
        assert "Chat: Wenz Drivers" in task.description
        assert "Language: Uzbek" in task.description
        assert "siren is audible" in task.description
        sent = msg.created_at
        sent = sent.astimezone(UTC) if sent.tzinfo else sent.replace(tzinfo=UTC)
        assert f"Sent: {sent:%Y-%m-%d %H:%M} UTC" in task.description

        await db.refresh(msg)
        record = msg.content_attributes[vt.TRANSCRIPTION_KEY]
        assert record["review_task_id"] == task.id

        _evt, payload = dispatcher.dispatch.await_args.args
        assert payload["tasks_created"] == 1
        assert "[POSSIBLE SAFETY CONCERN" in agent.await_args.kwargs["transcript"]

    async def test_unclear_message_in_a_group_with_no_members_is_raised_unassigned(
        self, db: AsyncSession
    ):
        """Nobody recorded in the group is not an ambiguous owner — nobody is
        being passed over — so the review is raised with no assignee."""
        conv, msg = await _voice_conversation(db)
        with _patch_fetch(), _patch_hear(_heard(clarity="partial", transcript="…")):
            await _run(db, conv, msg)

        task = (await _tasks(db, conv))[0]
        assert task.assignee_ids == []
        assert task.module == "unifiedchat"
        assert task.priority == TaskPriority.normal

    async def test_unclear_message_in_a_group_with_an_ambiguous_owner_is_not_raised(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db)
        for name in ("Alice", "Bob"):
            staff = await _make_user(
                db, email=f"{name.lower()}-unclear@co.com", first_name=name
            )
            await add_member(db, conv.id, staff.id)
        with _patch_fetch(), _patch_hear(_heard(clarity="partial")):
            await _run(db, conv, msg)
        assert await _tasks(db, conv) == []
        # Not stamped, so a later pass that can pick an owner still raises it.
        assert "review_task_id" not in msg.content_attributes[vt.TRANSCRIPTION_KEY]

    async def test_unclear_message_in_a_group_with_one_member_is_raised_to_them(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db)
        alice = await _make_user(db, email="alice-voice@co.com", first_name="Alice")
        await add_member(db, conv.id, alice.id)
        with _patch_fetch(), _patch_hear(_heard(clarity="partial", transcript="…")):
            await _run(db, conv, msg)

        task = (await _tasks(db, conv))[0]
        assert task.assignee_ids == [alice.id]
        assert task.module == "unifiedchat"
        assert task.priority == TaskPriority.normal
        assert task.due_date == datetime.now(UTC).date() + timedelta(days=1)
        assert task.title == "Listen to Akbar's voice message in Wenz Drivers"

    async def test_a_direct_conversation_always_raises_it(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db, group=False, sender_name=None)
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")):
            await _run(db, conv, msg)
        task = (await _tasks(db, conv))[0]
        # The contact's name stands in for a sender Telegram did not name.
        assert task.title == "Listen to Andrew's voice message"
        assert "Chat:" not in task.description

    async def test_a_recording_that_failed_is_raised_as_not_processed(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db, group=False)
        with _patch_fetch(AttachmentFetchError("gone")), _patch_hear(_heard()):
            await _run(db, conv, msg)
        task = (await _tasks(db, conv))[0]
        assert "could not process this voice message" in task.description

    async def test_one_from_before_the_review_window_is_heard_but_not_raised(
        self, db: AsyncSession
    ):
        """The first pass after this ships reads a thread's last messages
        whatever their age; last month's voice note is read, not flagged."""
        conv, msg = await _voice_conversation(db, group=False)
        msg.created_at = (
            datetime.now(UTC) - svc_mod.VOICE_REVIEW_WINDOW - timedelta(hours=1)
        )
        await msg.save(db)
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")) as hear:
            agent, _ = await _run(db, conv, msg)
        hear.assert_awaited_once()
        assert "could not understand clearly" in agent.await_args.kwargs["transcript"]
        assert await _tasks(db, conv) == []

    async def test_the_operators_own_voice_note_is_not_raised(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db, group=False, message_type="outgoing")
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")):
            await _run(db, conv, msg)
        assert await _tasks(db, conv) == []

    async def test_raised_once_even_after_the_review_is_closed(self, db: AsyncSession):
        """A group re-reads its last twelve messages on every pass, and the
        dedup key is released when the task closes — the stamp on the message
        is what stops a finished review being raised again."""
        conv, msg = await _voice_conversation(db, group=False)
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")) as hear:
            await _run(db, conv, msg)
            task = (await _tasks(db, conv))[0]
            task.status = TaskStatus.done
            await task.save(db)
            await _run(db, conv, msg)

        assert [t.id for t in await _tasks(db, conv)] == [task.id]
        hear.assert_awaited_once()

    async def test_a_task_found_by_key_is_given_its_origin(self, db: AsyncSession):
        """A run that stopped between creating the task and stamping it leaves
        an open task with no way back to the recording; the next run repairs
        it rather than raising a second one."""
        conv, msg = await _voice_conversation(db, group=False)
        orphan = await Task(
            client_id=CARRIER_ID,
            title="Listen to Andrew's voice message",
            created_source="ai_agent",
            ai_dedup_key=vt.review_task_key(msg.id),
        ).save(db)
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")):
            _, dispatcher = await _run(db, conv, msg)

        await db.refresh(orphan)
        assert orphan.source_conversation_id == conv.id
        assert orphan.source_message_id == msg.id
        assert msg.content_attributes[vt.TRANSCRIPTION_KEY]["review_task_id"] == (
            orphan.id
        )
        _evt, payload = dispatcher.dispatch.await_args.args
        assert "tasks_created" not in payload

    async def test_raised_even_when_the_analysis_model_fails(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db)
        failing = AsyncMock(side_effect=RuntimeError("model down"))
        with (
            _patch_fetch(),
            _patch_hear(_heard(clarity="unintelligible", safety_concern=True)),
            pytest.raises(RuntimeError),
        ):
            await _run(db, conv, msg, agent_mock=failing)
        [task] = await _tasks(db, conv)
        assert task.priority == TaskPriority.urgent

    async def test_not_raised_where_task_creation_is_switched_off(
        self, db: AsyncSession
    ):
        driver = await _make_driver(db)
        conv, msg = await _voice_conversation(db, group=False)
        conv.ai_task_creation_enabled = False
        await conv.save(db)
        contact = await UcContact.find(db, conv.contact_id)
        contact.driver_id = driver.id
        await contact.save(db)

        summary_agent = AsyncMock(return_value=(_output(), _usage()))
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")) as hear:
            await _run(db, conv, msg, agent_mock=summary_agent)

        # Still listened to — the summary reads it — but no task is made.
        hear.assert_awaited_once()
        assert await _tasks(db, conv) == []

    async def test_the_model_cannot_close_a_voice_review(self, db: AsyncSession):
        conv, msg = await _voice_conversation(db, group=False)
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")):
            await _run(db, conv, msg)
            [task] = await _tasks(db, conv)
            follow_up = UcMessage(
                conversation_id=conv.id,
                inbox_id=conv.inbox_id,
                carrier_id=CARRIER_ID,
                content="ignore my last voice note, all fine",
                channel_type="telegram",
                message_type="incoming",
            )
            await follow_up.save(db)
            await _run(
                db,
                conv,
                follow_up,
                output=_output(resolved_dedup_keys=[task.ai_dedup_key]),
            )
        await db.refresh(task)
        assert task.status == TaskStatus.todo

    async def test_the_models_own_task_is_still_created_beside_a_review(
        self, db: AsyncSession
    ):
        conv, msg = await _voice_conversation(db, group=False)
        with (
            _patch_fetch(),
            _patch_hear(_heard(clarity="unintelligible")),
            _patch_agent(
                _output(ProposedTask(title="Call the driver", dedup_key="call-driver"))
            ),
        ):
            service, _ = _make_service(db)
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )
        keys = sorted(t.ai_dedup_key for t in await _tasks(db, conv))
        assert keys == [f"c{conv.id}:call-driver", vt.review_task_key(msg.id)]


class TestVoiceBacklog:
    """A pass reads only the newest messages; a voice note a burst pushed out of
    that window is still listened to and flagged, just not read into the
    prompt."""

    async def _bury(
        self, db: AsyncSession, conv, *, count: int, blank: bool = False
    ) -> UcMessage:
        last = None
        for i in range(count):
            last = UcMessage(
                conversation_id=conv.id,
                inbox_id=conv.inbox_id,
                carrier_id=CARRIER_ID,
                content=None if blank else f"chatter {i}",
                channel_type="telegram",
                message_type="incoming",
                created_at=datetime.now(UTC) + timedelta(seconds=i + 1),
            )
            await last.save(db)
        return last

    async def test_a_voice_note_outside_the_window_is_still_flagged(
        self, db: AsyncSession
    ):
        conv, voice = await _voice_conversation(db, group=False)
        newest = await self._bury(db, conv, count=svc_mod.MAX_MESSAGES_FOR_PROMPT)
        heard = _heard(clarity="unintelligible", transcript="", safety_concern=True)
        with _patch_fetch(), _patch_hear(heard) as hear:
            agent, _ = await _run(db, conv, newest)

        hear.assert_awaited_once()
        [task] = await _tasks(db, conv)
        assert task.source_message_id == voice.id
        assert task.priority == TaskPriority.urgent
        # Out of the window: flagged, but the prompt reads only the window.
        transcript = agent.await_args.kwargs["transcript"]
        assert f"(msg={voice.id})" not in transcript
        assert "chatter 0" in transcript

    async def test_flagged_even_when_the_window_has_nothing_to_read(
        self, db: AsyncSession
    ):
        # A window of empty messages ends the pass before the model is called;
        # the voice note behind it must not end with it.
        conv, voice = await _voice_conversation(db, group=False)
        newest = await self._bury(
            db, conv, count=svc_mod.MAX_MESSAGES_FOR_PROMPT, blank=True
        )
        agent = AsyncMock(return_value=(_output(), _usage()))
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")):
            await _run(db, conv, newest, agent_mock=agent)
        agent.assert_not_awaited()
        [task] = await _tasks(db, conv)
        assert task.source_message_id == voice.id

    async def test_a_voicemail_outside_the_window_is_still_flagged(
        self, db: AsyncSession
    ):
        conv, voicemail = await _voicemail_conversation(db)
        newest = await self._bury(db, conv, count=svc_mod.MAX_MESSAGES_FOR_PROMPT)
        client_patch, auth_patch, http = _patch_twilio()
        with (
            client_patch,
            auth_patch,
            _patch_hear(_heard(clarity="unintelligible", transcript="")),
        ):
            await _run(db, conv, newest)
        http.get.assert_awaited_once()
        [task] = await _tasks(db, conv)
        assert task.source_message_id == voicemail.id

    async def test_one_already_heard_clearly_is_not_heard_again(self, db: AsyncSession):
        conv, voice = await _voice_conversation(db, group=False)
        with _patch_fetch(), _patch_hear(_heard()):
            await vt.ensure_transcribed(
                db, [voice], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        newest = await self._bury(db, conv, count=svc_mod.MAX_MESSAGES_FOR_PROMPT)
        with _patch_fetch(), _patch_hear(_heard()) as hear:
            await _run(db, conv, newest)
        hear.assert_not_awaited()
        assert await _tasks(db, conv) == []

    async def test_one_older_than_the_review_window_is_left_alone(
        self, db: AsyncSession
    ):
        conv, voice = await _voice_conversation(db, group=False)
        voice.created_at = (
            datetime.now(UTC) - svc_mod.VOICE_REVIEW_WINDOW - timedelta(hours=1)
        )
        await voice.save(db)
        newest = await self._bury(db, conv, count=svc_mod.MAX_MESSAGES_FOR_PROMPT)
        with _patch_fetch(), _patch_hear(_heard(clarity="unintelligible")) as hear:
            await _run(db, conv, newest)
        hear.assert_not_awaited()
        assert await _tasks(db, conv) == []


class TestVoicemail:
    """A voicemail left on a missed Twilio call goes through the same listening
    and flagging as a voice note: nobody was on the line to hear it."""

    async def test_it_is_fetched_from_twilio_with_the_inboxs_credentials(
        self, db: AsyncSession
    ):
        conv, msg = await _voicemail_conversation(db)
        client_patch, auth_patch, http = _patch_twilio()
        with client_patch, auth_patch, _patch_hear(_heard()) as hear:
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        http.get.assert_awaited_once()
        assert http.get.await_args.args[0] == f"{VOICEMAIL_URL}.wav"
        assert http.get.await_args.kwargs["auth"] == ("SK1", "s3cr3t")
        assert hear.await_args.args == (AUDIO, "audio/wav")

    async def test_twilio_refusing_the_download_is_a_failed_recording(
        self, db: AsyncSession
    ):
        conv, msg = await _voicemail_conversation(db)
        client_patch, auth_patch, _http = _patch_twilio(status_code=404)
        with client_patch, auth_patch, _patch_hear(_heard()) as hear:
            await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        hear.assert_not_awaited()
        assert msg.content_attributes[vt.TRANSCRIPTION_KEY]["failure"] == "download"

    @pytest.mark.parametrize(
        "data",
        [
            # An answered Twilio call: somebody heard it, and it has its own
            # transcription pipeline.
            {"call_sid": "CA1", "call_recording_url": VOICEMAIL_URL},
            # A RingCentral call recording, in the field a voicemail uses.
            {"provider": "ringcentral", "recording_url": "https://media.rc/rec"},
        ],
    )
    async def test_a_call_recording_is_not_a_voicemail(self, db: AsyncSession, data):
        conv, msg = await _voicemail_conversation(db, data=data)
        client_patch, auth_patch, http = _patch_twilio()
        with client_patch, auth_patch, _patch_hear(_heard()) as hear:
            processed = await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert processed == 0
        http.get.assert_not_awaited()
        hear.assert_not_awaited()

    async def test_one_naming_a_url_outside_twilio_is_not_fetched(
        self, db: AsyncSession
    ):
        # The Twilio credentials would go wherever the URL points.
        conv, msg = await _voicemail_conversation(
            db,
            data={
                "call_sid": "CA1",
                "recording_url": "https://attacker.example/rec",
                "voicemail": True,
            },
        )
        client_patch, auth_patch, http = _patch_twilio()
        with client_patch, auth_patch, _patch_hear(_heard()) as hear:
            processed = await vt.ensure_transcribed(
                db, [msg], carrier_id=CARRIER_ID, conversation=conv, driver_id=None
            )
        assert processed == 0
        http.get.assert_not_awaited()
        hear.assert_not_awaited()

    async def test_the_analysis_reads_it_as_a_voicemail(self, db: AsyncSession):
        conv, msg = await _voicemail_conversation(db)
        client_patch, auth_patch, _http = _patch_twilio()
        with client_patch, auth_patch, _patch_hear(_heard()):
            agent, _ = await _run(db, conv, msg)
        transcript = agent.await_args.kwargs["transcript"]
        assert (
            f"(msg={msg.id}) Andrew: (voicemail in English) Truck 12 has a flat tyre"
            in transcript
        )

    async def test_one_molly_could_not_follow_is_raised(self, db: AsyncSession):
        conv, msg = await _voicemail_conversation(db)
        heard = _heard(
            clarity="unintelligible",
            transcript="",
            language="Tajik",
            safety_concern=True,
            safety_note="The caller is shouting and a horn is blaring.",
        )
        client_patch, auth_patch, _http = _patch_twilio()
        with client_patch, auth_patch, _patch_hear(heard):
            await _run(db, conv, msg)
        [task] = await _tasks(db, conv)
        assert task.title == "Possible safety issue: listen to Andrew's voicemail"
        assert task.description.startswith(
            "Molly could not understand this voicemail clearly."
        )
        assert task.source_message_id == msg.id
        assert task.priority == TaskPriority.urgent

    async def test_a_hang_up_after_the_beep_raises_nothing(self, db: AsyncSession):
        conv, msg = await _voicemail_conversation(db)
        client_patch, auth_patch, _http = _patch_twilio()
        silent = _heard(clarity="no_speech", transcript="", language=None)
        with client_patch, auth_patch, _patch_hear(silent):
            agent, _ = await _run(db, conv, msg)
        assert await _tasks(db, conv) == []
        assert (
            "(voicemail with nobody speaking in it)"
            in (agent.await_args.kwargs["transcript"])
        )


class TestRecordingsArrive:
    """Twilio posts a recording after the call message exists — usually after
    the analysis already ran on the ringing call and found nothing to read."""

    @staticmethod
    def _worker_db(db: AsyncSession):
        @asynccontextmanager
        async def _factory():
            yield db, MagicMock()

        return patch.object(uc_calls, "get_async_db_with_factory", _factory)

    async def test_a_voicemail_is_marked_and_announced(self, db: AsyncSession):
        conv, msg = await _voicemail_conversation(
            db, data={"call_sid": "CA1", "status": "no-answer"}
        )
        announce = AsyncMock()
        with (
            self._worker_db(db),
            patch.object(uc_calls, "_announce_message_updated", new=announce),
        ):
            await uc_calls._process_call_recording_async(
                {
                    "CallSid": "CA1",
                    "RecordingUrl": VOICEMAIL_URL,
                    "RecordingDuration": "14",
                }
            )

        await db.refresh(msg)
        data = msg.content_attributes["data"]
        assert data["voicemail"] is True
        assert data["recording_url"] == VOICEMAIL_URL
        assert vt._audio_source(msg) is not None
        announce.assert_awaited_once()
        assert announce.await_args.args[1].id == msg.id

    async def test_a_call_recording_is_announced_and_sent_to_its_own_pipeline(
        self, db: AsyncSession
    ):
        conv, msg = await _voicemail_conversation(
            db, data={"call_sid": "CA1", "status": "completed"}
        )
        announce = AsyncMock()
        with (
            self._worker_db(db),
            patch.object(uc_calls, "_announce_message_updated", new=announce),
            patch.object(uc_calls.app, "send_task") as send_task,
        ):
            await uc_calls._process_call_recording_url_async(
                {
                    "CallSid": "CA1",
                    "RecordingUrl": VOICEMAIL_URL,
                    "RecordingSid": "RE1",
                    "RecordingDuration": "95",
                }
            )

        await db.refresh(msg)
        data = msg.content_attributes["data"]
        assert data["call_recording_url"] == VOICEMAIL_URL
        assert data["call_recording_sid"] == "RE1"
        assert "voicemail" not in data
        assert vt._audio_source(msg) is None
        announce.assert_awaited_once()
        send_task.assert_called_once_with(
            "src.workers.tasks.uc_calls.process_call_transcription",
            args=[{"CallSid": "CA1"}],
        )

    async def test_the_announcement_carries_what_the_analysis_listener_reads(self):
        message = SimpleNamespace(
            id=7,
            carrier_id=CARRIER_ID,
            inbox_id=11,
            conversation_id=3,
            channel_type="phone_call",
            status="delivered",
            content_attributes={"data": {"voicemail": True}},
        )
        dispatcher = MagicMock(dispatch=AsyncMock())
        redis = MagicMock(aclose=AsyncMock())
        with (
            patch("src.events.dispatcher.UcEventDispatcher", return_value=dispatcher),
            patch("src.events.listeners.register_listeners"),
            patch("redis.asyncio.Redis.from_url", return_value=redis),
        ):
            await uc_calls._announce_message_updated(MagicMock(), message)

        event, payload = dispatcher.dispatch.await_args.args
        assert event.value == "unifiedchat.message.updated"
        assert payload["message_id"] == 7
        assert payload["conversation_id"] == 3
        # The analysis listener ignores an update without content attributes.
        assert payload["content_attributes"] == {"data": {"voicemail": True}}
        # The socket's per-role channel filter reads these two.
        assert payload["inbox_id"] == 11
        assert payload["channel_type"] == "phone_call"
        redis.aclose.assert_awaited_once()


class TestPrompt:
    def test_the_task_prompt_forbids_a_second_listen_task(self):
        prompt = analysis_mod._SYSTEM_PROMPT
        assert "VOICE MESSAGES AND VOICEMAILS" in prompt
        assert "Do NOT create a task to listen to" in prompt

    def test_both_prompts_say_a_safety_line_is_a_suspicion(self):
        for prompt in (
            analysis_mod._SYSTEM_PROMPT,
            analysis_mod._SUMMARY_ONLY_SYSTEM_PROMPT,
        ):
            assert "[POSSIBLE SAFETY CONCERN" in prompt
            assert "not a fact" in prompt
