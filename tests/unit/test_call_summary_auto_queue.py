"""ENG-1183: every recorded call is summarised once its transcript lands.

The inbox shows the summary under the call bubble, labelled by its headline,
without anyone asking for it. These cover when the summary task is queued, the
headline it carries, and that both providers' transcript services queue it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fleetmule_core.models.uc_message import UcMessage
from pydantic_ai.models.test import TestModel

from src.services.unifiedchat_service.calls import summary, summary_service
from src.services.unifiedchat_service.calls import transcription as twilio_transcription
from src.services.unifiedchat_service.calls.transcription import (
    CallTranscriptCompletedService,
    _Participant,
)
from src.services.unifiedchat_service.ringcentral_calls import (
    transcription as rc_transcription,
)
from src.services.unifiedchat_service.ringcentral_calls.transcription import (
    RingCentralTranscriptionService,
)
from src.workers.celery_app import app as celery_app


def _message(data: dict, source_id: str = "CA123") -> UcMessage:
    return UcMessage(
        id=7,
        conversation_id=11,
        inbox_id=3,
        carrier_id=5,
        source_id=source_id,
        content_attributes={"data": data},
    )


@pytest.fixture()
def sent(monkeypatch):
    calls: list[tuple[str, list]] = []
    monkeypatch.setattr(
        celery_app,
        "send_task",
        lambda name, args=None, **kw: calls.append((name, args)),
    )
    return calls


class TestQueueSummaryForTranscript:
    def test_queues_the_summary_task_for_a_ready_transcript(self, sent):
        message = _message({"transcript": {"status": "ready", "dialogue": "A: hi"}})

        assert summary_service.queue_summary_for_transcript(message) is True
        assert sent == [
            (
                "src.workers.tasks.uc_calls.process_call_summary",
                [{"CallSid": "CA123"}],
            )
        ]

    @pytest.mark.parametrize(
        "data",
        [
            {"transcript": {"status": "processing"}},
            {"transcript": {"status": "failed", "dialogue": "A: hi"}},
            # Nobody spoke: nothing to summarise, and the inbox shows no link.
            {"transcript": {"status": "ready", "dialogue": "  "}},
            {"transcript": {"status": "ready"}},
            {},
        ],
    )
    def test_nothing_is_queued_without_dialogue(self, sent, data):
        assert summary_service.queue_summary_for_transcript(_message(data)) is False
        assert sent == []

    @pytest.mark.parametrize("status", ["ready", "processing"])
    def test_a_summary_on_file_or_in_flight_is_not_paid_for_twice(self, sent, status):
        message = _message(
            {
                "transcript": {"status": "ready", "dialogue": "A: hi"},
                "summary": {"status": status, "summary": "Old."},
            }
        )

        assert summary_service.queue_summary_for_transcript(message) is False
        assert sent == []

    def test_a_failed_summary_is_tried_again_on_a_new_transcript(self, sent):
        message = _message(
            {
                "transcript": {"status": "ready", "dialogue": "A: hi"},
                "summary": {"status": "failed", "error": "boom"},
            }
        )

        assert summary_service.queue_summary_for_transcript(message) is True
        assert len(sent) == 1

    def test_an_enqueue_failure_is_swallowed(self, monkeypatch):
        def _down(*_a, **_kw):
            raise ConnectionError("broker down")

        monkeypatch.setattr(celery_app, "send_task", _down)
        message = _message({"transcript": {"status": "ready", "dialogue": "A: hi"}})

        assert summary_service.queue_summary_for_transcript(message) is False


class TestSummaryHeadline:
    @pytest.mark.asyncio
    async def test_the_blob_carries_the_trimmed_headline(self, monkeypatch):
        model = TestModel(
            custom_output_args={
                "headline": "  Road test set for Monday ",
                "summary": " The driver agreed to a Monday road test. ",
                "key_points": ["Monday 9am"],
                "suggested_actions": [],
            }
        )
        monkeypatch.setattr(summary, "profile_model", lambda *a, **kw: model)
        monkeypatch.setattr(
            summary, "get_settings", lambda: SimpleNamespace(GOOGLE_API_KEY="g")
        )
        summary._create_summary_agent.cache_clear()
        try:
            blob, _ = await summary.summarise_dialogue("Speaker 1: Monday works.")
        finally:
            summary._create_summary_agent.cache_clear()

        assert blob["status"] == "ready"
        assert blob["headline"] == "Road test set for Monday"
        assert blob["summary"] == "The driver agreed to a Monday road test."
        assert blob["key_points"] == ["Monday 9am"]


class _Dispatcher:
    def __init__(self) -> None:
        self.dispatch = AsyncMock()


@pytest.fixture()
def queued(monkeypatch):
    """Record the messages each transcript service hands to the summary queue."""
    seen: list[dict] = []

    def _record(message):
        seen.append(dict(message.content_attributes["data"]["transcript"]))
        return True

    monkeypatch.setattr(twilio_transcription, "queue_summary_for_transcript", _record)
    monkeypatch.setattr(rc_transcription, "queue_summary_for_transcript", _record)
    monkeypatch.setattr(UcMessage, "save", AsyncMock())
    return seen


def _participants(monkeypatch):
    monkeypatch.setattr(
        twilio_transcription.CallTranscriptionService,
        "_participant_identities",
        AsyncMock(
            return_value=(
                _Participant(name="Dan Driver", phone="+15550001111"),
                _Participant(name="Ops", phone="+15550002222"),
            )
        ),
    )


class TestTranscriptServicesQueueTheSummary:
    @pytest.mark.asyncio
    async def test_twilio_completion_queues_after_saving_the_dialogue(
        self, monkeypatch, queued
    ):
        message = _message(
            {
                "call_direction": "outbound",
                "transcript": {"status": "processing", "twilio_transcript_sid": "GT1"},
            }
        )
        inbox = SimpleNamespace(id=3)
        sentences = [
            SimpleNamespace(media_channel=1, start_time=0.0, transcript="Hello Dan."),
            SimpleNamespace(media_channel=2, start_time=1.0, transcript="Hi there."),
        ]
        client = SimpleNamespace(
            intelligence=SimpleNamespace(
                v2=SimpleNamespace(
                    transcripts=lambda _sid: SimpleNamespace(
                        sentences=SimpleNamespace(list=lambda: sentences)
                    )
                )
            )
        )
        monkeypatch.setattr(
            twilio_transcription.UcInbox, "find", AsyncMock(return_value=inbox)
        )
        monkeypatch.setattr(
            twilio_transcription,
            "resolve_transport_inbox",
            AsyncMock(return_value=inbox),
        )
        monkeypatch.setattr(
            twilio_transcription, "build_twilio_client_for_inbox", lambda _i: client
        )
        monkeypatch.setattr(
            twilio_transcription, "track_call_transcription", AsyncMock()
        )
        _participants(monkeypatch)

        service = CallTranscriptCompletedService(
            db=AsyncMock(), dispatcher=_Dispatcher()
        )
        monkeypatch.setattr(
            service, "_find_by_call_sid", AsyncMock(return_value=message)
        )

        await service.process({"TranscriptSid": "GT1", "CustomerKey": "CA123"})

        assert len(queued) == 1
        assert queued[0]["status"] == "ready"
        assert "Hello Dan." in queued[0]["dialogue"]

    @pytest.mark.asyncio
    async def test_ringcentral_transcription_queues_after_saving_the_dialogue(
        self, monkeypatch, queued
    ):
        message = _message(
            {"recording_url": "https://media.ringcentral.com/x"}, source_id="s-1"
        )
        monkeypatch.setattr(
            rc_transcription,
            "get_ringcentral_service_for_inbox",
            lambda _i: SimpleNamespace(
                fetch_recording_media=AsyncMock(return_value=b"")
            ),
        )
        monkeypatch.setattr(
            rc_transcription,
            "transcribe_audio",
            AsyncMock(return_value=("Ops: Hello Dan.", {})),
        )
        monkeypatch.setattr(rc_transcription, "track_call_transcription", AsyncMock())
        _participants(monkeypatch)

        service = RingCentralTranscriptionService(
            db=AsyncMock(), inbox=SimpleNamespace(id=3), dispatcher=_Dispatcher()
        )
        monkeypatch.setattr(service, "_find_message", AsyncMock(return_value=message))

        await service.process({"CallSid": "s-1"})

        assert len(queued) == 1
        assert queued[0]["status"] == "ready"
        assert queued[0]["dialogue"] == "Ops: Hello Dan."
