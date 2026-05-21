"""Unit tests for ConversationSummaryService.

Mocks the LLM helper (``summarise_conversation``) so we exercise the
service's persistence + significance gating without making a network
call. Mocks the DB session so we don't need a real engine.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.unifiedchat_service.conversation import summary_service as svc_mod
from src.services.unifiedchat_service.conversation.summary import (
    ConversationSummaryOutput,
)
from src.services.unifiedchat_service.conversation.summary_service import (
    CONVERSATION_SUMMARY_ACTIVITY_TYPE,
    ConversationSummaryService,
)

pytestmark = pytest.mark.asyncio


def _make_message(
    *,
    msg_id: int = 1,
    content: str = "hello",
    message_type: str = "incoming",
    content_type: str = "text",
    channel_type: str = "sms",
    content_attributes: dict | None = None,
) -> MagicMock:
    m = MagicMock()
    m.id = msg_id
    m.content = content
    m.message_type = message_type
    m.content_type = content_type
    m.channel_type = channel_type
    m.content_attributes = content_attributes or {}
    m.sender_name = None
    m.created_at = datetime(2026, 5, 20, 12, 0, tzinfo=UTC)
    return m


def _make_service(
    *,
    conversation=None,
    contact=None,
    driver=None,
    messages: list | None = None,
    prior_activity=None,
) -> tuple[ConversationSummaryService, MagicMock]:
    db = AsyncMock()
    dispatcher = AsyncMock()
    dispatcher.dispatch = AsyncMock()
    service = ConversationSummaryService(db=db, dispatcher=dispatcher)

    # The service calls ``UcConversation.find``, ``UcContact.find``,
    # ``Driver.find``, ``db.exec(...).all()`` for messages, and
    # ``db.exec(...).first()`` for the prior summary. The test injects
    # all of these via patches on the imported module attributes.
    return service, db


@pytest.fixture
def patched_models():
    """Patch the model lookups + LLM helper used by the service."""
    with (
        patch.object(svc_mod, "UcConversation") as MConv,
        patch.object(svc_mod, "UcContact") as MContact,
        patch.object(svc_mod, "Driver") as MDriver,
        patch.object(svc_mod, "summarise_conversation") as MSummarise,
        patch.object(svc_mod, "track_conversation_summary_tokens") as MTrack,
    ):
        MConv.find = AsyncMock()
        MContact.find = AsyncMock()
        MDriver.find = AsyncMock()
        MSummarise.return_value = None  # tests configure per-case
        MTrack.return_value = None
        yield {
            "UcConversation": MConv,
            "UcContact": MContact,
            "Driver": MDriver,
            "summarise_conversation": MSummarise,
            "track_conversation_summary_tokens": MTrack,
        }


def _make_conversation(
    *, conv_id: int = 100, carrier_id: int = 5, contact_id: int = 20
) -> MagicMock:
    conv = MagicMock()
    conv.id = conv_id
    conv.carrier_id = carrier_id
    conv.contact_id = contact_id
    conv.inbox_id = 30
    return conv


def _make_contact(driver_id: int | None = 42) -> MagicMock:
    c = MagicMock()
    c.driver_id = driver_id
    c.name = "Test Contact"
    return c


def _make_driver(driver_id: int = 42) -> MagicMock:
    d = MagicMock()
    d.id = driver_id
    d.first_name = "Jane"
    d.last_name = "Doe"
    return d


def _stub_messages_query(db: AsyncMock, messages: list) -> None:
    """Make ``db.exec`` return an object whose ``.all()`` returns messages,
    newest first (the service reverses it)."""
    result = MagicMock()
    # Service calls ``select(...).order_by(desc(...))`` so newest is first.
    result.all = MagicMock(return_value=list(reversed(messages)))
    db.exec = AsyncMock(return_value=result)


def _stub_prior_summary_query(
    db: AsyncMock, messages: list, prior_summary=None
) -> None:
    """Stub the two ``db.exec`` calls: messages then prior-summary lookup."""
    msg_result = MagicMock()
    msg_result.all = MagicMock(return_value=list(reversed(messages)))

    prior_result = MagicMock()
    prior_result.first = MagicMock(return_value=prior_summary)

    db.exec = AsyncMock(side_effect=[msg_result, prior_result])


class TestConversationSummarySkipPaths:
    async def test_skips_when_contact_has_no_driver_link(self, patched_models):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact(driver_id=None)

        await service.process({"conversation_id": 100, "message_id": 1})

        patched_models["summarise_conversation"].assert_not_awaited()

    async def test_skips_when_conversation_not_found(self, patched_models):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = None

        await service.process({"conversation_id": 100, "message_id": 1})

        patched_models["UcContact"].find.assert_not_awaited()
        patched_models["summarise_conversation"].assert_not_awaited()

    async def test_skips_when_driver_missing(self, patched_models):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = None

        await service.process({"conversation_id": 100, "message_id": 1})

        patched_models["summarise_conversation"].assert_not_awaited()

    async def test_skips_when_no_messages_in_conversation(self, patched_models):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = _make_driver()
        _stub_messages_query(db, [])

        await service.process({"conversation_id": 100, "message_id": 1})

        patched_models["summarise_conversation"].assert_not_awaited()

    async def test_skips_voice_call_trigger_without_ready_transcript(
        self, patched_models
    ):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = _make_driver()

        msg = _make_message(
            msg_id=7,
            content_type="voice_call",
            channel_type="phone_call",
            content_attributes={"data": {"transcript": {"status": "queued"}}},
        )
        _stub_messages_query(db, [msg])

        await service.process({"conversation_id": 100, "message_id": 7})

        patched_models["summarise_conversation"].assert_not_awaited()

    async def test_skips_when_trigger_is_activity_marker(self, patched_models):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = _make_driver()

        msg = _make_message(msg_id=8, message_type="activity")
        _stub_messages_query(db, [msg])

        await service.process({"conversation_id": 100, "message_id": 8})

        patched_models["summarise_conversation"].assert_not_awaited()


class TestConversationSummarySignificance:
    async def test_writes_activity_when_significant(self, patched_models):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = _make_driver()

        msgs = [
            _make_message(msg_id=1, content="hi"),
            _make_message(
                msg_id=2,
                content="Can we reschedule the road test to Friday?",
            ),
        ]
        _stub_prior_summary_query(db, msgs, prior_summary=None)

        patched_models["summarise_conversation"].return_value = (
            ConversationSummaryOutput(
                is_significant=True,
                summary="Driver requested rescheduling road test to Friday.",
                topics=["scheduling"],
            ),
            {
                "input_tokens": 100,
                "output_tokens": 50,
                "model_spec": "gemini-2.5-flash",
            },
        )

        saved_activities: list = []

        async def _capture_save(self, *_args, **_kwargs):  # noqa: ANN001
            # The service relies on activity.id after save(); assign one
            # so the dispatch payload includes a real value.
            self.id = 999
            saved_activities.append(self)
            return self

        with patch.object(svc_mod.CandidateActivity, "save", _capture_save):
            await service.process({"conversation_id": 100, "trigger_message_id": 2})

        assert len(saved_activities) == 1
        saved = saved_activities[0]
        assert saved.driver_id == 42
        assert saved.type == CONVERSATION_SUMMARY_ACTIVITY_TYPE
        assert "Friday" in saved.description
        assert saved.metadata_["conversation_id"] == 100
        assert saved.metadata_["message_id"] == 2
        assert saved.metadata_["channel_type"] == "sms"
        assert "scheduling" in saved.metadata_["topics"]

        patched_models["track_conversation_summary_tokens"].assert_awaited_once()
        # CONVERSATION_UPDATED with summary_added=True must fire so the WS
        # invalidates the driver/candidate detail query on the frontend.
        service.dispatcher.dispatch.assert_awaited_once()
        evt_type, evt_payload = service.dispatcher.dispatch.await_args.args
        assert evt_payload["summary_added"] is True
        assert evt_payload["driver_id"] == 42

    async def test_skips_write_when_not_significant_but_still_tracks_usage(
        self, patched_models
    ):
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = _make_driver()

        msgs = [
            _make_message(msg_id=1, content="hi"),
            _make_message(msg_id=2, content="hello"),
        ]
        _stub_prior_summary_query(db, msgs, prior_summary=None)

        patched_models["summarise_conversation"].return_value = (
            ConversationSummaryOutput(
                is_significant=False,
                summary=None,
                reason_skipped="only a greeting",
            ),
            {"input_tokens": 50, "output_tokens": 5, "model_spec": "gemini-2.5-flash"},
        )

        saved_activities: list = []

        async def _capture_save(self, *_args, **_kwargs):  # noqa: ANN001
            saved_activities.append(self)
            return self

        with patch.object(svc_mod.CandidateActivity, "save", _capture_save):
            await service.process({"conversation_id": 100, "trigger_message_id": 2})

        assert saved_activities == []
        patched_models["track_conversation_summary_tokens"].assert_awaited_once()
        service.dispatcher.dispatch.assert_not_awaited()

    async def test_uses_prior_summary_as_baseline(self, patched_models):
        """The latest prior CandidateActivity.description must be passed to the LLM."""
        service, db = _make_service()
        patched_models["UcConversation"].find.return_value = _make_conversation()
        patched_models["UcContact"].find.return_value = _make_contact()
        patched_models["Driver"].find.return_value = _make_driver()

        msgs = [_make_message(msg_id=1, content="anything")]
        prior = MagicMock()
        prior.description = "Driver agreed to a road test on Thursday."
        _stub_prior_summary_query(db, msgs, prior_summary=prior)

        patched_models["summarise_conversation"].return_value = (
            ConversationSummaryOutput(is_significant=False, reason_skipped="ack"),
            {"input_tokens": 1, "output_tokens": 1, "model_spec": "gemini-2.5-flash"},
        )

        await service.process({"conversation_id": 100, "trigger_message_id": 1})

        prior_arg = patched_models["summarise_conversation"].await_args.kwargs[
            "prior_summary"
        ]
        assert prior_arg == "Driver agreed to a road test on Thursday."
