"""Unit tests for CallStatusService and _message_status_for mapping."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.unifiedchat_service.calls.status import (
    CallStatusService,
    _message_status_for,
)

_MODULE = "src.services.unifiedchat_service.calls.status"


# ---------------------------------------------------------------------------
# _message_status_for — pure function tests
# ---------------------------------------------------------------------------


class TestMessageStatusFor:
    """Map Twilio call statuses to internal MessageStatus values."""

    def test_completed_returns_delivered(self):
        assert _message_status_for("completed") == "delivered"

    def test_failed_returns_failed(self):
        assert _message_status_for("failed") == "failed"

    def test_busy_returns_failed(self):
        assert _message_status_for("busy") == "failed"

    def test_no_answer_returns_failed(self):
        assert _message_status_for("no-answer") == "failed"

    def test_canceled_returns_failed(self):
        assert _message_status_for("canceled") == "failed"

    def test_initiated_returns_pending(self):
        assert _message_status_for("initiated") == "pending"

    def test_ringing_returns_pending(self):
        assert _message_status_for("ringing") == "pending"

    def test_in_progress_returns_pending(self):
        assert _message_status_for("in-progress") == "pending"

    def test_answered_returns_pending(self):
        assert _message_status_for("answered") == "pending"

    def test_unknown_status_returns_pending(self):
        assert _message_status_for("some-new-status") == "pending"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_message(
    call_sid: str = "CA123",
    carrier_id: int = 1,
    inbox_id: int = 10,
    conversation_id: int = 100,
    contact_id: int | None = 200,
    content_attributes: dict | None = None,
) -> MagicMock:
    msg = MagicMock()
    msg.id = 999
    msg.source_id = call_sid
    msg.carrier_id = carrier_id
    msg.inbox_id = inbox_id
    msg.conversation_id = conversation_id
    msg.contact_id = contact_id
    msg.content_attributes = content_attributes or {}
    msg.status = "pending"
    msg.save = AsyncMock()
    return msg


def _make_conversation(carrier_id: int = 1, inbox_id: int = 10) -> MagicMock:
    conv = MagicMock()
    conv.carrier_id = carrier_id
    conv.inbox_id = inbox_id
    return conv


def _make_contact(name: str = "John", phone: str = "+15551234") -> MagicMock:
    contact = MagicMock()
    contact.name = name
    contact.phone_number = phone
    return contact


# ---------------------------------------------------------------------------
# CallStatusService.process
# ---------------------------------------------------------------------------


class TestCallStatusProcess:
    """Test CallStatusService.process() method."""

    def _build_service(self) -> tuple[CallStatusService, AsyncMock, AsyncMock]:
        db = AsyncMock()
        db.add = MagicMock()
        dispatcher = AsyncMock()
        svc = CallStatusService(db=db, dispatcher=dispatcher)
        return svc, db, dispatcher

    @pytest.mark.asyncio
    async def test_missing_call_sid_returns_early(self):
        """Payload without CallSid → no DB query, no dispatch."""
        svc, db, dispatcher = self._build_service()

        await svc.process({"CallStatus": "completed"})

        db.exec.assert_not_called()
        dispatcher.dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_matching_message_returns_early(self):
        """CallSid present but no matching UcMessage → no dispatch."""
        svc, db, dispatcher = self._build_service()
        result_mock = MagicMock()
        result_mock.first.return_value = None
        db.exec = AsyncMock(return_value=result_mock)

        await svc.process({"CallSid": "CAnomatch", "CallStatus": "completed"})

        dispatcher.dispatch.assert_not_called()

    @pytest.mark.asyncio
    async def test_completed_call_updates_message_to_delivered(self):
        """Completed call → status=delivered, content_attributes updated."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message()
        conv = _make_conversation()
        contact = _make_contact()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find",
                new_callable=AsyncMock,
                return_value=contact,
            ),
            patch(
                f"{_MODULE}.UcInbox.find",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                f"{_MODULE}.track_call_completed",
                new_callable=AsyncMock,
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "completed",
                    "CallDuration": "45",
                    "Direction": "outbound-api",
                }
            )

        assert msg.status == "delivered"
        # The terminal status and the bill share one commit.
        db.add.assert_called_with(msg)
        db.commit.assert_awaited_once()
        msg.save.assert_not_awaited()

        attrs = msg.content_attributes
        assert attrs["data"]["status"] == "completed"
        assert attrs["data"]["call_duration"] == 45
        assert attrs["data"]["call_direction"] == "outbound"

    @pytest.mark.asyncio
    async def test_failed_call_updates_message_to_failed(self):
        """Failed call → status=failed."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message()
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "failed",
                }
            )

        assert msg.status == "failed"

    @pytest.mark.asyncio
    async def test_inbound_direction_mapped(self):
        """Direction not starting with 'outbound' → mapped to 'inbound'."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message()
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "ringing",
                    "Direction": "inbound",
                }
            )

        attrs = msg.content_attributes
        assert attrs["data"]["call_direction"] == "inbound"

    @pytest.mark.asyncio
    async def test_invalid_call_duration_ignored(self):
        """Non-numeric CallDuration → call_duration not set in attrs."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message()
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "completed",
                    "CallDuration": "not-a-number",
                }
            )

        attrs = msg.content_attributes
        assert "call_duration" not in attrs["data"]

    @pytest.mark.asyncio
    async def test_terminal_status_dispatches_inbox_updated(self):
        """Terminal statuses dispatch CALL_STATUS_UPDATED + MESSAGE_UPDATED + INBOX_UPDATED."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message()
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "completed",
                }
            )

        # Should have 3 dispatch calls: CALL_STATUS_UPDATED, MESSAGE_UPDATED, INBOX_UPDATED
        assert dispatcher.dispatch.await_count == 3
        call_args = [c.args[0].value for c in dispatcher.dispatch.await_args_list]
        assert "unifiedchat.call.status_updated" in call_args
        assert "unifiedchat.message.updated" in call_args
        assert "unifiedchat.inbox.updated" in call_args

    @pytest.mark.asyncio
    async def test_non_terminal_status_no_inbox_updated(self):
        """Non-terminal status dispatches CALL_STATUS_UPDATED + MESSAGE_UPDATED only."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message()
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "ringing",
                }
            )

        # Should have 2 dispatch calls: CALL_STATUS_UPDATED, MESSAGE_UPDATED (no INBOX_UPDATED)
        assert dispatcher.dispatch.await_count == 2
        call_args = [c.args[0].value for c in dispatcher.dispatch.await_args_list]
        assert "unifiedchat.call.status_updated" in call_args
        assert "unifiedchat.message.updated" in call_args
        assert "unifiedchat.inbox.updated" not in call_args

    @pytest.mark.asyncio
    async def test_contact_info_in_dispatch_event(self):
        """When contact exists, contact_name and contact_phone are included."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message(contact_id=200)
        conv = _make_conversation()
        contact = _make_contact(name="Alice", phone="+15559876")

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find",
                new_callable=AsyncMock,
                return_value=contact,
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "completed",
                }
            )

        # First dispatch is CALL_STATUS_UPDATED — check its event payload
        event = dispatcher.dispatch.await_args_list[0].args[1]
        assert event["contact_name"] == "Alice"
        assert event["contact_phone"] == "+15559876"

    @pytest.mark.asyncio
    async def test_no_contact_id_skips_contact_lookup(self):
        """When message has no contact_id, contact fields are None."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message(contact_id=None)
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "completed",
                }
            )

        event = dispatcher.dispatch.await_args_list[0].args[1]
        assert event["contact_name"] is None
        assert event["contact_phone"] is None

    @pytest.mark.asyncio
    async def test_preserves_existing_content_attributes(self):
        """Existing content_attributes.data fields are preserved."""
        svc, db, dispatcher = self._build_service()
        msg = _make_message(
            content_attributes={"data": {"from": "+15551111", "to": "+15552222"}}
        )
        conv = _make_conversation()

        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        with (
            patch(
                f"{_MODULE}.UcConversation.find",
                new_callable=AsyncMock,
                return_value=conv,
            ),
            patch(
                f"{_MODULE}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
            patch(
                f"{_MODULE}.UcInbox.find",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                f"{_MODULE}.track_call_completed",
                new_callable=AsyncMock,
            ),
        ):
            await svc.process(
                {
                    "CallSid": "CA123",
                    "CallStatus": "completed",
                    "CallDuration": "30",
                }
            )

        attrs = msg.content_attributes
        assert attrs["data"]["from"] == "+15551111"
        assert attrs["data"]["to"] == "+15552222"
        assert attrs["data"]["status"] == "completed"
        assert attrs["data"]["call_duration"] == 30
