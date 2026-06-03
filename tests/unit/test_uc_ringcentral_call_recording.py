"""Unit tests for RingCentral call-recording extraction on telephony events.

RingCentral rejects a standalone ``account/~/recording`` event filter, so the
recording id rides along on the ``telephony/sessions`` event's party
``recordings`` array. ``RingCentralCallStatusService`` is responsible for
pulling it off the terminal event, building the media URL, and handing it to
``RingCentralRecordingService`` (which attaches the URL + auto-enqueues
transcription). These tests cover that wiring — the piece that was previously
missing entirely, so recordings/transcription never fired.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.unifiedchat_service.ringcentral_calls.incoming import (
    RingCentralCallStatusService,
    _extract_recording_id,
)

_INCOMING = "src.services.unifiedchat_service.ringcentral_calls.incoming"
_PROVIDERS = "src.services.unifiedchat_service.providers"
_RECORDING = "src.services.unifiedchat_service.ringcentral_calls.recording"


def _make_message(session_id: str = "s-1", data: dict | None = None) -> MagicMock:
    msg = MagicMock()
    msg.id = 999
    msg.source_id = session_id
    msg.carrier_id = 1
    msg.inbox_id = 10
    msg.conversation_id = 100
    msg.contact_id = 200
    msg.content_attributes = {"data": {"call_direction": "inbound", **(data or {})}}
    msg.status = "pending"
    msg.save = AsyncMock()
    return msg


def _telephony_payload(
    session_id: str = "s-1",
    status_code: str = "Disconnected",
    recording_id: str | None = "rec-123",
) -> dict:
    party: dict = {
        "id": "p-1",
        "direction": "Inbound",
        "status": {"code": status_code},
    }
    if recording_id is not None:
        party["recordings"] = [{"id": recording_id, "active": False}]
    return {"body": {"telephonySessionId": session_id, "parties": [party]}}


def _build_service() -> tuple[
    RingCentralCallStatusService, AsyncMock, AsyncMock, MagicMock
]:
    db = AsyncMock()
    dispatcher = AsyncMock()
    inbox = MagicMock()
    inbox.id = 10
    svc = RingCentralCallStatusService(db=db, dispatcher=dispatcher, inbox=inbox)
    return svc, db, dispatcher, inbox


# ---------------------------------------------------------------------------
# _extract_recording_id — pure function
# ---------------------------------------------------------------------------


class TestExtractRecordingId:
    def test_finds_recording_on_party(self):
        parties = [{"id": "p-1", "recordings": [{"id": "rec-9", "active": True}]}]
        assert _extract_recording_id(parties) == "rec-9"

    def test_scans_all_parties(self):
        parties = [
            {"id": "p-1"},
            {"id": "p-2", "recordings": [{"id": "rec-2"}]},
        ]
        assert _extract_recording_id(parties) == "rec-2"

    def test_no_recordings_returns_empty(self):
        assert _extract_recording_id([{"id": "p-1"}]) == ""

    def test_ignores_non_dict_entries(self):
        assert _extract_recording_id(["nope", {"recordings": []}]) == ""


# ---------------------------------------------------------------------------
# RingCentralCallStatusService.process — recording handoff
# ---------------------------------------------------------------------------


class TestRecordingHandoff:
    @pytest.mark.asyncio
    async def test_terminal_event_with_recording_hands_off(self):
        """Disconnected event + recording id → recording service invoked with
        a synthesized payload carrying the constructed content URI."""
        svc, db, dispatcher, inbox = _build_service()
        msg = _make_message()
        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        rc_service = MagicMock()
        rc_service.recording_content_uri.return_value = (
            "https://media.rc/rec-123/content"
        )
        recording_instance = MagicMock()
        recording_instance.process = AsyncMock()
        recording_cls = MagicMock(return_value=recording_instance)

        with (
            patch(
                f"{_INCOMING}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
            patch(
                f"{_PROVIDERS}.get_ringcentral_service_for_inbox",
                return_value=rc_service,
            ),
            patch(f"{_RECORDING}.RingCentralRecordingService", recording_cls),
        ):
            await svc.process(_telephony_payload())

        rc_service.recording_content_uri.assert_called_once_with("rec-123")
        recording_instance.process.assert_awaited_once()
        handed = recording_instance.process.await_args.args[0]
        assert handed["body"]["telephonySessionId"] == "s-1"
        assert handed["body"]["recordingId"] == "rec-123"
        assert handed["body"]["contentUri"] == "https://media.rc/rec-123/content"

    @pytest.mark.asyncio
    async def test_already_attached_recording_is_not_reprocessed(self):
        """Redelivered event when recording_url already set → no handoff (dedupe)."""
        svc, db, dispatcher, inbox = _build_service()
        msg = _make_message(data={"status": "completed", "recording_url": "https://x"})
        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        recording_cls = MagicMock()
        with (
            patch(
                f"{_INCOMING}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
            patch(f"{_RECORDING}.RingCentralRecordingService", recording_cls),
        ):
            await svc.process(_telephony_payload())

        recording_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_terminal_event_does_not_hand_off(self):
        """Recording id present but call still answered → wait, no handoff yet."""
        svc, db, dispatcher, inbox = _build_service()
        msg = _make_message(data={"status": "ringing"})
        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec = AsyncMock(return_value=result_mock)

        recording_cls = MagicMock()
        with (
            patch(
                f"{_INCOMING}.UcContact.find", new_callable=AsyncMock, return_value=None
            ),
            patch(f"{_RECORDING}.RingCentralRecordingService", recording_cls),
        ):
            await svc.process(_telephony_payload(status_code="Answered"))

        recording_cls.assert_not_called()
