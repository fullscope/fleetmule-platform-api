"""Call records keep the status a call ended with, bill once, and are not lost.

Status callbacks arrive out of order and are replayed; recording callbacks are
retried; and several of these tasks write the same message at once.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.usage_record import UsageRecord
from sqlalchemy import update
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.calls.status import CallStatusService
from src.services.unifiedchat_service.calls.transcription import (
    CallTranscriptionService,
)
from src.services.unifiedchat_service.usage_categories import (
    CATEGORY_UC_CALL_INCOMING,
)


async def _carrier(db: AsyncSession, usdot: str) -> Carrier:
    carrier = Carrier(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _inbox(db: AsyncSession, carrier: Carrier, **fields) -> UcInbox:
    inbox = UcInbox(
        name="Phones", type=UcInboxType.custom, carrier_id=carrier.id, **fields
    )
    await inbox.save(db)
    return inbox


async def _call(db: AsyncSession, inbox: UcInbox, call_sid: str, **data) -> UcMessage:
    contact = UcContact(carrier_id=inbox.carrier_id, phone_number="+15550009999")
    await contact.save(db)
    conversation = UcConversation(
        carrier_id=inbox.carrier_id,
        inbox_id=inbox.id,
        contact_id=contact.id,
        display_id=1,
    )
    await conversation.save(db)
    message = UcMessage(
        carrier_id=inbox.carrier_id,
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        contact_id=contact.id,
        source_id=call_sid,
        message_type=MessageType.incoming,
        content_type=ContentType.voice_call,
        channel_type=ChannelType.phone_call,
        status=MessageStatus.pending,
        content_attributes={
            "data": {"status": "ringing", "call_direction": "inbound", **data}
        },
    )
    await message.save(db)
    return message


def _dispatcher() -> AsyncMock:
    return AsyncMock(spec=UcEventDispatcher)


def _events(dispatcher: AsyncMock) -> list:
    return [call.args[0] for call in dispatcher.dispatch.await_args_list]


async def _call_usage(db: AsyncSession) -> int:
    rows = (
        await db.exec(
            select(UsageRecord).where(UsageRecord.category == CATEGORY_UC_CALL_INCOMING)
        )
    ).all()
    return len(rows)


def _status(call_sid: str, status: str, duration: str | None = None) -> dict:
    payload = {"CallSid": call_sid, "CallStatus": status}
    if duration:
        payload["CallDuration"] = duration
    return payload


class TestTwilioCallStatus:
    async def test_a_late_ringing_does_not_reopen_a_completed_call(
        self, db: AsyncSession
    ):
        inbox = await _inbox(db, await _carrier(db, "10871001"))
        message = await _call(db, inbox, "CA1")
        service = CallStatusService(db=db, dispatcher=_dispatcher())

        await service.process(_status("CA1", "completed", "30"))
        await service.process(_status("CA1", "ringing"))

        await db.refresh(message)
        assert message.status == MessageStatus.delivered
        assert message.content_attributes["data"]["status"] == "completed"
        assert message.content_attributes["data"]["call_duration"] == 30

    async def test_a_replayed_completed_bills_the_call_once(self, db: AsyncSession):
        inbox = await _inbox(db, await _carrier(db, "10871002"))
        await _call(db, inbox, "CA2")
        service = CallStatusService(db=db, dispatcher=_dispatcher())

        await service.process(_status("CA2", "completed", "45"))
        await service.process(_status("CA2", "completed", "45"))

        assert await _call_usage(db) == 1

    async def test_the_status_write_keeps_what_another_task_wrote_meanwhile(
        self, db: AsyncSession
    ):
        inbox = await _inbox(db, await _carrier(db, "10871003"))
        message = await _call(db, inbox, "CA3")
        # The recording callback commits from its own worker while this one
        # already holds the message. A table-level statement, so this session's
        # copy of the row is left as it was — as another worker's commit would.
        await db.exec(
            update(UcMessage.__table__)
            .where(UcMessage.__table__.c.id == message.id)
            .values(
                content_attributes={
                    "data": {
                        "status": "ringing",
                        "call_direction": "inbound",
                        "call_recording_url": "https://api.twilio.com/rec/RE1",
                    }
                }
            )
        )

        await CallStatusService(db=db, dispatcher=_dispatcher()).process(
            _status("CA3", "in-progress")
        )

        await db.refresh(message)
        data = message.content_attributes["data"]
        assert data["status"] == "in-progress"
        assert data["call_recording_url"] == "https://api.twilio.com/rec/RE1"


@asynccontextmanager
async def _worker_db(db: AsyncSession):
    yield db, MagicMock()


class TestTranscriptionIsRequestedOnce:
    async def test_a_replayed_recording_callback_queues_one_transcript(
        self, db: AsyncSession
    ):
        from src.workers.tasks import uc_calls

        inbox = await _inbox(db, await _carrier(db, "10871031"))
        message = await _call(db, inbox, "CA31")
        callback = {
            "CallSid": "CA31",
            "RecordingUrl": "https://api.twilio.com/rec/RE31",
            "RecordingSid": "RE31",
            "RecordingDuration": "20",
        }

        with (
            patch.object(uc_calls, "get_async_db_with_factory", lambda: _worker_db(db)),
            patch.object(uc_calls, "_announce_message_updated", AsyncMock()),
            patch.object(uc_calls.app, "send_task") as send_task,
        ):
            await uc_calls._process_call_recording_url_async(callback)
            # The queued task claimed the recording.
            await db.refresh(message)
            attrs = dict(message.content_attributes)
            attrs["data"] = {
                **attrs["data"],
                "transcript": {"status": "processing", "recording_sid": "RE31"},
            }
            message.content_attributes = attrs
            await message.save(db)

            await uc_calls._process_call_recording_url_async(callback)

        assert send_task.call_count == 1

    async def test_the_worker_skips_a_recording_it_already_sent(self, db: AsyncSession):
        from src.services.unifiedchat_service.calls import transcription

        inbox = await _inbox(db, await _carrier(db, "10871032"))
        await _call(
            db,
            inbox,
            "CA32",
            call_recording_sid="RE32",
            transcript={"status": "ready", "recording_sid": "RE32"},
        )

        with patch.object(
            transcription, "build_twilio_client_for_inbox", return_value=None
        ) as build:
            await CallTranscriptionService(db=db, dispatcher=_dispatcher()).process(
                {"CallSid": "CA32"}
            )
            build.assert_not_called()

            # The operator's regenerate goes through.
            with pytest.raises(RuntimeError):
                await CallTranscriptionService(db=db, dispatcher=_dispatcher()).process(
                    {"CallSid": "CA32", "force": True}
                )
            build.assert_called_once()
