"""An inbound message stored but never finished is finished by the sweep.

Finishing — billing, then the events the Inbox and the AI listeners consume —
normally falls to the provider's next delivery of the message. When none comes
(RingCentral SMS runs inside its webhook; Celery gives up after its retries),
``finish_pending_ingests`` finishes it from what the message recorded.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from functools import partial
from unittest.mock import AsyncMock, patch

import pytest
import sqlalchemy as sa
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.usage_record import UsageRecord
from sqlmodel import select

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service import ingest_recovery
from src.services.unifiedchat_service.email.incoming import IncomingEmailService
from src.services.unifiedchat_service.ingest_completion import PENDING_KEY
from src.services.unifiedchat_service.ingest_recovery import pending_message_ids
from src.services.unifiedchat_service.ringcentral_sms import (
    incoming as rc_incoming,
)
from src.services.unifiedchat_service.ringcentral_sms.incoming import (
    RingCentralSmsIncomingService,
)
from src.services.unifiedchat_service.sms.incoming import SmsIncomingMessageService
from src.services.unifiedchat_service.telegram.incoming import (
    TelegramIncomingMessageService,
)
from src.services.unifiedchat_service.usage_categories import (
    CATEGORY_UC_EMAIL_INCOMING,
    CATEGORY_UC_SMS_INCOMING,
)
from src.workers.tasks import uc_ingest_recovery


def _dispatcher(*, fail_first: bool = False) -> AsyncMock:
    dispatcher = AsyncMock(spec=UcEventDispatcher)
    if fail_first:
        calls = {"n": 0}

        async def dispatch(*_args, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("broker went away")

        dispatcher.dispatch.side_effect = dispatch
    return dispatcher


def _created(dispatcher: AsyncMock) -> int:
    return [c.args[0] for c in dispatcher.dispatch.await_args_list].count(
        UcEventType.MESSAGE_CREATED
    )


def _twilio(db, inbox, dispatcher):
    service = SmsIncomingMessageService(db=db, inbox=inbox, dispatcher=dispatcher)
    payload = {"MessageSid": "SM1", "From": "+15550001111", "Body": "loaded"}
    return service.process(payload)


def _ringcentral(db, inbox, dispatcher):
    service = RingCentralSmsIncomingService(db=db, inbox=inbox, dispatcher=dispatcher)
    body = {
        "id": 701,
        "direction": "Inbound",
        "from": {"phoneNumber": "+15550002222"},
        "to": [{"phoneNumber": "+15559990000"}],
        "subject": "on my way",
    }
    return service.process({"body": body})


def _telegram(db, inbox, dispatcher):
    service = TelegramIncomingMessageService(
        db=db,
        chat_id="-100500",
        chat_type="supergroup",
        chat_title="Dispatch group",
        inbox=inbox,
        dispatcher=dispatcher,
    )
    return service.process(
        {
            "message_id": 31,
            "from": {"id": 905, "first_name": "Sam", "username": "sam"},
            "chat": {"id": -100500, "type": "supergroup", "title": "Dispatch group"},
            "text": "at the gate",
        }
    )


def _email(db, inbox, dispatcher):
    service = IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher)
    return service.process(
        {
            "from_address": "broker@shipper.com",
            "message_id": "<m1@shipper.com>",
            "subject": "Load 42",
            "body_text": "Ready at 3.",
        }
    )


CHANNELS = {
    "twilio_sms": (_twilio, CATEGORY_UC_SMS_INCOMING),
    "rc_sms": (_ringcentral, CATEGORY_UC_SMS_INCOMING),
    "telegram": (_telegram, None),
    "email": (_email, CATEGORY_UC_EMAIL_INCOMING),
}


@pytest.fixture
def no_resume_queue():
    """RingCentral queues a resume when finishing fails; record it instead."""
    queued: list[int] = []
    with patch.object(rc_incoming, "_queue_resume", side_effect=queued.append):
        yield queued


async def _world(session) -> int:
    async with session() as db:
        carrier = Carrier(
            name="Recovery Co", usdot_number="10879001", driver_count=0, vehicle_count=0
        )
        await carrier.save(db)
        # The platform's own number, so an inbound SMS is billed.
        inbox = UcInbox(name="Ops", type=UcInboxType.custom, carrier_id=carrier.id)
        await inbox.save(db)
        return inbox.id


async def _store_unannounced(session, ingest) -> int:
    """Store a message whose delivery dies before announcing it."""
    inbox_id = await _world(session)
    async with session() as db:
        inbox = await db.get(UcInbox, inbox_id)
        try:
            await ingest(db, inbox, _dispatcher(fail_first=True))
        except RuntimeError:
            await db.rollback()
    async with session() as db:
        [message] = (await db.exec(select(UcMessage))).all()
        assert PENDING_KEY in message.content_attributes
        return message.id


async def _age(session, message_id: int, by: timedelta) -> None:
    async with session() as db:
        await db.exec(
            sa.update(UcMessage)
            .where(UcMessage.id == message_id)
            .values(created_at=datetime.now(UTC) - by)
        )
        await db.commit()


@asynccontextmanager
async def _sweeping(session, dispatcher):
    @asynccontextmanager
    async def dispatching():
        async with session() as db:
            yield db, dispatcher

    with patch.object(uc_ingest_recovery, "_dispatching", dispatching):
        yield


async def _usage(session, category: str) -> int:
    async with session() as db:
        rows = await db.exec(
            select(UsageRecord).where(UsageRecord.category == category)
        )
        return len(rows.all())


class TestTheSweepFinishesWhatWasLeft:
    @pytest.mark.parametrize("channel", sorted(CHANNELS))
    async def test_a_stored_unannounced_message_is_finished_once(
        self, committing_db, no_resume_queue, channel
    ):
        ingest, category = CHANNELS[channel]
        message_id = await _store_unannounced(committing_db, ingest)
        await _age(committing_db, message_id, timedelta(minutes=5))
        dispatcher = _dispatcher()

        async with _sweeping(committing_db, dispatcher):
            first = await uc_ingest_recovery._sweep()
            second = await uc_ingest_recovery._sweep()

        assert first == {"found": 1, "resumed": 1, "failed": 0}
        assert second == {"found": 0, "resumed": 0, "failed": 0}
        assert _created(dispatcher) == 1
        if category is not None:
            assert await _usage(committing_db, category) == 1
        async with committing_db() as db:
            message = await db.get(UcMessage, message_id)
            assert PENDING_KEY not in message.content_attributes

    async def test_a_finished_message_is_left_alone(self, committing_db):
        inbox_id = await _world(committing_db)
        async with committing_db() as db:
            await _twilio(db, await db.get(UcInbox, inbox_id), _dispatcher())
        async with committing_db() as db:
            [message] = (await db.exec(select(UcMessage))).all()
        await _age(committing_db, message.id, timedelta(minutes=5))
        dispatcher = _dispatcher()

        async with _sweeping(committing_db, dispatcher):
            summary = await uc_ingest_recovery._sweep()

        assert summary["found"] == 0
        dispatcher.dispatch.assert_not_awaited()
        assert await _usage(committing_db, CATEGORY_UC_SMS_INCOMING) == 1

    async def test_only_messages_inside_the_window_are_picked(self, committing_db):
        message_id = await _store_unannounced(committing_db, _twilio)
        now = datetime.now(UTC)

        async with committing_db() as db:
            # Just stored: its own delivery may still be finishing it.
            assert await pending_message_ids(db, now=now) == []
            assert await pending_message_ids(db, now=now + timedelta(minutes=3)) == [
                message_id
            ]
            # Hours on, a reaction would be stale.
            assert await pending_message_ids(db, now=now + timedelta(hours=3)) == []

    async def test_the_window_ends_two_hours_back(self, committing_db):
        message_id = await _store_unannounced(committing_db, _twilio)

        await _age(committing_db, message_id, timedelta(hours=1))
        async with committing_db() as db:
            assert await pending_message_ids(db, now=datetime.now(UTC)) == [message_id]

        await _age(committing_db, message_id, timedelta(hours=3))
        async with committing_db() as db:
            assert await pending_message_ids(db, now=datetime.now(UTC)) == []

    async def test_a_batch_is_bounded(self, committing_db):
        inbox_id = await _world(committing_db)
        ids = []
        for sid in ("SM1", "SM2"):
            async with committing_db() as db:
                service = SmsIncomingMessageService(
                    db=db,
                    inbox=await db.get(UcInbox, inbox_id),
                    dispatcher=_dispatcher(fail_first=True),
                )
                try:
                    await service.process(
                        {"MessageSid": sid, "From": "+15550001111", "Body": sid}
                    )
                except RuntimeError:
                    await db.rollback()
            async with committing_db() as db:
                [message_id] = (
                    await db.exec(
                        select(UcMessage.id).where(UcMessage.source_id == sid)
                    )
                ).all()
            await _age(committing_db, message_id, timedelta(minutes=5))
            ids.append(message_id)
        one_at_a_time = partial(pending_message_ids, limit=1)

        async def still_pending() -> list[int]:
            async with committing_db() as db:
                rows = await db.exec(select(UcMessage).order_by(UcMessage.id))
                return [m.id for m in rows.all() if PENDING_KEY in m.content_attributes]

        with patch.object(ingest_recovery, "pending_message_ids", one_at_a_time):
            async with _sweeping(committing_db, _dispatcher()):
                first = await uc_ingest_recovery._sweep()
                after_first = await still_pending()
                second = await uc_ingest_recovery._sweep()

        assert first == {"found": 1, "resumed": 1, "failed": 0}
        # Oldest first; the other waits for the next run.
        assert after_first == [ids[1]]
        assert second == {"found": 1, "resumed": 1, "failed": 0}
        assert await still_pending() == []


async def _break(session, message_id: int, how: str) -> None:
    async with session() as db:
        message = await db.get(UcMessage, message_id)
        if how == "unknown_kind":
            attrs = dict(message.content_attributes)
            pending = dict(attrs[PENDING_KEY])
            pending["resume"] = {**pending["resume"], "kind": "carrier_pigeon"}
            attrs[PENDING_KEY] = pending
            message.content_attributes = attrs
        elif how == "contact_gone":
            message.contact_id = None
        elif how == "conversation_gone":
            message.conversation_id = 999_999
        elif how == "inbox_gone":
            message.inbox_id = 999_999
        db.add(message)
        await db.commit()


class TestAMessageNothingCanFinish:
    @pytest.mark.parametrize(
        "how", ["unknown_kind", "contact_gone", "conversation_gone", "inbox_gone"]
    )
    async def test_stops_owing_and_leaves_the_batch(self, committing_db, how):
        # Picked oldest first, 200 a run: kept owing, enough of these would
        # fill every batch and starve the messages behind them.
        message_id = await _store_unannounced(committing_db, _twilio)
        await _age(committing_db, message_id, timedelta(minutes=5))
        await _break(committing_db, message_id, how)
        dispatcher = _dispatcher()

        async with _sweeping(committing_db, dispatcher):
            first = await uc_ingest_recovery._sweep()
            second = await uc_ingest_recovery._sweep()

        assert first == {"found": 1, "resumed": 0, "failed": 0}
        assert second == {"found": 0, "resumed": 0, "failed": 0}
        dispatcher.dispatch.assert_not_awaited()
        # Billed by the delivery that stored it, before it failed; not again.
        assert await _usage(committing_db, CATEGORY_UC_SMS_INCOMING) == 1
        async with committing_db() as db:
            message = await db.get(UcMessage, message_id)
            assert PENDING_KEY not in message.content_attributes

    async def test_a_failure_while_finishing_keeps_it_owed(self, committing_db):
        message_id = await _store_unannounced(committing_db, _twilio)
        await _age(committing_db, message_id, timedelta(minutes=5))
        broken = AsyncMock(side_effect=RuntimeError("database went away"))

        with patch.dict(ingest_recovery._RESUMERS, {"twilio_sms": broken}):
            async with _sweeping(committing_db, _dispatcher()):
                first = await uc_ingest_recovery._sweep()
                second = await uc_ingest_recovery._sweep()

        assert first == {"found": 1, "resumed": 0, "failed": 1}
        assert second == {"found": 1, "resumed": 0, "failed": 1}
        async with committing_db() as db:
            message = await db.get(UcMessage, message_id)
            assert PENDING_KEY in message.content_attributes


class TestTheSweepRunsOutOfTime:
    async def test_stops_at_the_soft_time_limit(self, committing_db):
        pending = [7, 8, 9]
        attempted: list[int] = []

        async def resume(_db, message_id, _dispatcher):
            attempted.append(message_id)
            if message_id == 8:
                raise SoftTimeLimitExceeded()
            return True

        async def found(_db, *, now):
            return pending

        with (
            patch.object(ingest_recovery, "pending_message_ids", found),
            patch.object(ingest_recovery, "resume_ingest", resume),
        ):
            async with _sweeping(committing_db, _dispatcher()):
                summary = await uc_ingest_recovery._sweep()

        assert attempted == [7, 8]
        assert summary == {"found": 3, "resumed": 1, "failed": 0}


class TestRingCentralQueuesItsOwnResume:
    async def test_a_failure_after_storing_queues_the_resume(
        self, committing_db, no_resume_queue
    ):
        # RingCentral will not deliver the message again, and its webhook has
        # no Celery retry behind it.
        message_id = await _store_unannounced(committing_db, _ringcentral)
        assert no_resume_queue == [message_id]
        dispatcher = _dispatcher()

        async with _sweeping(committing_db, dispatcher):
            assert await uc_ingest_recovery._resume_one(message_id) is True
            assert await uc_ingest_recovery._resume_one(message_id) is False

        assert _created(dispatcher) == 1
        assert await _usage(committing_db, CATEGORY_UC_SMS_INCOMING) == 1
