"""Inbound messages are stored once, announced once, and never dropped.

Each provider redelivers, and Celery retries a task that failed part-way; the
same message therefore reaches ingest more than once. These run the real
services against the database: a redelivery stores and announces nothing new,
and a retry after the message was committed announces it — once — instead of
skipping it as a duplicate.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
import sqlalchemy as sa
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.usage_record import UsageRecord
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.email.incoming import IncomingEmailService
from src.services.unifiedchat_service.ingest_completion import PENDING_KEY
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


async def _carrier(db: AsyncSession, usdot: str) -> Carrier:
    carrier = Carrier(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _inbox(
    db: AsyncSession, carrier: Carrier | None, *, lock_to_single: bool = False
) -> UcInbox:
    inbox = UcInbox(
        name="Inbox",
        type=UcInboxType.custom if carrier else UcInboxType.primary,
        carrier_id=carrier.id if carrier else None,
        lock_to_single_conversation=lock_to_single,
    )
    await inbox.save(db)
    return inbox


def _dispatcher() -> AsyncMock:
    return AsyncMock(spec=UcEventDispatcher)


def _events(dispatcher: AsyncMock) -> list:
    return [call.args[0] for call in dispatcher.dispatch.await_args_list]


async def _messages(db: AsyncSession) -> list[UcMessage]:
    return list((await db.exec(select(UcMessage).order_by(UcMessage.id))).all())


async def _usage(db: AsyncSession, category: str) -> int:
    rows = (
        await db.exec(select(UsageRecord).where(UsageRecord.category == category))
    ).all()
    return len(rows)


def _fail_once(real):
    """Stand-in for ``real`` that raises on its first call only."""
    calls = {"n": 0}

    async def stand_in(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database went away")
        return await real(*args, **kwargs)

    return stand_in


def _new_worker(db: AsyncSession) -> None:
    """What a retry starts from: nothing the failed attempt held in memory.

    A real worker's session is closed on the failure and its open transaction
    rolled back. The suite's session cannot roll back without losing the whole
    test, so the attempt's unflushed changes are discarded instead — before
    any query could autoflush them.
    """
    db.expunge_all()


def _sms(sid: str, body: str = "load delivered", sender: str = "+15550001111"):
    return {"MessageSid": sid, "From": sender, "To": "+15559990000", "Body": body}


# ---------------------------------------------------------------------------
# Twilio SMS
# ---------------------------------------------------------------------------


class TestTwilioSmsRedelivery:
    async def test_a_redelivered_sms_is_stored_and_announced_once(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870001")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()
        service = SmsIncomingMessageService(db=db, inbox=inbox, dispatcher=dispatcher)

        await service.process(_sms("SM1"))
        await service.process(_sms("SM1"))

        messages = await _messages(db)
        assert len(messages) == 1
        assert PENDING_KEY not in messages[0].content_attributes
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1
        assert await _usage(db, CATEGORY_UC_SMS_INCOMING) == 1

    async def test_a_retry_after_the_message_was_stored_announces_it_once(
        self, db: AsyncSession
    ):
        from src.services.unifiedchat_service.sms import incoming

        carrier = await _carrier(db, "10870002")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()

        with patch.object(
            incoming, "track_sms_incoming", _fail_once(incoming.track_sms_incoming)
        ):
            service = SmsIncomingMessageService(
                db=db, inbox=inbox, dispatcher=dispatcher
            )
            with pytest.raises(RuntimeError):
                await service.process(_sms("SM2"))
            _new_worker(db)
            # Stored, and nothing announced yet.
            assert len(await _messages(db)) == 1
            assert _events(dispatcher) == []

            inbox = await UcInbox.find(db, inbox.id)
            service = SmsIncomingMessageService(
                db=db, inbox=inbox, dispatcher=dispatcher
            )
            await service.process(_sms("SM2"))

        messages = await _messages(db)
        assert len(messages) == 1
        assert PENDING_KEY not in messages[0].content_attributes
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1
        assert _events(dispatcher).count(UcEventType.CONVERSATION_CREATED) == 1
        assert await _usage(db, CATEGORY_UC_SMS_INCOMING) == 1

    async def test_two_texts_with_different_ids_are_both_stored(self, db: AsyncSession):
        carrier = await _carrier(db, "10870003")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()
        service = SmsIncomingMessageService(db=db, inbox=inbox, dispatcher=dispatcher)

        await service.process(_sms("SM3a", "first"))
        await service.process(_sms("SM3b", "second"))

        assert [m.content for m in await _messages(db)] == ["first", "second"]
        assert len((await db.exec(select(UcContact))).all()) == 1
        assert len((await db.exec(select(UcConversation))).all()) == 1

    async def test_an_sms_with_no_text_and_no_media_creates_nothing(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870004")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()
        service = SmsIncomingMessageService(db=db, inbox=inbox, dispatcher=dispatcher)

        await service.process(_sms("SM4", body=""))

        assert await _messages(db) == []
        assert (await db.exec(select(UcContact))).all() == []
        assert _events(dispatcher) == []

    async def test_a_reply_into_an_archived_single_thread_reopens_it(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870005")
        inbox = await _inbox(db, carrier, lock_to_single=True)
        dispatcher = _dispatcher()
        service = SmsIncomingMessageService(db=db, inbox=inbox, dispatcher=dispatcher)
        await service.process(_sms("SM5a", "first"))
        conversation = (await db.exec(select(UcConversation))).one()
        conversation.status = ConversationStatus.archived
        await conversation.save(db)
        dispatcher.dispatch.reset_mock()

        await service.process(_sms("SM5b", "are you there"))

        assert [m.content for m in await _messages(db)] == ["first", "are you there"]
        await db.refresh(conversation)
        assert conversation.status == ConversationStatus.pending
        assert _events(dispatcher) == [
            UcEventType.MESSAGE_CREATED,
            UcEventType.CONVERSATION_STATUS_CHANGED,
            UcEventType.INBOX_UPDATED,
        ]
        changed = dispatcher.dispatch.await_args_list[1].args[1]
        assert (changed["old_status"], changed["new_status"]) == (
            ConversationStatus.archived,
            ConversationStatus.pending,
        )

    async def test_a_crash_after_storing_a_reply_still_reopens_its_thread(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870006")
        inbox = await _inbox(db, carrier, lock_to_single=True)
        dispatcher = _dispatcher()
        service = SmsIncomingMessageService(db=db, inbox=inbox, dispatcher=dispatcher)
        await service.process(_sms("SM6a", "first"))
        conversation = (await db.exec(select(UcConversation))).one()
        conversation.status = ConversationStatus.archived
        await conversation.save(db)
        conversation_id = conversation.id
        dispatcher.dispatch.reset_mock()

        # The worker dies straight after the commit that stores the reply:
        # the next statement it tries is never run.
        stored = {"flushed": False, "committed": False, "crashed": False}

        def _after_flush(session, _context):
            if any(
                isinstance(obj, UcMessage) and obj.source_id == "SM6b"
                for obj in session.new
            ):
                stored["flushed"] = True

        def _after_commit(_session):
            stored["committed"] = stored["flushed"]

        def _next_statement(_state):
            if stored["committed"] and not stored["crashed"]:
                stored["crashed"] = True
                raise RuntimeError("worker killed")

        hooks = (
            ("after_flush", _after_flush),
            ("after_commit", _after_commit),
            ("do_orm_execute", _next_statement),
        )
        for name, hook in hooks:
            sa.event.listen(db.sync_session, name, hook)
        try:
            with pytest.raises(RuntimeError):
                await service.process(_sms("SM6b", "are you there"))
        finally:
            for name, hook in hooks:
                sa.event.remove(db.sync_session, name, hook)
        assert stored["crashed"]
        _new_worker(db)

        inbox = await UcInbox.find(db, inbox.id)
        await SmsIncomingMessageService(
            db=db, inbox=inbox, dispatcher=dispatcher
        ).process(_sms("SM6b", "are you there"))

        conversation = await UcConversation.find(db, conversation_id)
        assert conversation.status == ConversationStatus.pending
        assert _events(dispatcher).count(UcEventType.CONVERSATION_STATUS_CHANGED) == 1


# ---------------------------------------------------------------------------
# RingCentral SMS
# ---------------------------------------------------------------------------


def _rc_sms(message_id: int, text: str = "on my way") -> dict:
    return {
        "body": {
            "id": message_id,
            "direction": "Inbound",
            "from": {"phoneNumber": "+15550002222"},
            "to": [{"phoneNumber": "+15559990000"}],
            "subject": text,
        }
    }


class TestRingCentralSmsRedelivery:
    async def test_a_redelivered_message_is_stored_and_announced_once(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870011")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()
        service = RingCentralSmsIncomingService(
            db=db, inbox=inbox, dispatcher=dispatcher
        )

        await service.process(_rc_sms(501))
        await service.process(_rc_sms(501))

        assert len(await _messages(db)) == 1
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1

    async def test_a_retry_after_the_message_was_stored_announces_it_once(
        self, committing_db
    ):
        from src.services.unifiedchat_service.ringcentral_sms import incoming

        async with committing_db() as db:
            inbox_id = (await _inbox(db, await _carrier(db, "10870012"))).id
        dispatcher = _dispatcher()

        with (
            patch.object(
                incoming, "track_sms_incoming", _fail_once(incoming.track_sms_incoming)
            ),
            patch.object(incoming, "_queue_resume") as queued,
        ):
            # Handled inside RingCentral's webhook, so the failure is not
            # handed back to RingCentral: the rest is queued instead.
            async with committing_db() as db:
                await RingCentralSmsIncomingService(
                    db=db, inbox=await db.get(UcInbox, inbox_id), dispatcher=dispatcher
                ).process(_rc_sms(502))
            assert _events(dispatcher) == []
            async with committing_db() as db:
                await RingCentralSmsIncomingService(
                    db=db, inbox=await db.get(UcInbox, inbox_id), dispatcher=dispatcher
                ).process(_rc_sms(502))

        async with committing_db() as db:
            messages = await _messages(db)
        assert len(messages) == 1
        queued.assert_called_once_with(messages[0].id)
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1

    async def test_a_message_with_no_text_and_no_media_creates_nothing(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870013")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()

        await RingCentralSmsIncomingService(
            db=db, inbox=inbox, dispatcher=dispatcher
        ).process(_rc_sms(503, text=""))

        assert await _messages(db) == []
        assert _events(dispatcher) == []

    async def test_a_reply_into_an_archived_single_thread_is_stored(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870014")
        inbox = await _inbox(db, carrier, lock_to_single=True)
        dispatcher = _dispatcher()
        service = RingCentralSmsIncomingService(
            db=db, inbox=inbox, dispatcher=dispatcher
        )
        await service.process(_rc_sms(504, "first"))
        conversation = (await db.exec(select(UcConversation))).one()
        conversation.status = ConversationStatus.archived
        await conversation.save(db)

        await service.process(_rc_sms(505, "second"))

        assert [m.content for m in await _messages(db)] == ["first", "second"]
        await db.refresh(conversation)
        assert conversation.status == ConversationStatus.pending
        assert UcEventType.CONVERSATION_STATUS_CHANGED in _events(dispatcher)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------


def _tg(chat_id: int, message_id: int, text: str = "hello", chat_type="private"):
    chat: dict = {"id": chat_id, "type": chat_type}
    if chat_type != "private":
        chat["title"] = "Dispatch group"
    return {
        "message_id": message_id,
        "from": {"id": 900 + chat_id % 7, "first_name": "Sam"},
        "chat": chat,
        "text": text,
    }


def _tg_service(db, inbox, dispatcher, chat_id: int, chat_type: str = "private"):
    return TelegramIncomingMessageService(
        db=db,
        chat_id=str(chat_id),
        chat_type=chat_type,
        chat_title="Dispatch group" if chat_type != "private" else None,
        inbox=inbox,
        dispatcher=dispatcher,
    )


class TestTelegramRedelivery:
    async def test_a_redelivered_update_is_stored_and_announced_once(
        self, db: AsyncSession
    ):
        inbox = await _inbox(db, None)
        dispatcher = _dispatcher()

        await _tg_service(db, inbox, dispatcher, 111).process(_tg(111, 7))
        await _tg_service(db, inbox, dispatcher, 111).process(_tg(111, 7))

        assert len(await _messages(db)) == 1
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1

    async def test_the_same_message_id_in_another_chat_is_a_different_message(
        self, db: AsyncSession
    ):
        # Every Telegram chat counts its message ids from 1, so the id alone
        # identifies nothing on an inbox that serves many chats.
        inbox = await _inbox(db, None)
        dispatcher = _dispatcher()

        await _tg_service(db, inbox, dispatcher, 111).process(_tg(111, 7, "from A"))
        await _tg_service(db, inbox, dispatcher, 222).process(_tg(222, 7, "from B"))

        assert [m.content for m in await _messages(db)] == ["from A", "from B"]

    async def test_a_retry_after_the_message_was_stored_announces_it_once(
        self, db: AsyncSession
    ):
        from src.services.unifiedchat_service.telegram import incoming

        carrier = await _carrier(db, "10870021")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()

        with patch.object(incoming.Carrier, "find", _fail_once(incoming.Carrier.find)):
            with pytest.raises(RuntimeError):
                await _tg_service(db, inbox, dispatcher, 333).process(_tg(333, 9))
            assert _events(dispatcher) == []
            _new_worker(db)
            inbox = await UcInbox.find(db, inbox.id)
            await _tg_service(db, inbox, dispatcher, 333).process(_tg(333, 9))

        assert len(await _messages(db)) == 1
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1

    async def test_a_message_into_an_archived_group_thread_reopens_it(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870022")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()
        group = -100444
        await _tg_service(db, inbox, dispatcher, group, "supergroup").process(
            _tg(group, 1, "first", "supergroup")
        )
        conversation = (await db.exec(select(UcConversation))).one()
        conversation.status = ConversationStatus.archived
        await conversation.save(db)

        await _tg_service(db, inbox, dispatcher, group, "supergroup").process(
            _tg(group, 2, "second", "supergroup")
        )

        assert [m.content for m in await _messages(db)] == ["first", "second"]
        await db.refresh(conversation)
        assert conversation.status == ConversationStatus.pending
        assert UcEventType.CONVERSATION_STATUS_CHANGED in _events(dispatcher)


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------


def _email(
    message_id: str,
    sender: str = "broker@shipper.com",
    subject: str = "Load 42",
    **extra,
) -> dict:
    return {
        "from_address": sender,
        "message_id": message_id,
        "subject": subject,
        "body_text": "body",
        **extra,
    }


class TestEmailRetry:
    async def test_a_retry_after_the_message_was_stored_announces_it_once(
        self, db: AsyncSession
    ):
        from src.services.unifiedchat_service.email import incoming

        carrier = await _carrier(db, "10870031")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()

        with patch.object(
            incoming, "track_email_incoming", _fail_once(incoming.track_email_incoming)
        ):
            with pytest.raises(RuntimeError):
                await IncomingEmailService(
                    db=db, inbox=inbox, dispatcher=dispatcher
                ).process(_email("<r1@shipper.com>"))
            assert _events(dispatcher) == []
            _new_worker(db)
            inbox = await UcInbox.find(db, inbox.id)
            await IncomingEmailService(
                db=db, inbox=inbox, dispatcher=dispatcher
            ).process(_email("<r1@shipper.com>"))
            # And a third delivery is a plain duplicate.
            await IncomingEmailService(
                db=db, inbox=inbox, dispatcher=dispatcher
            ).process(_email("<r1@shipper.com>"))

        assert len(await _messages(db)) == 1
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 1
        assert await _usage(db, CATEGORY_UC_EMAIL_INCOMING) == 1


class TestEmailThreading:
    async def test_a_reply_from_another_address_joins_the_thread_it_answers(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870041")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()
        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher)

        await service.process(_email("<m1@shipper.com>"))
        await service.process(
            _email(
                "<m2@shipper.com>",
                sender="colleague@shipper.com",
                subject="Re: Load 42",
                in_reply_to="<m1@shipper.com>",
            )
        )

        first, reply = await _messages(db)
        assert reply.conversation_id == first.conversation_id
        assert reply.contact_id != first.contact_id
        assert reply.sender_email == "colleague@shipper.com"
        assert len((await db.exec(select(UcConversation))).all()) == 1

    async def test_a_reference_to_an_earlier_message_finds_the_thread(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870042")
        inbox = await _inbox(db, carrier)
        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=_dispatcher())

        await service.process(_email("<m1@shipper.com>"))
        await service.process(
            _email(
                "<m3@shipper.com>",
                sender="cc@shipper.com",
                in_reply_to="<never-stored@elsewhere>",
                references=["m1@shipper.com", "<never-stored@elsewhere>"],
            )
        )

        first, reply = await _messages(db)
        assert reply.conversation_id == first.conversation_id

    async def test_a_blocked_sender_replying_on_a_thread_is_still_filed_away(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.uc_inbox_sender_rule import (
            SenderRuleAction,
            UcInboxSenderRule,
        )

        carrier = await _carrier(db, "10870045")
        inbox = await _inbox(db, carrier)
        await UcInboxSenderRule(
            carrier_id=carrier.id, pattern="*@promo.com", action=SenderRuleAction.block
        ).save(db)
        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=_dispatcher())

        await service.process(_email("<m1@shipper.com>"))
        await service.process(
            _email(
                "<m5@promo.com>",
                sender="deals@promo.com",
                in_reply_to="<m1@shipper.com>",
            )
        )

        first, filed = await _messages(db)
        assert filed.conversation_id != first.conversation_id
        thread = await UcConversation.find(db, first.conversation_id)
        # The blocked sender's AI switch-off stays on its own archived thread.
        assert thread.ai_task_creation_enabled is True
        assert (await UcConversation.find(db, filed.conversation_id)).status == (
            ConversationStatus.archived
        )

    async def test_a_text_with_the_same_id_is_not_a_thread_to_join(
        self, db: AsyncSession
    ):
        # Every channel's provider id lands in ``source_id``; an email naming
        # one only matches an email.
        carrier = await _carrier(db, "10870047")
        inbox = await _inbox(db, carrier)
        await SmsIncomingMessageService(
            db=db, inbox=inbox, dispatcher=_dispatcher()
        ).process(_sms("abc123@x"))
        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=_dispatcher())

        await service.process(_email("<m1@shipper.com>", in_reply_to="abc123@x"))

        text, email = await _messages(db)
        assert email.conversation_id != text.conversation_id

    async def test_a_resend_id_is_not_remembered_as_the_threads_message_id(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870048")
        inbox = await _inbox(db, carrier)
        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=_dispatcher())

        await service.process(_email("<m1@shipper.com>"))
        # Resend reported no Message-ID; its own id stands in for one.
        await service.process(
            _email(
                "4ef9a417-02e9-4d39-ad75-9611e0fcc33c",
                provider="resend",
                in_reply_to="<m1@shipper.com>",
            )
        )

        [conversation] = (await db.exec(select(UcConversation))).all()
        await db.refresh(conversation)
        last = conversation.additional_attributes["last_message_attributes"]
        assert last["message_id_header"] == "<m1@shipper.com>"

    async def test_an_earlier_email_finished_late_leaves_the_thread_where_it_is(
        self, db: AsyncSession
    ):
        from src.services.unifiedchat_service.email import incoming

        carrier = await _carrier(db, "10870049")
        inbox = await _inbox(db, carrier)
        dispatcher = _dispatcher()

        with patch.object(
            incoming, "track_email_incoming", _fail_once(incoming.track_email_incoming)
        ):
            # Stored, then the worker dies before finishing it.
            with pytest.raises(RuntimeError):
                await IncomingEmailService(
                    db=db, inbox=inbox, dispatcher=dispatcher
                ).process(_email("<m1@shipper.com>"))
            _new_worker(db)
            inbox = await UcInbox.find(db, inbox.id)
            service = IncomingEmailService(db=db, inbox=inbox, dispatcher=dispatcher)
            await service.process(
                _email(
                    "<m2@shipper.com>",
                    subject="Load 42 moved to 5",
                    in_reply_to="<m1@shipper.com>",
                )
            )
            # The retry of the first finishes it after the second arrived.
            await service.process(_email("<m1@shipper.com>"))

        first, second = await _messages(db)
        assert second.conversation_id == first.conversation_id
        assert _events(dispatcher).count(UcEventType.MESSAGE_CREATED) == 2
        conversation = await UcConversation.find(db, first.conversation_id)
        await db.refresh(conversation)
        attrs = conversation.additional_attributes
        assert attrs["last_message_attributes"]["message_id_header"] == (
            "<m2@shipper.com>"
        )
        assert attrs["last_subject"] == "Load 42 moved to 5"

    async def test_a_reply_naming_nothing_stored_starts_its_own_thread(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "10870043")
        inbox = await _inbox(db, carrier)
        service = IncomingEmailService(db=db, inbox=inbox, dispatcher=_dispatcher())

        await service.process(_email("<m1@shipper.com>"))
        await service.process(
            _email("<m4@x.com>", sender="stranger@x.com", in_reply_to="<other@x.com>")
        )

        first, other = await _messages(db)
        assert other.conversation_id != first.conversation_id
        assert other.sender_email is None

    async def test_a_reply_typed_without_a_subject_threads_under_the_last_email(
        self, db: AsyncSession
    ):
        from src.services.unifiedchat_service.email.send import SendEmailService

        carrier = await _carrier(db, "10870044")
        inbox = await _inbox(db, carrier)
        await IncomingEmailService(
            db=db, inbox=inbox, dispatcher=_dispatcher()
        ).process(_email("<load42@shipper.com>"))
        conversation = (await db.exec(select(UcConversation))).one()

        sent = AsyncMock(
            return_value=(
                type("Result", (), {"message_id": "<ours1@fleetmule>"})(),
                None,
                {"transport": "agentmail", "agentmail_message_id": "<ours1@fleetmule>"},
            )
        )
        with patch.object(SendEmailService, "_dispatch_send", sent):
            service = SendEmailService(db=db, inbox=inbox, conversation=conversation)
            await service.send_text(content="Picked up.", sender_id=None)
            assert sent.await_args.kwargs["subject"] == "Re: Load 42"
            assert sent.await_args.kwargs["in_reply_to"] == "<load42@shipper.com>"

            # The follow-up continues from what we just sent.
            await service.send_text(content="Delivered.", sender_id=None)
            assert sent.await_args.kwargs["subject"] == "Re: Load 42"
            assert sent.await_args.kwargs["in_reply_to"] == "<ours1@fleetmule>"
