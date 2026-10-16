"""A Telegram group upgraded to a supergroup keeps its inbox and its thread.

Telegram gives the supergroup a new chat id and every later message arrives
under it. The inbox bound to the group was left on the old id, so those
messages found no inbox and were dropped; and a conversation already started
under the new id made the migration delete the group's whole history.
"""

from unittest.mock import AsyncMock

from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.telegram.incoming import (
    TelegramIncomingMessageService,
)
from src.workers.tasks.uc_telegram import _migrate_group_chat, _resolve_inbox

OLD = "-4001"
NEW = "-1004001"


async def _group_inbox(db: AsyncSession) -> UcInbox:
    carrier = Carrier(
        name="Carrier", usdot_number="10875001", driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    inbox = UcInbox(
        name="Drivers group",
        type=UcInboxType.custom,
        carrier_id=carrier.id,
        telegram_id=OLD,
    )
    await inbox.save(db)
    return inbox


async def _deliver(db: AsyncSession, chat_id: str, message_id: int, text: str):
    inbox = await _resolve_inbox(db, chat_id, "supergroup")
    assert inbox is not None, f"no inbox for chat {chat_id}"
    await TelegramIncomingMessageService(
        db=db,
        chat_id=chat_id,
        chat_type="supergroup",
        chat_title="Drivers",
        inbox=inbox,
        dispatcher=AsyncMock(spec=UcEventDispatcher),
    ).process(
        {
            "message_id": message_id,
            "from": {"id": 77, "first_name": "Dee"},
            "chat": {"id": int(chat_id), "type": "supergroup", "title": "Drivers"},
            "text": text,
        }
    )


class TestSupergroupMigration:
    async def test_messages_after_the_upgrade_land_in_the_same_thread(
        self, db: AsyncSession
    ):
        inbox = await _group_inbox(db)
        await _deliver(db, OLD, 10, "before")

        await _migrate_group_chat(db, OLD, NEW, "Drivers")
        await _deliver(db, NEW, 1, "after")

        await db.refresh(inbox)
        assert inbox.telegram_id == NEW
        conversations = (await db.exec(select(UcConversation))).all()
        assert len(conversations) == 1
        messages = (await db.exec(select(UcMessage).order_by(UcMessage.id))).all()
        assert [m.content for m in messages] == ["before", "after"]
        assert {m.conversation_id for m in messages} == {conversations[0].id}
        # Still one contact for the group, now under its new id.
        contacts = (await db.exec(select(UcContact))).all()
        assert [c.telegram_id for c in contacts] == [NEW]

    async def test_a_thread_started_under_the_new_id_is_folded_in_not_deleted(
        self, db: AsyncSession
    ):
        inbox = await _group_inbox(db)
        contact = UcContact(
            name="Drivers", telegram_id=OLD, carrier_id=inbox.carrier_id
        )
        await contact.save(db)
        history = UcConversation(
            carrier_id=inbox.carrier_id,
            inbox_id=inbox.id,
            contact_id=contact.id,
            display_id=1,
            identifier=OLD,
        )
        early = UcConversation(
            carrier_id=inbox.carrier_id,
            inbox_id=inbox.id,
            contact_id=contact.id,
            display_id=2,
            identifier=NEW,
        )
        await history.save(db)
        await early.save(db)
        for conversation, text in ((history, "old news"), (early, "first in new")):
            await UcMessage(
                carrier_id=inbox.carrier_id,
                conversation_id=conversation.id,
                inbox_id=inbox.id,
                content=text,
                channel_type=ChannelType.telegram,
            ).save(db)

        await _migrate_group_chat(db, OLD, NEW, "Drivers")

        await db.refresh(history)
        await db.refresh(early)
        messages = (await db.exec(select(UcMessage).order_by(UcMessage.id))).all()
        assert [m.content for m in messages] == ["old news", "first in new"]
        assert {m.conversation_id for m in messages} == {history.id}
        assert history.identifier == NEW
        assert (early.identifier, early.status) == (None, ConversationStatus.archived)

    async def test_the_new_id_is_never_given_to_a_second_inbox(self, db: AsyncSession):
        group = await _group_inbox(db)
        duplicate = UcInbox(
            name="Legacy duplicate",
            type=UcInboxType.custom,
            carrier_id=group.carrier_id,
            telegram_id=OLD,
        )
        await duplicate.save(db)

        await _migrate_group_chat(db, OLD, NEW, "Drivers")

        holders = (
            await db.exec(select(UcInbox.id).where(UcInbox.telegram_id == NEW))
        ).all()
        assert holders == [group.id]
        await db.refresh(duplicate)
        assert duplicate.telegram_id == OLD
