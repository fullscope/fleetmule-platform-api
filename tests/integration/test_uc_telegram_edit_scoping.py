"""An edited Telegram message updates only the message in its own chat.

Telegram numbers messages per chat, so message 42 exists in every chat that
reached 42. These run the real lookup against the database, since the scoping
lives entirely in the query.
"""

from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.telegram.update import (
    TelegramUpdateMessageService,
)

_GROUP_A = "-1001111111111"
_GROUP_B = "-1002222222222"
_PRIVATE = "555000111"


async def _conversation(
    db: AsyncSession,
    inbox: UcInbox,
    *,
    contact_telegram_id: str,
    group_chat_id: str | None = None,
) -> UcConversation:
    """A Telegram conversation shaped the way ``TelegramIncomingMessageService``
    leaves one: a group carries its chat id as ``telegram_chat_id``, a private
    chat only through its contact."""
    contact = UcContact(name="c", telegram_id=contact_telegram_id, is_guest=True)
    await contact.save(db)
    existing = (await db.exec(select(UcConversation))).all()
    conversation = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        status="open",
        display_id=max((c.display_id for c in existing), default=0) + 1,
        identifier=group_chat_id,
        additional_attributes=(
            {"telegram_chat_id": group_chat_id} if group_chat_id else {}
        ),
    )
    await conversation.save(db)
    return conversation


async def _message(
    db: AsyncSession,
    conversation: UcConversation,
    *,
    source_id: str = "42",
    channel_type: str = ChannelType.telegram,
) -> UcMessage:
    message = UcMessage(
        conversation_id=conversation.id,
        inbox_id=conversation.inbox_id,
        content="original",
        channel_type=channel_type,
        source_id=source_id,
        content_attributes={},
    )
    await message.save(db)
    return message


async def _inbox(db: AsyncSession) -> UcInbox:
    inbox = UcInbox(name="Telegram", type=UcInboxType.custom)
    await inbox.save(db)
    return inbox


async def _edit(db: AsyncSession, chat_id: str, text: str, message_id: int = 42):
    await TelegramUpdateMessageService(db).process(
        {"message_id": message_id, "chat": {"id": int(chat_id)}, "text": text}
    )


class TestTelegramEditScoping:
    async def test_group_edit_leaves_the_same_number_in_another_group_alone(
        self, db: AsyncSession
    ):
        inbox = await _inbox(db)
        in_a = await _message(
            db,
            await _conversation(
                db, inbox, contact_telegram_id=_GROUP_A, group_chat_id=_GROUP_A
            ),
        )
        in_b = await _message(
            db,
            await _conversation(
                db, inbox, contact_telegram_id=_GROUP_B, group_chat_id=_GROUP_B
            ),
        )

        await _edit(db, _GROUP_B, "edited in B")

        await db.refresh(in_a)
        await db.refresh(in_b)
        assert in_a.content == "original"
        assert in_b.content == "edited in B"

    async def test_private_chat_is_matched_through_its_contact(self, db: AsyncSession):
        inbox = await _inbox(db)
        private = await _message(
            db, await _conversation(db, inbox, contact_telegram_id=_PRIVATE)
        )
        group = await _message(
            db,
            await _conversation(
                db, inbox, contact_telegram_id=_GROUP_A, group_chat_id=_GROUP_A
            ),
        )

        await _edit(db, _PRIVATE, "edited privately")

        await db.refresh(private)
        await db.refresh(group)
        assert private.content == "edited privately"
        assert group.content == "original"

    async def test_migrated_group_is_matched_on_its_new_chat_id(self, db: AsyncSession):
        """A conversation re-keyed to its supergroup is matched on the new chat
        id even where its contact still carries the old one — as contacts did
        before ``_migrate_group_chat`` began carrying them over too."""
        inbox = await _inbox(db)
        message = await _message(
            db,
            await _conversation(
                db, inbox, contact_telegram_id="-4001", group_chat_id=_GROUP_A
            ),
        )

        await _edit(db, _GROUP_A, "edited after migration")

        await db.refresh(message)
        assert message.content == "edited after migration"

    async def test_non_telegram_message_with_the_same_source_id_is_untouched(
        self, db: AsyncSession
    ):
        inbox = await _inbox(db)
        conversation = await _conversation(
            db, inbox, contact_telegram_id=_GROUP_A, group_chat_id=_GROUP_A
        )
        sms = await _message(db, conversation, channel_type=ChannelType.sms)

        await _edit(db, _GROUP_A, "edited")

        await db.refresh(sms)
        assert sms.content == "original"
