import structlog
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_message import (
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import User
from fleetmule_core.services.agent_identity_service import MOLLY_DISPLAY_NAME
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.conversation_member_service import add_member

logger = structlog.get_logger(__name__)


class MessageBuilder:
    """Create a unified message record."""

    def __init__(
        self,
        db: AsyncSession,
        conversation_id: int,
        inbox_id: int,
        carrier_id: int | None = None,
    ):
        self.db = db
        self.carrier_id = carrier_id
        self.conversation_id = conversation_id
        self.inbox_id = inbox_id

    async def create(
        self,
        content: str | None = None,
        content_type: str = ContentType.text,
        message_type: str = MessageType.incoming,
        source_id: str | None = None,
        sender_id: int | None = None,
        contact_id: int | None = None,
        content_attributes: dict | None = None,
        status: str = MessageStatus.sent,
        private: bool = False,
        channel_type: str | None = None,
        sender_name: str | None = None,
        sender_email: str | None = None,
        update_conversation_status: bool = True,
    ) -> UcMessage:
        if message_type == MessageType.outgoing and not sender_name:
            sender_name, sender_email = await self._outgoing_sender(
                sender_id, sender_email
            )

        message = UcMessage(
            carrier_id=self.carrier_id,
            conversation_id=self.conversation_id,
            inbox_id=self.inbox_id,
            content=content,
            content_type=content_type,
            channel_type=channel_type,
            message_type=message_type,
            source_id=source_id,
            sender_id=sender_id,
            contact_id=contact_id,
            content_attributes=content_attributes or {},
            status=status,
            private=private,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        # Auto-transition conversation status based on message direction:
        # incoming → pending (unattended), outgoing → open (attended). A caller
        # that has filed the conversation away on purpose (a filtered sender's
        # archived thread) opts out, or the first message would un-archive it.
        # The status commits with the message: committed after it, a crash in
        # between left a reply sitting in an archived thread.
        await self._lock_conversation()
        if update_conversation_status:
            await self._update_conversation_status(message_type)
        await message.save(self.db)

        # Assign the sender as a member of the conversation. Any staff user who
        # sends an outgoing message (email / SMS / telegram / call) is added to
        # the conversation's members; idempotent, so repeated sends never
        # create a duplicate member.
        if message_type == MessageType.outgoing and sender_id is not None:
            await add_member(self.db, self.conversation_id, sender_id)

        logger.info(
            "message_created",
            message_id=message.id,
            conversation_id=self.conversation_id,
            content_type=content_type,
        )
        return message

    async def _outgoing_sender(
        self, sender_id: int | None, sender_email: str | None
    ) -> tuple[str | None, str | None]:
        """Name the sender of an outgoing message whose caller did not.

        The Inbox labels an outgoing message with ``sender_name``. The composer
        always passes one; compliance mail (PEV requests, insurance notices) and
        chains outreach don't, and a null name used to render as whoever was
        viewing the thread (ENG-1039). No ``sender_id`` means nobody pressed
        send — an auto-sent PEV request, say — so the message is Molly's, as is
        one sent by her service account.
        """
        if sender_id is None:
            return MOLLY_DISPLAY_NAME, sender_email
        user = await self.db.get(User, sender_id)
        if user is None:
            return None, sender_email
        if user.is_service:
            return MOLLY_DISPLAY_NAME, sender_email
        name = f"{user.first_name or ''} {user.last_name or ''}".strip()
        return name or user.email, sender_email or user.email

    async def _lock_conversation(self) -> None:
        """Lock the conversation row until the message's commit.

        The insert's foreign key checks share-lock the contact and then the
        conversation, in the order the constraints were created, while a
        status change above locks the conversation first. A contact merge
        locks conversations, then contacts; taking the conversation here
        first gives every insert that same order, so the two queue instead of
        deadlocking. ``NO KEY`` leaves other messages' inserts unblocked.
        """
        await self.db.exec(
            select(UcConversation.id)
            .where(UcConversation.id == self.conversation_id)
            .with_for_update(key_share=True)
        )

    async def _update_conversation_status(self, message_type: str) -> None:
        """Set conversation to 'pending' on incoming, 'open' on outgoing.

        Staged only; the message's own commit writes it.
        """
        conversation = await UcConversation.find(self.db, self.conversation_id)
        if not conversation:
            return

        if (
            message_type == MessageType.incoming
            and conversation.status != ConversationStatus.pending
        ):
            conversation.status = ConversationStatus.pending
            self.db.add(conversation)
        elif (
            message_type == MessageType.outgoing
            and conversation.status == ConversationStatus.pending
        ):
            conversation.status = ConversationStatus.open
            self.db.add(conversation)
