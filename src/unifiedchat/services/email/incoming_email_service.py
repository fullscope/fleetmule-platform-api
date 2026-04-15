import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ChannelType, ContentType

logger = structlog.get_logger(__name__)


class IncomingEmailService:
    """Process an inbound email from AgentMail webhook."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: EventDispatcher,
    ):
        self.db = db
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, payload: dict):
        from_address = payload.get("from_address", "")
        if not from_address:
            logger.warning("email_no_sender")
            return

        message_id = payload.get("message_id", "")
        subject = payload.get("subject", "")
        body_text = payload.get("body_text", "")
        body_html = payload.get("body_html", "")
        in_reply_to = payload.get("in_reply_to")

        # Step 1: identify contact by from_address
        contact, contact_inbox = await self._set_contact(from_address)

        # Step 2: find or create conversation
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact.id,
        )
        conversation, created = await builder.find_or_create()

        # Step 3: create message
        content = body_text or body_html or ""
        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        content_attributes = {}
        if body_html:
            content_attributes["body_html"] = body_html
        if subject:
            content_attributes["subject"] = subject
        if payload.get("cc_addresses"):
            content_attributes["cc"] = payload["cc_addresses"]
        if in_reply_to:
            content_attributes["in_reply_to"] = in_reply_to
        if payload.get("attachments"):
            content_attributes["attachments"] = payload["attachments"]
            # Store agentmail identifiers so the attachment proxy can
            # call AgentMail's get_attachment API later.
            content_attributes["agentmail_inbox_id"] = payload.get("inbox_id") or ""
            content_attributes["agentmail_message_id"] = message_id

        message = await msg_builder.create(
            content=content,
            content_type=ContentType.text,
            source_id=message_id,
            contact_id=contact.id,
            content_attributes=content_attributes,
            channel_type=ChannelType.email,
        )

        # Step 4: dispatch events
        event_payload = {
            "account_id": conversation.account_id,
            "inbox_id": self.inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.MESSAGE_CREATED.value,
        }
        await self.dispatcher.dispatch(EventType.MESSAGE_CREATED, event_payload)

        if created:
            event_payload["event"] = EventType.CONVERSATION_CREATED.value
            await self.dispatcher.dispatch(
                EventType.CONVERSATION_CREATED, event_payload
            )

        await self.dispatcher.dispatch(
            EventType.INBOX_UPDATED,
            {
                "account_id": conversation.account_id,
                "inbox_id": self.inbox.id,
                "event": EventType.INBOX_UPDATED.value,
            },
        )

    async def _set_contact(self, email: str):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=email,
        )
        return await builder.find_or_create(email=email)
