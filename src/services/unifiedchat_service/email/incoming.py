import structlog
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, ContentType
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.inbox_resolver import resolve_record_inbox
from src.services.unifiedchat_service.usage_tracking import track_email_incoming

logger = structlog.get_logger(__name__)


class IncomingEmailService:
    """Process an inbound email from an AgentMail or Resend webhook."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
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

        record_inbox = await resolve_record_inbox(self.db, self.inbox, contact)

        # Step 2: find or create conversation
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=record_inbox.id,
            contact_id=contact.id,
            carrier_id=record_inbox.carrier_id,
        )
        conversation, created = await builder.find_or_create()

        # Step 3: create message
        content = body_text or body_html or ""
        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=record_inbox.id,
            carrier_id=record_inbox.carrier_id,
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
            # Store provider identifiers so the attachment proxy can fetch the
            # binary from the right provider later. IMAP attachments are
            # already persisted to S3 at fetch time (each carries an
            # ``s3_key``), so no remote provider reference is needed.
            provider = payload.get("provider")
            if provider == "resend":
                content_attributes["resend_email_id"] = (
                    payload.get("resend_email_id") or ""
                )
                content_attributes["resend_message_id"] = message_id
            elif provider == "imap":
                pass
            else:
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

        await track_email_incoming(
            self.db,
            carrier_id=record_inbox.carrier_id,
            inbox_id=record_inbox.id,
            message_id=message.id,
        )

        # Step 4: dispatch events
        preview_source = subject or body_text or body_html or ""
        content_preview = (
            preview_source[:140] + "…" if len(preview_source) > 140 else preview_source
        ) or None
        carrier_name: str | None = None
        if conversation.carrier_id is not None:
            carrier_obj = await Carrier.find(self.db, conversation.carrier_id)
            carrier_name = carrier_obj.name if carrier_obj else None
        event_payload = {
            "carrier_id": conversation.carrier_id,
            "carrier_name": carrier_name,
            "inbox_id": record_inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "message_type": "incoming",
            "channel_type": ChannelType.email,
            "contact_id": contact.id,
            "contact_name": contact.name,
            "contact_identifier": from_address or None,
            "content_preview": content_preview,
            "event": UcEventType.MESSAGE_CREATED.value,
        }
        await self.dispatcher.dispatch(UcEventType.MESSAGE_CREATED, event_payload)

        if created:
            event_payload["event"] = UcEventType.CONVERSATION_CREATED.value
            await self.dispatcher.dispatch(
                UcEventType.CONVERSATION_CREATED, event_payload
            )

        await self.dispatcher.dispatch(
            UcEventType.INBOX_UPDATED,
            {
                "carrier_id": conversation.carrier_id,
                "inbox_id": record_inbox.id,
                "event": UcEventType.INBOX_UPDATED.value,
            },
        )

    async def _set_contact(self, email: str):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=email,
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(email=email)
