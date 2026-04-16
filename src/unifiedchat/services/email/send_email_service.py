import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import MessageType
from src.unifiedchat.services.email.agentmail_client import send_email

logger = structlog.get_logger(__name__)


class SendEmailService:
    """Send an outbound email via AgentMail and record the message."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        conversation: UcConversation,
    ):
        self.db = db
        self.inbox = inbox
        self.conversation = conversation

    async def send(
        self,
        to: str,
        subject: str,
        body_html: str,
        sender_id: int,
        attachments: list[dict] | None = None,
        in_reply_to: str | None = None,
    ):
        result, sent_attachments = await send_email(
            mailbox_id=self.inbox.agentmail_mailbox_id,
            to=to,
            subject=subject,
            body_html=body_html,
            attachments=attachments,
            in_reply_to=in_reply_to,
        )

        source_id = getattr(result, "message_id", None) or getattr(result, "id", None)

        builder = MessageBuilder(
            db=self.db,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )

        content_attributes = {"subject": subject}
        if body_html:
            content_attributes["body_html"] = body_html
        if attachments:
            # Prefer AgentMail-assigned attachment metadata (includes attachment_id)
            if sent_attachments:
                content_attributes["attachments"] = sent_attachments
            else:
                content_attributes["attachments"] = attachments
            content_attributes["agentmail_inbox_id"] = self.inbox.agentmail_mailbox_id
            content_attributes["agentmail_message_id"] = (
                str(source_id) if source_id else ""
            )

        message = await builder.create(
            content=body_html,
            message_type=MessageType.outgoing,
            source_id=str(source_id) if source_id else None,
            sender_id=sender_id,
            content_attributes=content_attributes,
        )
        return message
