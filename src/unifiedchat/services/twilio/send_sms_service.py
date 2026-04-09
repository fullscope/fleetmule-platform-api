import structlog
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.rest import Client

from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.config import settings
from src.unifiedchat.models.channels.twilio_sms import ChannelTwilioSms
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import MessageType

logger = structlog.get_logger(__name__)


class SendSmsService:
    """Send an outbound SMS via Twilio and record the message."""

    def __init__(
        self,
        db: AsyncSession,
        channel: ChannelTwilioSms,
        inbox: UcInbox,
        conversation: UcConversation,
    ):
        self.db = db
        self.channel = channel
        self.inbox = inbox
        self.conversation = conversation

    async def send(
        self,
        to: str,
        body: str,
        sender_id: int,
        media_urls: list[str] | None = None,
    ):
        twilio_client = Client(settings.twilio_account_sid, settings.twilio_auth_token)

        params = {
            "from_": self.channel.phone_number,
            "to": to,
            "body": body,
        }
        if media_urls:
            params["media_url"] = media_urls

        twilio_message = twilio_client.messages.create(**params)

        builder = MessageBuilder(
            db=self.db,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=body,
            message_type=MessageType.outgoing,
            source_id=twilio_message.sid,
            sender_id=sender_id,
        )
        logger.info(
            "sms_sent",
            twilio_sid=twilio_message.sid,
            to=to,
        )
        return message
