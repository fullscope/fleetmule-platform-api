import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.config import settings
from src.unifiedchat.models.channels.voice import ChannelVoice
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ContentType, MessageType
from src.unifiedchat.services.voice.provider.twilio_adapter import TwilioAdapter

logger = structlog.get_logger(__name__)


class OutboundCallBuilder:
    """Initiate an outbound call and create conversation records."""

    def __init__(
        self,
        db: AsyncSession,
        channel: ChannelVoice,
        inbox: UcInbox,
    ):
        self.db = db
        self.channel = channel
        self.inbox = inbox

    async def initiate(
        self,
        to_phone: str,
        contact_id: int,
        sender_id: int,
    ):
        prefix = settings.url_prefix
        base = settings.base_url
        phone = self.channel.phone_number

        adapter = TwilioAdapter()
        call = adapter.create_call(
            from_=phone,
            to=to_phone,
            twiml_url=f"{base}{prefix}/webhooks/twilio/voice/connect/{phone}",
            status_callback=f"{base}{prefix}/webhooks/twilio/voice/status/{phone}",
        )

        conv_builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact_id,
        )
        conversation, _ = await conv_builder.find_or_create(
            identifier=call.sid,
            additional_attributes={
                "call_sid": call.sid,
                "call_direction": "outbound",
                "call_status": "initiated",
            },
        )

        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await msg_builder.create(
            content="Voice Call",
            content_type=ContentType.voice_call,
            message_type=MessageType.outgoing,
            source_id=call.sid,
            sender_id=sender_id,
            content_attributes={
                "data": {
                    "call_sid": call.sid,
                    "status": "initiated",
                    "from": phone,
                    "to": to_phone,
                }
            },
        )

        return conversation, message
