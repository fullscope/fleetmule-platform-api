import structlog
from fastapi import HTTPException, status
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder

logger = structlog.get_logger(__name__)


class InitiateCallService:
    """Persist an outgoing voice_call message that the browser SDK will place.

    The actual Twilio call is initiated by the operator's browser via
    ``device.connect({params: {To, MessageId}})`` so the browser leg is
    already live by the time the PSTN side picks up — bridging is then
    instantaneous and the callee doesn't sit through a second ringback while
    Twilio dials the operator's <Client>. This service only owns the DB
    side of that flow; the ``CallSid`` is stamped onto the message later
    when the /voice TwiML webhook fires for the placed call.
    """

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        contact: UcContact,
        transport_inbox: UcInbox | None = None,
    ):
        self.db = db
        self.inbox = inbox
        self.contact = contact
        # The TwiML App SID and Twilio from-number come from
        # ``transport_inbox`` when supplied — lets a carrier inbox flagged
        # ``use_system_default`` place calls through the platform primary
        # inbox while the conversation/message stays on the carrier's own
        # ``inbox``.
        self.transport_inbox = transport_inbox or inbox

    async def initiate(
        self,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> tuple[UcConversation, UcMessage]:
        if not self.contact.phone_number:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Contact has no phone number",
            )

        application_sid = (self.transport_inbox.twiml_app_sid or "").strip()
        if not application_sid:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"Inbox {self.transport_inbox.id} has no TwiML App SID — "
                "voice is not provisioned for this inbox yet",
            )

        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=self.contact.id,
            carrier_id=self.contact.carrier_id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        conversation, _ = await builder.find_or_create()

        to_phone = BaseSmsService.format_phone_number(self.contact.phone_number)
        from_phone = self.transport_inbox.phone_number or ""

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=conversation.carrier_id,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        # source_id is left null until /voice fires for this call and stamps
        # the real CallSid (matched by MessageId param). Status callbacks
        # look up by source_id, so any status fired before /voice runs
        # (only "initiated" in practice) won't find this message — that's
        # acceptable; the modal is already showing locally from
        # onCallInitiated and "ringing" is the first state we care about.
        message = await msg_builder.create(
            content=f"Outgoing call to {to_phone}",
            content_type=ContentType.voice_call,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            contact_id=self.contact.id,
            channel_type=ChannelType.phone_call,
            status=MessageStatus.pending,
            sender_name=sender_name,
            sender_email=sender_email,
            content_attributes={
                "data": {
                    "status": "initiated",
                    "call_direction": "outbound",
                    "from": from_phone,
                    "to": to_phone,
                }
            },
        )

        return conversation, message
