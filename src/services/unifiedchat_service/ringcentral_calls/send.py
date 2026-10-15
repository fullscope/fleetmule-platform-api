"""Outbound voice via RingCentral.

Persists the outgoing ``voice_call`` message. The actual call is placed by
the operator's browser via the RingCentral Web Phone SDK (mirrors how
Twilio's <Client> dialer works) — when WebRTC isn't available we fall back
to a server-initiated RingOut so an inbox without a browser-registered
operator can still place calls.
"""

from __future__ import annotations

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
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralAuthenticationError,
    RingCentralDeliveryError,
    RingCentralInvalidNumberError,
    RingCentralNotConfiguredError,
)

logger = structlog.get_logger(__name__)


class RingCentralInitiateCallService:
    """Persist outgoing voice_call for the RingCentral provider.

    Two call paths share this service:
      - ``initiate_browser_call`` — for WebRTC browser dialing. We only
        create the message; the browser places the actual call via the
        Web Phone SDK and the resulting telephony session id is stamped
        on the message by the RC webhook handler.
      - ``initiate_ringout`` — server-initiated 2-leg fallback used when
        no browser session is available. The RC API places the call;
        we stamp the returned id immediately on the new message.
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
        self.transport_inbox = transport_inbox or inbox

    async def _setup(self) -> tuple[UcConversation, str, str]:
        if not self.contact.phone_number:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Contact has no phone number",
            )

        service = get_ringcentral_service_for_inbox(self.transport_inbox)
        if not service.is_configured():
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"Inbox {self.transport_inbox.id} has no RingCentral credentials — "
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
        from_phone = self.transport_inbox.phone_number or service.from_number
        return conversation, to_phone, BaseSmsService.format_phone_number(from_phone)

    async def initiate_browser_call(
        self,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> tuple[UcConversation, UcMessage]:
        """Persist the outgoing message; the browser places the WebRTC call."""
        conversation, to_phone, from_phone = await self._setup()

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=conversation.carrier_id,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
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
                    "provider": "ringcentral",
                    "from": from_phone,
                    "to": to_phone,
                }
            },
        )

        return conversation, message

    async def initiate_ringout(
        self,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> tuple[UcConversation, UcMessage]:
        """Server-initiated 2-leg call via RingCentral RingOut."""
        conversation, to_phone, from_phone = await self._setup()
        service = get_ringcentral_service_for_inbox(self.transport_inbox)

        try:
            ringout = await service.initiate_ringout(
                to_phone=to_phone,
                from_phone=from_phone,
            )
        except RingCentralNotConfiguredError as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "RingCentral voice is not configured",
            ) from exc
        except RingCentralAuthenticationError as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "RingCentral authentication failed",
            ) from exc
        except RingCentralInvalidNumberError as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Invalid or unreachable phone number '{to_phone}'",
            ) from exc
        except RingCentralDeliveryError as exc:
            logger.warning("ringcentral_delivery_failed", exc_info=True)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "The call could not be placed",
            ) from exc

        source_id = str(ringout.get("id") or "")
        logger.info("uc_rc_ringout_initiated", id=source_id)

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=conversation.carrier_id,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await msg_builder.create(
            content=f"Outgoing call to {to_phone}",
            content_type=ContentType.voice_call,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            contact_id=self.contact.id,
            channel_type=ChannelType.phone_call,
            source_id=source_id or None,
            status=MessageStatus.pending,
            sender_name=sender_name,
            sender_email=sender_email,
            content_attributes={
                "data": {
                    "status": "initiated",
                    "call_direction": "outbound",
                    "provider": "ringcentral",
                    "ringout_id": source_id,
                    "from": from_phone,
                    "to": to_phone,
                }
            },
        )

        return conversation, message
