from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.dependencies import get_uc_db
from src.unifiedchat.models.channels.phone import ChannelPhone
from src.unifiedchat.models.contact import UcContact
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.services.voice.outbound_call_builder import OutboundCallBuilder
from src.unifiedchat.services.voice.provider.twilio_adapter import TwilioAdapter

logger = structlog.get_logger(__name__)
router = APIRouter()


class CallCreate(SQLModel):
    inbox_id: int
    sender_id: int


class VoiceTokenRead(SQLModel):
    token: str


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_call(
    contact_id: int,
    body: CallCreate,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Initiate an outbound call to a contact."""
    contact = await UcContact.find(db, contact_id)
    if not contact or not contact.phone_number:
        logger.warning("call_create_contact_not_found", contact_id=contact_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Contact not found or has no phone number",
        )

    inbox = await UcInbox.find(db, body.inbox_id)
    if not inbox:
        logger.warning("call_create_inbox_not_found", inbox_id=body.inbox_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )

    result = await db.exec(
        select(ChannelPhone).where(ChannelPhone.inbox_id == inbox.id)
    )
    channel = result.first()
    if not channel:
        logger.warning("call_create_no_phone_channel", inbox_id=inbox.id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inbox has no phone channel configured",
        )

    builder = OutboundCallBuilder(db=db, channel=channel, inbox=inbox)
    conversation, message = await builder.initiate(
        to_phone=contact.phone_number,
        contact_id=contact.id,
        sender_id=body.sender_id,
    )

    logger.info(
        "outbound_call_initiated",
        conversation_id=conversation.id,
        contact_id=contact_id,
        inbox_id=inbox.id,
        call_sid=conversation.additional_attributes.get("call_sid"),
    )
    call_data = (message.content_attributes or {}).get("data", {})
    return {
        "conversation_id": conversation.id,
        "message_id": message.id,
        "call_sid": call_data.get("call_sid"),
    }


@router.post("/token", response_model=VoiceTokenRead)
async def get_voice_token(
    identity: str,
) -> Any:
    """Generate a Twilio access token for WebRTC voice client."""
    adapter = TwilioAdapter()
    token = adapter.generate_access_token(identity)
    logger.info("voice_token_generated", identity=identity)
    return {"token": token}
