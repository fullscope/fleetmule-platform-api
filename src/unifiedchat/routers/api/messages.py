from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.dependencies import (
    AccountScope,
    UcCurrentUser,
    get_uc_db,
    get_uc_dispatcher,
)
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.conversation_participant import UcConversationParticipant
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ChannelType, MessageStatus, UcMessage
from src.unifiedchat.schemas.message import MessageCreate, MessageRead


def _resolve_channel_type(inbox: UcInbox, explicit: str | None = None) -> str | None:
    """Derive channel_type from the inbox when not explicitly provided."""
    if explicit:
        return explicit
    if inbox.email or inbox.agentmail_mailbox_id:
        return ChannelType.email
    if inbox.telegram_id:
        return ChannelType.telegram
    if inbox.phone_number:
        return ChannelType.sms
    return None


logger = structlog.get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=list[MessageRead])
async def list_messages(
    conversation_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List messages for a conversation."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    if account_scope is not None and conversation.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    result = await db.exec(
        select(UcMessage)
        .where(UcMessage.conversation_id == conversation_id)
        .order_by(UcMessage.created_at.asc())
    )
    all_msgs = result.all()

    messages = [MessageRead.model_validate(msg) for msg in all_msgs]
    logger.info(
        "messages_listed",
        conversation_id=conversation_id,
        count=len(messages),
    )
    return messages


@router.post("/", response_model=MessageRead, status_code=status.HTTP_201_CREATED)
async def create_message(
    conversation_id: int,
    body: MessageCreate,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Create a new outgoing message in a conversation."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    if account_scope is not None and conversation.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    inbox_id = conversation.inbox_id
    inbox = await UcInbox.find(db, inbox_id)

    channel_type = body.channel_type
    if not channel_type and inbox:
        channel_type = _resolve_channel_type(inbox, body.channel_type)

    builder = MessageBuilder(
        db=db,
        account_id=conversation.account_id,
        conversation_id=conversation.id,
        inbox_id=inbox_id,
    )
    message = await builder.create(
        content=body.content,
        content_type=body.content_type,
        message_type=body.message_type,
        private=body.private,
        content_attributes=body.content_attributes or {},
        sender_id=current_user.id,
        channel_type=channel_type,
        status=MessageStatus.pending,
    )

    # Update sender's last_seen_at so their own message doesn't count as unread
    stmt = select(UcConversationParticipant).where(
        UcConversationParticipant.user_id == current_user.id,
        UcConversationParticipant.conversation_id == conversation_id,
    )
    result = await db.exec(stmt)
    participant = result.first()

    now = datetime.now(UTC)
    if participant:
        participant.last_seen_at = now
        await participant.save(db)
    else:
        participant = UcConversationParticipant(
            user_id=current_user.id,
            conversation_id=conversation_id,
            last_seen_at=now,
        )
        await participant.save(db)

    await dispatcher.dispatch(
        EventType.MESSAGE_CREATED,
        {
            "account_id": conversation.account_id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.MESSAGE_CREATED.value,
        },
    )

    await dispatcher.dispatch(
        EventType.INBOX_UPDATED,
        {
            "account_id": conversation.account_id,
            "inbox_id": inbox_id,
            "event": EventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "message_created",
        message_id=message.id,
        conversation_id=conversation.id,
        user_id=current_user.id,
        message_type=body.message_type,
    )

    return MessageRead.model_validate(message)
