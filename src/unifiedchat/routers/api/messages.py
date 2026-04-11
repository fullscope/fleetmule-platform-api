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
from src.unifiedchat.models.message import UcMessage
from src.unifiedchat.schemas.message import MessageCreate, MessageRead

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

    # Resolve channel_type per-message from each message's inbox_id
    # (merged conversations may contain messages from different inboxes)
    inbox_ids = {msg.inbox_id for msg in all_msgs}
    inbox_map: dict[int, str | None] = {}
    for iid in inbox_ids:
        ib = await UcInbox.find(db, iid)
        inbox_map[iid] = ib.channel_type if ib else None

    messages = [
        MessageRead.model_validate(
            msg, update={"channel_type": inbox_map.get(msg.inbox_id)}
        )
        for msg in all_msgs
    ]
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

    # When channel_type is specified (e.g. for non-guest contacts with merged
    # conversations), resolve the matching inbox instead of using the
    # conversation's default inbox.
    inbox_id = conversation.inbox_id
    if body.channel_type:
        inbox_result = await db.exec(
            select(UcInbox).where(UcInbox.channel_type == body.channel_type)
        )
        resolved_inbox = inbox_result.first()
        if resolved_inbox:
            inbox_id = resolved_inbox.id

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

    inbox = await UcInbox.find(db, inbox_id)
    channel_type = inbox.channel_type if inbox else None
    return MessageRead.model_validate(message, update={"channel_type": channel_type})
