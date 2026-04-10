from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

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
from src.unifiedchat.schemas.conversation import (
    ConversationRead,
    ConversationUpdate,
)
from src.unifiedchat.schemas.message import MessageRead

logger = structlog.get_logger(__name__)
router = APIRouter()


async def _get_unread_counts(
    db: AsyncSession,
    user_id: int,
    conversation_ids: list[int],
) -> dict[int, int]:
    """Return {conversation_id: unread_count} for the given user."""
    if not conversation_ids:
        return {}

    # Sub-query: last_seen_at per conversation for this user
    participant_sub = (
        select(
            UcConversationParticipant.conversation_id,
            UcConversationParticipant.last_seen_at,
        )
        .where(
            UcConversationParticipant.user_id == user_id,
            UcConversationParticipant.conversation_id.in_(conversation_ids),
        )
        .subquery()
    )

    # Count messages created after last_seen_at (or all messages if no participant row)
    stmt = (
        select(
            UcMessage.conversation_id,
            sa.func.count(UcMessage.id).label("unread"),
        )
        .outerjoin(
            participant_sub,
            UcMessage.conversation_id == participant_sub.c.conversation_id,
        )
        .where(
            UcMessage.conversation_id.in_(conversation_ids),
            sa.or_(
                participant_sub.c.last_seen_at.is_(None),
                UcMessage.created_at > participant_sub.c.last_seen_at,
            ),
        )
        .group_by(UcMessage.conversation_id)
    )

    result = await db.exec(stmt)
    return {row.conversation_id: row.unread for row in result.all()}


async def _get_last_messages(
    db: AsyncSession,
    conversation_ids: list[int],
) -> dict[int, UcMessage]:
    """Return {conversation_id: last_message} for the given conversations."""
    if not conversation_ids:
        return {}

    # Subquery: max message id per conversation
    latest_sub = (
        select(
            UcMessage.conversation_id,
            sa.func.max(UcMessage.id).label("max_id"),
        )
        .where(UcMessage.conversation_id.in_(conversation_ids))
        .group_by(UcMessage.conversation_id)
        .subquery()
    )

    stmt = select(UcMessage).join(
        latest_sub,
        sa.and_(
            UcMessage.conversation_id == latest_sub.c.conversation_id,
            UcMessage.id == latest_sub.c.max_id,
        ),
    )
    result = await db.exec(stmt)
    return {msg.conversation_id: msg for msg in result.all()}


async def _get_channel_types(
    db: AsyncSession,
    inbox_ids: list[int],
) -> dict[int, str]:
    """Return {inbox_id: channel_type} for the given inboxes."""
    if not inbox_ids:
        return {}
    stmt = select(UcInbox.id, UcInbox.channel_type).where(UcInbox.id.in_(inbox_ids))
    result = await db.exec(stmt)
    return {row.id: row.channel_type for row in result.all()}


async def _gather_conversation_meta(
    db: AsyncSession,
    user_id: int,
    conversation_ids: list[int],
    inbox_ids: list[int],
) -> tuple[dict[int, int], dict[int, UcMessage], dict[int, str]]:
    """Return (unread_map, last_msg_map, channel_type_map) in one pass."""
    unread_map = await _get_unread_counts(db, user_id, conversation_ids)
    last_msg_map = await _get_last_messages(db, conversation_ids)
    channel_type_map = await _get_channel_types(db, inbox_ids)
    return unread_map, last_msg_map, channel_type_map


@router.get("/", response_model=list[ConversationRead])
async def list_conversations(
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    inbox_id: int | None = None,
    status_filter: str | None = None,
    assignee_id: int | None = None,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List conversations scoped by the user's role."""
    stmt = select(UcConversation)

    # Admin: no account filter. Non-admin: filter to their clients.
    if account_scope is not None:
        stmt = stmt.where(UcConversation.account_id.in_(account_scope))

    if inbox_id is not None:
        stmt = stmt.where(UcConversation.inbox_id == inbox_id)
    if status_filter is not None:
        stmt = stmt.where(UcConversation.status == status_filter)
    if assignee_id is not None:
        stmt = stmt.where(UcConversation.assignee_id == assignee_id)

    stmt = stmt.order_by(UcConversation.created_at.desc())
    result = await db.exec(stmt)
    conversations = list(result.all())

    # Compute unread counts, last messages, and channel types
    conv_ids = [c.id for c in conversations]
    inbox_ids = list({c.inbox_id for c in conversations})
    unread_map, last_msg_map, channel_type_map = await _gather_conversation_meta(
        db,
        current_user.id,
        conv_ids,
        inbox_ids,
    )

    items = []
    for conv in conversations:
        data = ConversationRead.model_validate(conv)
        data.unread_count = unread_map.get(conv.id, 0)
        data.channel_type = channel_type_map.get(conv.inbox_id)
        msg = last_msg_map.get(conv.id)
        if msg:
            msg_data = MessageRead.model_validate(msg)
            msg_data.channel_type = data.channel_type
            data.last_message = msg_data
        items.append(data)

    logger.info(
        "conversations_listed",
        user_id=current_user.id,
        count=len(conversations),
        inbox_id=inbox_id,
        status_filter=status_filter,
    )
    return items


@router.get("/{conversation_id}", response_model=ConversationRead)
async def get_conversation(
    conversation_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single conversation by ID."""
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

    unread_map, last_msg_map, channel_type_map = await _gather_conversation_meta(
        db,
        current_user.id,
        [conversation.id],
        [conversation.inbox_id],
    )
    data = ConversationRead.model_validate(conversation)
    data.unread_count = unread_map.get(conversation.id, 0)
    data.channel_type = channel_type_map.get(conversation.inbox_id)
    msg = last_msg_map.get(conversation.id)
    if msg:
        msg_data = MessageRead.model_validate(msg)
        msg_data.channel_type = data.channel_type
        data.last_message = msg_data
    return data


@router.patch("/{conversation_id}", response_model=ConversationRead)
async def update_conversation(
    conversation_id: int,
    body: ConversationUpdate,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Update a conversation (status, assignee, priority, etc.)."""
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

    old_status = conversation.status
    data = body.model_dump(exclude_unset=True)
    for key, value in data.items():
        setattr(conversation, key, value)
    await conversation.save(db)

    if "status" in data and data["status"] != old_status:
        await dispatcher.dispatch(
            EventType.CONVERSATION_STATUS_CHANGED,
            {
                "account_id": conversation.account_id,
                "conversation_id": conversation.id,
                "old_status": old_status,
                "new_status": conversation.status,
                "event": EventType.CONVERSATION_STATUS_CHANGED.value,
            },
        )

    await dispatcher.dispatch(
        EventType.INBOX_UPDATED,
        {
            "account_id": conversation.account_id,
            "inbox_id": conversation.inbox_id,
            "event": EventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "conversation_updated",
        conversation_id=conversation.id,
        user_id=current_user.id,
        fields=list(data.keys()),
    )

    unread_map, last_msg_map, channel_type_map = await _gather_conversation_meta(
        db,
        current_user.id,
        [conversation.id],
        [conversation.inbox_id],
    )
    result = ConversationRead.model_validate(conversation)
    result.unread_count = unread_map.get(conversation.id, 0)
    result.channel_type = channel_type_map.get(conversation.inbox_id)
    msg = last_msg_map.get(conversation.id)
    if msg:
        msg_data = MessageRead.model_validate(msg)
        msg_data.channel_type = result.channel_type
        result.last_message = msg_data
    return result


@router.post("/{conversation_id}/read", status_code=status.HTTP_204_NO_CONTENT)
async def mark_conversation_read(
    conversation_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> None:
    """Mark a conversation as read for the current user (sets last_seen_at to now)."""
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

    # Upsert participant row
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

    logger.info(
        "conversation_marked_read",
        conversation_id=conversation_id,
        user_id=current_user.id,
    )
