from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from pydantic import BaseModel, model_validator
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import (
    CurrentUser,
    UcCarrierScope,
    assert_in_uc_scope,
    get_uc_db,
    get_uc_dispatcher,
)
from src.events.types import UcEventType
from src.schemas.uc_contact import ContactRead
from src.schemas.uc_conversation import (
    ConversationRead,
    ConversationUpdate,
)
from src.schemas.uc_inbox import InboxRead
from src.schemas.uc_message import MessageRead
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.email.send import SendEmailService
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
from src.services.unifiedchat_service.sms.send import SendSmsService

logger = structlog.get_logger(__name__)

# Fields to exclude when validating ORM → schema to avoid triggering
# lazy-loaded relationship access outside a greenlet context.
_CONVERSATION_RELATIONSHIP_FIELDS = {"contact", "inbox", "messages", "participants"}


def _validate_conversation(conversation: UcConversation) -> ConversationRead:
    """Build ConversationRead without touching lazy-loaded relationships."""
    data = {
        k: v
        for k, v in conversation.__dict__.items()
        if not k.startswith("_") and k not in _CONVERSATION_RELATIONSHIP_FIELDS
    }
    return ConversationRead.model_validate(data)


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


async def _gather_conversation_meta(
    db: AsyncSession,
    user_id: int,
    conversation_ids: list[int],
) -> tuple[dict[int, int], dict[int, UcMessage]]:
    """Return (unread_map, last_msg_map) in one pass."""
    unread_map = await _get_unread_counts(db, user_id, conversation_ids)
    last_msg_map = await _get_last_messages(db, conversation_ids)
    return unread_map, last_msg_map


class NewConversationChannel(StrEnum):
    email = "email"
    phone = "phone"


class ConversationStartRequest(BaseModel):
    inbox_id: int
    channel: NewConversationChannel
    email: str | None = None
    phone_number: str | None = None
    name: str | None = None
    initial_message: str | None = None

    @model_validator(mode="after")
    def validate_recipient(self):
        if self.channel == NewConversationChannel.email:
            if not (self.email and self.email.strip()):
                raise ValueError("email is required when channel is 'email'")
        elif self.channel == NewConversationChannel.phone:
            if not (self.phone_number and self.phone_number.strip()):
                raise ValueError("phone_number is required when channel is 'phone'")
        return self


class ConversationStartResponse(BaseModel):
    conversation: ConversationRead
    created: bool


async def _find_or_create_contact(
    db: AsyncSession,
    channel: NewConversationChannel,
    email: str | None,
    phone_number: str | None,
    name: str | None,
    carrier_id: int | None,
) -> UcContact:
    """Find an existing contact by (email/phone, carrier_id) or create one.

    Contacts are scoped per-carrier: a row with the same email/phone but a
    different carrier_id is a distinct contact and will not be reused.
    """
    stmt = select(UcContact)
    if channel == NewConversationChannel.email:
        normalized = (email or "").strip().lower()
        stmt = stmt.where(sa.func.lower(UcContact.email) == normalized)
    else:
        normalized = (phone_number or "").strip()
        stmt = stmt.where(UcContact.phone_number == normalized)

    if carrier_id is None:
        stmt = stmt.where(UcContact.carrier_id.is_(None))
    else:
        stmt = stmt.where(UcContact.carrier_id == carrier_id)

    existing = (await db.exec(stmt.limit(1))).first()
    if existing:
        return existing

    contact = UcContact(
        name=(name or "").strip() or None,
        email=email.strip() if channel == NewConversationChannel.email else None,
        phone_number=phone_number.strip()
        if channel == NewConversationChannel.phone
        else None,
        is_guest=carrier_id is None,
        carrier_id=carrier_id,
    )
    await contact.save(db)
    logger.info(
        "uc_contact_created",
        contact_id=contact.id,
        channel=channel.value,
        is_guest=contact.is_guest,
    )
    return contact


@router.get("/", response_model=list[ConversationRead])
async def list_conversations(
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    carrier_id: int | None = None,
    inbox_id: int | None = None,
    status_filter: str | None = Query(None, max_length=20),
    assignee_id: int | None = None,
    contact_type: str | None = Query(None, max_length=20),
    blocked_only: bool = False,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List conversations scoped by the user's role.

    carrier_id: when provided, narrows the result to a single carrier the user
    has access to. Must fall within the user's carrier_scope for non-admins.

    contact_type filters by the associated contact:
      - "client": is_guest=False, carrier_id IS NOT NULL, driver_id IS NULL
      - "driver": is_guest=False, driver_id IS NOT NULL
      - "guest": is_guest=True

    blocked_only: when True, returns only conversations with blocked contacts.
    By default, blocked contacts' conversations are excluded.
    """

    stmt = select(UcConversation)

    # Admin: no carrier filter. Non-admin: filter to their carriers.
    if carrier_scope is not None:
        stmt = stmt.where(UcConversation.carrier_id.in_(carrier_scope))

    if carrier_id is not None:
        assert_in_uc_scope(carrier_scope, carrier_id)
        stmt = stmt.where(UcConversation.carrier_id == carrier_id)
    if inbox_id is not None:
        stmt = stmt.where(UcConversation.inbox_id == inbox_id)
    if status_filter is not None:
        stmt = stmt.where(UcConversation.status == status_filter)
    if assignee_id is not None:
        stmt = stmt.where(UcConversation.assignee_id == assignee_id)

    if blocked_only:
        stmt = stmt.join(UcContact, UcConversation.contact_id == UcContact.id).where(
            UcContact.is_blocked.is_(True)
        )
    else:
        # Filter by contact type via join on uc_contacts
        if contact_type is not None:
            stmt = stmt.join(UcContact, UcConversation.contact_id == UcContact.id)
            if contact_type == "client":
                stmt = stmt.where(
                    UcContact.is_guest.is_(False),
                    UcContact.carrier_id.isnot(None),
                    UcContact.driver_id.is_(None),
                    UcContact.is_blocked.is_(False),
                )
            elif contact_type == "driver":
                stmt = stmt.where(
                    UcContact.is_guest.is_(False),
                    UcContact.driver_id.isnot(None),
                    UcContact.is_blocked.is_(False),
                )
            elif contact_type == "guest":
                stmt = stmt.where(
                    UcContact.is_guest.is_(True), UcContact.is_blocked.is_(False)
                )

    # Order by latest message activity, falling back to the conversation's
    # created_at when no messages exist yet.
    last_msg_sub = (
        select(
            UcMessage.conversation_id,
            sa.func.max(UcMessage.created_at).label("last_at"),
        )
        .group_by(UcMessage.conversation_id)
        .subquery()
    )
    stmt = (
        stmt.outerjoin(
            last_msg_sub, UcConversation.id == last_msg_sub.c.conversation_id
        )
        .order_by(
            sa.func.coalesce(last_msg_sub.c.last_at, UcConversation.created_at).desc()
        )
        .offset(offset)
        .limit(limit)
    )
    result = await db.exec(stmt)
    conversations = list(result.all())

    # Compute unread counts and last messages
    conv_ids = [c.id for c in conversations]
    inbox_ids = list({c.inbox_id for c in conversations})
    unread_map, last_msg_map = await _gather_conversation_meta(
        db,
        current_user.id,
        conv_ids,
    )

    # Batch-load contacts and inboxes for embedding
    contact_ids = list({c.contact_id for c in conversations})
    contact_map: dict[int, UcContact] = {}
    if contact_ids:
        contact_result = await db.exec(
            select(UcContact).where(UcContact.id.in_(contact_ids))
        )
        contact_map = {c.id: c for c in contact_result.all()}

    inbox_map: dict[int, UcInbox] = {}
    if inbox_ids:
        inbox_result = await db.exec(select(UcInbox).where(UcInbox.id.in_(inbox_ids)))
        inbox_map = {i.id: i for i in inbox_result.all()}

    items = []
    for conv in conversations:
        data = _validate_conversation(conv)
        data.unread_count = unread_map.get(conv.id, 0)
        msg = last_msg_map.get(conv.id)
        if msg:
            data.last_message = MessageRead.model_validate(msg)
        # Embed related contact and inbox
        contact = contact_map.get(conv.contact_id)
        if contact:
            data.contact = ContactRead.model_validate(contact)
        inbox = inbox_map.get(conv.inbox_id)
        if inbox:
            data.inbox = InboxRead.model_validate(inbox)
        items.append(data)

    logger.info(
        "conversations_listed",
        user_id=current_user.id,
        count=len(conversations),
        carrier_id=carrier_id,
        status_filter=status_filter,
        contact_type=contact_type,
    )
    return items


@router.post(
    "/",
    response_model=ConversationStartResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_conversation(
    body: ConversationStartRequest,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Start a new conversation with a recipient by email or phone.

    Finds or creates a contact by email/phone, finds or creates the
    conversation in the given inbox, and optionally sends an initial
    message. If a conversation already exists for this contact+inbox,
    it is returned instead of creating a new one.

    Telegram is not supported here because Telegram bots cannot
    initiate chats with users who haven't first messaged the bot.
    """
    inbox = await UcInbox.find(db, body.inbox_id)
    if not inbox:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inbox not found")
    assert_in_uc_scope(carrier_scope, inbox.carrier_id)

    # When the carrier inbox flags ``use_system_default`` for the requested
    # channel, ``transport_inbox`` resolves to the platform primary inbox so
    # we send through the shared mailbox / Twilio number. The conversation,
    # contact, and messages still belong to the carrier's own ``inbox``.
    if body.channel == NewConversationChannel.email:
        transport_inbox = await resolve_transport_inbox(db, inbox, "email")
        if not (
            transport_inbox.email
            or getattr(transport_inbox, "agentmail_mailbox_id", None)
        ):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "This inbox is not configured for email",
            )
        channel_type = ChannelType.email
    else:
        transport_inbox = await resolve_transport_inbox(db, inbox, "phone")
        if not transport_inbox.phone_number:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "This inbox is not configured for Voice Call and SMS",
            )
        channel_type = ChannelType.sms

    contact = await _find_or_create_contact(
        db=db,
        channel=body.channel,
        email=body.email,
        phone_number=body.phone_number,
        name=body.name,
        carrier_id=inbox.carrier_id,
    )

    if contact.is_blocked:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Contact is blocked")

    builder = ConversationBuilder(
        db=db,
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=inbox.carrier_id,
        lock_to_single=inbox.lock_to_single_conversation,
    )
    conversation, created = await builder.find_or_create(
        status=ConversationStatus.open,
    )

    if body.initial_message and body.initial_message.strip():
        parts = [
            getattr(current_user, "first_name", None),
            getattr(current_user, "last_name", None),
        ]
        sender_name = " ".join(p for p in parts if p) or None
        sender_email = getattr(current_user, "email", None)

        if channel_type == ChannelType.email:
            service = SendEmailService(
                db=db,
                inbox=inbox,
                conversation=conversation,
                transport_inbox=transport_inbox,
            )
            message = await service.send_text(
                content=body.initial_message,
                sender_id=current_user.id,
                sender_name=sender_name,
                sender_email=sender_email,
            )
        else:
            service = SendSmsService(
                db=db,
                inbox=inbox,
                conversation=conversation,
                transport_inbox=transport_inbox,
            )
            message = await service.send_text(
                content=body.initial_message,
                sender_id=current_user.id,
                sender_name=sender_name,
                sender_email=sender_email,
            )

        await dispatcher.dispatch(
            UcEventType.MESSAGE_CREATED,
            {
                "carrier_id": conversation.carrier_id,
                "conversation_id": conversation.id,
                "message_id": message.id,
                "event": UcEventType.MESSAGE_CREATED.value,
            },
        )

    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": inbox.id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "conversation_started",
        user_id=current_user.id,
        conversation_id=conversation.id,
        contact_id=contact.id,
        created=created,
        channel=body.channel.value,
        with_initial_message=bool(body.initial_message),
    )

    unread_map, last_msg_map = await _gather_conversation_meta(
        db, current_user.id, [conversation.id]
    )
    data = _validate_conversation(conversation)
    data.unread_count = unread_map.get(conversation.id, 0)
    msg = last_msg_map.get(conversation.id)
    if msg:
        data.last_message = MessageRead.model_validate(msg)
    data.contact = ContactRead.model_validate(contact)
    data.inbox = InboxRead.model_validate(inbox)

    return ConversationStartResponse(conversation=data, created=created)


@router.get("/{conversation_id}", response_model=ConversationRead)
async def get_conversation(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single conversation by ID."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    unread_map, last_msg_map = await _gather_conversation_meta(
        db,
        current_user.id,
        [conversation.id],
    )
    data = _validate_conversation(conversation)
    data.unread_count = unread_map.get(conversation.id, 0)
    msg = last_msg_map.get(conversation.id)
    if msg:
        data.last_message = MessageRead.model_validate(msg)
    # Embed related contact and inbox
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        data.contact = ContactRead.model_validate(contact)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    if inbox:
        data.inbox = InboxRead.model_validate(inbox)
    return data


@router.patch("/{conversation_id}", response_model=ConversationRead)
async def update_conversation(
    conversation_id: int,
    body: ConversationUpdate,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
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
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    old_status = conversation.status
    data = body.model_dump(exclude_unset=True)
    for key, value in data.items():
        setattr(conversation, key, value)
    await conversation.save(db)

    if "status" in data and data["status"] != old_status:
        await dispatcher.dispatch(
            UcEventType.CONVERSATION_STATUS_CHANGED,
            {
                "carrier_id": conversation.carrier_id,
                "conversation_id": conversation.id,
                "old_status": old_status,
                "new_status": conversation.status,
                "event": UcEventType.CONVERSATION_STATUS_CHANGED.value,
            },
        )

    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": conversation.inbox_id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "conversation_updated",
        conversation_id=conversation.id,
        user_id=current_user.id,
        fields=list(data.keys()),
    )

    unread_map, last_msg_map = await _gather_conversation_meta(
        db,
        current_user.id,
        [conversation.id],
    )
    result = _validate_conversation(conversation)
    result.unread_count = unread_map.get(conversation.id, 0)
    msg = last_msg_map.get(conversation.id)
    if msg:
        result.last_message = MessageRead.model_validate(msg)
    # Embed related contact and inbox
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        result.contact = ContactRead.model_validate(contact)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    if inbox:
        result.inbox = InboxRead.model_validate(inbox)
    return result


@router.post("/{conversation_id}/read", status_code=status.HTTP_204_NO_CONTENT)
async def mark_conversation_read(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> None:
    """Mark a conversation as read for the current user (sets last_seen_at to now)."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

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


@router.post("/{conversation_id}/restore", response_model=ConversationRead)
async def restore_conversation(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Restore an archived conversation back to open status."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    if conversation.status != ConversationStatus.archived:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Conversation is not archived",
        )

    old_status = conversation.status
    conversation.status = ConversationStatus.open
    await conversation.save(db)

    await dispatcher.dispatch(
        UcEventType.CONVERSATION_STATUS_CHANGED,
        {
            "carrier_id": conversation.carrier_id,
            "conversation_id": conversation.id,
            "old_status": old_status,
            "new_status": conversation.status,
            "event": UcEventType.CONVERSATION_STATUS_CHANGED.value,
        },
    )
    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": conversation.inbox_id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "conversation_restored",
        conversation_id=conversation.id,
        user_id=current_user.id,
    )

    unread_map, last_msg_map = await _gather_conversation_meta(
        db, current_user.id, [conversation.id]
    )
    result = _validate_conversation(conversation)
    result.unread_count = unread_map.get(conversation.id, 0)
    msg = last_msg_map.get(conversation.id)
    if msg:
        result.last_message = MessageRead.model_validate(msg)
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        result.contact = ContactRead.model_validate(contact)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    if inbox:
        result.inbox = InboxRead.model_validate(inbox)
    return result


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> None:
    """Delete a conversation and all its messages."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    inbox_id = conversation.inbox_id
    carrier_id = conversation.carrier_id
    await conversation.delete(db)

    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": carrier_id,
            "inbox_id": inbox_id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "conversation_deleted",
        conversation_id=conversation_id,
        user_id=current_user.id,
    )
