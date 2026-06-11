from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from fleetmule_core.schemas.task import TaskRead
from pydantic import BaseModel, model_validator
from sqlalchemy import case, func
from sqlmodel import desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import (
    CurrentUser,
    UcCarrierScope,
    assert_in_uc_scope,
    get_uc_db,
    get_uc_dispatcher,
    uc_scope_filter,
)
from src.api.v1.pagination import FleetPage, paginate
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
from src.services.unifiedchat_service.channel_permissions import (
    assert_can_send_channel,
    conversation_visible,
    get_allowed_channels,
    get_conversation_channels,
    is_unrestricted,
    message_channel_allowed,
)
from src.services.unifiedchat_service.contact_resolver import (
    find_contact_for_carrier,
    normalize_email,
    normalize_phone,
)
from src.services.unifiedchat_service.email.send import SendEmailService
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
from src.services.unifiedchat_service.sms.send import SendSmsService

logger = structlog.get_logger(__name__)

# Fields to exclude when validating ORM → schema to avoid triggering
# lazy-loaded relationship access outside a greenlet context.
_CONVERSATION_RELATIONSHIP_FIELDS = {"contact", "inbox", "messages", "participants"}

# Driver lifecycle stages that represent a candidate (in the hiring pipeline)
# vs. an onboarded driver. Mirrors the set used in documents/esign endpoints.
_CANDIDATE_LIFECYCLE_STAGES = (
    LifecycleStage.lead,
    LifecycleStage.screening,
    LifecycleStage.background_check,
    LifecycleStage.offer,
    LifecycleStage.onboarding,
)

# Maps the inbox-level channel categories the sidebar filters by onto the
# granular per-message ``ChannelType`` values. "phone" spans both SMS and
# voice calls.
_CHANNEL_FILTER_MAP: dict[str, tuple[str, ...]] = {
    "email": (ChannelType.email,),
    "telegram": (ChannelType.telegram,),
    "phone": (ChannelType.sms, ChannelType.phone_call),
}


async def _load_candidate_driver_ids(
    db: AsyncSession, driver_ids: list[int]
) -> set[int]:
    """Return the subset of ``driver_ids`` whose lifecycle stage marks them
    as a candidate (still in the hiring pipeline)."""
    if not driver_ids:
        return set()
    stmt = select(Driver.id).where(
        Driver.id.in_(driver_ids),
        Driver.lifecycle_stage.in_(_CANDIDATE_LIFECYCLE_STAGES),
    )
    result = await db.exec(stmt)
    return set(result.all())


def _contact_read_with_candidate_flag(
    contact: UcContact, candidate_driver_ids: set[int]
) -> ContactRead:
    data = ContactRead.model_validate(contact)
    if contact.driver_id is not None and contact.driver_id in candidate_driver_ids:
        data.is_candidate = True
    return data


async def _build_contact_read_single(
    db: AsyncSession, contact: UcContact
) -> ContactRead:
    """Build ContactRead for a single contact, looking up the linked driver's
    lifecycle stage when present to populate ``is_candidate``."""
    candidate_ids: set[int] = set()
    if contact.driver_id is not None:
        candidate_ids = await _load_candidate_driver_ids(db, [contact.driver_id])
    return _contact_read_with_candidate_flag(contact, candidate_ids)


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
    # Both identifiers are accepted independently. Callers that know the full
    # contact identity (driver/candidate profile clicks) should send both so
    # the same person can never produce two contacts under one carrier — one
    # email-only and one phone-only.
    email: str | None = None
    phone_number: str | None = None
    name: str | None = None
    # When launched from a driver / candidate profile page, the caller passes
    # the driver row id so the resulting contact is linked to that person
    # (and promoted out of "guest" status). Backfilled onto an existing
    # matching contact when missing.
    driver_id: int | None = None
    initial_message: str | None = None
    # Optional subject for the initial message. Only meaningful when channel
    # is "email"; ignored for SMS/phone.
    subject: str | None = None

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
    email: str | None,
    phone_number: str | None,
    name: str | None,
    carrier_id: int | None,
    driver_id: int | None = None,
) -> UcContact:
    """Find an existing contact by (carrier_id, email OR phone) or create one.

    The OR'd lookup ensures a person who already has a contact under this
    carrier (matched by either identifier) is reused, even when only the
    other identifier was provided originally. When creating a new contact
    and both identifiers are present, both are stored so the next inbound
    message on the other channel finds the same row.

    When ``driver_id`` is provided (launch from a driver / candidate profile
    page), the contact is linked to that driver row and promoted out of
    guest status. An existing match is backfilled with the link when it
    was previously unlinked.
    """
    norm_email = normalize_email(email)
    norm_phone = normalize_phone(phone_number)

    norm_name = (name or "").strip() or None

    existing = await find_contact_for_carrier(
        db,
        carrier_id=carrier_id,
        email=norm_email,
        phone_number=norm_phone,
    )
    if existing:
        # Backfill the channel that was missing on the existing row so a
        # subsequent inbound on that channel matches by direct lookup.
        changed = False
        if norm_email and not existing.email:
            existing.email = norm_email
            changed = True
        if norm_phone and not existing.phone_number:
            existing.phone_number = norm_phone
            changed = True
        if norm_name and not existing.name:
            existing.name = norm_name
            changed = True
        if driver_id is not None and existing.driver_id is None:
            existing.driver_id = driver_id
            existing.is_guest = False
            changed = True
        if changed:
            await existing.save(db)
            logger.info(
                "uc_contact_backfilled",
                contact_id=existing.id,
                carrier_id=carrier_id,
                driver_id=existing.driver_id,
            )
        return existing

    contact = UcContact(
        name=norm_name,
        email=norm_email,
        phone_number=norm_phone,
        is_guest=carrier_id is None and driver_id is None,
        carrier_id=carrier_id,
        driver_id=driver_id,
    )
    await contact.save(db)
    logger.info(
        "uc_contact_created",
        contact_id=contact.id,
        carrier_id=carrier_id,
        driver_id=driver_id,
        is_guest=contact.is_guest,
        has_email=bool(norm_email),
        has_phone=bool(norm_phone),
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
    channel_type: str | None = Query(None, max_length=20),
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
      - "driver": is_guest=False, driver_id IS NOT NULL,
                  driver.lifecycle_stage NOT IN (hiring stages)
      - "candidate": is_guest=False, driver_id IS NOT NULL,
                     driver.lifecycle_stage IN (lead, screening,
                     background_check, offer, onboarding)
      - "guest": is_guest=True

    channel_type filters by the conversation's latest message channel, mapped
    to the inbox-level channel categories used by the sidebar:
      - "email":    latest message channel_type == email
      - "telegram": latest message channel_type == telegram
      - "phone":    latest message channel_type IN (sms, phone_call)
    Unknown values are ignored (no channel narrowing applied).

    blocked_only: when True, returns only conversations with blocked contacts.
    By default, blocked contacts' conversations are excluded.
    """

    scope_where = uc_scope_filter(UcConversation.carrier_id, carrier_scope)
    if scope_where is None:
        return []

    stmt = select(UcConversation).where(scope_where)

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
                stmt = stmt.join(Driver, UcContact.driver_id == Driver.id).where(
                    UcContact.is_guest.is_(False),
                    UcContact.driver_id.isnot(None),
                    UcContact.is_blocked.is_(False),
                    Driver.lifecycle_stage.notin_(_CANDIDATE_LIFECYCLE_STAGES),
                )
            elif contact_type == "candidate":
                stmt = stmt.join(Driver, UcContact.driver_id == Driver.id).where(
                    UcContact.is_guest.is_(False),
                    UcContact.driver_id.isnot(None),
                    UcContact.is_blocked.is_(False),
                    Driver.lifecycle_stage.in_(_CANDIDATE_LIFECYCLE_STAGES),
                )
            elif contact_type == "guest":
                stmt = stmt.where(
                    UcContact.is_guest.is_(True), UcContact.is_blocked.is_(False)
                )

    # Channel narrowing: keep only conversations whose latest message (by id,
    # matching the embedded last_message preview below) is on the requested
    # channel. Independent of every other filter above.
    channel_values = (
        _CHANNEL_FILTER_MAP.get(channel_type) if channel_type is not None else None
    )
    if channel_values:
        latest_msg_id_sub = (
            select(
                UcMessage.conversation_id,
                sa.func.max(UcMessage.id).label("max_id"),
            )
            .group_by(UcMessage.conversation_id)
            .subquery()
        )
        last_channel_sub = (
            select(
                latest_msg_id_sub.c.conversation_id.label("conversation_id"),
                UcMessage.channel_type.label("channel_type"),
            )
            .join(UcMessage, UcMessage.id == latest_msg_id_sub.c.max_id)
            .subquery()
        )
        stmt = stmt.join(
            last_channel_sub,
            UcConversation.id == last_channel_sub.c.conversation_id,
        ).where(last_channel_sub.c.channel_type.in_(channel_values))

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

    # Resolve candidate flag in a single query covering every contact with
    # a linked driver, then index by driver_id for O(1) lookup below.
    contact_driver_ids = [
        c.driver_id for c in contact_map.values() if c.driver_id is not None
    ]
    candidate_driver_ids = await _load_candidate_driver_ids(db, contact_driver_ids)

    inbox_map: dict[int, UcInbox] = {}
    if inbox_ids:
        inbox_result = await db.exec(select(UcInbox).where(UcInbox.id.in_(inbox_ids)))
        inbox_map = {i.id: i for i in inbox_result.all()}

    # Per-role channel access: restricted roles only see conversations whose
    # channel they may view, and never the last-message preview of a channel
    # they can't view. Owner/admin (inboxes.manage) are unrestricted.
    allowed_by_inbox: dict[int, set[str]] = {
        iid: await get_allowed_channels(db, current_user, ibx)
        for iid, ibx in inbox_map.items()
    }
    needs_channel_filter = any(
        not is_unrestricted(a) for a in allowed_by_inbox.values()
    )
    conv_channels = (
        await get_conversation_channels(db, conv_ids) if needs_channel_filter else {}
    )

    items = []
    for conv in conversations:
        allowed = allowed_by_inbox.get(conv.inbox_id, set())
        if not is_unrestricted(allowed) and not conversation_visible(
            allowed, conv_channels.get(conv.id, set())
        ):
            continue
        data = _validate_conversation(conv)
        data.unread_count = unread_map.get(conv.id, 0)
        msg = last_msg_map.get(conv.id)
        if msg and message_channel_allowed(allowed, msg.channel_type):
            data.last_message = MessageRead.model_validate(msg)
        # Embed related contact and inbox
        contact = contact_map.get(conv.contact_id)
        if contact:
            data.contact = _contact_read_with_candidate_flag(
                contact, candidate_driver_ids
            )
        inbox = inbox_map.get(conv.inbox_id)
        if inbox:
            data.inbox = InboxRead.model_validate(inbox)
        items.append(data)

    logger.info(
        "conversations_listed",
        user_id=current_user.id,
        count=len(items),
        carrier_id=carrier_id,
        status_filter=status_filter,
        contact_type=contact_type,
        channel_type=channel_type,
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

    # Per-role channel access: a restricted role can't open a conversation on
    # a channel it isn't allowed to send on.
    await assert_can_send_channel(db, current_user, inbox, channel_type)

    contact = await _find_or_create_contact(
        db=db,
        email=body.email,
        phone_number=body.phone_number,
        name=body.name,
        carrier_id=inbox.carrier_id,
        driver_id=body.driver_id,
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
            email_content_attrs: dict | None = None
            if body.subject and body.subject.strip():
                email_content_attrs = {"subject": body.subject.strip()}
            message = await service.send_text(
                content=body.initial_message,
                sender_id=current_user.id,
                sender_name=sender_name,
                sender_email=sender_email,
                content_attributes=email_content_attrs,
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
    data.contact = await _build_contact_read_single(db, contact)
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
    # Embed related contact and inbox
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        data.contact = await _build_contact_read_single(db, contact)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    if inbox:
        data.inbox = InboxRead.model_validate(inbox)
    # Per-role channel access: don't leak a last-message preview on a channel
    # the caller can't view.
    allowed = (
        await get_allowed_channels(db, current_user, inbox)
        if inbox is not None
        else set()
    )
    msg = last_msg_map.get(conversation.id)
    if msg and (inbox is None or message_channel_allowed(allowed, msg.channel_type)):
        data.last_message = MessageRead.model_validate(msg)
    return data


@router.get("/{conversation_id}/tasks", response_model=FleetPage[TaskRead])
async def list_conversation_tasks(
    conversation_id: int,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    status_filter: TaskStatus | None = None,
) -> Any:
    """List tasks created from this conversation (AI-created and any human
    tasks back-linked to it), newest first, paginated. Powers the conversation
    header's task-history drawer.

    Optional ``status_filter`` narrows to a single status (e.g. ``todo``,
    ``in_progress``, ``done``) for the drawer's status tabs.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)

    stmt = select(Task).where(Task.source_conversation_id == conversation_id)
    if status_filter is not None:
        stmt = stmt.where(Task.status == status_filter)
    stmt = stmt.order_by(desc(Task.created_at), desc(Task.id))

    result = await paginate(db, stmt)

    # Inject subtask counts for each task in the page (mirrors tasks.py).
    if result.items:
        task_ids = [t.id for t in result.items]
        count_stmt = (
            select(
                Subtask.task_id,
                func.count().label("total"),
                func.sum(
                    case((Subtask.is_completed == True, 1), else_=0)  # noqa: E712
                ).label("completed"),
            )
            .where(Subtask.task_id.in_(task_ids))
            .group_by(Subtask.task_id)
        )
        count_result = await db.exec(count_stmt)
        counts_map = {
            row.task_id: (row.total, row.completed or 0) for row in count_result.all()
        }
        for item in result.items:
            total, completed = counts_map.get(item.id, (0, 0))
            object.__setattr__(item, "subtask_count", total)
            object.__setattr__(item, "subtask_completed_count", completed)

    return result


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
        result.contact = await _build_contact_read_single(db, contact)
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
        result.contact = await _build_contact_read_single(db, contact)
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
