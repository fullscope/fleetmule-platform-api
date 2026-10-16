from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_conversation_member import UcConversationMember
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, MessageType, UcMessage
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.schemas.task import TaskRead
from pydantic import BaseModel, model_validator
from sqlalchemy import case, func
from sqlmodel import desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import agent_brief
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
    ConversationMemberCreate,
    ConversationMemberRead,
    ConversationRead,
    ConversationUpdate,
)
from src.schemas.uc_inbox import InboxRead
from src.schemas.uc_message import MessageRead
from src.services.autopilot.membership import is_carrier_member
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.channel_permissions import (
    ChannelAccess,
    assert_can_act_on_conversation,
    assert_can_send_channel,
    channel_access,
    conversation_visible_to,
    message_channel_allowed,
    viewable_messages_clause,
    visible_conversations_clause,
)
from src.services.unifiedchat_service.contact_resolver import (
    digits_only,
    find_or_create_contact,
    normalize_phone,
)
from src.services.unifiedchat_service.conversation_member_service import (
    add_member,
    list_members_for_conversations,
    remove_member,
)
from src.services.unifiedchat_service.email.send import SendEmailService
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
from src.services.unifiedchat_service.sms.send import sms_send_service

logger = structlog.get_logger(__name__)

# Fields to exclude when validating ORM → schema to avoid triggering
# lazy-loaded relationship access outside a greenlet context.
_CONVERSATION_RELATIONSHIP_FIELDS = {
    "contact",
    "inbox",
    "messages",
    "participants",
    "members",
}

# Driver statuses that represent a candidate (in the hiring pipeline)
# vs. an onboarded driver. Mirrors the set used in documents/esign endpoints.
_CANDIDATE_STATUSES = (
    DriverStatus.lead,
    DriverStatus.screening,
    DriverStatus.background_check,
    DriverStatus.offer,
    DriverStatus.onboarding,
)

# Maps the ``channel_type`` filter values onto the granular per-message
# ``ChannelType`` values: the inbox-level categories ("phone" spans both SMS
# and voice calls) and the per-message channels the list's channel chips use.
_CHANNEL_FILTER_MAP: dict[str, tuple[str, ...]] = {
    "email": (ChannelType.email,),
    "telegram": (ChannelType.telegram,),
    "phone": (ChannelType.sms, ChannelType.phone_call),
    "sms": (ChannelType.sms,),
    "phone_call": (ChannelType.phone_call,),
}

# Statuses the inbox files under "Archive": archived, plus the legacy resolved.
_ARCHIVED_STATUSES = (ConversationStatus.archived, ConversationStatus.resolved)


async def _load_candidate_driver_ids(
    db: AsyncSession, driver_ids: list[int]
) -> set[int]:
    """Return the subset of ``driver_ids`` whose status marks them
    as a candidate (still in the hiring pipeline)."""
    if not driver_ids:
        return set()
    stmt = select(Driver.id).where(
        Driver.id.in_(driver_ids),
        Driver.status.in_(_CANDIDATE_STATUSES),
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
    status when present to populate ``is_candidate``."""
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


def _member_read(user: User) -> ConversationMemberRead:
    """Build a member entry (display info for the conversation avatar stack)."""
    return ConversationMemberRead(
        user_id=user.id,
        first_name=user.first_name,
        last_name=user.last_name,
        email=user.email,
        avatar_url=getattr(user, "google_picture", None),
    )


async def _load_members_map(
    db: AsyncSession, conversation_ids: list[int]
) -> dict[int, list[ConversationMemberRead]]:
    """Return ``{conversation_id: [member, ...]}`` for the given conversations.

    Members keep their assignment order. Conversations with no members map to an
    empty list so callers can assign unconditionally.
    """
    member_ids_map = await list_members_for_conversations(db, conversation_ids)
    user_ids = {uid for uids in member_ids_map.values() for uid in uids}
    user_map: dict[int, User] = {}
    if user_ids:
        result = await db.exec(select(User).where(User.id.in_(user_ids)))
        user_map = {u.id: u for u in result.all()}

    out: dict[int, list[ConversationMemberRead]] = {cid: [] for cid in conversation_ids}
    for cid, uids in member_ids_map.items():
        out[cid] = [_member_read(user_map[uid]) for uid in uids if uid in user_map]
    return out


async def _members_for_conversation(
    db: AsyncSession, conversation_id: int
) -> list[ConversationMemberRead]:
    """Return the ordered member list for a single conversation."""
    members_map = await _load_members_map(db, [conversation_id])
    return members_map.get(conversation_id, [])


router = APIRouter()


async def _get_unread_counts(
    db: AsyncSession,
    user_id: int,
    conversation_ids: list[int],
    access: ChannelAccess,
) -> dict[int, int]:
    """Return {conversation_id: unread_count} for the given user.

    Only messages the user may view count (``access`` holds their channels):
    a message on a channel their role cannot open is not something they can
    read.
    """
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
        .join(UcConversation, UcConversation.id == UcMessage.conversation_id)
        .outerjoin(
            participant_sub,
            UcMessage.conversation_id == participant_sub.c.conversation_id,
        )
        .where(
            UcMessage.conversation_id.in_(conversation_ids),
            viewable_messages_clause(access),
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
    access: ChannelAccess,
) -> tuple[dict[int, int], dict[int, UcMessage]]:
    """Return (unread_map, last_msg_map) in one pass."""
    unread_map = await _get_unread_counts(db, user_id, conversation_ids, access)
    last_msg_map = await _get_last_messages(db, conversation_ids)
    return unread_map, last_msg_map


async def _single_conversation_meta(
    db: AsyncSession, user: User, conversation: UcConversation
) -> tuple[int, UcMessage | None]:
    """Unread count and last message of one conversation, as ``user`` sees it.

    Both count only messages on channels the user may view, as the list does.
    """
    access = await channel_access(db, user, [conversation.carrier_id])
    allowed = access.channels(conversation.carrier_id, conversation.inbox_id)
    unread_map, last_msg_map = await _gather_conversation_meta(
        db, user.id, [conversation.id], access
    )
    msg = last_msg_map.get(conversation.id)
    if msg is not None and not message_channel_allowed(allowed, msg.channel_type):
        msg = None
    return unread_map.get(conversation.id, 0), msg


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


def _member_exists_clause(user_id: int):
    """SQL clause: the conversation has *user_id* as a member ("Mine")."""
    return sa.exists().where(
        UcConversationMember.conversation_id == UcConversation.id,
        UcConversationMember.user_id == user_id,
    )


def _no_members_clause():
    """SQL clause: the conversation has no members at all ("Unassigned")."""
    return ~sa.exists().where(UcConversationMember.conversation_id == UcConversation.id)


def _unread_clause(user_id: int, access: ChannelAccess):
    """SQL clause: the conversation has messages *user_id* has not seen.

    Mirrors ``_get_unread_counts``, so it holds exactly when the row's
    ``unread_count`` is above zero: a viewable message newer than the user's
    ``last_seen_at``, or any when they have no participant row.
    """
    seen = (
        sa.exists()
        .where(
            UcConversationParticipant.conversation_id == UcConversation.id,
            UcConversationParticipant.user_id == user_id,
            UcConversationParticipant.last_seen_at >= UcMessage.created_at,
        )
        .correlate(UcConversation, UcMessage)
    )
    return (
        sa.exists()
        .where(
            UcMessage.conversation_id == UcConversation.id,
            viewable_messages_clause(access),
            ~seen,
        )
        .correlate(UcConversation)
    )


# Fewer digits than this in a search term would match most phone numbers, so
# the digits-only phone comparison is skipped for short numeric fragments.
_MIN_PHONE_SEARCH_DIGITS = 3


def _search_clause(q: str, access: ChannelAccess):
    """SQL clause: the conversation matches free-text search term *q*.

    Matches, case-insensitively, the contact's name, email, or phone number,
    the Telegram group title, or the text of any message in the conversation
    (system activity rows excluded). The phone is also compared digits-only so
    "(347) 968" finds "+13479682822". Uses EXISTS rather than a join so it
    composes with the contact-type joins without duplicating rows; each
    EXISTS is correlated to ``UcConversation`` only, because the blocked /
    contact-type filters put ``uc_contacts`` in the outer FROM and plain
    auto-correlation would then strip it out of the subquery.

    Only messages the caller may view are searched, or a match would tell
    them what a message on a channel they cannot open says.

    The message match is a per-conversation walk of the
    ``uc_messages.conversation_id`` index with an unindexed ILIKE, so its cost
    grows with the message volume of the scoped conversations.
    """
    contact_match = [
        UcContact.name.icontains(q, autoescape=True),
        UcContact.email.icontains(q, autoescape=True),
        UcContact.phone_number.icontains(q, autoescape=True),
    ]
    digits = "".join(ch for ch in q if ch.isdigit())
    if len(digits) >= _MIN_PHONE_SEARCH_DIGITS:
        contact_match.append(
            digits_only(UcContact.phone_number).contains(digits, autoescape=True)
        )
    return sa.or_(
        UcConversation.telegram_chat_title.icontains(q, autoescape=True),
        sa.exists()
        .where(UcContact.id == UcConversation.contact_id, sa.or_(*contact_match))
        .correlate(UcConversation),
        sa.exists()
        .where(
            UcMessage.conversation_id == UcConversation.id,
            UcMessage.message_type != MessageType.activity,
            UcMessage.content.icontains(q, autoescape=True),
            viewable_messages_clause(access),
        )
        .correlate(UcConversation),
    )


def _filtered_conversation_stmt(
    *,
    carrier_scope: Any,
    carrier_id: int | None,
    inbox_id: int | None,
    status_filter: str | None,
    contact_type: str | None,
    channel_type: str | None,
    blocked_only: bool,
    q: str | None = None,
    archived: bool | None = None,
    unread_for_user_id: int | None = None,
    access: ChannelAccess,
):
    """Build the base conversation query shared by listing and counting.

    Applies scope, per-role channel visibility (``access``, from
    :func:`_channel_access_in_scope`), carrier, inbox, status, archived,
    unread, blocked/contact-type, search, and channel narrowing — every filter
    except the membership ("Mine"/"Unassigned") and ordering/pagination that
    callers layer on top. Returns ``None`` when the user's scope excludes
    everything.
    """
    scope_where = uc_scope_filter(UcConversation.carrier_id, carrier_scope)
    if scope_where is None:
        return None

    stmt = select(UcConversation).where(
        scope_where, visible_conversations_clause(access)
    )

    if carrier_id is not None:
        assert_in_uc_scope(carrier_scope, carrier_id)
        stmt = stmt.where(UcConversation.carrier_id == carrier_id)
    if inbox_id is not None:
        stmt = stmt.where(UcConversation.inbox_id == inbox_id)
    if status_filter is not None:
        stmt = stmt.where(UcConversation.status == status_filter)
    if archived is True:
        stmt = stmt.where(UcConversation.status.in_(_ARCHIVED_STATUSES))
    elif archived is False:
        stmt = stmt.where(UcConversation.status.notin_(_ARCHIVED_STATUSES))
    if unread_for_user_id is not None:
        stmt = stmt.where(_unread_clause(unread_for_user_id, access))
    search = q.strip() if q else ""
    if search:
        stmt = stmt.where(_search_clause(search, access))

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
                    Driver.status.notin_(_CANDIDATE_STATUSES),
                )
            elif contact_type == "candidate":
                stmt = stmt.join(Driver, UcContact.driver_id == Driver.id).where(
                    UcContact.is_guest.is_(False),
                    UcContact.driver_id.isnot(None),
                    UcContact.is_blocked.is_(False),
                    Driver.status.in_(_CANDIDATE_STATUSES),
                )
            elif contact_type == "guest":
                stmt = stmt.where(
                    UcContact.is_guest.is_(True), UcContact.is_blocked.is_(False)
                )

    # Channel narrowing: keep only conversations whose latest message (by id,
    # matching the embedded last_message preview) is on the requested channel.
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

    return stmt


async def _channel_access_in_scope(
    db: AsyncSession, user: User, carrier_scope: Any
) -> ChannelAccess:
    """The caller's viewable channels on every conversation in their scope."""
    return await channel_access(db, user, carrier_scope.carrier_ids)


@router.get(
    "/",
    response_model=list[ConversationRead],
    operation_id="list_chats",
    openapi_extra=agent_brief(
        "Lists Inbox conversations (SMS, email, Telegram, calls), latest activity first, with contact, last message and your unread count. Messages: get_messages.",
        params={
            "carrier_id": "Only this carrier's conversations; must be a carrier you belong to. Omit for all your carriers.",
            "inbox_id": "Only conversations in this Inbox (one mailbox, number or Telegram connection).",
            "status_filter": "Only conversations with this status: open, pending, resolved, snoozed or archived.",
            "assignee_id": "Only conversations assigned to this user id.",
            "member_user_id": "Only conversations this user id is a member of (their 'Mine' tab).",
            "unassigned": "true returns only conversations with no members.",
            "contact_type": "Only this kind of contact: client, driver, candidate (a driver still in hiring) or guest.",
            "channel_type": "Only conversations whose latest message was on this channel: email, telegram, phone (sms or calls), sms or phone_call.",
            "blocked_only": "true returns only conversations with blocked contacts, which are hidden by default.",
            "q": "Free-text search over contact name, email, phone, Telegram group title and message text, up to 100 characters.",
            "archived": "true = only archived/resolved conversations, false = hide them; omit for all.",
            "unread_only": "true returns only conversations with messages you have not seen.",
            "limit": "Page size, 1-500 (default 200).",
            "offset": "Number of conversations to skip, for paging (default 0).",
        },
    ),
    tags=["agent:inbox"],
)
async def list_conversations(
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    carrier_id: int | None = None,
    inbox_id: int | None = None,
    status_filter: str | None = Query(None, max_length=20),
    assignee_id: int | None = None,
    member_user_id: int | None = None,
    unassigned: bool = False,
    contact_type: str | None = Query(None, max_length=20),
    channel_type: str | None = Query(None, max_length=20),
    blocked_only: bool = False,
    q: str | None = Query(None, max_length=100),
    archived: bool | None = None,
    unread_only: bool = False,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List conversations scoped by the user's role.

    carrier_id: when provided, narrows the result to a single carrier the user
    has access to. Must fall within the user's carrier_scope for non-admins.

    archived: true returns only archived (and legacy resolved) conversations,
    false leaves them out; omitted, every status is listed.

    unread_only: when True, returns only conversations with messages the
    current user has not seen (unread_count > 0).

    contact_type filters by the associated contact:
      - "client": is_guest=False, carrier_id IS NOT NULL, driver_id IS NULL
      - "driver": is_guest=False, driver_id IS NOT NULL,
                  driver.status NOT IN (hiring stages)
      - "candidate": is_guest=False, driver_id IS NOT NULL,
                     driver.status IN (lead, screening,
                     background_check, offer, onboarding)
      - "guest": is_guest=True

    channel_type filters by the conversation's latest message channel:
      - "email":      latest message channel_type == email
      - "telegram":   latest message channel_type == telegram
      - "phone":      latest message channel_type IN (sms, phone_call)
      - "sms":        latest message channel_type == sms
      - "phone_call": latest message channel_type == phone_call
    Unknown values are ignored (no channel narrowing applied).

    blocked_only: when True, returns only conversations with blocked contacts.
    By default, blocked contacts' conversations are excluded.

    q: free-text search over the contact's name, email, and phone number (also
    matched digits-only, ignoring formatting), the Telegram group title, and
    the text of the conversation's messages. Combines with every other filter.
    """

    access = await _channel_access_in_scope(db, current_user, carrier_scope)
    stmt = _filtered_conversation_stmt(
        carrier_scope=carrier_scope,
        carrier_id=carrier_id,
        inbox_id=inbox_id,
        status_filter=status_filter,
        contact_type=contact_type,
        channel_type=channel_type,
        blocked_only=blocked_only,
        q=q,
        archived=archived,
        unread_for_user_id=current_user.id if unread_only else None,
        access=access,
    )
    if stmt is None:
        return []

    if assignee_id is not None:
        stmt = stmt.where(UcConversation.assignee_id == assignee_id)

    # Membership filters power the "Mine" / "Unassigned" tabs server-side.
    # "Mine" → conversations the user is a member of; "Unassigned" → no members.
    if member_user_id is not None:
        stmt = stmt.where(_member_exists_clause(member_user_id))
    if unassigned:
        stmt = stmt.where(_no_members_clause())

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
        db, current_user.id, conv_ids, access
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

    # Per-role channel access: the query above already left out conversations
    # on channels the caller can't view; the last-message preview of a channel
    # they can't view is withheld too.
    items = []
    for conv in conversations:
        allowed = access.channels(conv.carrier_id, conv.inbox_id)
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

    # Embed the member avatar stack for the conversations actually returned.
    members_map = await _load_members_map(db, [item.id for item in items])
    for item in items:
        item.members = members_map.get(item.id, [])

    logger.info(
        "conversations_listed",
        user_id=current_user.id,
        count=len(items),
        carrier_id=carrier_id,
        status_filter=status_filter,
        contact_type=contact_type,
        channel_type=channel_type,
        archived=archived,
        unread_only=unread_only,
        searched=bool(q and q.strip()),
    )
    return items


class ConversationCounts(BaseModel):
    mine: int
    unassigned: int
    all: int


async def _count(db: AsyncSession, stmt) -> int:
    """Count the rows a conversation query would return."""
    result = await db.exec(select(func.count()).select_from(stmt.subquery()))
    return result.one() or 0


@router.get("/counts", response_model=ConversationCounts)
async def conversation_counts(
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    carrier_id: int | None = None,
    inbox_id: int | None = None,
    status_filter: str | None = Query(None, max_length=20),
    contact_type: str | None = Query(None, max_length=20),
    channel_type: str | None = Query(None, max_length=20),
    blocked_only: bool = False,
    q: str | None = Query(None, max_length=100),
    archived: bool | None = None,
    unread_only: bool = False,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Conversation counts per "Mine" / "Unassigned" / "All" tab.

    Honors the same sidebar filters as the list endpoint (carrier, inbox,
    status, contact_type, channel_type, blocked_only, q, archived, unread_only)
    so the tab badges match what each tab would actually show. "Mine" counts
    conversations the current user is a member of; "Unassigned" counts those
    with no members.
    """
    base = _filtered_conversation_stmt(
        carrier_scope=carrier_scope,
        carrier_id=carrier_id,
        inbox_id=inbox_id,
        status_filter=status_filter,
        contact_type=contact_type,
        channel_type=channel_type,
        blocked_only=blocked_only,
        q=q,
        archived=archived,
        unread_for_user_id=current_user.id if unread_only else None,
        access=await _channel_access_in_scope(db, current_user, carrier_scope),
    )
    if base is None:
        return ConversationCounts(mine=0, unassigned=0, all=0)

    all_count = await _count(db, base)
    mine_count = await _count(db, base.where(_member_exists_clause(current_user.id)))
    unassigned_count = await _count(db, base.where(_no_members_clause()))
    return ConversationCounts(
        mine=mine_count, unassigned=unassigned_count, all=all_count
    )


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

    contact = await find_or_create_contact(
        db=db,
        email=body.email,
        phone_number=body.phone_number,
        name=body.name,
        carrier_id=inbox.carrier_id,
        driver_id=body.driver_id,
        channel=channel_type,
    )

    if contact.is_blocked:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Contact is blocked")
    if body.driver_id is not None and contact.driver_id != body.driver_id:
        # The address is on another driver's contact: the message would go out
        # in that driver's thread and the reply be read as theirs.
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "That "
            + ("email address" if channel_type == ChannelType.email else "phone number")
            + " belongs to a contact linked to a different driver",
        )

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
            service = sms_send_service(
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
                to_phone=normalize_phone(body.phone_number),
            )

        await dispatcher.dispatch(
            UcEventType.MESSAGE_CREATED,
            {
                "carrier_id": conversation.carrier_id,
                "inbox_id": conversation.inbox_id,
                "conversation_id": conversation.id,
                "message_id": message.id,
                "channel_type": message.channel_type,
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

    unread_count, msg = await _single_conversation_meta(db, current_user, conversation)
    data = _validate_conversation(conversation)
    data.unread_count = unread_count
    if msg:
        data.last_message = MessageRead.model_validate(msg)
    data.contact = await _build_contact_read_single(db, contact)
    data.inbox = InboxRead.model_validate(inbox)
    data.members = await _members_for_conversation(db, conversation.id)

    return ConversationStartResponse(conversation=data, created=created)


@router.get("/{conversation_id}", response_model=ConversationRead)
async def get_conversation(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single conversation by ID.

    404 for a conversation the list would not show the caller (no message on
    a channel their role may view).
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    if not await conversation_visible_to(db, current_user, conversation):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    unread_count, msg = await _single_conversation_meta(db, current_user, conversation)
    data = _validate_conversation(conversation)
    data.unread_count = unread_count
    # Embed related contact and inbox
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        data.contact = await _build_contact_read_single(db, contact)
    data.inbox = InboxRead.model_validate(inbox)
    if msg:
        data.last_message = MessageRead.model_validate(msg)
    data.members = await _members_for_conversation(db, conversation.id)
    return data


# Carrier owner/admin hold this permission; it gates managing a conversation's
# members (only they can add/remove; everyone in scope can view).
_MANAGE_MEMBERS_PERMISSION = "inboxes.manage"


async def _assert_can_manage_members(
    db: AsyncSession, user: User, conversation: UcConversation
) -> None:
    """Only carrier owner/admin (``inboxes.manage``) may add/remove members.

    Platform-inbox conversations (``carrier_id IS NULL``) are reachable only by
    system admins via the UnifiedChat scope, so management is permitted there.
    """
    if conversation.carrier_id is None:
        return
    if not await has_carrier_permission(
        db, user, conversation.carrier_id, _MANAGE_MEMBERS_PERMISSION
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the carrier owner or admin can manage members.",
        )


async def _assert_can_manage_task_creation(
    db: AsyncSession, user: User, conversation: UcConversation
) -> None:
    """Only a carrier owner/admin (``inboxes.manage``) may toggle AI task creation.

    Unlike member management, there is no platform-inbox (``carrier_id IS NULL``)
    allowance: such conversations never auto-create tasks anyway, and the toggle
    is exclusively a carrier owner/admin control — a system admin without a
    carrier role must not flip it.
    """
    if conversation.carrier_id is None or not await has_carrier_permission(
        db, user, conversation.carrier_id, _MANAGE_MEMBERS_PERMISSION
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the carrier owner or admin can change AI task creation.",
        )


async def _assert_carrier_member(
    db: AsyncSession, conversation: UcConversation, user_id: int, *, detail: str
) -> None:
    """Refuse handing a conversation to a user with no role on its carrier.

    The UC scope proves only that the *caller* may see this conversation; a user
    id in the body is unconstrained, so without this an in-scope caller could
    make another carrier's user a member or the assignee — the two things
    ``analysis_service._resolve_assignee`` picks an AI-created task's assignee
    from. Platform-inbox conversations (``carrier_id IS NULL``) are system-admin
    only and have no carrier to check against, so they are exempt.
    """
    if conversation.carrier_id is None:
        return
    if not await is_carrier_member(
        db, carrier_id=conversation.carrier_id, user_id=user_id
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


def _refuse_service_account(user: User | None, *, detail: str) -> None:
    """Refuse handing a conversation to a service account.

    Molly holds a real carrier role, so :func:`_assert_carrier_member` admits
    her by id although no picker offers her. Members and assignees are staff.
    """
    if getattr(user, "is_service", False):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


async def _dispatch_members_changed(dispatcher, conversation: UcConversation) -> None:
    """Notify clients to refresh after a conversation's member list changes."""
    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": conversation.inbox_id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )


@router.get("/{conversation_id}/members", response_model=list[ConversationMemberRead])
async def list_conversation_members(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List the staff members assigned to a conversation.

    404 for a conversation the caller may not open, as for the single read.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    if not await conversation_visible_to(db, current_user, conversation):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return await _members_for_conversation(db, conversation_id)


@router.post(
    "/{conversation_id}/members",
    response_model=list[ConversationMemberRead],
    status_code=status.HTTP_201_CREATED,
)
async def add_conversation_member(
    conversation_id: int,
    body: ConversationMemberCreate,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Assign a staff user as a member of a conversation.

    Idempotent: assigning a user who is already a member returns the unchanged
    member list, so a conversation never ends up with a duplicate member.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    await _assert_can_manage_members(db, current_user, conversation)

    user = await User.find(db, body.user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    _refuse_service_account(
        user, detail="A service account cannot be a conversation member"
    )
    await _assert_carrier_member(
        db, conversation, body.user_id, detail="User is not a member of this carrier"
    )

    await add_member(db, conversation_id, body.user_id)
    await _dispatch_members_changed(dispatcher, conversation)
    logger.info(
        "conversation_member_added_api",
        conversation_id=conversation_id,
        user_id=body.user_id,
        actor_id=current_user.id,
    )
    return await _members_for_conversation(db, conversation_id)


@router.delete(
    "/{conversation_id}/members/{user_id}",
    response_model=list[ConversationMemberRead],
)
async def remove_conversation_member(
    conversation_id: int,
    user_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Remove a staff user from a conversation's members."""
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    await _assert_can_manage_members(db, current_user, conversation)

    removed = await remove_member(db, conversation_id, user_id)
    if removed:
        await _dispatch_members_changed(dispatcher, conversation)
        logger.info(
            "conversation_member_removed_api",
            conversation_id=conversation_id,
            user_id=user_id,
            actor_id=current_user.id,
        )
    return await _members_for_conversation(db, conversation_id)


@router.get("/{conversation_id}/tasks", response_model=FleetPage[TaskRead])
async def list_conversation_tasks(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    status_filter: TaskStatus | None = None,
) -> Any:
    """List tasks created from this conversation (AI-created and any human
    tasks back-linked to it), newest first, paginated. Powers the conversation
    header's task-history drawer.

    Optional ``status_filter`` narrows to a single status (e.g. ``todo``,
    ``in_progress``, ``done``) for the drawer's status tabs.

    Needs ``tasks.view`` on the conversation's carrier (403), and lists only
    that carrier's tasks: a task row only names the conversation it came
    from, which says nothing about whose task it is.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    if conversation.carrier_id is not None and not await has_carrier_permission(
        db, current_user, conversation.carrier_id, "tasks.view"
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Permission denied"
        )

    # Every task belongs to a carrier, so a platform conversation (no
    # carrier) lists none.
    stmt = select(Task).where(
        Task.source_conversation_id == conversation_id,
        Task.client_id == conversation.carrier_id,
    )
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
    """Update a conversation (status, assignee, priority, etc.).

    A new assignee must hold a role on the conversation's carrier (400 otherwise).
    The caller needs a channel they may send on in the conversation (403).
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    await assert_can_act_on_conversation(db, current_user, conversation)

    old_status = conversation.status
    data = body.model_dump(exclude_unset=True)
    # Toggling AI task creation is a carrier owner/admin-only control; gate it
    # without blocking the other (scope-only) fields in the same request.
    if "ai_task_creation_enabled" in data:
        await _assert_can_manage_task_creation(db, current_user, conversation)
    # Only a *change* of assignee is checked. ``null`` unassigns, and echoing the
    # current assignee back beside another field must still save after that
    # person has left the carrier: this refuses what a request adds, not what the
    # row already holds.
    new_assignee_id = data.get("assignee_id")
    if new_assignee_id is not None and new_assignee_id != conversation.assignee_id:
        await _assert_carrier_member(
            db,
            conversation,
            new_assignee_id,
            detail="Assignee is not a member of this carrier",
        )
        _refuse_service_account(
            await User.find(db, new_assignee_id),
            detail="A service account cannot be a conversation assignee",
        )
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

    unread_count, msg = await _single_conversation_meta(db, current_user, conversation)
    result = _validate_conversation(conversation)
    result.unread_count = unread_count
    if msg:
        result.last_message = MessageRead.model_validate(msg)
    # Embed related contact and inbox
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        result.contact = await _build_contact_read_single(db, contact)
    if inbox:
        result.inbox = InboxRead.model_validate(inbox)
    result.members = await _members_for_conversation(db, conversation.id)
    return result


@router.post("/{conversation_id}/read", status_code=status.HTTP_204_NO_CONTENT)
async def mark_conversation_read(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> None:
    """Mark a conversation as read for the current user (sets last_seen_at to now).

    Open to anyone who can view the conversation; 404 otherwise, as on read.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    if not await conversation_visible_to(db, current_user, conversation):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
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


@router.post("/{conversation_id}/restore", response_model=ConversationRead)
async def restore_conversation(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Restore an archived conversation back to open status.

    Needs a channel the caller may send on in the conversation (403).
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    inbox = await UcInbox.find(db, conversation.inbox_id)
    await assert_can_act_on_conversation(db, current_user, conversation)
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

    unread_count, msg = await _single_conversation_meta(db, current_user, conversation)
    result = _validate_conversation(conversation)
    result.unread_count = unread_count
    if msg:
        result.last_message = MessageRead.model_validate(msg)
    contact = await UcContact.find(db, conversation.contact_id)
    if contact:
        result.contact = await _build_contact_read_single(db, contact)
    if inbox:
        result.inbox = InboxRead.model_validate(inbox)
    result.members = await _members_for_conversation(db, conversation.id)
    return result


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> None:
    """Delete a conversation and all its messages.

    Needs ``inboxes.manage`` on the conversation's carrier (403): the history
    is gone for everyone.
    """
    conversation = await UcConversation.find(db, conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    assert_in_uc_scope(carrier_scope, conversation.carrier_id)
    if conversation.carrier_id is not None and not await has_carrier_permission(
        db, current_user, conversation.carrier_id, "inboxes.manage"
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the carrier owner or admin can delete conversations.",
        )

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
