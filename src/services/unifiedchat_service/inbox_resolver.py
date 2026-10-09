"""Resolve, load, and upsert UnifiedChat inboxes.

Bootstrap-time management (``load_primary_inbox`` / ``upsert_primary_inbox``):
used by ``uc_initialize`` at app startup to create the singleton primary
inbox and later persist the resolved TwiML App SID on it.

Request-time routing helpers used by the chat surfaces:
``resolve_transport_inbox``, ``resolve_record_inbox``,
``find_inbox_by_phone_number``, ``list_voice_inboxes_for_user``,
``find_carrier_ids_with_contact_phone``,
``find_inbox_ids_routing_through_primary_voice``.
"""

from __future__ import annotations

from typing import Literal

import structlog
from fastapi import HTTPException, status
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.channel_permissions import (
    allowed_channels_for_inboxes,
)
from src.services.unifiedchat_service.contact_resolver import phone_column_matches
from src.services.unifiedchat_service.inbox_channels import CHANNEL_PHONE
from src.services.unifiedchat_service.inbox_identifiers import (
    InboxIdentifiers,
    find_identifier_conflict,
    first_inbox_where,
    identifiers_of,
)
from src.services.unifiedchat_service.providers import sends_from_own_mailbox

logger = structlog.get_logger(__name__)

ChannelDefaultName = Literal["email", "telegram", "phone"]

PRIMARY_INBOX_NAME = "Fleetmule Platform"


async def load_primary_inbox(db: AsyncSession) -> UcInbox | None:
    """Return the platform primary inbox row, or None if not provisioned."""
    result = await db.exec(
        select(UcInbox).where(UcInbox.type == UcInboxType.primary).limit(1)
    )
    return result.first()


async def upsert_primary_inbox(
    db: AsyncSession,
    *,
    phone_number: str | None,
    twiml_app_sid: str | None,
    email: str | None,
    voice_intelligence_service_sid: str | None = None,
) -> UcInbox:
    """Create or update the platform primary inbox from resolved values.

    Only overwrites a field when the incoming value is non-None (aside
    from identity fields ``type`` / ``carrier_id`` which are always
    enforced). This preserves operator edits made in the admin UI across
    restarts — a cleared setting never clobbers a populated column.

    ``voice_intelligence_service_sid`` is stored under
    ``additional_attributes.voice_intelligence_service_sid`` rather than a
    dedicated column so adding it doesn't need a schema migration in
    fleetmule-core. It's resolved at startup by the Voice Intelligence
    registrar.
    """
    from sqlalchemy.orm.attributes import flag_modified

    derived = {
        "name": PRIMARY_INBOX_NAME,
        "type": UcInboxType.primary,
        "carrier_id": None,
        "phone_number": phone_number,
        "twiml_app_sid": twiml_app_sid,
        "email": email,
        "agentmail_mailbox_id": email,
        "telegram_id": None,
    }

    inbox = await load_primary_inbox(db)
    if inbox is None:
        init_kwargs = {k: v for k, v in derived.items() if v is not None}
        if voice_intelligence_service_sid:
            init_kwargs["additional_attributes"] = {
                "voice_intelligence_service_sid": voice_intelligence_service_sid,
            }
        inbox = UcInbox(**init_kwargs)
        await _warn_on_identifier_conflict(db, inbox, before=None)
        db.add(inbox)
        await db.commit()
        await db.refresh(inbox)
        logger.info(
            "primary_inbox_created",
            inbox_id=inbox.id,
            phone_number=inbox.phone_number,
            twiml_app_sid=inbox.twiml_app_sid,
            voice_intelligence_service_sid=voice_intelligence_service_sid,
            email=inbox.email,
            telegram_id=inbox.telegram_id,
        )
        return inbox

    before = identifiers_of(inbox)
    changed: dict[str, object] = {}
    for field, value in derived.items():
        if field in ("type", "carrier_id") or value is not None:
            if getattr(inbox, field) != value:
                setattr(inbox, field, value)
                changed[field] = value

    if voice_intelligence_service_sid is not None:
        attrs = dict(inbox.additional_attributes or {})
        if (
            attrs.get("voice_intelligence_service_sid")
            != voice_intelligence_service_sid
        ):
            attrs["voice_intelligence_service_sid"] = voice_intelligence_service_sid
            inbox.additional_attributes = attrs
            flag_modified(inbox, "additional_attributes")
            changed["voice_intelligence_service_sid"] = voice_intelligence_service_sid

    if not changed:
        logger.info("primary_inbox_unchanged", inbox_id=inbox.id)
        return inbox

    await _warn_on_identifier_conflict(db, inbox, before=before)
    await db.commit()
    await db.refresh(inbox)
    logger.info(
        "primary_inbox_updated",
        inbox_id=inbox.id,
        changed_fields=list(changed.keys()),
    )
    return inbox


async def _warn_on_identifier_conflict(
    db: AsyncSession, inbox: UcInbox, *, before: InboxIdentifiers | None
) -> None:
    """Log, never refuse, a primary-inbox identifier a carrier inbox holds.

    The primary's number and mailbox come from deploy configuration, and
    refusing them here would leave the platform without its own channels at
    startup. Inbound routing hands a shared identifier to the oldest inbox,
    which for the primary is normally itself.
    """
    field = await find_identifier_conflict(db, inbox, before=before)
    if field is not None:
        logger.error(
            "uc_primary_inbox_identifier_conflict", inbox_id=inbox.id, field=field
        )


async def resolve_transport_inbox(
    db: AsyncSession,
    record_inbox: UcInbox,
    channel: ChannelDefaultName,
) -> UcInbox:
    """Return the inbox whose credentials should drive `channel` transport.

    When ``record_inbox.additional_attributes.channel_defaults.<channel>.
    use_system_default`` is explicitly True, transport falls back to the
    platform primary inbox so carriers can send through the shared
    Fleetmule mailbox / Twilio number without provisioning their own.
    Conversations, contacts, and messages stay scoped to ``record_inbox``'s
    carrier — only the outbound transport differs.

    Absent or False flags return ``record_inbox`` unchanged. For the email
    channel a ``record_inbox`` that has its own SMTP server configured also
    returns ``record_inbox`` regardless of the flag — see the inline note.

    Raises HTTPException 503 when fallback is requested but the primary
    inbox has not been provisioned yet.
    """
    if record_inbox.type == UcInboxType.primary:
        return record_inbox

    # A carrier inbox with its own mailbox always sends email through it —
    # whether that is a configured SMTP server or a Gmail/Outlook account
    # connected by consent. Setting one up is an unambiguous operator signal
    # that overrides ``use_system_default`` — otherwise a stale or
    # explicitly-set ``use_system_default=True`` would silently reroute the
    # carrier's mail through the platform's Resend/AgentMail sender (a
    # different, often unverified, From domain). Scoped to email: phone/voice
    # deliberately share the platform Twilio account under
    # ``use_system_default`` even for inboxes that hold their own creds.
    if channel == "email" and sends_from_own_mailbox(record_inbox):
        return record_inbox

    attrs = record_inbox.additional_attributes or {}
    defaults = (attrs.get("channel_defaults") or {}).get(channel) or {}
    if not defaults.get("use_system_default"):
        return record_inbox

    primary = await load_primary_inbox(db)
    if primary is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Inbox {record_inbox.id} is configured to use the platform "
                f"default for {channel}, but the primary inbox is not "
                "provisioned."
            ),
        )
    return primary


async def find_inbox_by_phone_number(
    db: AsyncSession,
    phone_number: str | None,
) -> UcInbox | None:
    """Resolve the inbox whose ``phone_number`` matches the Twilio To-field.

    Tries the value as-supplied first, then re-tries with the canonical
    E.164 format so an inbox saved without the leading ``+`` still
    resolves when Twilio normalizes the To-field. Returns ``None`` when
    no row matches — callers must decide whether to fall back to a
    platform-wide default or refuse the call.
    """
    if not phone_number:
        return None

    from fleetmule_core.integrations.sms.base import BaseSmsService

    candidates: list[str] = [phone_number]
    try:
        normalized = BaseSmsService.format_phone_number(phone_number)
        if normalized != phone_number:
            candidates.append(normalized)
    except Exception:  # noqa: BLE001 — defensive against non-E.164 input
        pass

    for candidate in candidates:
        inbox = await first_inbox_where(db, UcInbox.phone_number == candidate)
        if inbox is not None:
            return inbox
    return None


async def resolve_record_inbox(
    db: AsyncSession,
    inbox: UcInbox,
    contact: UcContact,
    channel: ChannelDefaultName,
) -> UcInbox:
    """Return the inbox an incoming message's conversation/message should be
    recorded on.

    Defaults to ``inbox`` (the one the webhook resolved from a To-address /
    chat_id / phone number). When the message landed on the platform primary
    inbox and the contact is already claimed by a carrier
    (``contact.carrier_id`` set), redirect to that carrier's custom inbox so
    the existing thread — migrated there at contact-assignment time by
    ``PATCH /unifiedchat/contacts/{id}`` — is reused instead of duplicated
    onto the primary inbox where only admins would see it.

    The carrier inbox is the one that routes ``channel`` through the primary
    (the inbox that sends on the shared number or mailbox, so the one the
    person is replying to), else the carrier's oldest inbox.

    Mirrors the outgoing convention used by ``InitiateCallService`` etc.,
    where transport flows through one inbox while the thread lives on
    another.
    """
    if inbox.type != UcInboxType.primary or contact.carrier_id is None:
        return inbox

    carrier_inbox = await find_carrier_system_default_inbox(
        db, contact.carrier_id, channel
    )
    if carrier_inbox is None:
        result = await db.exec(
            select(UcInbox)
            .where(
                UcInbox.type == UcInboxType.custom,
                UcInbox.carrier_id == contact.carrier_id,
            )
            .order_by(UcInbox.id.asc())
            .limit(1)
        )
        carrier_inbox = result.first()
    return carrier_inbox or inbox


# The message channel types each inbox channel sends on.
_CHANNEL_MESSAGE_TYPES: dict[str, tuple[str, ...]] = {
    "email": (ChannelType.email,),
    "phone": (ChannelType.sms, ChannelType.phone_call),
    "telegram": (ChannelType.telegram,),
}


async def latest_outgoing_carrier(
    db: AsyncSession,
    *,
    primary_inbox: UcInbox,
    channel: ChannelDefaultName,
    contacts: list[UcContact],
) -> int | None:
    """Carrier whose conversation last sent to ``contacts`` over the primary.

    Only messages that actually left through the primary inbox's number or
    mailbox count — those on the primary itself and on carrier inboxes that
    route ``channel`` through it — since a reply arriving on the primary is
    a reply to one of them. ``None`` when the latest such message was the
    primary's own (platform staff) or when none was ever sent.
    """
    contact_ids = [c.id for c in contacts if c.id is not None]
    if not contact_ids:
        return None
    carrier_ids = sorted({c.carrier_id for c in contacts if c.carrier_id is not None})
    routed_inbox_ids = [primary_inbox.id]
    if carrier_ids:
        result = await db.exec(
            select(UcInbox).where(
                UcInbox.type == UcInboxType.custom,
                UcInbox.carrier_id.in_(carrier_ids),
            )
        )
        for carrier_inbox in result.all():
            transport = await resolve_transport_inbox(db, carrier_inbox, channel)
            if transport.id == primary_inbox.id:
                routed_inbox_ids.append(carrier_inbox.id)

    result = await db.exec(
        select(UcConversation.carrier_id)
        .join(UcMessage, UcMessage.conversation_id == UcConversation.id)
        .where(
            UcConversation.contact_id.in_(contact_ids),
            UcMessage.inbox_id.in_(routed_inbox_ids),
            UcMessage.message_type == MessageType.outgoing,
            UcMessage.channel_type.in_(_CHANNEL_MESSAGE_TYPES[channel]),
            UcMessage.status != MessageStatus.failed,
        )
        .order_by(UcMessage.created_at.desc(), UcMessage.id.desc())
        .limit(1)
    )
    return result.first()


async def find_carrier_system_default_inbox(
    db: AsyncSession,
    carrier_id: int,
    channel: ChannelDefaultName,
) -> UcInbox | None:
    """Return the carrier's custom inbox that routes ``channel`` through the
    platform primary (system default), or ``None`` if it has none.

    A carrier can own several inboxes; the one flagged
    ``channel_defaults.<channel>.use_system_default=True`` is the inbox that
    mirrors the platform's shared number/mailbox for that channel. Inboxes are
    scanned in id order so the choice is deterministic when (mis)configured to
    have more than one.
    """
    result = await db.exec(
        select(UcInbox)
        .where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id == carrier_id,
        )
        .order_by(UcInbox.id)
    )
    for inbox in result.all():
        attrs = inbox.additional_attributes or {}
        defaults = (attrs.get("channel_defaults") or {}).get(channel) or {}
        if defaults.get("use_system_default"):
            return inbox
    return None


async def find_carrier_ids_with_system_default_inbox(
    db: AsyncSession,
    channel: ChannelDefaultName,
    carrier_ids: list[int] | None = None,
) -> list[int]:
    """Return carrier ids that have ≥1 inbox routing ``channel`` through the
    platform primary (system default).

    When ``carrier_ids`` is provided, only those carriers are considered — let
    callers pre-narrow to a permission scope so the scan stays bounded. An
    empty ``carrier_ids`` list short-circuits to ``[]``.
    """
    if carrier_ids is not None and not carrier_ids:
        return []
    stmt = select(UcInbox).where(
        UcInbox.type == UcInboxType.custom,
        UcInbox.carrier_id.is_not(None),
    )
    if carrier_ids is not None:
        stmt = stmt.where(UcInbox.carrier_id.in_(carrier_ids))
    result = await db.exec(stmt)
    matched: set[int] = set()
    for inbox in result.all():
        if inbox.carrier_id is None:
            continue
        attrs = inbox.additional_attributes or {}
        defaults = (attrs.get("channel_defaults") or {}).get(channel) or {}
        if defaults.get("use_system_default"):
            matched.add(inbox.carrier_id)
    return sorted(matched)


async def find_carrier_ids_with_contact_phone(
    db: AsyncSession,
    phone_number: str,
) -> list[int]:
    """Return distinct carrier_ids whose contacts include ``phone_number``.

    Used to scope inbound-call routing for the platform primary number: a
    call from an unknown caller reaches admins only, but once a carrier has
    registered the caller as a contact (``UcContact.carrier_id IS NOT NULL``)
    that carrier's operators join the modal/fan-out audience.
    """
    if not phone_number:
        return []
    # Compared on digits, not raw text: the caller ID arrives E.164 while a
    # contact row may hold the national form, and a miss here silently drops
    # the owning carrier's operators out of the call's audience.
    phone_condition = phone_column_matches(UcContact.phone_number, phone_number)
    if phone_condition is None:
        return []
    result = await db.exec(
        select(UcContact.carrier_id)
        .where(
            phone_condition,
            UcContact.carrier_id.is_not(None),
        )
        .distinct()
    )
    return sorted({cid for cid in result.all() if cid is not None})


async def find_inbox_ids_routing_through_primary_voice(
    db: AsyncSession,
    carrier_ids: list[int],
) -> list[int]:
    """Return inbox ids for ``carrier_ids`` whose phone transport is primary.

    A custom inbox with ``channel_defaults.phone.use_system_default=True``
    shares the platform primary's Twilio account for voice — its operators
    register Devices keyed by the carrier inbox id but against the primary
    account, so the fan-out for a primary-number call must include those
    inbox ids when the carrier is in the call's audience.
    """
    if not carrier_ids:
        return []
    result = await db.exec(
        select(UcInbox).where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id.in_(carrier_ids),
        )
    )
    inbox_ids: list[int] = []
    for inbox in result.all():
        if inbox.id is None:
            continue
        attrs = inbox.additional_attributes or {}
        defaults = (attrs.get("channel_defaults") or {}).get("phone") or {}
        if defaults.get("use_system_default"):
            inbox_ids.append(inbox.id)
    return inbox_ids


async def list_voice_inboxes_for_user(
    db: AsyncSession,
    user: User,
) -> list[UcInbox]:
    """Return every inbox the user can transact voice on, in stable order.

    Voice tokens are minted **per inbox** because each inbox's calls flow
    through its owning Twilio account (primary → platform; custom →
    carrier sub-account). A user with several inboxes registers a Voice
    SDK Device per account so inbound calls arriving on any of those
    accounts can resolve their ``<Client>`` identity.

    Access rules (no admin bypass for carrier-scoped inboxes per RBAC v2):
      - Every user (including super_admin/admin): every custom inbox for
        carriers they hold a ``user_carrier_roles`` role in, where their
        role holds the phone channel (``get_allowed_channels``).
      - super_admin / admin additionally see the platform primary inbox
        (residual privilege over ``carrier_id IS NULL`` rows).

    Inboxes are returned with the primary inbox (if any) first, then
    custom inboxes sorted by id — gives the frontend a deterministic
    fan-out order that's stable across mints.
    """
    inboxes: list[UcInbox] = []

    # Residual super_admin/admin privilege: access to the platform
    # primary inbox (carrier_id IS NULL).
    if user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
        primary = await load_primary_inbox(db)
        if primary is not None:
            inboxes.append(primary)

    # Carrier-scoped inboxes require explicit user_carrier_roles
    # membership for every user (including admins).
    role_result = await db.exec(
        select(UserCarrierRole.carrier_id).where(UserCarrierRole.user_id == user.id)
    )
    carrier_ids = [c for c in role_result.all() if c is not None]
    if carrier_ids:
        inbox_result = await db.exec(
            select(UcInbox)
            .where(
                UcInbox.type == UcInboxType.custom,
                UcInbox.carrier_id.in_(carrier_ids),
            )
            .order_by(UcInbox.id)
        )
        carrier_inboxes = inbox_result.all()
        allowed = await allowed_channels_for_inboxes(db, user, carrier_inboxes)
        inboxes.extend(
            inbox for inbox in carrier_inboxes if CHANNEL_PHONE in allowed[inbox.id]
        )

    return inboxes
