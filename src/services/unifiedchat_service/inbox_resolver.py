"""Resolve, load, and upsert UnifiedChat inboxes.

Request-time routing (``resolve_inbox_for_user``):

- System users (``super_admin``, ``admin``, ``manager``) always use the
  platform's **primary** inbox (``type=UcInboxType.primary``,
  ``carrier_id=NULL``) regardless of any provided ``carrier_id``.
- Carrier users use the **custom** inbox for the specified carrier
  (``type=UcInboxType.custom``, ``carrier_id=<carrier>``). The caller must
  provide ``carrier_id``; the resolver verifies the user has a role in
  that carrier via ``user_carrier_roles``.

Bootstrap-time management (``load_primary_inbox`` / ``upsert_primary_inbox``):
used by ``uc_initialize`` at app startup to create the singleton primary
inbox and later persist the resolved TwiML App SID on it.
"""

from __future__ import annotations

from typing import Literal

import structlog
from fastapi import HTTPException, status
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)

ChannelDefaultName = Literal["email", "telegram", "phone"]

PRIMARY_INBOX_NAME = "Fleetmule Platform"

_SYSTEM_ROLES = (
    SystemRoleEnum.super_admin,
    SystemRoleEnum.admin,
)


async def resolve_inbox_for_user(
    db: AsyncSession,
    user: User,
    carrier_id: int | None = None,
) -> UcInbox:
    """Return the inbox that ``user`` should transact against.

    Raises:
        HTTPException 400: carrier user called without ``carrier_id``.
        HTTPException 403: carrier user lacks a role in ``carrier_id``.
        HTTPException 503: no matching inbox exists yet (startup failed or
            per-carrier inbox not provisioned).
    """
    if user.role in _SYSTEM_ROLES:
        return await _resolve_primary_inbox(db)
    return await _resolve_carrier_inbox(db, user, carrier_id)


async def _resolve_primary_inbox(db: AsyncSession) -> UcInbox:
    inbox = await load_primary_inbox(db)
    if inbox is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Platform primary inbox has not been initialized yet — "
                "check startup logs for uc_initialize failures."
            ),
        )
    return inbox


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

    await db.commit()
    await db.refresh(inbox)
    logger.info(
        "primary_inbox_updated",
        inbox_id=inbox.id,
        changed_fields=list(changed.keys()),
    )
    return inbox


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

    Absent or False flags preserve current behaviour and return
    ``record_inbox`` unchanged.

    Raises HTTPException 503 when fallback is requested but the primary
    inbox has not been provisioned yet.
    """
    if record_inbox.type == UcInboxType.primary:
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
        result = await db.exec(
            select(UcInbox).where(UcInbox.phone_number == candidate).limit(1)
        )
        inbox = result.first()
        if inbox is not None:
            return inbox
    return None


async def resolve_record_inbox(
    db: AsyncSession,
    inbox: UcInbox,
    contact: UcContact,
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

    Mirrors the outgoing convention used by ``InitiateCallService`` etc.,
    where transport flows through one inbox while the thread lives on
    another.
    """
    if inbox.type != UcInboxType.primary or contact.carrier_id is None:
        return inbox

    result = await db.exec(
        select(UcInbox)
        .where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id == contact.carrier_id,
        )
        .limit(1)
    )
    carrier_inbox = result.first()
    return carrier_inbox or inbox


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
    result = await db.exec(
        select(UcContact.carrier_id)
        .where(
            UcContact.phone_number == phone_number,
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

    Access rules:
      - super_admin / admin: primary inbox + every custom inbox.
      - manager: every custom inbox for carriers they hold a role in.
        (No primary — managers don't operate the platform's own number.)
      - user: every custom inbox for carriers they hold a role in.

    Inboxes are returned with the primary inbox (if any) first, then
    custom inboxes sorted by id — gives the frontend a deterministic
    fan-out order that's stable across mints.
    """
    is_super_or_admin = user.role in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    )

    if is_super_or_admin:
        result = await db.exec(select(UcInbox).order_by(UcInbox.type, UcInbox.id))
        return list(result.all())

    # Carrier-tier users (manager / user / regular roles) see only
    # carriers they're a member of — same model as the rest of the
    # carrier-scoped endpoints.
    role_result = await db.exec(
        select(UserCarrierRole.carrier_id).where(UserCarrierRole.user_id == user.id)
    )
    carrier_ids = [c for c in role_result.all() if c is not None]
    if not carrier_ids:
        return []

    inbox_result = await db.exec(
        select(UcInbox)
        .where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id.in_(carrier_ids),
        )
        .order_by(UcInbox.id)
    )
    return list(inbox_result.all())


async def _resolve_carrier_inbox(
    db: AsyncSession,
    user: User,
    carrier_id: int | None,
) -> UcInbox:
    if carrier_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="carrier_id is required for carrier-tier users",
        )

    role_result = await db.exec(
        select(UserCarrierRole)
        .where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier_id,
        )
        .limit(1)
    )
    if role_result.first() is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this carrier",
        )

    inbox_result = await db.exec(
        select(UcInbox)
        .where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id == carrier_id,
        )
        .limit(1)
    )
    inbox = inbox_result.first()
    if inbox is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No UnifiedChat inbox is provisioned for carrier {carrier_id}",
        )
    return inbox
