from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from pydantic import BaseModel
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import (
    CurrentUser,
    UcCarrierScope,
    assert_in_uc_scope,
    get_uc_db,
    get_uc_dispatcher,
    get_uc_redis,
    uc_scope_filter,
)
from src.events.types import UcEventType
from src.schemas.uc_contact import (
    ContactCreate,
    ContactMerge,
    ContactMergeResponse,
    ContactRead,
    ContactUpdate,
)
from src.schemas.uc_message import MessageRead
from src.services.unifiedchat_service.channel_permissions import (
    assert_can_act_on_contacts,
    assert_can_send_channel,
    channel_access,
    viewable_messages_clause,
    visible_conversations_clause,
)
from src.services.unifiedchat_service.contact_resolver import (
    find_contact_for_carrier,
    find_driver_contact_for_carrier,
    normalize_email,
    normalize_phone,
)

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=list[ContactRead])
async def list_contacts(
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    search: str | None = Query(None, max_length=200),
    contact_type: str | None = Query(
        None,
        max_length=20,
        description="Filter by type: 'client', 'driver', or 'guest'",
    ),
    is_blocked: bool | None = Query(
        None,
        description="Filter by blocked status. Defaults to showing only non-blocked.",
    ),
    carrier_id: int | None = Query(
        None,
        description="Narrow results to a single carrier the user has access to.",
    ),
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List contacts scoped by the user's role, optionally filtered by type."""
    scope_where = uc_scope_filter(UcContact.carrier_id, carrier_scope)
    if scope_where is None:
        return []

    if is_blocked is not None:
        stmt = select(UcContact).where(UcContact.is_blocked == is_blocked)
    else:
        stmt = select(UcContact).where(UcContact.is_blocked == False)  # noqa: E712

    stmt = stmt.where(scope_where)

    if carrier_id is not None:
        assert_in_uc_scope(carrier_scope, carrier_id)
        stmt = stmt.where(UcContact.carrier_id == carrier_id)

    if search:
        escaped = escape_ilike(search)
        pattern = f"%{escaped}%"
        stmt = stmt.where(
            UcContact.name.ilike(pattern)
            | UcContact.email.ilike(pattern)
            | UcContact.phone_number.ilike(pattern)
            | UcContact.telegram_id.ilike(pattern)
        )

    if contact_type == "client":
        stmt = stmt.where(
            UcContact.is_guest == False,  # noqa: E712
            UcContact.carrier_id.isnot(None),
            UcContact.driver_id.is_(None),
        )
    elif contact_type == "driver":
        stmt = stmt.where(
            UcContact.is_guest == False,  # noqa: E712
            UcContact.driver_id.isnot(None),
        )
    elif contact_type == "guest":
        stmt = stmt.where(UcContact.is_guest == True)  # noqa: E712

    stmt = stmt.order_by(UcContact.created_at.desc()).offset(offset).limit(limit)
    result = await db.exec(stmt)
    contacts = result.all()
    logger.info(
        "contacts_listed",
        user_id=current_user.id,
        count=len(contacts),
        search=search,
        contact_type=contact_type,
    )
    return contacts


@router.post("/", response_model=ContactRead, status_code=status.HTTP_201_CREATED)
async def create_contact(
    body: ContactCreate,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    response: Response,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new contact, or reuse and update an existing one.

    Requires a contact_type ('client' or 'driver') and the corresponding
    carrier_id or driver_id. Manually created contacts are never guests.

    Per-carrier dedupe: a carrier has at most one contact per (driver,
    email-or-phone). When a matching contact already exists, this endpoint
    updates its fields from the body (and from the driver record for any
    fields left empty) and returns the existing row with HTTP 200; a brand
    new contact is created and returned with HTTP 201.
    """
    if body.carrier_id:
        assert_in_uc_scope(carrier_scope, body.carrier_id)

    # Validate that the referenced client or driver exists
    if body.carrier_id:
        client = await Client.find(db, body.carrier_id)
        if not client:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Client not found",
            )

    driver: Driver | None = None
    if body.driver_id:
        driver = await Driver.find(db, body.driver_id)
        if not driver:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Driver not found",
            )
        # A driver (including hiring-stage candidates) always belongs to a
        # carrier via Driver.client_id. Backfill so dedupe lookup, scope check,
        # and the resulting uc_contacts row all see the same carrier when the
        # admin only supplied driver_id.
        if not body.carrier_id:
            body.carrier_id = driver.client_id
            assert_in_uc_scope(carrier_scope, body.carrier_id)
        elif driver.client_id != body.carrier_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Driver does not belong to the specified carrier",
            )
    # A dedupe match below edits an existing contact.
    await assert_can_act_on_contacts(db, current_user, body.carrier_id)

    norm_email = normalize_email(body.email)
    norm_phone = normalize_phone(body.phone_number)
    # When the admin attaches a driver but didn't supply contact details,
    # the driver record itself is the authoritative source for dedupe lookup.
    if driver is not None:
        if not norm_email and getattr(driver, "email", None):
            norm_email = normalize_email(driver.email)
        if not norm_phone and getattr(driver, "phone", None):
            norm_phone = normalize_phone(driver.phone)

    existing: UcContact | None = None
    if body.carrier_id and body.driver_id:
        existing = await find_driver_contact_for_carrier(
            db, carrier_id=body.carrier_id, driver_id=body.driver_id
        )
    if existing is None and body.carrier_id and (norm_email or norm_phone):
        existing = await find_contact_for_carrier(
            db,
            carrier_id=body.carrier_id,
            email=norm_email,
            phone_number=norm_phone,
        )

    if existing is not None:
        body_data = body.model_dump(exclude_unset=True, exclude={"contact_type"})
        # email/phone go through the resolved (body OR driver) values so the
        # admin's explicit input wins but the driver record backfills when
        # the admin left them blank.
        body_data.pop("email", None)
        body_data.pop("phone_number", None)
        if norm_email:
            body_data["email"] = norm_email
        if norm_phone:
            body_data["phone_number"] = norm_phone
        if body.driver_id and existing.driver_id != body.driver_id:
            body_data["driver_id"] = body.driver_id
        if (
            driver is not None
            and not body_data.get("name")
            and not existing.name
            and getattr(driver, "name", None)
        ):
            body_data["name"] = driver.name

        changed_fields = []
        for key, value in body_data.items():
            if getattr(existing, key, None) != value:
                setattr(existing, key, value)
                changed_fields.append(key)
        if changed_fields:
            await existing.save(db)
        logger.info(
            "contact_reused",
            contact_id=existing.id,
            contact_type=body.contact_type.value,
            carrier_id=body.carrier_id,
            driver_id=body.driver_id,
            updated_fields=changed_fields,
        )
        response.status_code = status.HTTP_200_OK
        return existing

    data = body.model_dump(exclude_unset=True, exclude={"contact_type"})
    data.pop("email", None)
    data.pop("phone_number", None)
    # model_dump(exclude_unset=True) skips fields backfilled via attribute
    # assignment after model construction, so carry carrier_id over explicitly.
    if body.carrier_id is not None:
        data["carrier_id"] = body.carrier_id
    if norm_email:
        data["email"] = norm_email
    if norm_phone:
        data["phone_number"] = norm_phone
    if driver is not None and not data.get("name") and getattr(driver, "name", None):
        data["name"] = driver.name

    contact = UcContact(**data, is_guest=False)
    await contact.save(db)
    logger.info(
        "contact_created",
        contact_id=contact.id,
        contact_type=body.contact_type.value,
        carrier_id=body.carrier_id,
        driver_id=body.driver_id,
    )
    return contact


class AssignableCarrier(BaseModel):
    id: int
    name: str


@router.get("/assignable-carriers", response_model=list[AssignableCarrier])
async def list_assignable_carriers(
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    channel: str = Query(
        "phone",
        description="Channel whose system-default inbox is required: "
        "'phone', 'email', or 'telegram'.",
    ),
    search: str | None = Query(None, max_length=200),
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List carriers the caller can claim a system-default-channel guest into.

    Returns the carriers in the caller's UnifiedChat scope that have at least
    one inbox routing ``channel`` through the platform primary (system default)
    number/mailbox. The Add Contact modal uses this when claiming a guest that
    reached us on the system-default number, so the operator can only pick a
    carrier whose inbox mirrors that number — and the contact then lands on
    that inbox (see ``PATCH /contacts/{id}``).
    """
    if channel not in ("phone", "email", "telegram"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="channel must be one of: phone, email, telegram",
        )

    from src.services.unifiedchat_service.inbox_resolver import (
        find_carrier_ids_with_system_default_inbox,
    )

    eligible_ids = await find_carrier_ids_with_system_default_inbox(
        db, channel, carrier_scope.carrier_ids
    )
    if not eligible_ids:
        return []

    stmt = select(Client.id, Client.name).where(Client.id.in_(eligible_ids))
    if search:
        pattern = f"%{escape_ilike(search)}%"
        stmt = stmt.where(Client.name.ilike(pattern))
    stmt = stmt.order_by(Client.name)
    result = await db.exec(stmt)
    carriers = [AssignableCarrier(id=row.id, name=row.name) for row in result.all()]
    logger.info(
        "assignable_carriers_listed",
        user_id=current_user.id,
        channel=channel,
        count=len(carriers),
    )
    return carriers


@router.get("/{contact_id}", response_model=ContactRead)
async def get_contact(
    contact_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single contact by ID."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Contact not found"
        )
    assert_in_uc_scope(carrier_scope, contact.carrier_id)
    return contact


@router.patch("/{contact_id}", response_model=ContactRead)
async def update_contact(
    contact_id: int,
    body: ContactUpdate,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Update a contact.

    Needs a channel the caller may send on in the contact's carrier — and in
    the carrier it is moved to — or ``inboxes.manage`` (403).
    """
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Contact not found"
        )
    assert_in_uc_scope(carrier_scope, contact.carrier_id)
    await assert_can_act_on_contacts(db, current_user, contact.carrier_id)
    if (
        body.carrier_id != contact.carrier_id
        and body.carrier_id in carrier_scope.carrier_ids
    ):
        await assert_can_act_on_contacts(db, current_user, body.carrier_id)
    data = body.model_dump(exclude_unset=True)

    # When assigning a client, auto-populate contact fields from the client record
    new_carrier_id = data.get("carrier_id")
    carrier_changed = "carrier_id" in data and new_carrier_id != contact.carrier_id
    # The move carries the contact's conversations and messages with it, so
    # the destination needs the same scope as the source; a carrier outside it
    # reads as missing.
    if carrier_changed and new_carrier_id is None:
        assert_in_uc_scope(carrier_scope, None)
    if new_carrier_id is not None and new_carrier_id != contact.carrier_id:
        client = (
            await Client.find(db, new_carrier_id)
            if new_carrier_id in carrier_scope.carrier_ids
            else None
        )
        if not client:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Client not found",
            )
        if not data.get("name"):
            data["name"] = client.name

    # When assigning a driver, auto-populate contact fields from the driver record
    new_driver_id = data.get("driver_id")
    if new_driver_id is not None and new_driver_id != contact.driver_id:
        driver = await Driver.find(db, new_driver_id)
        # A driver outside the caller's carriers reads as missing: the contact
        # is filled from the driver's name, email and phone below.
        if not driver or driver.client_id not in carrier_scope.carrier_ids:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Driver not found",
            )
        effective_carrier_id = (
            data["carrier_id"] if "carrier_id" in data else contact.carrier_id
        )
        if (
            effective_carrier_id is not None
            and driver.client_id != effective_carrier_id
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Driver does not belong to the specified carrier",
            )
        if not data.get("name"):
            data["name"] = driver.name
        if not data.get("email") and driver.email:
            data["email"] = driver.email
        if not data.get("phone_number") and driver.phone:
            data["phone_number"] = driver.phone

    for key, value in data.items():
        setattr(contact, key, value)

    # Cascade carrier reassignment to this contact's conversations, messages,
    # and contact↔inbox links so a future call/message lookup finds the
    # existing thread instead of starting a new one.
    if carrier_changed:
        from src.services.unifiedchat_service.inbox_resolver import (
            find_carrier_system_default_inbox,
            load_primary_inbox,
        )

        primary_inbox = await load_primary_inbox(db)

        # Load the contact's conversations up front so we can both detect where
        # the thread originated and re-point them below in a single pass.
        convs_result = await db.exec(
            select(UcConversation).where(UcConversation.contact_id == contact.id)
        )
        conversations = list(convs_result.all())
        # A guest who reached us on the platform's system-default number lives
        # on the primary inbox. When claimed into a carrier, route the thread to
        # the carrier inbox that mirrors that number (the one flagged
        # ``channel_defaults.phone.use_system_default``) rather than an arbitrary
        # inbox — otherwise a carrier with its own (e.g. RingCentral) inbox would
        # swallow calls that actually came in on the shared platform number.
        originated_on_primary = primary_inbox is not None and any(
            conv.inbox_id == primary_inbox.id for conv in conversations
        )

        if new_carrier_id is not None:
            target_inbox = None
            if originated_on_primary:
                target_inbox = await find_carrier_system_default_inbox(
                    db, new_carrier_id, "phone"
                )
            if target_inbox is None:
                target_result = await db.exec(
                    select(UcInbox)
                    .where(
                        UcInbox.type == UcInboxType.custom,
                        UcInbox.carrier_id == new_carrier_id,
                    )
                    .order_by(UcInbox.id)
                    .limit(1)
                )
                target_inbox = target_result.first()
            if target_inbox is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        f"No UnifiedChat inbox is provisioned for carrier "
                        f"{new_carrier_id}"
                    ),
                )
        else:
            target_inbox = primary_inbox
            if target_inbox is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Platform primary inbox not provisioned",
                )

        for conv in conversations:
            conv.carrier_id = new_carrier_id
            conv.inbox_id = target_inbox.id
            db.add(conv)

        msgs_result = await db.exec(
            select(UcMessage).where(UcMessage.contact_id == contact.id)
        )
        for msg in msgs_result.all():
            msg.carrier_id = new_carrier_id
            msg.inbox_id = target_inbox.id
            db.add(msg)

        # Ensure the target inbox has a UcContactInbox row for each known
        # source_id so lookups by (inbox_id, source_id) find this contact.
        ci_result = await db.exec(
            select(UcContactInbox).where(UcContactInbox.contact_id == contact.id)
        )
        existing_links = list(ci_result.all())
        target_source_ids = {
            ci.source_id for ci in existing_links if ci.inbox_id == target_inbox.id
        }
        for ci in existing_links:
            if ci.inbox_id == target_inbox.id:
                continue
            if ci.source_id in target_source_ids:
                continue
            db.add(
                UcContactInbox(
                    contact_id=contact.id,
                    inbox_id=target_inbox.id,
                    source_id=ci.source_id,
                )
            )
            target_source_ids.add(ci.source_id)

    await contact.save(db)

    await dispatcher.dispatch(
        UcEventType.CONTACT_UPDATED,
        {
            "contact_id": contact.id,
            "carrier_id": contact.carrier_id,
            "event": UcEventType.CONTACT_UPDATED.value,
        },
    )

    logger.info("contact_updated", contact_id=contact.id, fields=list(data.keys()))
    return contact


async def _can_delete_contact(db: AsyncSession, user, carrier_id: int | None) -> bool:
    """``contacts.delete`` on ``carrier_id``.

    NULL-carrier contacts live in the platform primary inbox and have no
    carrier role to gate against; only super_admin/admin can reach them (see
    ``get_uc_carrier_scope().include_null``) and only they may delete them.
    """
    if carrier_id is None:
        return user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    return await has_carrier_permission(db, user, carrier_id, "contacts.delete")


async def _assert_can_merge(
    db: AsyncSession, user, *, source: UcContact, target: UcContact
) -> None:
    """Refuse a merge across carriers, or by someone who may not delete.

    The merge moves the source's conversations and messages onto the target,
    so it stays inside one carrier: a guest (no carrier) may be claimed into
    a carrier, but a carrier's contact never moves to a guest or to another
    carrier. It deletes the source, so it needs ``contacts.delete`` on the
    carrier merged into, as deleting does.
    """
    if source.carrier_id is not None and source.carrier_id != target.carrier_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Contacts from different carriers cannot be merged",
        )
    if not await _can_delete_contact(db, user, target.carrier_id):
        logger.warning(
            "rbac.carrier_permission_denied",
            user_id=user.id,
            carrier_id=target.carrier_id,
            permission="contacts.delete",
        )
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Permission denied")


@router.post("/{contact_id}/merge", response_model=ContactMergeResponse)
async def merge_contacts(
    contact_id: int,
    body: ContactMerge,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Merge source (guest) contact into target contact.

    Both must belong to the same carrier, or the source be a guest (400
    otherwise), and the caller needs ``contacts.delete`` on the target's
    carrier (403).

    Semantics:
    - Channel identifiers (email, phone_number, telegram_id,
      telegram_username) and name from the source are copied to the
      target when the target's field is empty.
    - For each source conversation: if the target already has a
      conversation in the same inbox, the source conversation's messages
      and participants are re-pointed to the target conversation and the
      source conversation is deleted. If the target has any conversation
      in a different inbox, source messages are merged into that one so
      the target keeps a single conversation item. If the target has no
      conversations yet, the source conversation is reassigned to the
      target.
    - The source contact is deleted.

    Returns the updated target contact along with `target_conversation_id`
    — the conversation the UI should navigate to after the merge.
    """
    target = await UcContact.find(db, contact_id)
    if not target:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail="Target contact not found"
        )

    source = await UcContact.find(db, body.source_contact_id)
    if not source:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail="Source contact not found"
        )

    if target.id == source.id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, detail="Cannot merge a contact into itself"
        )

    assert_in_uc_scope(carrier_scope, target.carrier_id)
    assert_in_uc_scope(carrier_scope, source.carrier_id)
    await _assert_can_merge(db, current_user, source=source, target=target)

    # Copy missing channel identifiers from source to target so the target
    # keeps its own values but inherits any that were only on the guest.
    if not target.email and source.email:
        target.email = source.email
    if not target.phone_number and source.phone_number:
        target.phone_number = source.phone_number
    if not target.telegram_id and source.telegram_id:
        target.telegram_id = source.telegram_id
    if not target.telegram_username and source.telegram_username:
        target.telegram_username = source.telegram_username
    if not target.name and source.name:
        target.name = source.name

    # Build a map of target's existing conversations by inbox_id
    target_convs_result = await db.exec(
        select(UcConversation).where(UcConversation.contact_id == target.id)
    )
    target_conv_by_inbox: dict[int, UcConversation] = {
        c.inbox_id: c for c in target_convs_result.all()
    }

    # The conversation the UI should land on after the merge. Preference:
    # (1) the target-side conversation the most-recent source conversation
    # was merged into; (2) a reassigned source conversation; (3) any
    # pre-existing target conversation.
    target_conversation_id: int | None = None

    # Merge or reassign source conversations
    source_convs_result = await db.exec(
        select(UcConversation).where(UcConversation.contact_id == source.id)
    )
    for source_conv in source_convs_result.all():
        target_conv = target_conv_by_inbox.get(source_conv.inbox_id)
        if target_conv:
            # Same inbox — merge messages into the target conversation
            msgs_result = await db.exec(
                select(UcMessage).where(UcMessage.conversation_id == source_conv.id)
            )
            for msg in msgs_result.all():
                msg.conversation_id = target_conv.id
                msg.contact_id = target.id
                db.add(msg)

            # Merge conversation participants (keep latest last_seen_at)
            source_parts = await db.exec(
                select(UcConversationParticipant).where(
                    UcConversationParticipant.conversation_id == source_conv.id
                )
            )
            target_parts = await db.exec(
                select(UcConversationParticipant).where(
                    UcConversationParticipant.conversation_id == target_conv.id
                )
            )
            target_parts_by_user = {p.user_id: p for p in target_parts.all()}
            for sp in source_parts.all():
                tp = target_parts_by_user.get(sp.user_id)
                if tp:
                    if sp.last_seen_at > tp.last_seen_at:
                        tp.last_seen_at = sp.last_seen_at
                        db.add(tp)
                    await sp.delete(db)
                else:
                    sp.conversation_id = target_conv.id
                    db.add(sp)

            target_conversation_id = target_conv.id
            # Delete the now-empty source conversation
            await source_conv.delete(db)
        else:
            # No matching inbox — pick any existing target conversation to
            # merge into so the contact keeps a single conversation item.
            # If the target has no conversations yet, just reassign.
            any_target_conv = next(iter(target_conv_by_inbox.values()), None)
            if any_target_conv:
                # Merge messages into the existing target conversation
                msgs_result = await db.exec(
                    select(UcMessage).where(UcMessage.conversation_id == source_conv.id)
                )
                for msg in msgs_result.all():
                    msg.conversation_id = any_target_conv.id
                    msg.contact_id = target.id
                    db.add(msg)

                # Merge conversation participants
                source_parts = await db.exec(
                    select(UcConversationParticipant).where(
                        UcConversationParticipant.conversation_id == source_conv.id
                    )
                )
                target_parts = await db.exec(
                    select(UcConversationParticipant).where(
                        UcConversationParticipant.conversation_id == any_target_conv.id
                    )
                )
                target_parts_by_user = {p.user_id: p for p in target_parts.all()}
                for sp in source_parts.all():
                    tp = target_parts_by_user.get(sp.user_id)
                    if tp:
                        if sp.last_seen_at > tp.last_seen_at:
                            tp.last_seen_at = sp.last_seen_at
                            db.add(tp)
                        await sp.delete(db)
                    else:
                        sp.conversation_id = any_target_conv.id
                        db.add(sp)

                target_conversation_id = any_target_conv.id
                # Delete the now-empty source conversation
                await source_conv.delete(db)
            else:
                # Target has no conversations — reassign
                source_conv.contact_id = target.id
                source_conv.carrier_id = target.carrier_id
                db.add(source_conv)
                target_conv_by_inbox[source_conv.inbox_id] = source_conv

                # Update messages contact_id
                msgs_result = await db.exec(
                    select(UcMessage).where(UcMessage.conversation_id == source_conv.id)
                )
                for msg in msgs_result.all():
                    msg.contact_id = target.id
                    db.add(msg)

                target_conversation_id = source_conv.id

    # If the source had no conversations (e.g. identifier-only merge),
    # fall back to any existing target conversation so the UI still has
    # somewhere to navigate to.
    if target_conversation_id is None:
        any_target_conv = next(iter(target_conv_by_inbox.values()), None)
        if any_target_conv:
            target_conversation_id = any_target_conv.id

    # Reassign contact_inboxes from source to target (deduplicate by inbox_id)
    target_ci_result = await db.exec(
        select(UcContactInbox).where(UcContactInbox.contact_id == target.id)
    )
    target_ci_inboxes = {ci.inbox_id for ci in target_ci_result.all()}

    source_ci_result = await db.exec(
        select(UcContactInbox).where(UcContactInbox.contact_id == source.id)
    )
    for ci in source_ci_result.all():
        if ci.inbox_id in target_ci_inboxes:
            await ci.delete(db)
        else:
            ci.contact_id = target.id
            db.add(ci)
            target_ci_inboxes.add(ci.inbox_id)

    # Reassign any remaining messages from source to target
    remaining_msgs = await db.exec(
        select(UcMessage).where(UcMessage.contact_id == source.id)
    )
    for msg in remaining_msgs.all():
        msg.contact_id = target.id
        db.add(msg)

    # Save target and delete source
    await target.save(db)
    await source.delete(db)

    await dispatcher.dispatch(
        UcEventType.CONTACT_UPDATED,
        {
            "contact_id": target.id,
            "carrier_id": target.carrier_id,
            "event": UcEventType.CONTACT_UPDATED.value,
        },
    )

    logger.info(
        "contacts_merged",
        target_id=target.id,
        source_id=body.source_contact_id,
        target_conversation_id=target_conversation_id,
        user_id=current_user.id,
    )
    return ContactMergeResponse(
        contact=ContactRead.model_validate(target),
        target_conversation_id=target_conversation_id,
    )


@router.post("/{contact_id}/block", response_model=ContactRead)
async def block_contact(
    contact_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Block a contact. Blocked contacts are hidden from the main contacts list."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Contact not found")
    assert_in_uc_scope(carrier_scope, contact.carrier_id)
    await assert_can_act_on_contacts(db, current_user, contact.carrier_id)

    contact.is_blocked = True
    await contact.save(db)

    await dispatcher.dispatch(
        UcEventType.CONTACT_UPDATED,
        {
            "contact_id": contact.id,
            "carrier_id": contact.carrier_id,
            "event": UcEventType.CONTACT_UPDATED.value,
        },
    )

    logger.info("contact_blocked", contact_id=contact.id, user_id=current_user.id)
    return contact


@router.post("/{contact_id}/unblock", response_model=ContactRead)
async def unblock_contact(
    contact_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Unblock a contact."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Contact not found")
    assert_in_uc_scope(carrier_scope, contact.carrier_id)
    await assert_can_act_on_contacts(db, current_user, contact.carrier_id)

    contact.is_blocked = False
    await contact.save(db)

    await dispatcher.dispatch(
        UcEventType.CONTACT_UPDATED,
        {
            "contact_id": contact.id,
            "carrier_id": contact.carrier_id,
            "event": UcEventType.CONTACT_UPDATED.value,
        },
    )

    logger.info("contact_unblocked", contact_id=contact.id, user_id=current_user.id)
    return contact


@router.delete("/{contact_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_contact(
    contact_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> None:
    """Delete a contact and all of its conversations and messages.

    FK cascades handle uc_contact_inbox, uc_conversations, uc_messages, and
    uc_conversation_participants. Inboxes that previously held a conversation
    with this contact get an INBOX_UPDATED event so the UI refreshes.
    """
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Contact not found"
        )
    assert_in_uc_scope(carrier_scope, contact.carrier_id)

    if not await _can_delete_contact(db, current_user, contact.carrier_id):
        logger.warning(
            "rbac.carrier_permission_denied",
            user_id=current_user.id,
            carrier_id=contact.carrier_id,
            permission="contacts.delete",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        )

    convs_result = await db.exec(
        select(UcConversation.inbox_id, UcConversation.carrier_id).where(
            UcConversation.contact_id == contact_id
        )
    )
    affected = {(row.inbox_id, row.carrier_id) for row in convs_result.all()}

    carrier_id = contact.carrier_id

    # Bulk-delete dependents via DML so SQLAlchemy's ORM cascade doesn't try
    # to nullify their NOT NULL contact_id FKs before issuing the parent
    # DELETE. DB-level CASCADE on uc_conversations handles uc_messages and
    # uc_conversation_participants.
    db.expunge(contact)
    await db.execute(
        sa.delete(UcContactInbox).where(UcContactInbox.contact_id == contact_id)
    )
    await db.execute(
        sa.delete(UcConversation).where(UcConversation.contact_id == contact_id)
    )
    await db.execute(sa.delete(UcContact).where(UcContact.id == contact_id))
    await db.commit()

    for inbox_id, conv_carrier_id in affected:
        await dispatcher.dispatch(
            UcEventType.INBOX_UPDATED,
            {
                "carrier_id": conv_carrier_id,
                "inbox_id": inbox_id,
                "event": UcEventType.INBOX_UPDATED.value,
            },
        )

    await dispatcher.dispatch(
        UcEventType.CONTACT_UPDATED,  # TODO: update it to CONTACT_DELETE event with deleted contact id for efficieny
        {
            "contact_id": contact_id,
            "carrier_id": carrier_id,
            "event": UcEventType.CONTACT_UPDATED.value,  # TODO: update it to CONTACT_DELETE event with deleted contact id for efficieny
        },
    )

    logger.info(
        "contact_deleted",
        contact_id=contact_id,
        user_id=current_user.id,
        affected_inboxes=len(affected),
    )


async def _contact_conversation_carriers(
    db: AsyncSession, contact_id: int
) -> list[int | None]:
    """The carriers of the contact's conversations."""
    result = await db.exec(
        select(UcConversation.carrier_id)
        .where(UcConversation.contact_id == contact_id)
        .distinct()
    )
    return list(result.all())


@router.get("/{contact_id}/messages", response_model=list[MessageRead])
async def list_contact_messages(
    contact_id: int,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """Get messages across all conversations for a contact, newest first (paginated).

    Only the conversations and messages the caller's role may view, by the
    same per-channel rules as the conversation list and message list.
    """
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Contact not found")
    assert_in_uc_scope(carrier_scope, contact.carrier_id)

    access = await channel_access(
        db, current_user, await _contact_conversation_carriers(db, contact_id)
    )

    # Get the IDs of this contact's conversations the caller may see
    conv_result = await db.exec(
        select(UcConversation.id).where(
            UcConversation.contact_id == contact_id,
            visible_conversations_clause(access),
        )
    )
    conv_ids = list(conv_result.all())
    if not conv_ids:
        return []

    # Fetch a page of messages across those conversations
    msg_result = await db.exec(
        select(UcMessage)
        .join(UcConversation, UcConversation.id == UcMessage.conversation_id)
        .where(
            UcMessage.conversation_id.in_(conv_ids),
            viewable_messages_clause(access),
        )
        .order_by(UcMessage.created_at.desc(), UcMessage.id.desc())
        .limit(limit)
        .offset(offset)
    )
    page_msgs = msg_result.all()

    messages = [MessageRead.model_validate(msg) for msg in page_msgs]

    logger.info(
        "contact_messages_listed",
        contact_id=contact_id,
        count=len(messages),
        limit=limit,
        offset=offset,
    )
    return messages


class CallCreate(BaseModel):
    inbox_id: int
    sender_id: int | None = None


class CallCreated(BaseModel):
    conversation_id: int
    message_id: int


@router.post(
    "/{contact_id}/call",
    response_model=CallCreated,
    status_code=status.HTTP_201_CREATED,
)
async def initiate_contact_call(
    contact_id: int,
    body: CallCreate,
    current_user: CurrentUser,
    carrier_scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
    redis: Any = Depends(get_uc_redis),
) -> Any:
    """Persist an outgoing voice_call message; the browser SDK places the call.

    Returns the message_id so the frontend can pass it to ``device.connect``
    as the ``MessageId`` param — the /voice TwiML webhook stamps the
    resulting CallSid onto this message and dispatches the first
    CALL_STATUS_UPDATED with the real SID.

    Rejects with 409 if any of the calling user's browser tabs is already
    ringing or in a call on any inbox — the platform serializes voice
    activity per user across inboxes (see uc_twilio_voice.is_user_busy).
    """
    from src.api.v1.endpoints.uc_twilio_voice import is_user_busy
    from src.events.types import UcEventType as _Evt
    from src.services.unifiedchat_service.calls.send import InitiateCallService
    from src.services.unifiedchat_service.inbox_channels import (
        PHONE_PROVIDER_RINGCENTRAL,
        get_phone_provider,
    )
    from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
    from src.services.unifiedchat_service.ringcentral_calls.send import (
        RingCentralInitiateCallService,
    )

    # The caller is always the signed-in user. Refused rather than ignored:
    # the call would otherwise be filed as another operator's.
    if body.sender_id is not None and body.sender_id != current_user.id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "sender_id must be your own user id; omit it to call as yourself",
        )
    caller_id = current_user.id
    if await is_user_busy(redis, caller_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You're already on a call.",
        )

    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Contact not found")
    assert_in_uc_scope(carrier_scope, contact.carrier_id)
    if contact.is_blocked:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Contact is blocked")

    inbox = await UcInbox.find(db, body.inbox_id)
    # The call's conversation and caller ID come from this inbox, so it must
    # be the contact's carrier's own, or — for platform staff, whose scope
    # alone admits it — the primary inbox. Anything else reads as missing.
    if (
        not inbox
        or inbox.carrier_id not in (contact.carrier_id, None)
        or (inbox.carrier_id is None and not carrier_scope.include_null)
    ):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Inbox not found")
    await assert_can_send_channel(db, current_user, inbox, ChannelType.phone_call)

    # When the carrier inbox flags ``use_system_default`` for the phone
    # channel, transport (TwiML App SID, from-number) falls back to the
    # platform primary inbox. The conversation, contact, and message stay
    # scoped to the carrier's own ``inbox``.
    transport_inbox = await resolve_transport_inbox(db, inbox, "phone")

    parts = [
        getattr(current_user, "first_name", None),
        getattr(current_user, "last_name", None),
    ]
    sender_name = " ".join(p for p in parts if p) or None
    sender_email = getattr(current_user, "email", None)

    if get_phone_provider(transport_inbox) == PHONE_PROVIDER_RINGCENTRAL:
        rc_service = RingCentralInitiateCallService(
            db=db,
            inbox=inbox,
            contact=contact,
            transport_inbox=transport_inbox,
        )
        conversation, message = await rc_service.initiate_browser_call(
            sender_id=caller_id,
            sender_name=sender_name,
            sender_email=sender_email,
        )
    else:
        service = InitiateCallService(
            db=db,
            inbox=inbox,
            contact=contact,
            transport_inbox=transport_inbox,
        )
        conversation, message = await service.initiate(
            sender_id=caller_id,
            sender_name=sender_name,
            sender_email=sender_email,
        )

    base_event = {
        "carrier_id": conversation.carrier_id,
        "inbox_id": inbox.id,
        "conversation_id": conversation.id,
        "message_id": message.id,
    }
    await dispatcher.dispatch(
        _Evt.MESSAGE_CREATED,
        {
            **base_event,
            "channel_type": message.channel_type,
            "event": _Evt.MESSAGE_CREATED.value,
        },
    )
    await dispatcher.dispatch(
        _Evt.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": inbox.id,
            "event": _Evt.INBOX_UPDATED.value,
        },
    )

    logger.info(
        "uc_call_message_created",
        contact_id=contact.id,
        inbox_id=inbox.id,
        conversation_id=conversation.id,
        message_id=message.id,
    )
    return CallCreated(
        conversation_id=conversation.id,
        message_id=message.id,
    )
