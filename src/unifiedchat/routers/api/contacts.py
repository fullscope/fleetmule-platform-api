from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.db.models.client import Client
from src.db.models.driver import Driver
from src.unifiedchat.dependencies import (
    AccountScope,
    UcCurrentUser,
    get_uc_db,
    get_uc_dispatcher,
)
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.contact import UcContact
from src.unifiedchat.models.contact_inbox import UcContactInbox
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.conversation_participant import UcConversationParticipant
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import UcMessage
from src.unifiedchat.schemas.contact import (
    ContactCreate,
    ContactMerge,
    ContactRead,
    ContactUpdate,
)
from src.unifiedchat.schemas.message import MessageRead

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=list[ContactRead])
async def list_contacts(
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    search: str | None = None,
    contact_type: str | None = Query(
        None, description="Filter by type: 'client', 'driver', or 'guest'"
    ),
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List contacts scoped by the user's role, optionally filtered by type."""
    stmt = select(UcContact).where(UcContact.is_blocked == False)  # noqa: E712

    if account_scope is not None:
        stmt = stmt.where(UcContact.account_id.in_(account_scope))

    if search:
        stmt = stmt.where(
            UcContact.name.icontains(search)
            | UcContact.email.icontains(search)
            | UcContact.phone_number.icontains(search)
            | UcContact.telegram_id.icontains(search)
        )

    if contact_type == "client":
        stmt = stmt.where(
            UcContact.is_guest == False,  # noqa: E712
            UcContact.account_id.isnot(None),
            UcContact.driver_id.is_(None),
        )
    elif contact_type == "driver":
        stmt = stmt.where(
            UcContact.is_guest == False,  # noqa: E712
            UcContact.driver_id.isnot(None),
        )
    elif contact_type == "guest":
        stmt = stmt.where(UcContact.is_guest == True)  # noqa: E712

    stmt = stmt.order_by(UcContact.created_at.desc())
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
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new contact.

    Requires a contact_type ('client' or 'driver') and the corresponding
    account_id or driver_id.  Manually created contacts are never guests.
    """
    if body.account_id and account_scope is not None and body.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    # Validate that the referenced client or driver exists
    if body.account_id:
        client = await Client.find(db, body.account_id)
        if not client:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Client not found",
            )

    if body.driver_id:
        driver = await Driver.find(db, body.driver_id)
        if not driver:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Driver not found",
            )

    data = body.model_dump(exclude_unset=True, exclude={"contact_type"})
    contact = UcContact(**data, is_guest=False)
    await contact.save(db)
    logger.info(
        "contact_created",
        contact_id=contact.id,
        contact_type=body.contact_type.value,
        account_id=body.account_id,
        driver_id=body.driver_id,
    )
    return contact


@router.get("/{contact_id}", response_model=ContactRead)
async def get_contact(
    contact_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single contact by ID."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Contact not found"
        )
    if account_scope is not None and contact.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )
    return contact


@router.patch("/{contact_id}", response_model=ContactRead)
async def update_contact(
    contact_id: int,
    body: ContactUpdate,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Update a contact."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Contact not found"
        )
    if account_scope is not None and contact.account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )
    data = body.model_dump(exclude_unset=True)

    # When assigning a client, auto-populate contact fields from the client record
    new_account_id = data.get("account_id")
    if new_account_id is not None and new_account_id != contact.account_id:
        client = await Client.find(db, new_account_id)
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
        if not driver:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Driver not found",
            )
        if not data.get("name"):
            data["name"] = driver.name
        if not data.get("email") and driver.email:
            data["email"] = driver.email
        if not data.get("phone_number") and driver.phone:
            data["phone_number"] = driver.phone

    for key, value in data.items():
        setattr(contact, key, value)
    await contact.save(db)

    await dispatcher.dispatch(
        EventType.CONTACT_UPDATED,
        {
            "contact_id": contact.id,
            "event": EventType.CONTACT_UPDATED.value,
        },
    )

    logger.info("contact_updated", contact_id=contact.id, fields=list(data.keys()))
    return contact


@router.post("/{contact_id}/merge", response_model=ContactRead)
async def merge_contacts(
    contact_id: int,
    body: ContactMerge,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Merge source contact into target contact.

    All source conversations are merged into the target's existing
    conversations so the target keeps a single conversation item.
    If the target has no conversations, the source conversation is
    reassigned. Channel identifiers (email, phone, telegram) from
    the source are copied if missing. The source contact is then deleted.
    """
    target = await UcContact.find(db, contact_id)
    if not target:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Target contact not found")

    source = await UcContact.find(db, body.source_contact_id)
    if not source:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Source contact not found")

    if target.id == source.id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Cannot merge a contact into itself")

    if account_scope is not None:
        if target.account_id not in account_scope or source.account_id not in account_scope:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")

    # Copy missing channel identifiers from source to target
    if not target.email and source.email:
        target.email = source.email
    if not target.phone_number and source.phone_number:
        target.phone_number = source.phone_number
    if not target.telegram_id and source.telegram_id:
        target.telegram_id = source.telegram_id
    if not target.name and source.name:
        target.name = source.name

    # Build a map of target's existing conversations by inbox_id
    target_convs_result = await db.exec(
        select(UcConversation).where(UcConversation.contact_id == target.id)
    )
    target_conv_by_inbox: dict[int, UcConversation] = {
        c.inbox_id: c for c in target_convs_result.all()
    }

    # Merge or reassign source conversations
    source_convs_result = await db.exec(
        select(UcConversation).where(UcConversation.contact_id == source.id)
    )
    for source_conv in source_convs_result.all():
        target_conv = target_conv_by_inbox.get(source_conv.inbox_id)
        if target_conv:
            # Same inbox — merge messages into the target conversation
            msgs_result = await db.exec(
                select(UcMessage).where(
                    UcMessage.conversation_id == source_conv.id
                )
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
                    select(UcMessage).where(
                        UcMessage.conversation_id == source_conv.id
                    )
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

                # Delete the now-empty source conversation
                await source_conv.delete(db)
            else:
                # Target has no conversations — reassign
                source_conv.contact_id = target.id
                db.add(source_conv)
                target_conv_by_inbox[source_conv.inbox_id] = source_conv

                # Update messages contact_id
                msgs_result = await db.exec(
                    select(UcMessage).where(
                        UcMessage.conversation_id == source_conv.id
                    )
                )
                for msg in msgs_result.all():
                    msg.contact_id = target.id
                    db.add(msg)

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
        EventType.CONTACT_UPDATED,
        {
            "contact_id": target.id,
            "event": EventType.CONTACT_UPDATED.value,
        },
    )

    logger.info(
        "contacts_merged",
        target_id=target.id,
        source_id=body.source_contact_id,
        user_id=current_user.id,
    )
    return target


@router.post("/{contact_id}/block", response_model=ContactRead)
async def block_contact(
    contact_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Block a contact. Blocked contacts are hidden from the main contacts list."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Contact not found")
    if account_scope is not None and contact.account_id not in account_scope:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")

    contact.is_blocked = True
    await contact.save(db)

    await dispatcher.dispatch(
        EventType.CONTACT_UPDATED,
        {
            "contact_id": contact.id,
            "event": EventType.CONTACT_UPDATED.value,
        },
    )

    logger.info("contact_blocked", contact_id=contact.id, user_id=current_user.id)
    return contact


@router.post("/{contact_id}/unblock", response_model=ContactRead)
async def unblock_contact(
    contact_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    """Unblock a contact."""
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Contact not found")
    if account_scope is not None and contact.account_id not in account_scope:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")

    contact.is_blocked = False
    await contact.save(db)

    await dispatcher.dispatch(
        EventType.CONTACT_UPDATED,
        {
            "contact_id": contact.id,
            "event": EventType.CONTACT_UPDATED.value,
        },
    )

    logger.info("contact_unblocked", contact_id=contact.id, user_id=current_user.id)
    return contact


@router.get("/{contact_id}/messages", response_model=list[MessageRead])
async def list_contact_messages(
    contact_id: int,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get all messages across all conversations for a contact.

    Returns messages from every channel (email, telegram, phone) unified
    in a single chronological list. Each message includes its channel_type
    so the UI can show channel indicators.
    """
    contact = await UcContact.find(db, contact_id)
    if not contact:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Contact not found")
    if account_scope is not None and contact.account_id not in account_scope:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")

    # Get all conversation IDs for this contact
    conv_result = await db.exec(
        select(UcConversation.id, UcConversation.inbox_id).where(
            UcConversation.contact_id == contact_id
        )
    )
    conv_rows = conv_result.all()
    if not conv_rows:
        return []

    conv_ids = [row.id for row in conv_rows]

    # Fetch all messages across all conversations
    msg_result = await db.exec(
        select(UcMessage)
        .where(UcMessage.conversation_id.in_(conv_ids))
        .order_by(UcMessage.created_at.asc())
    )
    all_msgs = msg_result.all()

    # Build inbox_id -> channel_type map from each message's own inbox_id
    # (merged conversations may contain messages from different inboxes)
    msg_inbox_ids = list({msg.inbox_id for msg in all_msgs})
    inbox_result = await db.exec(
        select(UcInbox.id, UcInbox.channel_type).where(UcInbox.id.in_(msg_inbox_ids))
    ) if msg_inbox_ids else None
    channel_map: dict[int, str] = (
        {row.id: row.channel_type for row in inbox_result.all()}
        if inbox_result else {}
    )

    messages = []
    for msg in all_msgs:
        channel_type = channel_map.get(msg.inbox_id)
        messages.append(
            MessageRead.model_validate(msg, update={"channel_type": channel_type})
        )

    logger.info(
        "contact_messages_listed",
        contact_id=contact_id,
        count=len(messages),
    )
    return messages
