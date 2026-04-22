from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import CarrierScope, CurrentUser, get_uc_db
from src.schemas.uc_inbox import InboxRead
from src.services.unifiedchat_service.calls.initialize import provision_voice_for_inbox
from src.settings import get_settings

ADMIN_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)

_MANAGE_PERMISSION = "inboxes.manage"

logger = structlog.get_logger(__name__)
router = APIRouter()


class InboxCreate(SQLModel):
    name: str
    # ``type`` is deliberately absent — callers always create ``custom``
    # inboxes; the ``primary`` inbox is provisioned by uc_initialize() at
    # startup and is a singleton.
    carrier_id: int | None = None
    greeting_enabled: bool = False
    greeting_message: str | None = None
    enable_auto_assignment: bool = True
    lock_to_single_conversation: bool = False
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None


class InboxUpdate(SQLModel):
    model_config = {"extra": "ignore"}

    name: str | None = None
    carrier_id: int | None = None
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    greeting_enabled: bool | None = None
    greeting_message: str | None = None
    enable_auto_assignment: bool | None = None
    lock_to_single_conversation: bool | None = None


def _is_system_admin(user) -> bool:
    return user.role in ADMIN_ROLES


@router.get("/", response_model=list[InboxRead])
async def list_inboxes(
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List inboxes the caller can see.

    System admins see all inboxes. All other users see only the custom
    inboxes belonging to carriers they hold any role in — the platform's
    primary inbox is hidden from non-admins.
    """
    if carrier_ids is None:  # None = admin, no scope filter
        result = await db.exec(select(UcInbox))
    elif not carrier_ids:
        return []
    else:
        result = await db.exec(
            select(UcInbox).where(UcInbox.carrier_id.in_(carrier_ids))
        )
    inboxes = result.all()
    logger.info("inboxes_listed", user_id=current_user.id, count=len(inboxes))
    return inboxes


@router.post("/", response_model=InboxRead, status_code=status.HTTP_201_CREATED)
async def create_inbox(
    body: InboxCreate,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new (``custom``) inbox.

    System admins: can create for any carrier. Carrier users: must supply
    ``carrier_id`` and hold ``inboxes.manage`` on that carrier (i.e.
    ``carrier_owner`` or ``carrier_admin``).

    If the inbox is voice-capable (``phone_number`` + ``carrier_id``),
    provisions a per-carrier Twilio TwiML App and stores its SID on the
    row. Provisioning failures are logged but don't abort the create.
    """
    if not _is_system_admin(current_user):
        if body.carrier_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="carrier_id is required for non-admin users",
            )
        allowed = await has_carrier_permission(
            db, current_user, body.carrier_id, _MANAGE_PERMISSION
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No inbox management permission for this carrier",
            )

    inbox = UcInbox(type=UcInboxType.custom, **body.model_dump())
    await inbox.save(db)
    logger.info("inbox_created", inbox_id=inbox.id, carrier_id=inbox.carrier_id)

    await _provision_if_applicable(db, inbox)
    return inbox


@router.get("/{inbox_id}", response_model=InboxRead)
async def get_inbox(
    inbox_id: int,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single inbox by ID, scoped by the caller's carrier access."""
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )
    if carrier_ids is not None and inbox.carrier_id not in carrier_ids:
        # 404 rather than 403 — don't leak existence across tenants.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )
    return inbox


@router.patch("/{inbox_id}", response_model=InboxRead)
async def update_inbox(
    inbox_id: int,
    body: InboxUpdate,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Update an existing inbox.

    System admins: can update any inbox. Carrier users: can update only
    inboxes whose ``carrier_id`` they hold ``inboxes.manage`` on, and
    cannot move an inbox to a different carrier.

    Re-runs voice provisioning when ``phone_number`` or ``carrier_id``
    changes, or when the inbox is voice-capable but still missing a
    ``twiml_app_sid`` (typically recovers from a prior failure).
    """
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )

    if not _is_system_admin(current_user):
        if inbox.carrier_id is None:
            # Primary inbox — admin only.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
            )
        allowed = await has_carrier_permission(
            db, current_user, inbox.carrier_id, _MANAGE_PERMISSION
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No inbox management permission for this carrier",
            )
        # Non-admins may not reassign an inbox to a different carrier.
        updates = body.model_dump(exclude_unset=True)
        new_carrier_id = updates.get("carrier_id", inbox.carrier_id)
        if new_carrier_id != inbox.carrier_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot change the carrier of an inbox",
            )

    previous_phone = inbox.phone_number
    previous_carrier_id = inbox.carrier_id

    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(inbox, field, value)
    await inbox.save(db)
    logger.info("inbox_updated", inbox_id=inbox.id)

    voice_identity_changed = (
        inbox.phone_number != previous_phone
        or inbox.carrier_id != previous_carrier_id
    )
    needs_provisioning = (
        voice_identity_changed
        or (inbox.phone_number and not inbox.twiml_app_sid)
    )
    if needs_provisioning:
        await _provision_if_applicable(db, inbox)
    return inbox


async def _provision_if_applicable(db: AsyncSession, inbox: UcInbox) -> None:
    """Provision voice for voice-capable custom inboxes (phone + carrier_id).

    Best-effort: all errors are swallowed and logged so a Twilio outage
    doesn't block inbox CRUD. The inbox row is saved with whatever SID
    was resolved (or left NULL on failure, recoverable by re-PATCH).
    """
    settings = get_settings()
    base_url = settings.API_BASE_URL
    if not base_url:
        logger.info(
            "inbox_voice_provision_skipped",
            reason="API_BASE_URL not set",
            inbox_id=inbox.id,
        )
        return
    await provision_voice_for_inbox(
        db=db,
        inbox=inbox,
        settings=settings,
        base_url=base_url,
    )
