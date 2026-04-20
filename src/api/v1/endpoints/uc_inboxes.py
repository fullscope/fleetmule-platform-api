from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.user import SystemRoleEnum
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import CurrentUser, get_uc_db
from src.schemas.uc_inbox import InboxRead

ADMIN_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)

logger = structlog.get_logger(__name__)
router = APIRouter()


class InboxCreate(SQLModel):
    name: str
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
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    greeting_enabled: bool | None = None
    greeting_message: str | None = None
    enable_auto_assignment: bool | None = None
    lock_to_single_conversation: bool | None = None


@router.get("/", response_model=list[InboxRead])
async def list_inboxes(
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List all inboxes. All authenticated users can see inboxes."""
    result = await db.exec(select(UcInbox))
    inboxes = result.all()
    logger.info("inboxes_listed", user_id=current_user.id, count=len(inboxes))
    return inboxes


@router.post("/", response_model=InboxRead, status_code=status.HTTP_201_CREATED)
async def create_inbox(
    body: InboxCreate,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new inbox. Admin-only."""
    if current_user.role not in ADMIN_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins can create inboxes",
        )
    inbox = UcInbox(**body.model_dump())
    await inbox.save(db)
    logger.info(
        "inbox_created",
        inbox_id=inbox.id,
    )
    return inbox


@router.get("/{inbox_id}", response_model=InboxRead)
async def get_inbox(
    inbox_id: int,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single inbox by ID."""
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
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
    """Update an existing inbox. Admin-only."""
    if current_user.role not in ADMIN_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins can update inboxes",
        )
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(inbox, field, value)
    await inbox.save(db)
    logger.info("inbox_updated", inbox_id=inbox.id)
    return inbox
