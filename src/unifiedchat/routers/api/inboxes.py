from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.dependencies import UcCurrentUser, get_uc_db
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.schemas.inbox import InboxRead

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
    current_user: UcCurrentUser,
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
    current_user: UcCurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new inbox."""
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
    current_user: UcCurrentUser,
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
    current_user: UcCurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Update an existing inbox."""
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
