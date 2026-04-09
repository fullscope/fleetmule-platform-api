from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.db.models.client import Client
from src.unifiedchat.dependencies import AccountScope, UcCurrentUser, get_uc_db
from src.unifiedchat.models.contact import UcContact
from src.unifiedchat.schemas.contact import ContactCreate, ContactRead, ContactUpdate

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.get("/", response_model=list[ContactRead])
async def list_contacts(
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    search: str | None = None,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List contacts scoped by the user's role."""
    stmt = select(UcContact)

    if account_scope is not None:
        stmt = stmt.where(UcContact.account_id.in_(account_scope))

    if search:
        stmt = stmt.where(
            UcContact.name.icontains(search)
            | UcContact.email.icontains(search)
            | UcContact.phone_number.icontains(search)
        )
    stmt = stmt.order_by(UcContact.created_at.desc())
    result = await db.exec(stmt)
    contacts = result.all()
    logger.info(
        "contacts_listed",
        user_id=current_user.id,
        count=len(contacts),
        search=search,
    )
    return contacts


@router.post("/", response_model=ContactRead, status_code=status.HTTP_201_CREATED)
async def create_contact(
    account_id: int,
    body: ContactCreate,
    current_user: UcCurrentUser,
    account_scope: AccountScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new contact."""
    if account_scope is not None and account_id not in account_scope:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )
    contact = UcContact(
        account_id=account_id,
        **body.model_dump(exclude_unset=True),
    )
    await contact.save(db)
    logger.info("contact_created", contact_id=contact.id, account_id=account_id)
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

    for key, value in data.items():
        setattr(contact, key, value)
    await contact.save(db)
    logger.info(
        "contact_updated", contact_id=contact.id, fields=list(data.keys())
    )
    return contact
