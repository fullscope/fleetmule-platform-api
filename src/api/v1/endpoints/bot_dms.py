from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser, require_permission
from src.schemas.bot_allowed_dm import (
    BotAllowedDMCreate,
    BotAllowedDMRead,
    BotAllowedDMUpdate,
)

router = APIRouter()


@router.get(
    "/",
    response_model=list[BotAllowedDMRead],
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_VIEW))],
)
async def list_bot_dms(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List allowed Telegram DM users for this client."""
    stmt = (
        select(BotAllowedDM)
        .where(BotAllowedDM.client_id == client.id)
        .order_by(BotAllowedDM.created_at.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@router.post(
    "/",
    response_model=BotAllowedDMRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_EDIT))],
)
async def add_bot_dm(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dm_in: BotAllowedDMCreate,
) -> Any:
    """Add a Telegram DM user to the whitelist for this client."""
    # Check for duplicates
    stmt = select(BotAllowedDM).where(
        BotAllowedDM.client_id == client.id,
        BotAllowedDM.telegram_user_id == dm_in.telegram_user_id,
    )
    result = await db.execute(stmt)
    existing = result.scalar_one_or_none()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This DM user is already whitelisted for this client.",
        )

    dm = BotAllowedDM(
        client_id=client.id,
        added_by_user_id=current_user.id,
        **dm_in.model_dump(),
    )
    await dm.save(db)
    return dm


@router.patch(
    "/{dm_id}",
    response_model=BotAllowedDMRead,
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_EDIT))],
)
async def update_bot_dm(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dm_id: int,
    dm_in: BotAllowedDMUpdate,
) -> Any:
    """Update a whitelisted Telegram DM user."""
    dm = await BotAllowedDM.find(db, dm_id)
    if dm is None or dm.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="DM user not found",
        )

    update_data = dm_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(dm, field, value)

    await dm.save(db)
    return dm


@router.delete(
    "/{dm_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.CLIENTS_EDIT))],
)
async def delete_bot_dm(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dm_id: int,
) -> None:
    """Remove a Telegram DM user from the whitelist."""
    dm = await BotAllowedDM.find(db, dm_id)
    if dm is None or dm.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="DM user not found",
        )
    await dm.delete(db)
