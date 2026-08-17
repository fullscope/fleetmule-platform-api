from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.services import admin_service
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.bot_allowed_group import (
    BotAllowedGroupCreate,
    BotAllowedGroupRead,
    BotAllowedGroupUpdate,
)

router = APIRouter()


async def _reject_if_another_carrier_holds_the_chat(
    db: AsyncSession,
    telegram_group_id: str,
    client_id: int,
) -> None:
    """Refuse to bind a chat a different carrier is already using.

    The bot resolves one carrier per chat, so a second active row does not add
    a carrier to the chat — it creates a row that is silently unreachable while
    the winner answers questions in a chat its staff may not be in.  The bot's
    own connect flows have always refused this; the API surface has to refuse
    it identically, or the state is simply created from the other direction.

    The conflicting carrier is deliberately not named in the response: the
    caller has no membership there, and which carriers use a given Telegram
    chat is not theirs to learn.
    """
    conflict = await admin_service.find_active_group_carrier_conflict(
        db, telegram_group_id, client_id
    )
    if conflict is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This Telegram group is already connected to a different "
                "carrier. Disconnect it there before connecting it here."
            ),
        )


@router.get(
    "/",
    response_model=list[BotAllowedGroupRead],
    dependencies=[Depends(require_carrier_permission("clients.view"))],
    operation_id="list_bot_groups",
)
async def list_bot_groups(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List allowed Telegram groups for this client."""
    stmt = (
        select(BotAllowedGroup)
        .where(BotAllowedGroup.client_id == client.id)
        .order_by(BotAllowedGroup.created_at.desc())
    )
    result = await db.exec(stmt)
    return result.all()


@router.post(
    "/",
    response_model=BotAllowedGroupRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="add_bot_group",
)
async def add_bot_group(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    group_in: BotAllowedGroupCreate,
) -> Any:
    """Add a Telegram group to the whitelist for this client."""
    # Check for duplicates
    stmt = select(BotAllowedGroup).where(
        BotAllowedGroup.client_id == client.id,
        BotAllowedGroup.telegram_group_id == group_in.telegram_group_id,
    )
    result = await db.exec(stmt)
    existing = result.one_or_none()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This Telegram group is already whitelisted for this client.",
        )

    await _reject_if_another_carrier_holds_the_chat(
        db, group_in.telegram_group_id, client.id
    )

    group = BotAllowedGroup(
        client_id=client.id,
        added_by_user_id=current_user.id,
        **group_in.model_dump(),
    )
    await group.save(db)
    return group


@router.patch(
    "/{group_id}",
    response_model=BotAllowedGroupRead,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="update_bot_group",
)
async def update_bot_group(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    group_id: int,
    group_in: BotAllowedGroupUpdate,
) -> Any:
    """Update a whitelisted Telegram group."""
    group = await BotAllowedGroup.find(db, group_id)
    if group is None or group.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Bot group not found",
        )

    update_data = group_in.model_dump(exclude_unset=True)

    # Reactivation is a second way to claim a chat, and it needs the same guard
    # as the create path: deactivating a row releases the chat for anyone else
    # to connect, so the row this carrier left behind can find the chat taken
    # by the time it is switched back on. Only the transition is checked — a
    # no-op PATCH on an already-active row must not start failing.
    if update_data.get("is_active") and not group.is_active:
        await _reject_if_another_carrier_holds_the_chat(
            db, group.telegram_group_id, client.id
        )

    for field, value in update_data.items():
        setattr(group, field, value)

    await group.save(db)
    return group


@router.delete(
    "/{group_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="delete_bot_group",
)
async def delete_bot_group(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    group_id: int,
) -> None:
    """Remove a Telegram group from the whitelist."""
    group = await BotAllowedGroup.find(db, group_id)
    if group is None or group.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Bot group not found",
        )
    await group.delete(db)
