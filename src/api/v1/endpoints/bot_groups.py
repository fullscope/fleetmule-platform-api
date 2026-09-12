from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from sqlmodel import select

from src.api.agent_action import agent_action
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.bot_allowed_group import (
    BotAllowedGroupCreate,
    BotAllowedGroupRead,
    BotAllowedGroupUpdate,
)

router = APIRouter()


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
    openapi_extra=agent_action("update_settings"),
)
async def add_bot_group(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    group_in: BotAllowedGroupCreate,
) -> Any:
    """Add a Telegram group to the whitelist for this client."""
    # A row here is now load-bearing beyond bot access: notification
    # automations may only name a chat this carrier has connected, and this
    # is one of the two tables that answers "connected"
    # (``services/telegram_destination_service``). Loosening what lands here
    # widens where a carrier's safety-event text and dashcam video can be
    # sent — the in-chat connect flow checks the bot is present and refuses a
    # group another carrier holds, and this endpoint still checks neither.
    #
    # So the cross-tenant path is narrowed, not closed. The duplicate check
    # below is scoped to ``client.id`` and the table's only uniqueness is
    # ``uq_bot_group_client (telegram_group_id, client_id)`` — per carrier,
    # not global — so a ``clients.edit`` holder can whitelist a group id
    # another carrier already holds and then name it in a rule. That is the
    # same destination the automations check refuses in one step, reached in
    # two. Closing it means deciding what happens when two carriers legitimately
    # share a group, which is why it is not settled here; until it is, treat a
    # ``bot_allowed_groups`` row as "somebody with ``clients.edit`` asserted
    # this", not as proof of entitlement.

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
    openapi_extra=agent_action("update_settings"),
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
    for field, value in update_data.items():
        setattr(group, field, value)

    await group.save(db)
    return group


@router.delete(
    "/{group_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="delete_bot_group",
    openapi_extra=agent_action("update_settings"),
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
