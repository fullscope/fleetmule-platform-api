from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.bot_allowed_dm import (
    BotAllowedDMCreate,
    BotAllowedDMCreateFromMember,
    BotAllowedDMRead,
    BotAllowedDMUpdate,
)
from src.utils.telegram_link import (
    telegram_delivery_target,
    telegram_link_is_dead,
)

router = APIRouter()


@router.get(
    "/",
    response_model=list[BotAllowedDMRead],
    dependencies=[Depends(require_carrier_permission("clients.view"))],
    operation_id="list_bot_dms",
    openapi_extra=agent_brief(
        "Lists the Telegram users allowed to DM Molly for this carrier, with the linked Fleetmule user when known. A carrier-wide setting. Groups: list_bot_groups."
    ),
)
async def list_bot_dms(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List allowed Telegram DM users for this client, enriched with linked user info."""
    stmt = (
        select(BotAllowedDM)
        .where(BotAllowedDM.client_id == client.id)
        .order_by(BotAllowedDM.created_at.desc())
    )
    result = await db.exec(stmt)
    dms = result.all()

    # Batch-resolve users whose telegram_chat_id matches any telegram_user_id in the set.
    # Join against UserCarrierRole to prevent leaking users from other carriers.
    tg_ids = [dm.telegram_user_id for dm in dms]
    if tg_ids:
        user_result = await db.exec(
            select(User)
            .join(UserCarrierRole, UserCarrierRole.user_id == User.id)
            .where(
                User.telegram_chat_id.in_(tg_ids),
                User.is_active == True,  # noqa: E712
                UserCarrierRole.carrier_id == client.id,
            )
        )
        user_by_tg: dict[str, User] = {u.telegram_chat_id: u for u in user_result.all()}
    else:
        user_by_tg = {}

    enriched = []
    for dm in dms:
        user = user_by_tg.get(dm.telegram_user_id)
        enriched.append(
            BotAllowedDMRead(
                id=dm.id,
                telegram_user_id=dm.telegram_user_id,
                display_name=dm.display_name,
                client_id=dm.client_id,
                added_by_user_id=dm.added_by_user_id,
                is_active=dm.is_active,
                linked_user_id=user.id if user else None,
                linked_user_name=(
                    f"{user.first_name} {user.last_name or ''}".strip()
                    if user
                    else None
                ),
                linked_user_email=user.email if user else None,
            )
        )
    return enriched


@router.post(
    "/",
    response_model=BotAllowedDMRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="add_bot_dm",
    openapi_extra=agent_action(
        "update_settings",
        brief="Allows one Telegram user id to DM Molly for this carrier (carrier-wide setting); sends nothing. Undo: delete_bot_dm. Team member: add_bot_dm_from_member.",
        params={
            "telegram_user_id": "Numeric Telegram user id of the person, as text, e.g. '123456789'. Not a username or phone number.",
            "display_name": "Optional label shown in the list, e.g. the person's name.",
        },
    ),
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
    result = await db.exec(stmt)
    existing = result.one_or_none()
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

    # Best-effort enrichment: look up a carrier-scoped user with this telegram_chat_id.
    linked_user = None
    if dm.telegram_user_id:
        user_stmt = (
            select(User)
            .join(UserCarrierRole, UserCarrierRole.user_id == User.id)
            .where(
                User.telegram_chat_id == dm.telegram_user_id,
                User.is_active == True,  # noqa: E712
                UserCarrierRole.carrier_id == client.id,
            )
        )
        user_result = await db.exec(user_stmt)
        linked_user = user_result.first()

    return BotAllowedDMRead(
        id=dm.id,
        telegram_user_id=dm.telegram_user_id,
        display_name=dm.display_name,
        client_id=dm.client_id,
        added_by_user_id=dm.added_by_user_id,
        is_active=dm.is_active,
        linked_user_id=linked_user.id if linked_user else None,
        linked_user_name=(
            f"{linked_user.first_name} {linked_user.last_name or ''}".strip()
            if linked_user
            else None
        ),
        linked_user_email=linked_user.email if linked_user else None,
    )


@router.post(
    "/from-member",
    response_model=BotAllowedDMRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="add_bot_dm_from_member",
    openapi_extra=agent_action(
        "update_settings",
        brief="Allows a carrier team member's linked Telegram to DM Molly (carrier-wide setting); needs their Telegram connected. No message sent. Undo: delete_bot_dm.",
        params={
            "user_id": "Fleetmule user id of an active member of this carrier; find it with list_carrier_members."
        },
    ),
)
async def add_bot_dm_from_member(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: BotAllowedDMCreateFromMember,
) -> Any:
    """Add a carrier team member to the Telegram DM whitelist.

    Resolves the user's linked telegram_chat_id automatically.
    """
    # 1. Look up user
    user = await User.find(db, body.user_id)
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # 2. Verify carrier membership via user_carrier_roles
    membership_result = await db.exec(
        select(UserCarrierRole).where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == client.id,
        )
    )
    if not membership_result.first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User is not a member of this carrier",
        )

    # 3. Check telegram link. A dead link is not a link: whitelisting it
    #    registers a chat id the bot can never answer in.
    if not telegram_delivery_target(user):
        detail = (
            "This user's Telegram connection is no longer reachable — "
            "they need to reconnect it"
            if telegram_link_is_dead(user)
            else "User has not linked their Telegram account"
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)

    # 4. Check for duplicates
    dup_result = await db.exec(
        select(BotAllowedDM).where(
            BotAllowedDM.client_id == client.id,
            BotAllowedDM.telegram_user_id == user.telegram_chat_id,
        )
    )
    if dup_result.one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This user is already whitelisted for DM access",
        )

    # 5. Create the DM entry
    display = f"{user.first_name} {user.last_name or ''}".strip()
    dm = BotAllowedDM(
        telegram_user_id=user.telegram_chat_id,
        display_name=display,
        client_id=client.id,
        added_by_user_id=current_user.id,
    )
    await dm.save(db)

    # 6. Return enriched response
    return BotAllowedDMRead(
        id=dm.id,
        telegram_user_id=dm.telegram_user_id,
        display_name=dm.display_name,
        client_id=dm.client_id,
        added_by_user_id=dm.added_by_user_id,
        is_active=dm.is_active,
        linked_user_id=user.id,
        linked_user_name=display,
        linked_user_email=user.email,
    )


@router.patch(
    "/{dm_id}",
    response_model=BotAllowedDMRead,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="update_bot_dm",
    openapi_extra=agent_action(
        "update_settings",
        brief="Renames or switches off/on one allowed Telegram DM user (carrier-wide setting); is_active=false blocks their DMs without deleting. Remove fully: delete_bot_dm.",
        params={
            "dm_id": "Id of the whitelisted Telegram user; find it with list_bot_dms.",
            "display_name": "New label shown in the list.",
            "is_active": "false blocks this person's DMs to Molly, true allows them again.",
        },
    ),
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

    # Enrich response with carrier-scoped linked user info.
    linked_user = None
    if dm.telegram_user_id:
        user_stmt = (
            select(User)
            .join(UserCarrierRole, UserCarrierRole.user_id == User.id)
            .where(
                User.telegram_chat_id == dm.telegram_user_id,
                User.is_active == True,  # noqa: E712
                UserCarrierRole.carrier_id == client.id,
            )
        )
        user_result = await db.exec(user_stmt)
        linked_user = user_result.first()

    return BotAllowedDMRead(
        id=dm.id,
        telegram_user_id=dm.telegram_user_id,
        display_name=dm.display_name,
        client_id=dm.client_id,
        added_by_user_id=dm.added_by_user_id,
        is_active=dm.is_active,
        linked_user_id=linked_user.id if linked_user else None,
        linked_user_name=(
            f"{linked_user.first_name} {linked_user.last_name or ''}".strip()
            if linked_user
            else None
        ),
        linked_user_email=linked_user.email if linked_user else None,
    )


@router.delete(
    "/{dm_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("clients.edit"))],
    operation_id="delete_bot_dm",
    openapi_extra=agent_action(
        "update_settings",
        brief="Carrier-wide setting: removes a Telegram user from Molly's allowed DM list; they lose bot access. Undo: add_bot_dm.",
        params={
            "dm_id": "Id of the whitelisted Telegram user; find it with list_bot_dms."
        },
    ),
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
