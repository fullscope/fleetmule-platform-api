from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.client import Client, UserClientMembership
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.bootstrap.rbac_service import get_user_permissions
from src.core.security import ADMIN_ROLES, get_password_hash, verify_password
from src.schemas.user import UserPublic, UserUpdate

router = APIRouter()  # Self-management (write) — UNTAGGED for agents
context_router = APIRouter()  # Context-only (read) — agent:hiring tagged


@context_router.get("/me", response_model=UserPublic)
async def read_user_me(current_user: CurrentUser, db: AsyncSessionDep) -> Any:
    """
    Get current logged-in user with their permissions.
    """
    current_user.last_active_at = datetime.now(UTC)
    await current_user.save(db)

    if current_user.role.value in ADMIN_ROLES:
        permissions = PERMISSIONS.all_keys()
    else:
        permissions = sorted(await get_user_permissions(db, current_user.id))

    user_data = UserPublic.model_validate(current_user).model_dump()
    user_data["permissions"] = permissions
    membership_stmt = (
        select(UserClientMembership, Client.name)
        .join(Client, Client.id == UserClientMembership.client_id)
        .where(UserClientMembership.user_id == current_user.id)
    )
    membership_result = await db.execute(membership_stmt)
    user_data["client_memberships"] = [
        {
            "client_id": row[0].client_id,
            "client_name": row[1],
            "access_scope": row[0].access_scope,
        }
        for row in membership_result.all()
    ]
    return user_data


@router.patch("/me", response_model=UserPublic)
async def update_user_me(
    *, db: AsyncSessionDep, user_in: UserUpdate, current_user: CurrentUser
) -> Any:
    """
    Update own user profile.
    """
    update_data = user_in.model_dump(exclude_unset=True)

    if "password" in update_data:
        if not update_data.get("current_password"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is required to set a new password",
            )
        if not verify_password(
            update_data["current_password"], current_user.hashed_password
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Incorrect current password",
            )
        current_user.hashed_password = get_password_hash(update_data["password"])

    for field, value in update_data.items():
        if field not in ["password", "current_password"]:
            setattr(current_user, field, value)

    await current_user.save(db)

    if current_user.role.value in ADMIN_ROLES:
        permissions = PERMISSIONS.all_keys()
    else:
        permissions = sorted(await get_user_permissions(db, current_user.id))

    user_data = UserPublic.model_validate(current_user).model_dump()
    user_data["permissions"] = permissions
    membership_stmt = (
        select(UserClientMembership, Client.name)
        .join(Client, Client.id == UserClientMembership.client_id)
        .where(UserClientMembership.user_id == current_user.id)
    )
    membership_result = await db.execute(membership_stmt)
    user_data["client_memberships"] = [
        {
            "client_id": row[0].client_id,
            "client_name": row[1],
            "access_scope": row[0].access_scope,
        }
        for row in membership_result.all()
    ]
    return user_data
