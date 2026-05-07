from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import get_carrier_permissions_for
from fleetmule_core.rbac.seed import _CARRIER_PERMISSIONS
from fleetmule_core.rbac.system_role_service import get_system_permissions_for
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.core.security import (
    get_password_hash,
    validate_password_strength,
    verify_password,
)
from src.schemas.user import UserPublic, UserUpdate

router = APIRouter()  # Self-management (write) — UNTAGGED for agents
context_router = APIRouter()  # Context-only (read) — agent:hiring tagged


async def _build_user_response(user: User, db: AsyncSession) -> dict:
    """
    Assemble the full user response dict with system permissions, carrier
    memberships, and per-carrier roles/permissions.

    This is the single source of truth for the shape returned by both
    GET /me and PATCH /me so that both endpoints stay consistent.
    """
    is_admin = user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    sys_perms = sorted(await get_system_permissions_for(db, user))

    user_data = UserPublic.model_validate(user).model_dump()
    # Legacy ``permissions`` flat list kept for FE back-compat; mirrors system_permissions.
    user_data["permissions"] = sys_perms
    user_data["system_permissions"] = sys_perms
    user_data["is_admin"] = is_admin
    user_data["system_role"] = user.role.value if user.role else None
    user_data["roles"] = [user.role.value] if user.role else []

    # Legacy client memberships (pre-RBV2)
    membership_stmt = (
        select(UserClientMembership, Client.name)
        .join(Client, Client.id == UserClientMembership.client_id)
        .where(UserClientMembership.user_id == user.id)
    )
    membership_result = await db.execute(membership_stmt)
    client_memberships = [
        {
            "client_id": row[0].client_id,
            "client_name": row[1],
            "access_scope": row[0].access_scope,
        }
        for row in membership_result.all()
    ]
    user_data["client_memberships"] = client_memberships

    # RBV2.6: build carriers list with carrier-tier roles
    carrier_roles_stmt = (
        select(UserCarrierRole.carrier_id, Client.name, CarrierRole.name)
        .join(Client, Client.id == UserCarrierRole.carrier_id)
        .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
        .where(UserCarrierRole.user_id == user.id)
    )
    carrier_roles_result = await db.execute(carrier_roles_stmt)
    carrier_map: dict[int, dict] = {}
    for carrier_id, carrier_name, role_name in carrier_roles_result.all():
        if carrier_id not in carrier_map:
            carrier_map[carrier_id] = {
                "carrier_id": carrier_id,
                "carrier_name": carrier_name,
                "roles": [],
                "permissions": [],
            }
        carrier_map[carrier_id]["roles"].append(role_name)

    # Include carriers from legacy memberships that don't have v2 roles yet
    for cm in client_memberships:
        if cm["client_id"] not in carrier_map:
            carrier_map[cm["client_id"]] = {
                "carrier_id": cm["client_id"],
                "carrier_name": cm["client_name"],
                "roles": [],
                "permissions": [],
            }

    # Populate per-carrier permissions (RBV2 task #9).
    # Admin/super_admin bypass: return all carrier permission keys for every carrier.
    if is_admin:
        all_carrier_perms = sorted(p["key"] for p in _CARRIER_PERMISSIONS)
        for entry in carrier_map.values():
            entry["permissions"] = all_carrier_perms
    else:
        for cid, entry in carrier_map.items():
            perms = await get_carrier_permissions_for(db, user, cid)
            entry["permissions"] = sorted(perms)

    user_data["carriers"] = list(carrier_map.values())

    return user_data


@context_router.get("/me", response_model=UserPublic)
async def read_user_me(current_user: CurrentUser, db: AsyncSessionDep) -> Any:
    """
    Get current logged-in user with their permissions.
    """
    current_user.last_active_at = datetime.now(UTC)
    await current_user.save(db)

    return await _build_user_response(current_user, db)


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
        try:
            validate_password_strength(update_data["password"])
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        current_user.hashed_password = get_password_hash(update_data["password"])

    for field, value in update_data.items():
        if field not in ["password", "current_password"]:
            setattr(current_user, field, value)

    await current_user.save(db)

    return await _build_user_response(current_user, db)
