from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import get_carrier_permissions_for
from fleetmule_core.rbac.system_role_service import get_system_permissions_for
from fleetmule_core.services import user_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.bootstrap.rbac_service import get_user_permissions
from src.core.security import get_password_hash, verify_password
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

    is_admin = current_user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    role_keys = await user_service.get_user_role_keys(db, current_user)

    if is_admin:
        permissions = PERMISSIONS.all_keys()
    else:
        permissions = sorted(await get_user_permissions(db, current_user.id))

    sys_perms = sorted(await get_system_permissions_for(db, current_user))

    user_data = UserPublic.model_validate(current_user).model_dump()
    user_data["permissions"] = permissions
    user_data["system_permissions"] = sys_perms
    user_data["is_admin"] = is_admin
    user_data["system_role"] = current_user.role.value if current_user.role else None
    user_data["roles"] = sorted(role_keys)
    membership_stmt = (
        select(UserClientMembership, Client.name)
        .join(Client, Client.id == UserClientMembership.client_id)
        .where(UserClientMembership.user_id == current_user.id)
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
        .where(UserCarrierRole.user_id == current_user.id)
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

    # Populate per-carrier permissions (RBV2 task #9)
    for cid, entry in carrier_map.items():
        perms = await get_carrier_permissions_for(db, current_user, cid)
        entry["permissions"] = sorted(perms)

    user_data["carriers"] = list(carrier_map.values())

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

    is_admin = current_user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    role_keys = await user_service.get_user_role_keys(db, current_user)

    if is_admin:
        permissions = PERMISSIONS.all_keys()
    else:
        permissions = sorted(await get_user_permissions(db, current_user.id))

    sys_perms = sorted(await get_system_permissions_for(db, current_user))

    user_data = UserPublic.model_validate(current_user).model_dump()
    user_data["permissions"] = permissions
    user_data["system_permissions"] = sys_perms
    user_data["is_admin"] = is_admin
    user_data["roles"] = sorted(role_keys)
    membership_stmt = (
        select(UserClientMembership, Client.name)
        .join(Client, Client.id == UserClientMembership.client_id)
        .where(UserClientMembership.user_id == current_user.id)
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
        .where(UserCarrierRole.user_id == current_user.id)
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

    for cm in client_memberships:
        if cm["client_id"] not in carrier_map:
            carrier_map[cm["client_id"]] = {
                "carrier_id": cm["client_id"],
                "carrier_name": cm["client_name"],
                "roles": [],
                "permissions": [],
            }

    # Populate per-carrier permissions (RBV2 task #9)
    for cid, entry in carrier_map.items():
        perms = await get_carrier_permissions_for(db, current_user, cid)
        entry["permissions"] = sorted(perms)

    user_data["carriers"] = list(carrier_map.values())

    return user_data
