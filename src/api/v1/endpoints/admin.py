from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fleetmule_core.models.client import Client, UserClientMembership
from fleetmule_core.models.rbac import (
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.services import user_service
from sqlalchemy import func
from sqlmodel import delete, select

from src.api.deps import AdminUser, AsyncSessionDep
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.bootstrap.rbac_service import sync_user_role
from src.core.security import generate_password, get_password_hash
from src.deps.rbac import require_system_permission
from src.schemas.admin import (
    PasswordReset,
    PermissionRead,
    RoleCreate,
    RolePermissionsUpdate,
    RoleRead,
    UserAdminCreate,
    UserAdminRead,
    UserAdminUpdate,
    UserClientAssign,
    UserClientMembershipRead,
)

log = structlog.get_logger()

# Role hierarchy rank — higher value = more privileged. Used to deterministically
# pick the primary role when a user appears in multiple junction rows.
_ROLE_RANK = {"super_admin": 4, "admin": 3, "manager": 2, "recruiter": 1, "user": 0}

router = APIRouter()


@router.get("/users", response_model=FleetPage[UserAdminRead])
async def list_users(
    db: AsyncSessionDep,
    current_user: AdminUser,
    sort: SortParams = Depends(),
) -> Any:
    stmt = select(User)
    # Non-super-admins cannot see super_admin users.
    # DP.7b: read super_admin status from junction table.
    if not await user_service.has_super_admin_role(db, current_user):
        # Exclude users who have the super_admin role in the junction.
        # Use a plain subquery (not scalar_subquery) so multiple rows are allowed.
        super_admin_user_ids = (
            select(UserRoleAssignment.user_id)
            .join(Role, Role.id == UserRoleAssignment.role_id)
            .where(Role.key == "super_admin")
        )
        stmt = stmt.where(User.id.not_in(super_admin_user_ids))

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": User.created_at,
            "email": User.email,
            "first_name": User.first_name,
        },
        default_column=User.created_at,
    )

    async def transform(items: list) -> list:
        # DP.7b: resolve role from junction in one batch query.
        user_ids = [u.id for u in items]
        role_map: dict[int, str] = {}
        if user_ids:
            role_rows = await db.execute(
                select(UserRoleAssignment.user_id, Role.key)
                .join(Role, Role.id == UserRoleAssignment.role_id)
                .where(UserRoleAssignment.user_id.in_(user_ids))
            )
            # Collect all roles per user, then pick the highest-ranked one
            # so the result is deterministic regardless of DB row order.
            roles_by_user: dict[int, list[str]] = {}
            for uid, rkey in role_rows.all():
                roles_by_user.setdefault(uid, []).append(rkey)
            for uid, roles_for_user in roles_by_user.items():
                role_map[uid] = max(roles_for_user, key=lambda r: _ROLE_RANK.get(r, -1))

        ret = []
        for u in items:
            u_dict = u.model_dump()
            u_dict["has_google_login"] = u.google_id is not None
            # Override role with junction-read value when available.
            if u.id in role_map:
                try:
                    u_dict["role"] = UserRole(role_map[u.id])
                except ValueError:
                    pass
            ret.append(UserAdminRead(**u_dict))
        return ret

    return await paginate(db, stmt, transformer=transform)


@router.post("/users", response_model=UserAdminRead)
async def create_user(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_in: UserAdminCreate,
    background_tasks: BackgroundTasks,
) -> Any:
    existing = await db.execute(select(User).where(User.email == user_in.email))
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists",
        )

    # Prevent admin from creating admin or super_admin users
    # DP.7b: read super_admin status from junction table.
    if not await user_service.has_super_admin_role(
        db, current_user
    ) and user_in.role in {
        UserRole.super_admin,
        UserRole.admin,
    }:
        raise HTTPException(
            status_code=403,
            detail="Only super_admin can create admin-level users",
        )

    raw_password = user_in.password or generate_password()
    hashed_pwd = get_password_hash(raw_password)
    user = User(
        email=user_in.email,
        first_name=user_in.first_name,
        last_name=user_in.last_name,
        # DP.7a: stop-write — do not set users.role; junction only.
        # role=user_in.role,
        hashed_password=hashed_pwd,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    await sync_user_role(db, user.id, user_in.role.value)

    async def _send_invite() -> None:
        try:
            from fleetmule_core.integrations.email import get_email_service

            get_email_service().send_user_invite(
                to_email=user.email,
                first_name=user.first_name,
                temporary_password=raw_password,
            )
        except Exception:
            log.exception("user_invite_email_failed", user_id=user.id)

    background_tasks.add_task(_send_invite)

    u_dict = user.model_dump()
    u_dict["has_google_login"] = user.google_id is not None
    # DP.7b: override role in response with junction-read value (user.role may be None).
    role_keys = await user_service.get_user_role_keys(db, user)
    if role_keys:
        primary_role_key = next(iter(role_keys))
        try:
            u_dict["role"] = UserRole(primary_role_key)
        except ValueError:
            u_dict["role"] = user_in.role
    else:
        u_dict["role"] = user_in.role
    return UserAdminRead(**u_dict)


@router.patch("/users/{user_id}", response_model=UserAdminRead)
async def update_user(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    user_in: UserAdminUpdate,
) -> Any:
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # DP.7b: read role data from junction table.
    current_user_is_super_admin = await user_service.has_super_admin_role(
        db, current_user
    )
    current_user_is_admin = await user_service.has_admin_role(db, current_user)
    target_user_is_admin = await user_service.has_admin_role(db, user)
    target_user_is_super_admin = await user_service.has_super_admin_role(db, user)

    # Admin cannot modify admin-level users (except themselves for non-role fields)
    if current_user_is_admin and not current_user_is_super_admin:
        if target_user_is_admin and user.id != current_user.id:
            raise HTTPException(
                status_code=403,
                detail="Admins cannot modify other admin-level users",
            )

    # Only super_admin can promote to super_admin
    if user_in.role == UserRole.super_admin and not current_user_is_super_admin:
        raise HTTPException(
            status_code=403,
            detail="Only super_admin can assign super_admin role",
        )

    # Admin cannot promote to admin
    if user_in.role == UserRole.admin and not current_user_is_super_admin:
        raise HTTPException(
            status_code=403,
            detail="Only super_admin can assign admin role",
        )

    if user_in.role is not None and user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot change your own role")

    if target_user_is_super_admin and user_in.is_active is False:
        raise HTTPException(status_code=403, detail="Cannot deactivate super_admin")

    role_changed = False
    new_role = None
    if user_in.role is not None:
        # DP.7a: stop-write — do not set users.role; junction only.
        # user.role = user_in.role
        new_role = user_in.role
        role_changed = True

    if user_in.is_active is not None:
        user.is_active = user_in.is_active
    if user_in.first_name is not None:
        user.first_name = user_in.first_name
    if user_in.last_name is not None:
        user.last_name = user_in.last_name
    if "whatsapp_phone" in user_in.model_fields_set:
        user.whatsapp_phone = user_in.whatsapp_phone

    db.add(user)
    await db.commit()
    await db.refresh(user)

    if role_changed and new_role is not None:
        await sync_user_role(db, user.id, new_role.value)

    u_dict = user.model_dump()
    u_dict["has_google_login"] = user.google_id is not None
    # DP.7b: populate role in response from the junction table (users.role may be NULL).
    role_keys = await user_service.get_user_role_keys(db, user)
    if role_keys:
        # Return the first role key — single-role-per-user is the invariant enforced
        # by sync_user_role. Prefer the most-specific known role.
        primary_role_key = next(iter(role_keys))
        try:
            u_dict["role"] = UserRole(primary_role_key)
        except ValueError:
            pass  # unknown role key — leave model default
    return UserAdminRead(**u_dict)


@router.delete("/users/{user_id}")
async def delete_user(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int
) -> Any:
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot delete yourself")

    # DP.7b: read role data from junction table.
    target_is_super_admin = await user_service.has_super_admin_role(db, user)
    target_is_admin = await user_service.has_admin_role(db, user)
    current_is_super_admin = await user_service.has_super_admin_role(db, current_user)

    if target_is_super_admin:
        raise HTTPException(status_code=403, detail="Cannot delete super_admin")

    if not current_is_super_admin and target_is_admin:
        raise HTTPException(
            status_code=403,
            detail="Admins cannot deactivate admin-level users",
        )

    user.is_active = False
    db.add(user)
    await db.commit()
    return {"message": "User deactivated"}


@router.post("/users/{user_id}/hard-delete")
async def hard_delete_user(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int
) -> Any:
    # Only super_admin can permanently delete (DP.7b: junction read)
    if not await user_service.has_super_admin_role(db, current_user):
        raise HTTPException(
            status_code=403, detail="Only super admins can permanently delete users"
        )

    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot delete yourself")
    if await user_service.has_super_admin_role(db, user):
        raise HTTPException(status_code=403, detail="Cannot delete super_admin users")

    # Delete client memberships manually (FK has no ondelete clause)
    await db.execute(
        delete(UserClientMembership).where(UserClientMembership.user_id == user_id)
    )
    # Hard delete — cascades to notifications, RBAC assignments; SET NULL on tasks, etc.
    await db.delete(user)
    await db.commit()
    return {"message": "User permanently deleted"}


@router.post("/users/{user_id}/reset-password", status_code=status.HTTP_204_NO_CONTENT)
async def reset_password(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int, data: PasswordReset
) -> None:
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # DP.7b: read role data from junction table.
    current_is_super_admin = await user_service.has_super_admin_role(db, current_user)
    target_is_admin = await user_service.has_admin_role(db, user)
    if not current_is_super_admin and target_is_admin:
        raise HTTPException(
            status_code=403,
            detail="Admins cannot reset admin-level passwords",
        )

    user.hashed_password = get_password_hash(data.new_password)
    db.add(user)
    await db.commit()
    return None


@router.get("/roles", response_model=list[RoleRead])
async def list_roles(db: AsyncSessionDep, current_user: AdminUser) -> Any:
    result = await db.execute(select(Role))
    roles = result.scalars().all()

    ret = []
    for role in roles:
        perm_result = await db.execute(
            select(Permission)
            .join(RolePermission, RolePermission.permission_id == Permission.id)
            .where(RolePermission.role_id == role.id)
        )
        perms = perm_result.scalars().all()

        r_dict = role.model_dump()
        r_dict["permissions"] = [p.model_dump() for p in perms]
        ret.append(RoleRead(**r_dict))

    return ret


@router.get("/permissions", response_model=dict[str, list[PermissionRead]])
async def list_permissions(
    db: AsyncSessionDep,
    current_user: AdminUser,
    include_inactive: bool = Query(
        False,
        description="Include soft-retired permissions in the response",
    ),
) -> Any:
    stmt = select(Permission)
    if not include_inactive:
        stmt = stmt.where(Permission.is_active == True)  # noqa: E712

    result = await db.execute(stmt)
    perms = result.scalars().all()

    grouped: dict[str, list[PermissionRead]] = {}
    for p in perms:
        cat = p.category
        if cat not in grouped:
            grouped[cat] = []
        grouped[cat].append(PermissionRead.model_validate(p))
    return grouped


@router.put("/roles/{role_id}/permissions", response_model=RoleRead)
async def update_role_permissions(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    role_id: int,
    data: RolePermissionsUpdate,
) -> Any:
    role = await db.get(Role, role_id)
    if not role:
        raise HTTPException(status_code=404, detail="Role not found")

    if role.is_system:
        raise HTTPException(
            status_code=403,
            detail="System roles cannot have their permissions modified",
        )

    stmt = select(RolePermission).where(RolePermission.role_id == role_id)
    result = await db.execute(stmt)
    existing_rps = result.scalars().all()
    for rp in existing_rps:
        await db.delete(rp)

    for pid in data.permission_ids:
        db.add(RolePermission(role_id=role_id, permission_id=pid))

    await db.commit()

    perm_result = await db.execute(
        select(Permission)
        .join(RolePermission, RolePermission.permission_id == Permission.id)
        .where(RolePermission.role_id == role.id)
    )
    perms = perm_result.scalars().all()

    r_dict = role.model_dump()
    r_dict["permissions"] = [p.model_dump() for p in perms]
    return RoleRead(**r_dict)


@router.post("/roles", response_model=RoleRead)
async def create_role(
    *, db: AsyncSessionDep, current_user: AdminUser, data: RoleCreate
) -> Any:
    existing = await db.execute(select(Role).where(Role.key == data.key))
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Role key already exists")

    role = Role(
        key=data.key,
        name=data.name,
        description=data.description,
        is_system=False,
    )
    db.add(role)
    await db.commit()
    await db.refresh(role)

    for pid in data.permission_ids:
        db.add(RolePermission(role_id=role.id, permission_id=pid))

    await db.commit()

    perm_result = await db.execute(
        select(Permission)
        .join(RolePermission, RolePermission.permission_id == Permission.id)
        .where(RolePermission.role_id == role.id)
    )
    perms = perm_result.scalars().all()

    r_dict = role.model_dump()
    r_dict["permissions"] = [p.model_dump() for p in perms]
    return RoleRead(**r_dict)


@router.delete(
    "/roles/{role_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def delete_role(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    role_id: int,
) -> None:
    role = await db.get(Role, role_id)
    if not role:
        raise HTTPException(status_code=404, detail="Role not found")

    if role.is_system:
        raise HTTPException(
            status_code=403,
            detail="System roles cannot be deleted",
        )

    count_result = await db.execute(
        select(func.count()).where(UserRoleAssignment.role_id == role_id)
    )
    assigned_count = count_result.scalar_one()
    if assigned_count > 0:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete: {assigned_count} user(s) still assigned this role",
        )

    # Delete role_permissions rows first (CASCADE also handles this, but explicit is safer)
    await db.execute(delete(RolePermission).where(RolePermission.role_id == role_id))
    await db.delete(role)
    await db.commit()
    return None


# ---------- User-Client Membership ----------


@router.get("/users/{user_id}/clients", response_model=list[UserClientMembershipRead])
async def list_user_clients(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int
) -> Any:
    """List all client memberships for a user."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    result = await db.execute(
        select(UserClientMembership).where(UserClientMembership.user_id == user_id)
    )
    return result.scalars().all()


@router.post(
    "/users/{user_id}/clients",
    response_model=list[UserClientMembershipRead],
    status_code=status.HTTP_201_CREATED,
)
async def assign_user_to_clients(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    data: UserClientAssign,
) -> Any:
    """Assign a user to one or more clients."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Validate all client_ids exist
    for cid in data.client_ids:
        client = await db.get(Client, cid)
        if not client:
            raise HTTPException(status_code=404, detail=f"Client {cid} not found")

    created = []
    for cid in data.client_ids:
        # Check for existing membership
        existing = await db.execute(
            select(UserClientMembership).where(
                UserClientMembership.user_id == user_id,
                UserClientMembership.client_id == cid,
            )
        )
        if existing.scalar_one_or_none():
            log.info(
                "membership_already_exists",
                user_id=user_id,
                client_id=cid,
            )
            continue

        membership = UserClientMembership(
            user_id=user_id,
            client_id=cid,
            access_scope=data.access_scope or "full",
        )
        db.add(membership)
        created.append(membership)

    await db.commit()
    for m in created:
        await db.refresh(m)

    # Return all memberships for the user (including pre-existing)
    result = await db.execute(
        select(UserClientMembership).where(UserClientMembership.user_id == user_id)
    )
    return result.scalars().all()


@router.delete(
    "/users/{user_id}/clients/{client_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_user_from_client(
    *,
    db: AsyncSessionDep,
    current_user: AdminUser,
    user_id: int,
    client_id: int,
) -> None:
    """Remove a user's membership from a client."""
    result = await db.execute(
        select(UserClientMembership).where(
            UserClientMembership.user_id == user_id,
            UserClientMembership.client_id == client_id,
        )
    )
    membership = result.scalar_one_or_none()
    if not membership:
        raise HTTPException(status_code=404, detail="Membership not found")

    await db.delete(membership)
    await db.commit()
    return None
