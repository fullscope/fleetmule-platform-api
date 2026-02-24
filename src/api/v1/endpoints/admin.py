from typing import Any

from fastapi import APIRouter, HTTPException, status
from sqlmodel import select

from src.api.deps import AdminUser, AsyncSessionDep
from src.core.security import get_password_hash
from src.db.models.rbac import Permission, Role, RolePermission
from src.db.models.user import User, UserRole
from src.schemas.admin import (
    PasswordReset,
    PermissionRead,
    RoleCreate,
    RolePermissionsUpdate,
    RoleRead,
    UserAdminCreate,
    UserAdminRead,
    UserAdminUpdate,
)
from src.services.rbac_service import sync_user_role

router = APIRouter()


@router.get("/users", response_model=list[UserAdminRead])
async def list_users(db: AsyncSessionDep, current_user: AdminUser) -> Any:
    result = await db.execute(select(User))
    users = result.scalars().all()

    ret = []
    for u in users:
        u_dict = u.model_dump()
        u_dict["has_google_login"] = u.google_id is not None
        ret.append(UserAdminRead(**u_dict))
    return ret


@router.post("/users", response_model=UserAdminRead)
async def create_user(
    *, db: AsyncSessionDep, current_user: AdminUser, user_in: UserAdminCreate
) -> Any:
    hashed_pwd = get_password_hash(user_in.password)
    user = User(
        email=user_in.email,
        first_name=user_in.first_name,
        last_name=user_in.last_name,
        role=user_in.role,
        hashed_password=hashed_pwd,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    await sync_user_role(db, user.id, user.role.value)

    u_dict = user.model_dump()
    u_dict["has_google_login"] = user.google_id is not None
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

    if user_in.role is not None and user_id == current_user.id:
        raise HTTPException(status_code=403, detail="Cannot change your own role")

    if user.role == UserRole.super_admin and user_in.is_active is False:
        raise HTTPException(status_code=403, detail="Cannot deactivate super_admin")

    role_changed = False
    if user_in.role is not None and user_in.role != user.role:
        user.role = user_in.role
        role_changed = True

    if user_in.is_active is not None:
        user.is_active = user_in.is_active
    if user_in.first_name is not None:
        user.first_name = user_in.first_name
    if user_in.last_name is not None:
        user.last_name = user_in.last_name

    db.add(user)
    await db.commit()
    await db.refresh(user)

    if role_changed:
        await sync_user_role(db, user.id, user.role.value)

    u_dict = user.model_dump()
    u_dict["has_google_login"] = user.google_id is not None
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

    if user.role == UserRole.super_admin:
        raise HTTPException(status_code=403, detail="Cannot delete super_admin")

    user.is_active = False
    db.add(user)
    await db.commit()
    return {"message": "User deactivated"}


@router.post("/users/{user_id}/reset-password", status_code=status.HTTP_204_NO_CONTENT)
async def reset_password(
    *, db: AsyncSessionDep, current_user: AdminUser, user_id: int, data: PasswordReset
) -> None:
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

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
async def list_permissions(db: AsyncSessionDep, current_user: AdminUser) -> Any:
    result = await db.execute(select(Permission))
    perms = result.scalars().all()

    grouped = {}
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
