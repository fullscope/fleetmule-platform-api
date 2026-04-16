"""
RBAC service — resolves user permissions.
"""

import structlog
from fleetmule_core.models.rbac import (
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()


# ──────────────────────────────────────────────
# Service functions
# ──────────────────────────────────────────────


async def get_user_permissions(db: AsyncSession, user_id: str | int) -> set[str]:
    """
    Returns the set of permission keys for a user by joining:
    user_roles → role_permissions → permissions.
    """
    stmt = (
        select(Permission.key)
        .join(RolePermission, RolePermission.permission_id == Permission.id)
        .join(UserRoleAssignment, UserRoleAssignment.role_id == RolePermission.role_id)
        .where(UserRoleAssignment.user_id == int(user_id))
    )
    result = await db.exec(stmt)
    return set(result.all())


async def sync_user_role(db: AsyncSession, user_id: str | int, role_key: str) -> None:
    """
    Ensures user_id has EXACTLY ONE system-role assignment in user_roles,
    matching role_key. Removes any stale assignments left over from prior
    role changes.

    This is the canonical writer for user_roles. Callers do not need to
    delete stale rows themselves — single-role-per-user is the invariant.
    """
    target_role = (
        await db.exec(select(Role).where(Role.key == role_key))
    ).one_or_none()
    if target_role is None:
        logger.warning(
            "sync_user_role_unknown_role",
            role_key=role_key,
            user_id=user_id,
        )
        return

    # Delete any role assignments that aren't the target.
    await db.exec(
        delete(UserRoleAssignment)
        .where(UserRoleAssignment.user_id == int(user_id))
        .where(UserRoleAssignment.role_id != target_role.id)
    )

    # Upsert the target row.
    existing = (
        await db.exec(
            select(UserRoleAssignment).where(
                UserRoleAssignment.user_id == int(user_id),
                UserRoleAssignment.role_id == target_role.id,
            )
        )
    ).one_or_none()
    if existing is None:
        db.add(UserRoleAssignment(user_id=int(user_id), role_id=target_role.id))

    await db.commit()
