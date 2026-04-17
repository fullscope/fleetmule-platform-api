"""
RBAC service — resolves user permissions.

Also provides ``seed_legacy_rbac()`` which populates the v1 ``roles``,
``permissions``, and ``role_permissions`` tables.  These tables are still
read by the admin dashboard and by ``sync_user_role`` / ``get_user_permissions``.
The v2 seed (``seed_rbac_v2``) only writes to the new tables
(``system_roles``, ``carrier_roles``, etc.), so this bridge keeps the old
code working until the admin page is fully migrated.
"""

import structlog
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.rbac import (
    PERMISSION_CATEGORIES,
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
# Legacy v1 role → permission mapping
# ──────────────────────────────────────────────

_LEGACY_ROLES: list[dict] = [
    {"key": "super_admin", "name": "Super Admin", "description": "Full platform access", "is_system": True},
    {"key": "admin", "name": "Admin", "description": "Platform administration", "is_system": True},
    {"key": "manager", "name": "Manager", "description": "Platform staff with limited access", "is_system": True},
    {"key": "user", "name": "User", "description": "Default regular user", "is_system": True},
]

# super_admin & admin get ALL permissions; manager & user get read-only subset
_ALL_PERM_KEYS: list[str] = PERMISSIONS.all_keys()
_READ_ONLY_KEYS: list[str] = [
    k for k in _ALL_PERM_KEYS
    if k.endswith(".view") or k.endswith(".read")
]

_LEGACY_ROLE_PERMISSIONS: dict[str, list[str]] = {
    "super_admin": _ALL_PERM_KEYS,
    "admin": _ALL_PERM_KEYS,
    "manager": _ALL_PERM_KEYS,  # managers get full carrier-tier permissions
    "user": _READ_ONLY_KEYS,
}


def _category_for_key(key: str) -> str:
    """Derive the permission category from the key prefix."""
    prefix = key.split(".")[0] if "." in key else key
    # Check PERMISSION_CATEGORIES values for a match
    for _cat_key, cat_val in PERMISSION_CATEGORIES.items():
        if cat_val == prefix or cat_val.lower() == prefix:
            return cat_val
    return prefix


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


# ──────────────────────────────────────────────
# Legacy v1 RBAC seed (backward-compat bridge)
# ──────────────────────────────────────────────


async def seed_legacy_rbac(db: AsyncSession) -> None:
    """Populate the v1 ``roles``, ``permissions``, and ``role_permissions`` tables.

    Idempotent — skips rows that already exist (by unique key).
    Called from app startup after ``seed_rbac_v2`` so that the admin dashboard
    and ``sync_user_role()`` continue to work against the old tables.
    """
    # 1. Seed roles
    existing_roles_result = await db.exec(select(Role.key))
    existing_role_keys: set[str] = set(existing_roles_result.all())

    for role_data in _LEGACY_ROLES:
        if role_data["key"] not in existing_role_keys:
            db.add(Role(**role_data))

    await db.flush()

    # 2. Seed permissions
    existing_perms_result = await db.exec(select(Permission.key))
    existing_perm_keys: set[str] = set(existing_perms_result.all())

    for perm_key in _ALL_PERM_KEYS:
        if perm_key not in existing_perm_keys:
            name = perm_key.replace(".", " ").replace("_", " ").title()
            db.add(Permission(
                key=perm_key,
                name=name,
                description=name,
                category=_category_for_key(perm_key),
                is_active=True,
            ))

    await db.flush()

    # 3. Seed role_permissions
    role_result = await db.exec(select(Role))
    role_map: dict[str, int] = {r.key: r.id for r in role_result.all()}

    perm_result = await db.exec(select(Permission))
    perm_map: dict[str, int] = {p.key: p.id for p in perm_result.all()}

    existing_rp_result = await db.exec(select(RolePermission))
    existing_pairs: set[tuple[int, int]] = {
        (rp.role_id, rp.permission_id) for rp in existing_rp_result.all()
    }

    inserted = 0
    for role_key, perm_keys in _LEGACY_ROLE_PERMISSIONS.items():
        role_id = role_map.get(role_key)
        if role_id is None:
            continue
        for perm_key in perm_keys:
            perm_id = perm_map.get(perm_key)
            if perm_id is None:
                continue
            if (role_id, perm_id) not in existing_pairs:
                db.add(RolePermission(role_id=role_id, permission_id=perm_id))
                existing_pairs.add((role_id, perm_id))
                inserted += 1

    await db.commit()
    logger.info(
        "seed_legacy_rbac.complete",
        roles=len(_LEGACY_ROLES),
        permissions=len(_ALL_PERM_KEYS),
        role_permissions_inserted=inserted,
    )
