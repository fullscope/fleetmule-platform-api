"""
RBAC service — seeds permissions/roles on startup, resolves user permissions.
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
from sqlalchemy import delete, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()


# ──────────────────────────────────────────────
# Permission definitions with metadata
# ──────────────────────────────────────────────

PERMISSION_DEFINITIONS: list[dict] = [
    # Client permissions
    {
        "key": PERMISSIONS.CLIENTS_VIEW,
        "name": "View Clients",
        "description": "View client list and details",
        "category": PERMISSION_CATEGORIES["CLIENTS"],
    },
    {
        "key": PERMISSIONS.CLIENTS_CREATE,
        "name": "Create Clients",
        "description": "Create new client accounts",
        "category": PERMISSION_CATEGORIES["CLIENTS"],
    },
    {
        "key": PERMISSIONS.CLIENTS_EDIT,
        "name": "Edit Clients",
        "description": "Edit client information",
        "category": PERMISSION_CATEGORIES["CLIENTS"],
    },
    {
        "key": PERMISSIONS.CLIENTS_DELETE,
        "name": "Delete Clients",
        "description": "Delete client accounts",
        "category": PERMISSION_CATEGORIES["CLIENTS"],
    },
    # Driver permissions
    {
        "key": PERMISSIONS.DRIVERS_VIEW,
        "name": "View Drivers",
        "description": "View driver list and details",
        "category": PERMISSION_CATEGORIES["DRIVERS"],
    },
    {
        "key": PERMISSIONS.DRIVERS_CREATE,
        "name": "Create Drivers",
        "description": "Add new drivers",
        "category": PERMISSION_CATEGORIES["DRIVERS"],
    },
    {
        "key": PERMISSIONS.DRIVERS_EDIT,
        "name": "Edit Drivers",
        "description": "Edit driver information",
        "category": PERMISSION_CATEGORIES["DRIVERS"],
    },
    {
        "key": PERMISSIONS.DRIVERS_DELETE,
        "name": "Delete Drivers",
        "description": "Remove drivers",
        "category": PERMISSION_CATEGORIES["DRIVERS"],
    },
    # Hiring workflow permissions
    {
        "key": PERMISSIONS.HIRING_VIEW,
        "name": "View Hiring",
        "description": "View hiring workflow and candidates",
        "category": PERMISSION_CATEGORIES["HIRING"],
    },
    {
        "key": PERMISSIONS.HIRING_MANAGE,
        "name": "Manage Hiring",
        "description": "Manage hiring workflow stages",
        "category": PERMISSION_CATEGORIES["HIRING"],
    },
    {
        "key": PERMISSIONS.HIRING_APPROVE,
        "name": "Approve Hiring",
        "description": "Approve candidates in hiring workflow",
        "category": PERMISSION_CATEGORIES["HIRING"],
    },
    # Credential permissions
    {
        "key": PERMISSIONS.CREDENTIALS_VIEW,
        "name": "View Credentials",
        "description": "View sensitive carrier credentials",
        "category": PERMISSION_CATEGORIES["CREDENTIALS"],
    },
    {
        "key": PERMISSIONS.CREDENTIALS_MANAGE,
        "name": "Manage Credentials",
        "description": "Add, edit, and delete credentials",
        "category": PERMISSION_CATEGORIES["CREDENTIALS"],
    },
    # Document permissions
    {
        "key": PERMISSIONS.DOCUMENTS_VIEW,
        "name": "View Documents",
        "description": "View uploaded documents",
        "category": PERMISSION_CATEGORIES["DOCUMENTS"],
    },
    {
        "key": PERMISSIONS.DOCUMENTS_UPLOAD,
        "name": "Upload Documents",
        "description": "Upload new documents",
        "category": PERMISSION_CATEGORIES["DOCUMENTS"],
    },
    {
        "key": PERMISSIONS.DOCUMENTS_DELETE,
        "name": "Delete Documents",
        "description": "Delete documents",
        "category": PERMISSION_CATEGORIES["DOCUMENTS"],
    },
    {
        "key": PERMISSIONS.DOCUMENTS_BULK_INTAKE,
        "name": "Bulk Document Intake",
        "description": "Upload multiple documents with AI auto-creation of drivers and vehicles",
        "category": PERMISSION_CATEGORIES["DOCUMENTS"],
    },
    # Asset permissions
    {
        "key": PERMISSIONS.ASSETS_VIEW,
        "name": "View Assets",
        "description": "View fleet assets",
        "category": PERMISSION_CATEGORIES["ASSETS"],
    },
    {
        "key": PERMISSIONS.ASSETS_CREATE,
        "name": "Create Assets",
        "description": "Add new assets",
        "category": PERMISSION_CATEGORIES["ASSETS"],
    },
    {
        "key": PERMISSIONS.ASSETS_EDIT,
        "name": "Edit Assets",
        "description": "Edit asset information",
        "category": PERMISSION_CATEGORIES["ASSETS"],
    },
    {
        "key": PERMISSIONS.ASSETS_DELETE,
        "name": "Delete Assets",
        "description": "Remove assets",
        "category": PERMISSION_CATEGORIES["ASSETS"],
    },
    # User management permissions
    {
        "key": PERMISSIONS.USERS_VIEW,
        "name": "View Users",
        "description": "View user list",
        "category": PERMISSION_CATEGORIES["USERS"],
    },
    {
        "key": PERMISSIONS.USERS_INVITE,
        "name": "Invite Users",
        "description": "Invite new users",
        "category": PERMISSION_CATEGORIES["USERS"],
    },
    {
        "key": PERMISSIONS.USERS_MANAGE,
        "name": "Manage Users",
        "description": "Manage user roles and access",
        "category": PERMISSION_CATEGORIES["USERS"],
    },
    # Settings permissions
    {
        "key": PERMISSIONS.SETTINGS_VIEW,
        "name": "View Settings",
        "description": "View system settings",
        "category": PERMISSION_CATEGORIES["SETTINGS"],
    },
    {
        "key": PERMISSIONS.SETTINGS_MANAGE,
        "name": "Manage Settings",
        "description": "Modify system settings",
        "category": PERMISSION_CATEGORIES["SETTINGS"],
    },
    # Compliance permissions
    {
        "key": PERMISSIONS.COMPLIANCE_VIEW,
        "name": "View Compliance",
        "description": "View compliance data",
        "category": PERMISSION_CATEGORIES["COMPLIANCE"],
    },
    {
        "key": PERMISSIONS.COMPLIANCE_MANAGE,
        "name": "Manage Compliance",
        "description": "Manage compliance requirements",
        "category": PERMISSION_CATEGORIES["COMPLIANCE"],
    },
    # Fleet permissions
    {
        "key": PERMISSIONS.FLEET_VIEW,
        "name": "View Fleet Assets",
        "description": "View vehicles and assignments",
        "category": PERMISSION_CATEGORIES["FLEET"],
    },
    {
        "key": PERMISSIONS.FLEET_MANAGE,
        "name": "Manage Fleet Assets",
        "description": "Create, edit, archive vehicles",
        "category": PERMISSION_CATEGORIES["FLEET"],
    },
    {
        "key": PERMISSIONS.FLEET_ASSIGN,
        "name": "Assign Drivers to Vehicles",
        "description": "Manage driver-vehicle assignments",
        "category": PERMISSION_CATEGORIES["FLEET"],
    },
    # Task permissions
    {
        "key": PERMISSIONS.TASKS_VIEW,
        "name": "View Tasks",
        "description": "View tasks list and details",
        "category": PERMISSION_CATEGORIES["TASKS"],
    },
    {
        "key": PERMISSIONS.TASKS_CREATE,
        "name": "Create Tasks",
        "description": "Create new tasks",
        "category": PERMISSION_CATEGORIES["TASKS"],
    },
    {
        "key": PERMISSIONS.TASKS_EDIT,
        "name": "Edit Tasks",
        "description": "Edit and complete tasks",
        "category": PERMISSION_CATEGORIES["TASKS"],
    },
    {
        "key": PERMISSIONS.TASKS_DELETE,
        "name": "Delete Tasks",
        "description": "Delete tasks",
        "category": PERMISSION_CATEGORIES["TASKS"],
    },
    # Research permissions
    {
        "key": PERMISSIONS.RESEARCH_VIEW,
        "name": "View Research",
        "description": "View carrier research and FMCSA data",
        "category": PERMISSION_CATEGORIES["RESEARCH"],
    },
    # Document template permissions
    {
        "key": PERMISSIONS.TEMPLATES_VIEW,
        "name": "View Templates",
        "description": "View document templates",
        "category": PERMISSION_CATEGORIES["TEMPLATES"],
    },
    {
        "key": PERMISSIONS.TEMPLATES_CREATE,
        "name": "Create Templates",
        "description": "Upload and create new document templates",
        "category": PERMISSION_CATEGORIES["TEMPLATES"],
    },
    {
        "key": PERMISSIONS.TEMPLATES_EDIT,
        "name": "Edit Templates",
        "description": "Edit document template details and status",
        "category": PERMISSION_CATEGORIES["TEMPLATES"],
    },
    {
        "key": PERMISSIONS.TEMPLATES_DELETE,
        "name": "Delete Templates",
        "description": "Delete document templates",
        "category": PERMISSION_CATEGORIES["TEMPLATES"],
    },
    # eSign permissions
    {
        "key": PERMISSIONS.ESIGN_MANAGE,
        "name": "Manage eSign Templates",
        "description": "Create, edit, and delete client-level eSign templates",
        "category": PERMISSION_CATEGORIES["ESIGN"],
    },
    {
        "key": PERMISSIONS.ESIGN_GLOBAL_MANAGE,
        "name": "Manage Global eSign Templates",
        "description": "Create, edit, and delete global eSign templates (admin only)",
        "category": PERMISSION_CATEGORIES["ESIGN"],
    },
    # Automation permissions
    {
        "key": PERMISSIONS.AUTOMATIONS_VIEW,
        "name": "View Automations",
        "description": "View scheduled tasks and their run history",
        "category": PERMISSION_CATEGORIES["AUTOMATIONS"],
    },
    {
        "key": PERMISSIONS.AUTOMATIONS_MANAGE,
        "name": "Manage Automations",
        "description": "Create, edit, pause, and delete scheduled tasks",
        "category": PERMISSION_CATEGORIES["AUTOMATIONS"],
    },
    # Role management permissions
    {
        "key": PERMISSIONS.ROLES_DELETE,
        "name": "Delete Roles",
        "description": "Delete custom (non-system) roles",
        "category": PERMISSION_CATEGORIES["SETTINGS"],
    },
]


# ──────────────────────────────────────────────
# Default role definitions with their permissions
# ──────────────────────────────────────────────

DEFAULT_ROLES: list[dict] = [
    {
        "key": "super_admin",
        "name": "Super Administrator",
        "description": "Full system access with all permissions",
        "is_system": True,
        "permissions": PERMISSIONS.all_keys(),
    },
    {
        "key": "admin",
        "name": "Administrator",
        "description": "Full system access except client deletion",
        "is_system": True,
        "permissions": [
            p for p in PERMISSIONS.all_keys() if p != PERMISSIONS.CLIENTS_DELETE
        ],
    },
    {
        "key": "manager",
        "name": "Manager",
        "description": "Can manage clients and operations including credentials",
        "is_system": True,
        "permissions": [
            PERMISSIONS.CLIENTS_VIEW,
            PERMISSIONS.CLIENTS_EDIT,
            PERMISSIONS.DRIVERS_VIEW,
            PERMISSIONS.DRIVERS_CREATE,
            PERMISSIONS.DRIVERS_EDIT,
            PERMISSIONS.DRIVERS_DELETE,
            PERMISSIONS.HIRING_VIEW,
            PERMISSIONS.HIRING_MANAGE,
            PERMISSIONS.HIRING_APPROVE,
            PERMISSIONS.CREDENTIALS_VIEW,
            PERMISSIONS.CREDENTIALS_MANAGE,
            PERMISSIONS.DOCUMENTS_VIEW,
            PERMISSIONS.DOCUMENTS_UPLOAD,
            PERMISSIONS.DOCUMENTS_BULK_INTAKE,
            PERMISSIONS.ASSETS_VIEW,
            PERMISSIONS.ASSETS_CREATE,
            PERMISSIONS.ASSETS_EDIT,
            PERMISSIONS.ASSETS_DELETE,
            PERMISSIONS.USERS_VIEW,
            PERMISSIONS.USERS_INVITE,
            PERMISSIONS.COMPLIANCE_VIEW,
            PERMISSIONS.COMPLIANCE_MANAGE,
            PERMISSIONS.FLEET_VIEW,
            PERMISSIONS.FLEET_MANAGE,
            PERMISSIONS.FLEET_ASSIGN,
            PERMISSIONS.TASKS_VIEW,
            PERMISSIONS.TASKS_CREATE,
            PERMISSIONS.TASKS_EDIT,
            PERMISSIONS.TASKS_DELETE,
            PERMISSIONS.RESEARCH_VIEW,
            PERMISSIONS.TEMPLATES_VIEW,
            PERMISSIONS.TEMPLATES_CREATE,
            PERMISSIONS.TEMPLATES_EDIT,
            PERMISSIONS.TEMPLATES_DELETE,
            PERMISSIONS.ESIGN_MANAGE,
            PERMISSIONS.AUTOMATIONS_VIEW,
            PERMISSIONS.AUTOMATIONS_MANAGE,
            PERMISSIONS.SETTINGS_VIEW,
            PERMISSIONS.SETTINGS_MANAGE,
        ],
    },
    {
        "key": "client",
        "name": "Client User",
        "description": "Read-only access to assigned clients with credential viewing",
        "is_system": True,
        "permissions": [
            PERMISSIONS.CLIENTS_VIEW,
            PERMISSIONS.DRIVERS_VIEW,
            PERMISSIONS.HIRING_VIEW,
            PERMISSIONS.HIRING_MANAGE,
            PERMISSIONS.HIRING_APPROVE,
            PERMISSIONS.CREDENTIALS_VIEW,
            PERMISSIONS.DOCUMENTS_VIEW,
            PERMISSIONS.ASSETS_VIEW,
            PERMISSIONS.COMPLIANCE_VIEW,
            PERMISSIONS.FLEET_VIEW,
            PERMISSIONS.TASKS_VIEW,
            # Recently added
            PERMISSIONS.USERS_VIEW,
            PERMISSIONS.USERS_INVITE,
            PERMISSIONS.CREDENTIALS_MANAGE,
            PERMISSIONS.DOCUMENTS_UPLOAD,
            PERMISSIONS.ESIGN_MANAGE,
            PERMISSIONS.SETTINGS_VIEW,
        ],
    },
    {
        "key": "recruiter",
        "name": "Recruiter",
        "description": "Focused on hiring and onboarding new drivers",
        "is_system": True,
        "permissions": [
            PERMISSIONS.CLIENTS_VIEW,
            PERMISSIONS.HIRING_VIEW,
            PERMISSIONS.HIRING_MANAGE,
            PERMISSIONS.HIRING_APPROVE,
            PERMISSIONS.DOCUMENTS_VIEW,
            PERMISSIONS.DOCUMENTS_UPLOAD,
            # PERMISSIONS.DOCUMENTS_BULK_INTAKE,
            PERMISSIONS.TASKS_VIEW,
            PERMISSIONS.TASKS_CREATE,
            PERMISSIONS.TASKS_EDIT,
            # Recently added
            PERMISSIONS.ASSETS_VIEW,
            PERMISSIONS.FLEET_VIEW,
            PERMISSIONS.ESIGN_MANAGE,
        ],
    },
    {
        "key": "dispatcher",
        "name": "Dispatcher",
        "description": "Focused on driver and asset operations",
        "is_system": False,
        "permissions": [
            PERMISSIONS.CLIENTS_VIEW,
            PERMISSIONS.DRIVERS_VIEW,
            PERMISSIONS.DRIVERS_EDIT,
            PERMISSIONS.DOCUMENTS_VIEW,
            PERMISSIONS.DOCUMENTS_UPLOAD,
            PERMISSIONS.ASSETS_VIEW,
            PERMISSIONS.ASSETS_EDIT,
            PERMISSIONS.FLEET_VIEW,
            PERMISSIONS.FLEET_ASSIGN,
            PERMISSIONS.TASKS_VIEW,
            PERMISSIONS.TASKS_CREATE,
            PERMISSIONS.TASKS_EDIT,
        ],
    },
    {
        "key": "compliance_officer",
        "name": "Compliance Officer",
        "description": "Full access to compliance, documents, and credentials",
        "is_system": False,
        "permissions": [
            PERMISSIONS.CLIENTS_VIEW,
            PERMISSIONS.DRIVERS_VIEW,
            PERMISSIONS.CREDENTIALS_VIEW,
            PERMISSIONS.CREDENTIALS_MANAGE,
            PERMISSIONS.DOCUMENTS_VIEW,
            PERMISSIONS.DOCUMENTS_UPLOAD,
            PERMISSIONS.DOCUMENTS_DELETE,
            PERMISSIONS.DOCUMENTS_BULK_INTAKE,
            PERMISSIONS.ASSETS_VIEW,
            PERMISSIONS.COMPLIANCE_VIEW,
            PERMISSIONS.COMPLIANCE_MANAGE,
            PERMISSIONS.TASKS_VIEW,
            PERMISSIONS.TASKS_CREATE,
            PERMISSIONS.TASKS_EDIT,
            PERMISSIONS.ESIGN_MANAGE,
        ],
    },
]


# ──────────────────────────────────────────────
# Service functions
# ──────────────────────────────────────────────


async def seed_rbac(db: AsyncSession) -> None:
    """
    Idempotent seed — creates permissions and roles with their permission
    assignments on every startup.  Safe to call multiple times.

    .. deprecated::
        Replaced by ``fleetmule_core.rbac.seed.seed_rbac_v2`` (RBV2.2).
        This function will be removed in RBV2.7.  Do not call it from new code.
    """
    logger.warning(
        "seed_rbac_deprecated",
        message=(
            "seed_rbac() is deprecated and will be removed in RBV2.7. "
            "Use fleetmule_core.rbac.seed.seed_rbac_v2() instead."
        ),
    )
    logger.info("rbac_seed_start")

    # Compute the set of keys that should be active
    expected_keys: set[str] = {perm_def["key"] for perm_def in PERMISSION_DEFINITIONS}

    # Get existing permission keys first
    result = await db.exec(select(Permission.key))
    existing_keys = set(result.all())

    # Insert missing permissions (always active)
    for perm_def in PERMISSION_DEFINITIONS:
        if perm_def["key"] not in existing_keys:
            db.add(Permission(**perm_def, is_active=True))
            logger.info("rbac_permission_created", key=perm_def["key"])

    # Re-activate any expected permission that was previously marked inactive
    keys_to_reactivate = expected_keys & existing_keys
    if keys_to_reactivate:
        await db.exec(
            update(Permission)
            .where(Permission.key.in_(keys_to_reactivate))
            .where(Permission.is_active == False)  # noqa: E712
            .values(is_active=True)
        )

    # Soft-retire any permission whose key is no longer in expected_keys
    stale_keys = existing_keys - expected_keys
    if stale_keys:
        await db.exec(
            update(Permission)
            .where(Permission.key.in_(stale_keys))
            .where(Permission.is_active == True)  # noqa: E712
            .values(is_active=False)
        )
        logger.info("rbac_permissions_retired", keys=sorted(stale_keys))

    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        logger.info(
            "rbac_permission_seed_conflict",
            message="Permissions generated by another worker",
        )

    # Build permission key → id map
    result = await db.exec(select(Permission))
    all_permissions = result.all()
    perm_map: dict[str, int] = {p.key: p.id for p in all_permissions}

    # ── Seed roles ──
    for role_def in DEFAULT_ROLES:
        result = await db.exec(select(Role).where(Role.key == role_def["key"]))
        role = result.one_or_none()

        if role is None:
            role = Role(
                key=role_def["key"],
                name=role_def["name"],
                description=role_def["description"],
                is_system=role_def["is_system"],
            )
            try:
                db.add(role)
                await db.commit()
                await db.refresh(role)
                logger.info("rbac_role_created", key=role_def["key"])
            except IntegrityError:
                await db.rollback()
                logger.info("rbac_role_conflict", key=role_def["key"])
                # Fetch the role that was created by another worker
                result = await db.exec(select(Role).where(Role.key == role_def["key"]))
                role = result.one_or_none()
                if not role:
                    continue

        # Sync role → permission mappings
        result = await db.exec(
            select(RolePermission).where(RolePermission.role_id == role.id)
        )
        existing_rps = result.all()
        existing_perm_ids = {rp.permission_id for rp in existing_rps}

        for perm_key in role_def["permissions"]:
            perm_id = perm_map.get(perm_key)
            if perm_id and perm_id not in existing_perm_ids:
                db.add(RolePermission(role_id=role.id, permission_id=perm_id))

        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            logger.info("rbac_role_permission_conflict", role_key=role_def["key"])

    logger.info("rbac_seed_complete")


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
