import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel, UniqueConstraint

from .base import CRUDMixin, TimestampMixin

# ──────────────────────────────────────────────
# Permission categories for organising permissions in UI
# ──────────────────────────────────────────────

PERMISSION_CATEGORIES = {
    "CLIENTS": "clients",
    "DRIVERS": "drivers",
    "HIRING": "hiring",
    "CREDENTIALS": "credentials",
    "DOCUMENTS": "documents",
    "ASSETS": "assets",
    "USERS": "users",
    "SETTINGS": "settings",
    "COMPLIANCE": "compliance",
    "FLEET": "Fleet Management",
    "TASKS": "tasks",
    "RESEARCH": "research",
    "TEMPLATES": "templates",
    "ESIGN": "esign",
    "AUTOMATIONS": "automations",
}


# ──────────────────────────────────────────────
# All permission keys used in the system
# ──────────────────────────────────────────────


class PERMISSIONS:
    # Client permissions
    CLIENTS_VIEW = "clients.view"
    CLIENTS_CREATE = "clients.create"
    CLIENTS_EDIT = "clients.edit"
    CLIENTS_DELETE = "clients.delete"

    # Driver permissions
    DRIVERS_VIEW = "drivers.view"
    DRIVERS_CREATE = "drivers.create"
    DRIVERS_EDIT = "drivers.edit"
    DRIVERS_DELETE = "drivers.delete"

    # Hiring workflow permissions
    HIRING_VIEW = "hiring.view"
    HIRING_MANAGE = "hiring.manage"
    HIRING_APPROVE = "hiring.approve"

    # Credential permissions
    CREDENTIALS_VIEW = "credentials.view"
    CREDENTIALS_MANAGE = "credentials.manage"

    # Document permissions
    DOCUMENTS_VIEW = "documents.view"
    DOCUMENTS_UPLOAD = "documents.upload"
    DOCUMENTS_DELETE = "documents.delete"
    DOCUMENTS_BULK_INTAKE = "documents.bulk_intake"

    # Asset permissions
    ASSETS_VIEW = "assets.view"
    ASSETS_CREATE = "assets.create"
    ASSETS_EDIT = "assets.edit"
    ASSETS_DELETE = "assets.delete"

    # User management permissions
    USERS_VIEW = "users.view"
    USERS_INVITE = "users.invite"
    USERS_MANAGE = "users.manage"

    # Settings permissions
    SETTINGS_VIEW = "settings.view"
    SETTINGS_MANAGE = "settings.manage"

    # Compliance permissions
    COMPLIANCE_VIEW = "compliance.view"
    COMPLIANCE_MANAGE = "compliance.manage"

    # Fleet permissions
    FLEET_VIEW = "fleet.view"
    FLEET_MANAGE = "fleet.manage"
    FLEET_ASSIGN = "fleet.assign"

    # Task permissions
    TASKS_VIEW = "tasks.view"
    TASKS_CREATE = "tasks.create"
    TASKS_EDIT = "tasks.edit"
    TASKS_DELETE = "tasks.delete"

    # Research permissions
    RESEARCH_VIEW = "research.view"

    # Document template permissions
    TEMPLATES_VIEW = "templates.view"
    TEMPLATES_CREATE = "templates.create"
    TEMPLATES_EDIT = "templates.edit"
    TEMPLATES_DELETE = "templates.delete"

    # eSign permissions
    ESIGN_MANAGE = "esign.manage"
    ESIGN_GLOBAL_MANAGE = "esign.global_manage"
    ESIGN_TEMPLATES_LOCK = "esign.templates.lock"

    # Automation permissions
    AUTOMATIONS_VIEW = "automations.view"
    AUTOMATIONS_MANAGE = "automations.manage"

    @classmethod
    def all_keys(cls) -> list[str]:
        """Return all permission key strings."""
        return [
            v
            for k, v in vars(cls).items()
            if not k.startswith("_") and isinstance(v, str)
        ]


# ──────────────────────────────────────────────
# SQLModel tables
# ──────────────────────────────────────────────


class Permission(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "permissions"

    id: int | None = Field(default=None, primary_key=True)
    key: str = Field(nullable=False, unique=True, max_length=100, index=True)
    name: str = Field(nullable=False, max_length=255)
    description: str | None = Field(default=None)
    category: str = Field(nullable=False, max_length=50, index=True)


class Role(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "roles"

    id: int | None = Field(default=None, primary_key=True)
    key: str = Field(nullable=False, unique=True, max_length=50, index=True)
    name: str = Field(nullable=False, max_length=100)
    description: str | None = Field(default=None)
    is_system: bool = Field(default=True)


class RolePermission(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "role_permissions"
    __table_args__ = (
        UniqueConstraint("role_id", "permission_id", name="uq_role_permission"),
    )

    id: int | None = Field(default=None, primary_key=True)
    role_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("roles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    permission_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("permissions.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )


class UserRoleAssignment(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "user_roles"
    __table_args__ = (UniqueConstraint("user_id", "role_id", name="uq_user_role"),)

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    role_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("roles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
