import sqlalchemy as sa

# Transition shim — P1.4 moved PERMISSIONS to fleetmule-core.
# P1.5 moved RBAC tables + PERMISSION_CATEGORIES to fleetmule-core.
# P1.8 rewires all import sites; P1.9 removes this file entirely.
from fleetmule_core.auth.permissions import PERMISSIONS  # noqa: F401
from fleetmule_core.models.rbac import (  # noqa: F401
    PERMISSION_CATEGORIES,
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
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
