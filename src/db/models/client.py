from datetime import UTC, datetime
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlmodel import Column, Field, Relationship, SQLModel, UniqueConstraint

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum

if TYPE_CHECKING:
    from .driver import Driver


class AuthorityStatus(CIEnum):
    active = "active"
    pending = "pending"
    inactive = "inactive"


class AlertSeverity(CIEnum):
    info = "info"
    warning = "warning"
    critical = "critical"


# Alert category constants — plain strings instead of enum for extensibility
CDL_CATEGORY = "cdl"
DOC_CATEGORY_PREFIX = "doc:"


def doc_category(document_type: str) -> str:
    """Return the alert category string for a document type, e.g. 'doc:Medical Card'."""
    return f"{DOC_CATEGORY_PREFIX}{document_type}"


class AlertStatus(CIEnum):
    active = "active"
    resolved = "resolved"
    dismissed = "dismissed"


class ClientBase(SQLModel):
    name: str = Field(nullable=False, max_length=255)
    usdot_number: str = Field(nullable=False, max_length=20, unique=True, index=True)
    mc_number: str | None = Field(default=None, max_length=20)
    address: str | None = Field(default=None, max_length=500)
    city: str | None = Field(default=None, max_length=100)
    state: str | None = Field(default=None, max_length=50)
    zip_code: str | None = Field(default=None, max_length=20)
    authority_status: AuthorityStatus = Field(default=AuthorityStatus.active)
    driver_count: int = Field(default=0)
    vehicle_count: int = Field(default=0)


class Client(ClientBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "clients"

    id: int | None = Field(default=None, primary_key=True)
    client_since_date: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    settings: dict | None = Field(
        default=None,
        sa_column=Column("settings", sa.JSON, nullable=True),
    )

    drivers: list["Driver"] = Relationship(
        back_populates="client",
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )


# ---------- UserClientMembership ----------


class UserClientMembershipBase(SQLModel):
    user_id: int = Field(nullable=False, foreign_key="users.id", index=True)
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    access_scope: str = Field(default="full", max_length=20)


class UserClientMembership(
    UserClientMembershipBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "user_client_memberships"
    __table_args__ = (UniqueConstraint("user_id", "client_id", name="uq_user_client"),)

    id: int | None = Field(default=None, primary_key=True)


# ---------- Activity ----------


class ActivityBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )
    text: str = Field(nullable=False)
    type: str = Field(nullable=False, max_length=50)
    category: str | None = Field(default=None, max_length=50)
    severity: AlertSeverity | None = Field(default=AlertSeverity.info)
    actor_id: str | None = Field(default=None, max_length=255)
    actor_name: str | None = Field(default=None, max_length=255)
    entity_type: str | None = Field(default=None, max_length=50)
    entity_id: int | None = Field(default=None)
    entity_name: str | None = Field(default=None, max_length=255)
    metadata_: dict | None = Field(
        default=None,
        sa_column=Column("metadata", sa.JSON, nullable=True),
    )


class Activity(ActivityBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "activities"

    id: int | None = Field(default=None, primary_key=True)


# ---------- Alert ----------


class AlertBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    severity: AlertSeverity = Field(default=AlertSeverity.warning)
    status: AlertStatus = Field(default=AlertStatus.active)
    category: str = Field(nullable=False, max_length=100)
    title: str = Field(nullable=False, max_length=500)
    message: str = Field(nullable=False)
    entity_type: str | None = Field(default=None, max_length=50)
    entity_id: int | None = Field(default=None)
    entity_name: str | None = Field(default=None, max_length=255)
    due_date: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    resolved_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    resolved_by: str | None = Field(default=None, max_length=255)
    metadata_: dict | None = Field(
        default=None,
        sa_column=Column("metadata", sa.JSON, nullable=True),
    )


class Alert(AlertBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "alerts"
    __table_args__ = (
        sa.Index(
            "ix_alerts_dedup",
            "client_id",
            "category",
            "entity_type",
            "entity_id",
            unique=True,
            postgresql_where=sa.text("status = 'active'"),
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
