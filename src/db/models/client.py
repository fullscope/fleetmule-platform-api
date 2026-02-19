from datetime import datetime, timezone
from typing import Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, ForeignKey, SQLModel, UniqueConstraint

from .base import CRUDMixin, TimestampMixin


class ClientBase(SQLModel):
    name: str = Field(nullable=False, max_length=255)
    usdot_number: str = Field(nullable=False, max_length=20, unique=True, index=True)
    mc_number: Optional[str] = Field(default=None, max_length=20)
    address: Optional[str] = Field(default=None, max_length=500)
    city: Optional[str] = Field(default=None, max_length=100)
    state: Optional[str] = Field(default=None, max_length=50)
    zip_code: Optional[str] = Field(default=None, max_length=20)
    authority_status: str = Field(default="Active", max_length=50)
    safety_rating: str = Field(default="Satisfactory", max_length=50)
    driver_count: int = Field(default=0)
    vehicle_count: int = Field(default=0)


class Client(ClientBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "clients"

    id: Optional[int] = Field(default=None, primary_key=True)
    client_since_date: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# ---------- UserClientMembership ----------


class UserClientMembershipBase(SQLModel):
    user_id: str = Field(nullable=False, foreign_key="users.id", index=True)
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

    id: Optional[int] = Field(default=None, primary_key=True)


# ---------- Employee ----------


class EmployeeBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    email: Optional[str] = Field(default=None, max_length=255)
    phone: Optional[str] = Field(default=None, max_length=50)
    title: Optional[str] = Field(default=None, max_length=255)


class Employee(EmployeeBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "employees"

    id: Optional[int] = Field(default=None, primary_key=True)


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
    category: Optional[str] = Field(default=None, max_length=50)
    severity: Optional[str] = Field(default="info", max_length=20)
    actor_id: Optional[str] = Field(default=None, max_length=255)
    actor_name: Optional[str] = Field(default=None, max_length=255)
    entity_type: Optional[str] = Field(default=None, max_length=50)
    entity_id: Optional[int] = Field(default=None)
    entity_name: Optional[str] = Field(default=None, max_length=255)
    metadata_: Optional[dict] = Field(
        default=None,
        sa_column=Column("metadata", sa.JSON, nullable=True),
    )


class Activity(ActivityBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "activities"

    id: Optional[int] = Field(default=None, primary_key=True)


# ---------- Alert ----------


class AlertBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )
    severity: str = Field(default="warning", max_length=20)
    status: str = Field(default="active", max_length=20)
    category: str = Field(nullable=False, max_length=50)
    title: str = Field(nullable=False, max_length=500)
    message: str = Field(nullable=False)
    entity_type: Optional[str] = Field(default=None, max_length=50)
    entity_id: Optional[int] = Field(default=None)
    due_date: Optional[datetime] = Field(default=None)
    resolved_at: Optional[datetime] = Field(default=None)


class Alert(AlertBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "alerts"

    id: Optional[int] = Field(default=None, primary_key=True)


# ---------- Task ----------


class TaskBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    description: Optional[str] = Field(default=None)
    priority: str = Field(nullable=False, max_length=20)
    status: str = Field(default="To Do", max_length=50)
    assignee_id: Optional[str] = Field(
        default=None, foreign_key="users.id", max_length=255
    )
    due_date: Optional[str] = Field(default=None, max_length=20)
    module: str = Field(nullable=False, max_length=50)
    notes: Optional[str] = Field(default=None)


class Task(TaskBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "tasks"

    id: Optional[int] = Field(default=None, primary_key=True)
