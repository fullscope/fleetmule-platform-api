from datetime import date, datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class TaskPriority(CIEnum):
    low = "low"
    normal = "normal"
    high = "high"
    urgent = "urgent"


class TaskStatus(CIEnum):
    todo = "todo"
    in_progress = "in_progress"
    done = "done"
    removed = "removed"


class Task(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "tasks"

    id: int | None = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    title: str = Field(nullable=False, max_length=500)
    description: str | None = Field(default=None)

    priority: TaskPriority = Field(default=TaskPriority.normal)
    status: TaskStatus = Field(default=TaskStatus.todo)

    assignee_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    due_date: date | None = Field(default=None)

    module: str = Field(default="general", max_length=50)

    linked_entity_type: str | None = Field(default=None, max_length=50)
    linked_entity_id: int | None = Field(default=None)

    notes: str | None = Field(default=None)

    completed_by: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    created_by: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
