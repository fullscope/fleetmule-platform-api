from datetime import datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class ScheduledTaskType(CIEnum):
    compliance_scan = "compliance_scan"
    fmcsa_auto_sync = "fmcsa_auto_sync"
    expiration_reminder = "expiration_reminder"
    inactive_candidate_followup = "inactive_candidate_followup"
    weekly_kpi_report = "weekly_kpi_report"
    missing_documents_check = "missing_documents_check"
    cron_agent = "cron_agent"


class DeliveryChannel(CIEnum):
    in_app = "in_app"
    telegram = "telegram"
    email = "email"


class ScheduledTaskStatus(CIEnum):
    active = "active"
    paused = "paused"
    disabled = "disabled"


class RunStatus(CIEnum):
    pending = "pending"
    running = "running"
    success = "success"
    failed = "failed"
    timeout = "timeout"


class TriggeredBy(CIEnum):
    scheduler = "scheduler"
    manual = "manual"


class ScheduledTask(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "scheduled_tasks"

    id: int | None = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    created_by: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    name: str = Field(nullable=False, max_length=255)
    description: str | None = Field(default=None, max_length=1000)
    task_type: ScheduledTaskType = Field(nullable=False)
    interval_minutes: int = Field(nullable=False)
    status: ScheduledTaskStatus = Field(default=ScheduledTaskStatus.active)

    delivery_channels: list = Field(
        sa_column=Column(sa.JSON, nullable=False, server_default='["in_app"]'),
    )
    telegram_chat_ids: list | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )
    email_recipients: list | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )

    config: dict | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )
    agent_prompt: str | None = Field(default=None, sa_type=sa.Text)
    agent_tools: list | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )

    last_run_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    next_run_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    run_count: int = Field(default=0)

    is_system: bool = Field(
        default=False,
        sa_column=Column(sa.Boolean, nullable=False, server_default=sa.text("false")),
    )


class ScheduledTaskRun(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "scheduled_task_runs"

    id: int | None = Field(default=None, primary_key=True)

    scheduled_task_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("scheduled_tasks.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )

    status: RunStatus = Field(default=RunStatus.pending)
    started_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    finished_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    duration_ms: int | None = Field(default=None)

    output_text: str | None = Field(default=None, sa_type=sa.Text)
    output_data: dict | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )
    error_message: str | None = Field(default=None, sa_type=sa.Text)

    input_tokens: int | None = Field(default=None)
    output_tokens: int | None = Field(default=None)

    delivered_channels: list | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )
    triggered_by: TriggeredBy = Field(default=TriggeredBy.scheduler)
