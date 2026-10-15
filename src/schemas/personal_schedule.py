"""Request and response shapes for ``/users/me/schedules`` (personal schedules)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fleetmule_core.models.scheduled_task import ScheduleType
from pydantic import ConfigDict, computed_field
from sqlmodel import Field, SQLModel

from src.schemas.scheduled_task import ScheduledTaskRunRead
from src.services.schedule_service import describe_schedule

_CHANNELS = (
    "Where each run's output goes: 'telegram' and/or 'in_app'. Both reach only "
    "you. Defaults to 'telegram' when your Telegram is linked, else 'in_app'."
)


class PersonalScheduleCreate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=255)
    prompt: str = Field(
        min_length=1,
        max_length=2000,
        description="What Molly should do on each run (max 2000 characters).",
    )
    schedule_type: ScheduleType = Field(
        description="once | interval | daily | weekly (same meaning as automations)."
    )
    run_once_at: datetime | None = None
    interval_minutes: int | None = Field(
        default=None, description="Minutes between runs; at least 60."
    )
    run_at_time: str | None = Field(default=None, description="'HH:MM', 24-hour.")
    days_of_week: list[int] | None = Field(
        default=None, description="0=Monday .. 6=Sunday, for weekly."
    )
    timezone: str | None = Field(
        default=None, description="IANA zone; defaults to your own."
    )
    delivery_channels: list[Literal["telegram", "in_app"]] | None = Field(
        default=None, description=_CHANNELS
    )


class PersonalScheduleUpdate(SQLModel):
    """Partial update: send only what changes."""

    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, min_length=1, max_length=255)
    prompt: str | None = Field(default=None, min_length=1, max_length=2000)
    schedule_type: ScheduleType | None = None
    run_once_at: datetime | None = None
    interval_minutes: int | None = None
    run_at_time: str | None = None
    days_of_week: list[int] | None = None
    timezone: str | None = None
    delivery_channels: list[Literal["telegram", "in_app"]] | None = Field(
        default=None, description=_CHANNELS
    )
    status: Literal["active", "paused"] | None = Field(
        default=None, description="'paused' stops runs; 'active' resumes them."
    )


class PersonalSchedule(SQLModel):
    id: int
    name: str
    prompt: str
    schedule_type: str
    run_once_at: datetime | None
    interval_minutes: int | None
    run_at_time: str | None
    days_of_week: list[int] | None
    timezone: str | None
    delivery_channels: list[str]
    status: str
    next_run_at: datetime | None
    last_run_at: datetime | None
    last_run_status: str | None = None
    created_at: datetime | None
    updated_at: datetime | None

    @computed_field(description="One-line rendering of the schedule.")
    @property
    def schedule_summary(self) -> str:
        return describe_schedule(self)


class PersonalScheduleList(SQLModel):
    items: list[PersonalSchedule]
    total: int


class PersonalScheduleRunList(SQLModel):
    items: list[ScheduledTaskRunRead]
    total: int
