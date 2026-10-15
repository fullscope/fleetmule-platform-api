from datetime import datetime

from fleetmule_core.models.scheduled_task import (
    DeliveryChannel,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from pydantic import ConfigDict, computed_field, field_validator, model_validator
from sqlmodel import Field, SQLModel

from src.services.schedule_service import describe_schedule

_TASK_TYPE_DESCRIPTION = (
    "Type of automation to run. Valid values: compliance_scan (scan drivers/"
    "vehicles for compliance issues and generate alerts), fmcsa_auto_sync "
    "(sync inspection/violation/crash/carrier data from FMCSA), "
    "inactive_candidate_followup (track and follow up on candidates with no "
    "recent activity; optional config: inactive_hours, archive_after_hours), "
    "weekly_kpi_report (generate hiring/operations KPI summary; optional "
    "config: days), cron_agent (run the Molly AI agent on a schedule with a "
    "custom agent_prompt and full platform access), document_ai_backfill "
    "(run AI extraction on documents not yet processed). All six are "
    "user-creatable. Call list_task_types for the live, authoritative list "
    "with descriptions and config schemas."
)

_SCHEDULE_TYPE_DESCRIPTION = (
    "How the schedule repeats. Valid values: 'interval' (default — every "
    "interval_minutes minutes; requires interval_minutes), 'daily' (once a day "
    "at run_at_time; requires run_at_time), 'weekly' (at run_at_time on the "
    "weekdays in days_of_week; requires both), 'once' (a single run at "
    "run_once_at, after which the task's status becomes 'completed'; requires "
    "run_once_at). Prefer 'daily'/'weekly' over an interval when the user asks "
    "for a specific time of day ('every morning at 7', 'Mondays at 9am') — an "
    "interval drifts relative to the clock, a wall-clock schedule does not. "
    "Fields belonging to the other schedule types are ignored and cleared."
)

_INTERVAL_MINUTES_DESCRIPTION = (
    "Minutes between automated runs. Required when schedule_type=interval "
    "(the default) and must be a positive integer; ignored and cleared for the "
    "daily, weekly and once schedule types. Minimum 60 (1 hour), and 720 "
    "(12 hours) when task_type=cron_agent — smaller values are rejected with "
    "a 422."
)

_RUN_AT_TIME_DESCRIPTION = (
    "Wall-clock time of day to run, as a 24-hour 'HH:MM' string (e.g. '06:30', "
    "'18:00'). Required when schedule_type is 'daily' or 'weekly'; ignored "
    "otherwise. Interpreted in the task's `timezone` (UTC when that is unset), "
    "and it stays fixed across daylight-saving changes."
)

_DAYS_OF_WEEK_DESCRIPTION = (
    "Weekdays to run on when schedule_type=weekly, as integers where "
    "0=Monday, 1=Tuesday, 2=Wednesday, 3=Thursday, 4=Friday, 5=Saturday, "
    "6=Sunday. At least one is required for weekly; ignored otherwise. "
    "Example: [0, 2, 4] runs Monday/Wednesday/Friday at run_at_time. Weekdays "
    "are de-duplicated and sorted on save."
)

_TIMEZONE_DESCRIPTION = (
    "IANA timezone name (e.g. 'America/Chicago', 'America/New_York', 'UTC') "
    "that run_at_time is interpreted in. Defaults to UTC when unset. Ask the "
    "user for their timezone rather than guessing if they request a specific "
    "time of day and none is already set on the task."
)

_RUN_ONCE_AT_DESCRIPTION = (
    "The single instant to run at when schedule_type=once, as an ISO-8601 "
    "datetime. Must be in the future. Include an explicit UTC offset (e.g. "
    "'2026-08-14T13:30:00-05:00' or '2026-08-14T18:30:00Z'); a value with no "
    "offset is read as UTC. After the run is dispatched the task's status "
    "becomes 'completed' and it never fires again."
)

_DELIVERY_CHANNELS_DESCRIPTION = (
    "Channels to deliver each run's output to. Valid values: 'in_app' "
    "(default; posts an in-app notification), 'telegram' (requires "
    "telegram_chat_ids to be set, otherwise delivery is silently skipped), "
    "'email' (requires email_recipients to be set, otherwise delivery is "
    "silently skipped). Multiple channels may be combined; any other value is "
    "refused with a 422."
)

_TELEGRAM_CHAT_IDS_DESCRIPTION = (
    "Telegram chat IDs to send run output to. Only used when 'telegram' is "
    "included in delivery_channels; ignored (and delivery skipped with a "
    "warning) otherwise."
)

_EMAIL_RECIPIENTS_DESCRIPTION = (
    "Email addresses to send run output to. Only used when 'email' is "
    "included in delivery_channels; ignored (and delivery skipped with a "
    "warning) otherwise."
)

_AGENT_PROMPT_DESCRIPTION = (
    "Required when task_type=cron_agent; ignored for all other task types. "
    "Instructions for the Molly AI agent run on each schedule (max 2000 "
    "characters). The agent has full platform access (drivers, fleet, "
    "compliance, hiring, documents) via the Molly orchestrator — it is not "
    "restricted to a hand-picked tool list."
)

_CONFIG_DESCRIPTION = (
    "Per-task-type configuration object. Only consumed by "
    "inactive_candidate_followup ({'inactive_hours': int 1-8760, "
    "'archive_after_hours': int 24-8760}, defaults 24/72) and "
    "weekly_kpi_report ({'days': int 1-365}, default 7); a value outside its "
    "range is refused with a 422. Unused for cron_agent (use agent_prompt "
    "instead) and for compliance_scan, fmcsa_auto_sync, "
    "document_ai_backfill. Call list_task_types for the authoritative "
    "config_schema per type."
)


class ScheduledTaskCreate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(
        max_length=255,
        description="Display name for the scheduled task (max 255 chars).",
    )
    description: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional human-readable notes about this task (max 1000 chars).",
    )
    task_type: ScheduledTaskType = Field(description=_TASK_TYPE_DESCRIPTION)
    schedule_type: ScheduleType = Field(
        default=ScheduleType.interval, description=_SCHEDULE_TYPE_DESCRIPTION
    )
    interval_minutes: int | None = Field(
        default=None, description=_INTERVAL_MINUTES_DESCRIPTION
    )
    run_at_time: str | None = Field(default=None, description=_RUN_AT_TIME_DESCRIPTION)
    days_of_week: list[int] | None = Field(
        default=None, description=_DAYS_OF_WEEK_DESCRIPTION
    )
    timezone: str | None = Field(default=None, description=_TIMEZONE_DESCRIPTION)
    run_once_at: datetime | None = Field(
        default=None, description=_RUN_ONCE_AT_DESCRIPTION
    )
    delivery_channels: list[DeliveryChannel] = Field(
        default=[DeliveryChannel.in_app], description=_DELIVERY_CHANNELS_DESCRIPTION
    )
    telegram_chat_ids: list[str] | None = Field(
        default=None, description=_TELEGRAM_CHAT_IDS_DESCRIPTION
    )
    email_recipients: list[str] | None = Field(
        default=None, description=_EMAIL_RECIPIENTS_DESCRIPTION
    )
    config: dict | None = Field(default=None, description=_CONFIG_DESCRIPTION)
    agent_prompt: str | None = Field(
        default=None, description=_AGENT_PROMPT_DESCRIPTION
    )


class ScheduledTaskUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(
        default=None,
        max_length=255,
        description="Display name for the scheduled task (max 255 chars).",
    )
    description: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional human-readable notes about this task (max 1000 chars).",
    )
    schedule_type: ScheduleType | None = Field(
        default=None,
        description=(
            _SCHEDULE_TYPE_DESCRIPTION
            + " Sending this switches the task's schedule shape: the fields "
            "the new type requires must be sent alongside it (or already be "
            "set on the task), and the fields it does not use are cleared."
        ),
    )
    interval_minutes: int | None = Field(
        default=None, description=_INTERVAL_MINUTES_DESCRIPTION
    )
    run_at_time: str | None = Field(default=None, description=_RUN_AT_TIME_DESCRIPTION)
    days_of_week: list[int] | None = Field(
        default=None, description=_DAYS_OF_WEEK_DESCRIPTION
    )
    timezone: str | None = Field(default=None, description=_TIMEZONE_DESCRIPTION)
    run_once_at: datetime | None = Field(
        default=None, description=_RUN_ONCE_AT_DESCRIPTION
    )
    status: ScheduledTaskStatus | None = Field(
        default=None,
        description=(
            "Lifecycle status. Valid values: active, paused, disabled, "
            "completed. Use 'paused' to temporarily stop runs without deleting "
            "the task. 'completed' is set by the scheduler on a "
            "schedule_type=once task after its single run — setting it back to "
            "'active' re-arms the task, which needs a future run_once_at. "
            "System-managed tasks (is_system=true) can ONLY have this field "
            "updated — all other fields are rejected with a 403."
        ),
    )

    @field_validator("status", mode="before")
    @classmethod
    def _reject_explicit_null_status(cls, v):
        """Reject an explicit ``{"status": null}`` with a 422 instead of
        letting it fall through as an unset-looking None that reaches
        ``setattr`` and dies on the DB's NOT NULL/enum constraint.

        Omitting the field entirely still works — pydantic does not
        validate unset fields against their default, so this validator only
        runs when the client actually sent a value for ``status``.
        """
        if v is None:
            raise ValueError("status cannot be null")
        return v

    delivery_channels: list[DeliveryChannel] | None = Field(
        default=None, description=_DELIVERY_CHANNELS_DESCRIPTION
    )
    telegram_chat_ids: list[str] | None = Field(
        default=None, description=_TELEGRAM_CHAT_IDS_DESCRIPTION
    )
    email_recipients: list[str] | None = Field(
        default=None, description=_EMAIL_RECIPIENTS_DESCRIPTION
    )
    config: dict | None = Field(default=None, description=_CONFIG_DESCRIPTION)
    agent_prompt: str | None = Field(
        default=None, description=_AGENT_PROMPT_DESCRIPTION
    )


class ScheduledTaskRead(SQLModel):
    id: int
    client_id: int
    created_by: int | None
    name: str
    description: str | None
    task_type: str
    schedule_type: str
    interval_minutes: int | None
    run_at_time: str | None
    days_of_week: list[int] | None
    timezone: str | None
    run_once_at: datetime | None
    status: str
    delivery_channels: list[str]
    telegram_chat_ids: list[str] | None
    email_recipients: list[str] | None
    config: dict | None
    agent_prompt: str | None
    last_run_at: datetime | None
    next_run_at: datetime | None
    run_count: int
    is_system: bool
    created_at: datetime | None
    updated_at: datetime | None

    @computed_field(
        description=(
            "Human-readable one-line rendering of the schedule fields above, "
            "e.g. 'Every 6h', 'Daily at 06:30 (America/Chicago)', 'Weekly at "
            "09:00 on Mon, Fri (America/Chicago)', 'Once at 2026-08-14 18:30 "
            "UTC'. Read-only — derived from schedule_type and its companion "
            "fields. Quote this when telling a user when an automation runs."
        )
    )
    @property
    def schedule_summary(self) -> str:
        return describe_schedule(self)

    @computed_field(
        description=(
            "True when this row's outward effect is additionally gated on the "
            "carrier's assistant.event_agents_enabled setting — so an 'active' "
            "row still dispatches nothing while that switch is off. Read-only. "
            "Only event triggers are ever gated; everything else is False."
        )
    )
    @property
    def gated_by_event_agents(self) -> bool:
        """Whether ``assistant.event_agents_enabled`` also has to be on.

        Derived from ``fleetmule-core``'s ``GATED_KEYS`` rather than from a
        list restated here: the set is a property of the catalog, and a second
        copy in this repo — or in the frontend, which is where it would
        otherwise end up — drifts the first time an entry is added. The UI
        needs it because "Active" on a gated row is only half the story, and
        nothing else on the page names the switch that decides the other half.

        ``False`` while the pin predates the catalog: the rows do not exist
        yet either, so nothing is being mislabelled.
        """
        catalog_key = (self.config or {}).get("catalog_key")
        if not catalog_key:
            return False
        try:
            from fleetmule_core.services.agent_trigger_catalog import (  # noqa: PLC0415
                GATED_KEYS,
            )
        except ModuleNotFoundError:
            return False
        return catalog_key in GATED_KEYS


class ScheduledTaskRunRead(SQLModel):
    id: int
    scheduled_task_id: int
    #: NULL for the runs of a personal schedule.
    client_id: int | None
    status: str
    started_at: datetime | None
    finished_at: datetime | None
    duration_ms: int | None
    output_text: str | None
    output_data: dict | None
    error_message: str | None = None
    input_tokens: int | None
    output_tokens: int | None
    delivered_channels: list[str] | None
    triggered_by: str
    # Which domain event caused this run, for the event-driven ones.
    # ``triggered_by: "event"`` on its own is the least useful of the three
    # values — the point of this kind of run is that something specific
    # happened — and the UI names the occurrence beside it. Defaulted rather
    # than required so a row written before the column existed still reads.
    trigger_event_id: int | None = None
    created_at: datetime | None

    @model_validator(mode="before")
    @classmethod
    def sanitize_error_message(cls, data):
        """Never expose raw server errors to clients."""
        if hasattr(data, "__dict__"):
            # ORM model — check the attribute
            if getattr(data, "error_message", None):
                data.error_message = (
                    "Task execution failed. Please try again or contact support."
                )
        elif isinstance(data, dict) and data.get("error_message"):
            data["error_message"] = (
                "Task execution failed. Please try again or contact support."
            )
        return data


class TaskTypeInfo(SQLModel):
    type: str
    name: str
    description: str
    config_schema: dict | None = None
