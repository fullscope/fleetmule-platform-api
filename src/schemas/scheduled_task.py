from datetime import datetime

from fleetmule_core.models.scheduled_task import ScheduledTaskType
from pydantic import ConfigDict, model_validator
from sqlmodel import Field, SQLModel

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

_INTERVAL_MINUTES_DESCRIPTION = (
    "Minutes between automated runs. Must be a positive integer. Minimum "
    "720 (12 hours) when task_type=cron_agent — smaller values are rejected "
    "with a 422. No enforced minimum for other task types."
)

_DELIVERY_CHANNELS_DESCRIPTION = (
    "Channels to deliver each run's output to. Valid values: 'in_app' "
    "(default; posts an in-app notification), 'telegram' (requires "
    "telegram_chat_ids to be set, otherwise delivery is silently skipped), "
    "'email' (requires email_recipients to be set, otherwise delivery is "
    "silently skipped). Multiple channels may be combined."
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
    "inactive_candidate_followup ({'inactive_hours': int, "
    "'archive_after_hours': int}, defaults 24/72) and weekly_kpi_report "
    "({'days': int}, default 7). Unused for cron_agent (use agent_prompt "
    "instead) and for compliance_scan, fmcsa_auto_sync, "
    "document_ai_backfill. Call list_task_types for the authoritative "
    "config_schema per type."
)


class ScheduledTaskCreate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(
        description="Display name for the scheduled task (max 255 chars)."
    )
    description: str | None = Field(
        default=None, description="Optional human-readable notes about this task."
    )
    task_type: ScheduledTaskType = Field(description=_TASK_TYPE_DESCRIPTION)
    interval_minutes: int = Field(description=_INTERVAL_MINUTES_DESCRIPTION)
    delivery_channels: list[str] = Field(
        default=["in_app"], description=_DELIVERY_CHANNELS_DESCRIPTION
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
        default=None, description="Display name for the scheduled task (max 255 chars)."
    )
    description: str | None = Field(
        default=None, description="Optional human-readable notes about this task."
    )
    interval_minutes: int | None = Field(
        default=None, description=_INTERVAL_MINUTES_DESCRIPTION
    )
    status: str | None = Field(
        default=None,
        description=(
            "Lifecycle status. Valid values: active, paused, disabled. Use "
            "'paused' to temporarily stop runs without deleting the task. "
            "System-managed tasks (is_system=true) can ONLY have this field "
            "updated — all other fields are rejected with a 403."
        ),
    )
    delivery_channels: list[str] | None = Field(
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
    interval_minutes: int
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


class ScheduledTaskRunRead(SQLModel):
    id: int
    scheduled_task_id: int
    client_id: int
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
