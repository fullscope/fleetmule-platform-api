from datetime import datetime

from pydantic import ConfigDict, model_validator
from sqlmodel import SQLModel


class ScheduledTaskCreate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str  # max 255
    description: str | None = None
    task_type: str  # ScheduledTaskType value
    interval_minutes: int
    delivery_channels: list[str] = ["in_app"]
    telegram_chat_ids: list[str] | None = None
    email_recipients: list[str] | None = None
    config: dict | None = None
    agent_prompt: str | None = None
    agent_tools: list[str] | None = None


class ScheduledTaskUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    interval_minutes: int | None = None
    status: str | None = None  # ScheduledTaskStatus value
    delivery_channels: list[str] | None = None
    telegram_chat_ids: list[str] | None = None
    email_recipients: list[str] | None = None
    config: dict | None = None
    agent_prompt: str | None = None
    agent_tools: list[str] | None = None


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
    agent_tools: list[str] | None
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


class AvailableToolRead(SQLModel):
    name: str
    description: str
    category: str


class TaskTypeInfo(SQLModel):
    type: str
    name: str
    description: str
    config_schema: dict | None = None
