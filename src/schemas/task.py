from datetime import date, datetime

from fleetmule_core.models.task import TaskPriority, TaskStatus
from pydantic import ConfigDict
from sqlmodel import SQLModel


class TaskCreate(SQLModel):
    title: str
    description: str | None = None
    priority: TaskPriority = TaskPriority.normal
    status: TaskStatus = TaskStatus.todo
    assignee_id: int | None = None
    due_date: date | None = None
    module: str = "general"
    linked_entity_type: str | None = None
    linked_entity_id: int | None = None
    notes: str | None = None


class TaskUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    title: str | None = None
    description: str | None = None
    priority: TaskPriority | None = None
    status: TaskStatus | None = None
    assignee_id: int | None = None
    due_date: date | None = None
    module: str | None = None
    linked_entity_type: str | None = None
    linked_entity_id: int | None = None
    notes: str | None = None


class TaskRead(SQLModel):
    id: int
    client_id: int
    title: str
    description: str | None = None
    priority: TaskPriority
    status: TaskStatus
    assignee_id: int | None = None
    due_date: date | None = None
    module: str
    linked_entity_type: str | None = None
    linked_entity_id: int | None = None
    notes: str | None = None
    completed_by: int | None = None
    completed_at: datetime | None = None
    created_by: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
