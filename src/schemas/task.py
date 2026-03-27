from datetime import date, datetime

from pydantic import ConfigDict
from sqlmodel import SQLModel
from typing import Optional

from src.db.models.task import TaskPriority, TaskStatus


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
    linked_entity_type: Optional[str] = None
    linked_entity_id: Optional[int] = None
    notes: Optional[str] = None
    completed_by: Optional[int] = None
    completed_at: Optional[datetime] = None
    created_by: Optional[int] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class TaskListResponse(SQLModel):
    items: list[TaskRead]
    total: int
    offset: int
    limit: int
    has_more: bool
