from datetime import date, datetime
from typing import Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.task import TaskPriority, TaskStatus


class TaskCreate(SQLModel):
    title: str
    description: Optional[str] = None
    priority: TaskPriority = TaskPriority.normal
    status: TaskStatus = TaskStatus.todo
    assignee_id: Optional[int] = None
    due_date: Optional[date] = None
    module: str = "general"
    linked_entity_type: Optional[str] = None
    linked_entity_id: Optional[int] = None
    notes: Optional[str] = None


class TaskUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None
    description: Optional[str] = None
    priority: Optional[TaskPriority] = None
    status: Optional[TaskStatus] = None
    assignee_id: Optional[int] = None
    due_date: Optional[date] = None
    module: Optional[str] = None
    linked_entity_type: Optional[str] = None
    linked_entity_id: Optional[int] = None
    notes: Optional[str] = None


class TaskRead(SQLModel):
    id: int
    client_id: int
    title: str
    description: Optional[str] = None
    priority: TaskPriority
    status: TaskStatus
    assignee_id: Optional[int] = None
    due_date: Optional[date] = None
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
