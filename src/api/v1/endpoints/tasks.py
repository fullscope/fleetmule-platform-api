from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, status
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    TaskDep,
    require_permission,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.schemas.task import TaskCreate, TaskRead, TaskUpdate

router = APIRouter()


@router.get(
    "/",
    response_model=FleetPage[TaskRead],
    dependencies=[Depends(require_permission(PERMISSIONS.TASKS_VIEW))],
)
async def list_tasks(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status_filter: TaskStatus | None = None,
    priority: TaskPriority | None = None,
    assignee_id: int | None = None,
    module: str | None = None,
    linked_entity_type: str | None = None,
    linked_entity_id: int | None = None,
) -> Any:
    """List tasks for this client with optional filters."""
    stmt = select(Task).where(Task.client_id == client.id)

    if status_filter is not None:
        stmt = stmt.where(Task.status == status_filter)
    if priority is not None:
        stmt = stmt.where(Task.priority == priority)
    if assignee_id is not None:
        stmt = stmt.where(Task.assignee_id == assignee_id)
    if module is not None:
        stmt = stmt.where(Task.module == module)
    if linked_entity_type is not None:
        stmt = stmt.where(Task.linked_entity_type == linked_entity_type)
    if linked_entity_id is not None:
        stmt = stmt.where(Task.linked_entity_id == linked_entity_id)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Task.created_at,
            "priority": Task.priority,
            "status": Task.status,
            "due_date": Task.due_date,
        },
        default_column=Task.created_at,
    )
    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=TaskRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.TASKS_CREATE))],
)
async def create_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task_in: TaskCreate,
) -> Any:
    """Create a new task under this client."""
    task = Task(
        client_id=client.id,
        created_by=current_user.id,
        **task_in.model_dump(),
    )
    # If created directly as done, set completion metadata
    if task.status == TaskStatus.done:
        task.completed_at = datetime.now(UTC)
        task.completed_by = current_user.id
    await task.save(db)
    return task


@router.get(
    "/{task_id}",
    response_model=TaskRead,
    dependencies=[Depends(require_permission(PERMISSIONS.TASKS_VIEW))],
)
async def get_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    task: TaskDep,
) -> Any:
    """Get task detail."""
    return task


@router.put(
    "/{task_id}",
    response_model=TaskRead,
    dependencies=[Depends(require_permission(PERMISSIONS.TASKS_EDIT))],
)
async def update_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    task_in: TaskUpdate,
    task: TaskDep,
) -> Any:
    """Update a task."""
    update_data = task_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(task, field, value)

    # Guard status transitions: sync completion metadata
    new_status = update_data.get("status")
    if new_status is not None:
        if new_status == TaskStatus.done and task.completed_at is None:
            task.completed_at = datetime.now(UTC)
            task.completed_by = current_user.id
        elif new_status != TaskStatus.done:
            task.completed_at = None
            task.completed_by = None

    await task.save(db)
    return task


@router.delete(
    "/{task_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.TASKS_DELETE))],
)
async def delete_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    task: TaskDep,
) -> None:
    """Delete a task."""
    await task.delete(db)


@router.post(
    "/{task_id}/complete",
    response_model=TaskRead,
    dependencies=[Depends(require_permission(PERMISSIONS.TASKS_EDIT))],
)
async def complete_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    task: TaskDep,
) -> Any:
    """Mark a task as complete."""
    task.status = TaskStatus.done
    task.completed_at = datetime.now(UTC)
    task.completed_by = current_user.id
    await task.save(db)
    return task
