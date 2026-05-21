import re
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.task_attachment import TaskAttachment
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.services import audit_service, notification_service
from sqlalchemy import or_
from sqlalchemy.orm import selectinload
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    TaskAttachmentDep,
    TaskDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.document import _ALLOWED_CONTENT_TYPES
from src.schemas.task import (
    AuditLogRead,
    TaskAttachmentPresignRequest,
    TaskAttachmentRead,
    TaskAttachmentRecordRequest,
    TaskCreate,
    TaskDetailRead,
    TaskRead,
    TaskUpdate,
)
from src.utils.filenames import sanitize_filename

logger = structlog.get_logger(__name__)

router = APIRouter()


async def _ensure_task_visible(
    db: AsyncSessionDep,
    task: Task,
    current_user: CurrentUser,
    client_id: int,
) -> None:
    """Raise 404 if non-admin user is neither creator nor assignee of the task."""
    is_task_admin = await has_carrier_permission(
        db, current_user, client_id, "tasks.delete"
    )
    if (
        not is_task_admin
        and task.created_by != current_user.id
        and task.assignee_id != current_user.id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Task not found"
        )


@router.get(
    "/",
    response_model=FleetPage[TaskRead],
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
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

    # Admin users (carrier_owner/carrier_admin) see all tasks;
    # regular users only see tasks they created or are assigned to.
    is_task_admin = await has_carrier_permission(
        db, current_user, client.id, "tasks.delete"
    )
    if not is_task_admin:
        stmt = stmt.where(
            or_(
                Task.created_by == current_user.id,
                Task.assignee_id == current_user.id,
            )
        )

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
    dependencies=[Depends(require_carrier_permission("tasks.create"))],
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

    await audit_service.record(
        db,
        actor=current_user,
        action="task.created",
        target_type="task",
        target_id=task.id,
        metadata={
            "title": task.title,
            "priority": task.priority.value,
            "status": task.status.value,
            "module": task.module,
        },
    )

    # Notify the assignee (if set and not self-assigning).
    # Wrapped in try/except: notification is a side-effect and must not abort task creation.
    if task.assignee_id and task.assignee_id != current_user.id:
        assigner_name = f"{current_user.first_name} {current_user.last_name}".strip()
        try:
            await notification_service.notify_task_assigned(
                client_id=client.id,
                task_id=task.id,
                task_title=task.title,
                assignee_id=task.assignee_id,
                assigner_name=assigner_name or current_user.email,
                db=db,
            )
        except Exception:
            logger.exception("notify_task_assigned_failed", task_id=task.id)

    await db.commit()

    return task


@router.get(
    "/{task_id}",
    response_model=TaskDetailRead,
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
)
async def get_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> Any:
    """Get task detail with attachments."""
    # Enforce ownership visibility: non-admins can only see tasks they created or are assigned to.
    await _ensure_task_visible(db, task, current_user, client.id)

    stmt = (
        select(Task).where(Task.id == task.id).options(selectinload(Task.attachments))
    )
    result = await db.exec(stmt)
    return result.one()


@router.put(
    "/{task_id}",
    response_model=TaskRead,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
)
async def update_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task_in: TaskUpdate,
    task: TaskDep,
) -> Any:
    """Update a task."""
    update_data = task_in.model_dump(exclude_unset=True)

    is_creator = task.created_by == current_user.id
    is_task_admin = await has_carrier_permission(
        db, current_user, client.id, "tasks.delete"
    )
    if not is_creator and not is_task_admin and "assignee_id" in update_data:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the task creator can reassign this task",
        )

    # Build changes diff BEFORE applying updates
    changes: dict[str, Any] = {}
    for field, new_value in update_data.items():
        old_value = getattr(task, field)
        old_str = old_value.value if hasattr(old_value, "value") else old_value
        new_str = new_value.value if hasattr(new_value, "value") else new_value
        if str(old_str) != str(new_str):
            changes[field] = {"before": old_str, "after": new_str}

    for field, value in update_data.items():
        setattr(task, field, value)

    # Guard status transitions: sync completion metadata
    _just_completed = False
    new_status = update_data.get("status")
    if new_status is not None:
        if new_status == TaskStatus.done and task.completed_at is None:
            task.completed_at = datetime.now(UTC)
            task.completed_by = current_user.id
            _just_completed = True
        elif new_status != TaskStatus.done:
            task.completed_at = None
            task.completed_by = None

    await task.save(db)

    if changes:
        await audit_service.record(
            db,
            actor=current_user,
            action="task.updated",
            target_type="task",
            target_id=task.id,
            metadata={"changes": changes},
        )

    # Notify the new assignee if assignee_id changed to a different user.
    # Wrapped in try/except: notification is a side-effect and must not abort task update.
    if (
        "assignee_id" in changes
        and task.assignee_id
        and task.assignee_id != current_user.id
    ):
        assigner_name = f"{current_user.first_name} {current_user.last_name}".strip()
        try:
            await notification_service.notify_task_assigned(
                client_id=client.id,
                task_id=task.id,
                task_title=task.title,
                assignee_id=task.assignee_id,
                assigner_name=assigner_name or current_user.email,
                db=db,
            )
        except Exception:
            logger.exception("notify_task_assigned_failed", task_id=task.id)

    # --- Notification: Task Completed (on first transition to done) ---
    if _just_completed:
        try:
            from fleetmule_core.services.notification_service import (
                notify_task_completed,
            )

            _completer_name = (
                f"{current_user.first_name} {current_user.last_name or ''}".strip()
                or current_user.email
            )
            await notify_task_completed(
                client_id=task.client_id,
                task_id=task.id,
                task_title=task.title,
                completed_by_name=_completer_name,
                db=db,
            )
        except Exception:
            logger.exception("task_completed_notification_failed", task_id=task.id)

    if changes:
        await db.commit()

    return task


@router.delete(
    "/{task_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
)
async def delete_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> None:
    """Delete a task."""
    is_task_admin = await has_carrier_permission(
        db, current_user, client.id, "tasks.delete"
    )
    if task.created_by != current_user.id and not is_task_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the task creator can delete this task",
        )
    title = task.title
    task_id = task.id
    await audit_service.record(
        db,
        actor=current_user,
        action="task.deleted",
        target_type="task",
        target_id=task_id,
        metadata={"title": title},
    )
    # Use db.delete + single commit to keep audit + delete atomic
    # (CRUDMixin.delete commits internally, which would split the transaction)
    await db.delete(task)
    await db.commit()


@router.post(
    "/{task_id}/complete",
    response_model=TaskRead,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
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

    await audit_service.record(
        db,
        actor=current_user,
        action="task.completed",
        target_type="task",
        target_id=task.id,
    )

    # --- Notification: Task Completed ---
    try:
        from fleetmule_core.services.notification_service import notify_task_completed

        _completer_name = (
            f"{current_user.first_name} {current_user.last_name or ''}".strip()
            or current_user.email
        )
        await notify_task_completed(
            client_id=task.client_id,
            task_id=task.id,
            task_title=task.title,
            completed_by_name=_completer_name,
            db=db,
        )
    except Exception:
        logger.exception("task_completed_notification_failed", task_id=task.id)

    await db.commit()

    return task


# ---------------------------------------------------------------------------
# Attachments
# ---------------------------------------------------------------------------


@router.post(
    "/{task_id}/attachments/upload",
    response_model=TaskAttachmentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
)
async def upload_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    file: UploadFile,
) -> Any:
    """Upload a file attachment to a task (server-side, max 25MB)."""
    await _ensure_task_visible(db, task, current_user, client.id)
    if file.size and file.size > 25 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File too large (max 25MB)",
        )

    content_type = file.content_type or "application/octet-stream"
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(file.filename or "attachment")
    uid = uuid.uuid4().hex[:12]
    s3_key = f"clients/{client.id}/tasks/{task.id}/attachments/{uid}/{safe_name}"

    content = await file.read()

    # Size check using actual content (file.size may be absent)
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File too large (max 25MB)",
        )

    s3 = get_s3_service()
    success = s3.upload_file(content, s3_key, content_type)
    if not success:
        logger.error(
            "task_attachment_upload_failed",
            task_id=task.id,
            s3_key=s3_key,
            size_bytes=len(content),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )

    attachment = TaskAttachment(
        task_id=task.id,
        client_id=client.id,
        s3_key=s3_key,
        filename=safe_name,
        mime_type=content_type,
        size_bytes=len(content),
        uploaded_by_id=current_user.id,
    )
    await attachment.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="task.attachment_added",
        target_type="task",
        target_id=task.id,
        metadata={
            "filename": safe_name,
            "mime_type": content_type,
            "size_bytes": len(content),
        },
    )
    await db.commit()

    return attachment


@router.post(
    "/{task_id}/attachments/presign",
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
)
async def presign_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    body: TaskAttachmentPresignRequest,
) -> Any:
    """Generate a presigned S3 URL for browser-direct upload."""
    await _ensure_task_visible(db, task, current_user, client.id)
    if body.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(body.filename)
    uid = uuid.uuid4().hex[:12]
    s3_key = f"clients/{client.id}/tasks/{task.id}/attachments/{uid}/{safe_name}"

    s3 = get_s3_service()
    result = s3.generate_presigned_url(s3_key, body.content_type)
    if not result:
        logger.error(
            "task_attachment_presign_failed",
            task_id=task.id,
            s3_key=s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate presigned URL",
        )

    # generate_presigned_url returns dict with "url" and "fields" keys
    return {
        "upload_url": result["url"],
        "fields": result["fields"],
        "key": s3_key,
        "filename": safe_name,
    }


@router.post(
    "/{task_id}/attachments",
    response_model=TaskAttachmentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
)
async def record_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    body: TaskAttachmentRecordRequest,
) -> Any:
    """Record an attachment after a presigned upload completes."""
    await _ensure_task_visible(db, task, current_user, client.id)
    expected_prefix = f"clients/{client.id}/tasks/{task.id}/attachments/"
    if not body.s3_key.startswith(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key — must match the presigned upload path",
        )

    # Sanitize the key to prevent path-traversal (e.g. "../../secret.pdf").
    # Expected format: {prefix}{uid}/{filename} — extract uid + filename,
    # sanitize the filename, and rebuild a canonical key.
    raw_key_suffix = body.s3_key[len(expected_prefix) :]
    parts = raw_key_suffix.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key format — expected {prefix}{uid}/{filename}",
        )
    uid_segment = parts[0]
    # uid must be a hex string (generated by uuid4().hex[:12]) — reject
    # traversal tokens like ".." or any non-hex characters.
    if not re.fullmatch(r"[a-f0-9]{8,32}", uid_segment):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key format — uid segment is not valid",
        )
    raw_filename = parts[1]
    safe_key_name = sanitize_filename(raw_filename)
    canonical_s3_key = f"{expected_prefix}{uid_segment}/{safe_key_name}"

    if body.mime_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(body.filename)

    attachment = TaskAttachment(
        task_id=task.id,
        client_id=client.id,
        s3_key=canonical_s3_key,
        filename=safe_name,
        mime_type=body.mime_type,
        size_bytes=body.size_bytes,
        uploaded_by_id=current_user.id,
    )
    await attachment.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="task.attachment_added",
        target_type="task",
        target_id=task.id,
        metadata={
            "filename": safe_name,
            "mime_type": body.mime_type,
            "size_bytes": body.size_bytes,
        },
    )
    await db.commit()

    return attachment


@router.get(
    "/{task_id}/attachments/{attachment_id}/download",
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
)
async def download_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    attachment: TaskAttachmentDep,
    disposition: str = "attachment",
) -> Any:
    """Get a presigned download URL for a task attachment."""
    await _ensure_task_visible(db, task, current_user, client.id)
    s3 = get_s3_service()
    url = s3.get_presigned_download_url(
        attachment.s3_key,
        filename=attachment.filename,
        content_type=attachment.mime_type,
        disposition=disposition,
    )
    if url is None:
        logger.error(
            "task_attachment_download_url_failed",
            attachment_id=attachment.id,
            s3_key=attachment.s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate download URL",
        )
    return {"url": url}


@router.delete(
    "/{task_id}/attachments/{attachment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
)
async def delete_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    attachment: TaskAttachmentDep,
) -> None:
    """Delete a task attachment (DB record only; S3 object retained)."""
    await _ensure_task_visible(db, task, current_user, client.id)
    filename = attachment.filename
    await audit_service.record(
        db,
        actor=current_user,
        action="task.attachment_removed",
        target_type="task",
        target_id=task.id,
        metadata={"filename": filename},
    )
    # Use db.delete + single commit to keep audit + delete atomic
    # (CRUDMixin.delete commits internally, which would split the transaction)
    await db.delete(attachment)
    await db.commit()


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


@router.get(
    "/{task_id}/history",
    response_model=list[AuditLogRead],
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
)
async def get_task_history(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> Any:
    """Get audit trail for a task."""
    await _ensure_task_visible(db, task, current_user, client.id)
    return await audit_service.list_for_target(db, "task", task.id)
