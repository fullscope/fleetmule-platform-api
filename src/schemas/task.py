"""Task schemas — re-exported from fleetmule-core, with list/detail extras."""

from datetime import date, datetime

from fleetmule_core.models.dispute import DisputeStatus
from fleetmule_core.schemas.task import (  # noqa: F401
    AuditLogRead,
    SubtaskCreate,
    SubtaskRead,
    SubtaskReorderRequest,
    SubtaskUpdate,
    TaskAttachmentPresignRequest,
    TaskAttachmentRead,
    TaskAttachmentRecordRequest,
    TaskBulkStatusRequest,
    TaskBulkStatusResponse,
    TaskCreate,
    TaskUpdate,
)
from fleetmule_core.schemas.task import (
    TaskRead as _CoreTaskRead,
)


class TaskRead(_CoreTaskRead):
    """Task list/read payload with optional dispute stamp (link-and-stamp)."""

    dispute_status: DisputeStatus | None = None
    dispute_opened_at: datetime | None = None
    dispute_due_date: date | None = None
    dispute_lawyer_name: str | None = None


class TaskDetailRead(TaskRead):
    attachments: list[TaskAttachmentRead] = []
    subtasks: list[SubtaskRead] = []
