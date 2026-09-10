"""Task schemas — re-exported from fleetmule-core.

The dispute-stamp fields moved to core's ``TaskRead`` in v0.52.3 (core#272,
option (b) of the one-home decision on the api#522 review), so the local
subclass this module used to carry is gone. Everything here is a pure
re-export; add api-only shapes back only if they genuinely diverge from core.
"""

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
    TaskDetailRead,
    TaskRead,
    TaskUpdate,
)
