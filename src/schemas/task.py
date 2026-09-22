"""Task schemas — re-exported from fleetmule-core, with one request shape of its own.

The dispute-stamp fields moved to core's ``TaskRead`` in v0.52.3 (core#272,
option (b) of the one-home decision on the api#522 review), so the local
subclass this module used to carry is gone. Everything else here is a pure
re-export; add api-only shapes only where they genuinely diverge from core, as
:data:`TaskCreateRequest` does.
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
from pydantic import create_model

#: Where a task came from. The code that creates a task records it — the
#: conversation task service, the agent sweeps — and a request never may: taken
#: from a body, a person's task could be filed as the agent's, which Molly's
#: activity feed then reports as her work, or hold an ``ai_dedup_key`` the agent
#: task sweep needs for its own.
TASK_PROVENANCE_FIELDS = frozenset(
    {"created_source", "source_conversation_id", "source_message_id", "ai_dedup_key"}
)

#: ``TaskCreate`` as a request sends it: every field but the provenance ones,
#: which take the model's defaults — a person's task, from no conversation.
#: Derived rather than restated, so a field core adds is accepted here as well.
#:
#: ``create_model`` with no ``__base__`` produces a plain ``BaseModel``, so
#: **only fields cross over**. A ``@field_validator``, ``@model_validator``,
#: serializer or computed field added to core's ``TaskCreate`` would be dropped
#: here silently, and so is its ``model_config`` — including
#: ``from_attributes``, which a request schema parsed from JSON does not need.
#: Inheriting instead is not the answer: the point is to *remove* the
#: provenance fields, which subclassing cannot do.
#:
#: So the assumption is pinned rather than enforced —
#: ``test_the_request_schema_offers_everything_but_provenance`` fails if core's
#: ``TaskCreate`` ever grows any of it, which is the signal to come back here.
TaskCreateRequest = create_model(
    "TaskCreateRequest",
    **{
        name: (field.annotation, field)
        for name, field in TaskCreate.model_fields.items()
        if name not in TASK_PROVENANCE_FIELDS
    },
)
