"""Task schemas — re-exported from fleetmule-core, with the request shapes bounded here.

The dispute-stamp fields moved to core's ``TaskRead`` in v0.52.3 (core#272,
option (b) of the one-home decision on the api#522 review), so the local
subclass this module used to carry is gone. Everything else here is a pure
re-export; add api-only shapes only where they genuinely diverge from core, as
:data:`TaskCreateRequest` and the bounded update and subtask shapes do.
"""

from typing import Annotated

from fleetmule_core.schemas.task import (  # noqa: F401
    AuditLogRead,
    SubtaskRead,
    SubtaskReorderRequest,
    TaskAttachmentPresignRequest,
    TaskAttachmentRead,
    TaskAttachmentRecordRequest,
    TaskBulkStatusRequest,
    TaskBulkStatusResponse,
    TaskCreate,
    TaskDetailRead,
    TaskRead,
)
from fleetmule_core.schemas.task import SubtaskCreate as _CoreSubtaskCreate
from fleetmule_core.schemas.task import SubtaskUpdate as _CoreSubtaskUpdate
from fleetmule_core.schemas.task import TaskUpdate as _CoreTaskUpdate
from pydantic import BaseModel, StringConstraints, create_model, field_validator

#: A task or subtask title as its column holds it — ``VARCHAR(500) NOT NULL`` —
#: stripped first, so blank is empty. Core's schemas leave titles unbounded and
#: this repo runs core at a pinned release, so the bound lives here: an empty
#: title was stored, and one over 500 characters was a 500 on PostgreSQL.
TaskTitle = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
#: ``tasks.module`` is ``VARCHAR(50) NOT NULL``.
TaskModule = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)
]


def _refuse_null(value: object) -> object:
    """Refuse an explicit ``null`` for a field whose column is NOT NULL.

    A field validator runs only on a value the request sent, so leaving the
    field out still means "unchanged"; sending ``null`` was an IntegrityError
    and a 500.
    """
    if value is None:
        raise ValueError("may not be null")
    return value


class TaskUpdate(_CoreTaskUpdate):
    title: TaskTitle | None = None
    module: TaskModule | None = None

    _not_null = field_validator(
        "title", "priority", "status", "assignee_ids", "module"
    )(_refuse_null)


class SubtaskCreate(_CoreSubtaskCreate):
    title: TaskTitle


class SubtaskUpdate(_CoreSubtaskUpdate):
    title: TaskTitle | None = None

    _not_null = field_validator("title", "is_completed")(_refuse_null)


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
#:
#: ``title`` and ``module`` take this module's bounded types in place of
#: core's plain ``str``.
_REQUEST_TYPES = {"title": TaskTitle, "module": TaskModule}
TaskCreateRequest = create_model(
    "TaskCreateRequest",
    **{
        name: (_REQUEST_TYPES.get(name, field.annotation), field)
        for name, field in TaskCreate.model_fields.items()
        if name not in TASK_PROVENANCE_FIELDS
    },
)


class FormerAssigneeRead(BaseModel):
    """Someone still assigned open tasks who is no longer an active member.

    ``name`` is ``None`` when the user row itself is gone.
    """

    id: int
    name: str | None
