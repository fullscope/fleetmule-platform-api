"""Corrective actions on FMCSA records, the audit-readiness report, crash DataQs.

Mounted under ``/api/v1/carriers/{client_id}/compliance`` beside the dispute
routes, and only when the ``fleetmule-core`` pin carries
``corrective_action_service`` (``CORRECTIVE_ACTIONS_IN_CORE`` in ``api.py``).

Two routers, split on the agent surface:

- ``router`` holds the reads and is tagged ``agent:compliance``, so Molly can
  say what was done about a crash and what is still owed for an audit.
- ``write_router`` holds every write and carries no ``agent:*`` tag. A
  corrective action is the safety director's record of their own review — what
  they found, who is responsible, whether it worked — so recording one is a
  person's decision for now, not a tool. Opening a crash DataQ lives here for
  the same reason. So does ``/crashes/reviews``, a read: it batches, for the
  web's crash table, what ``list_corrective_actions`` and ``list_disputes``
  already answer one crash at a time, and it is no tool of its own.

The rules (subject scoping, people, the follow-up task, the DataQ suggestion)
are core's; this module is HTTP, storage, and the response shapes.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from typing import Any, NoReturn

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.corrective_action import (
    OUTSTANDING_STATUSES,
    CorrectiveAction,
    CorrectiveActionDocument,
    CorrectiveActionEvent,
    CorrectiveActionStatus,
    CorrectiveActionSubjectType,
)
from fleetmule_core.models.fmcsa import FmcsaCrash
from fleetmule_core.models.user import User
from fleetmule_core.schemas.corrective_action import (
    CorrectiveActionCancelRequest,
    CorrectiveActionCompleteRequest,
    CorrectiveActionCreate,
    CorrectiveActionDetailRead,
    CorrectiveActionDocumentRead,
    CorrectiveActionEventRead,
    CorrectiveActionRead,
    CorrectiveActionUpdate,
    CrashReviewRead,
    SafetyReportRead,
)
from fleetmule_core.schemas.dispute import CrashDisputeCreate, DisputeRead
from fleetmule_core.services import (
    corrective_action_service,
    dispute_service,
    safety_report_service,
)
from fleetmule_core.utils.person_name import user_display_name
from sqlmodel import col, select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.pagination import (
    FleetPage,
    apply_sorting,
    paginate,
    sort_params_for,
)
from src.deps.rbac import has_carrier_permission, require_carrier_permission
from src.schemas.document import _ALLOWED_CONTENT_TYPES
from src.utils.filenames import resolve_content_type, sanitize_filename, storage_headers
from src.utils.uploads import read_upload

logger = structlog.get_logger(__name__)

_VIEW = "compliance.corrective_actions.view"
_MANAGE = "compliance.corrective_actions.manage"
_MAX_EVIDENCE_BYTES = 25 * 1024 * 1024  # 25 MB, as dispute documents
#: The longest report window a caller may ask for: the SMS window plus slack.
_MAX_REPORT_DAYS = 3 * 366

router = APIRouter()
write_router = APIRouter()

_SORT_COLUMNS = {
    "created_at": CorrectiveAction.created_at,
    "follow_up_date": CorrectiveAction.follow_up_date,
    "subject_date": CorrectiveAction.subject_date,
    "status": CorrectiveAction.status,
}
_SortParams = sort_params_for(_SORT_COLUMNS)


def _raise_for(exc: corrective_action_service.CorrectiveActionError) -> NoReturn:
    if isinstance(exc, corrective_action_service.SubjectNotFound):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, corrective_action_service.InvalidCorrectiveActionTransition):
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


async def _get_action_or_404(
    db: AsyncSessionDep, client_id: int, action_id: int
) -> CorrectiveAction:
    result = await db.exec(
        select(CorrectiveAction).where(
            CorrectiveAction.id == action_id,
            CorrectiveAction.client_id == client_id,
        )
    )
    action = result.one_or_none()
    if action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Corrective action not found",
        )
    return action


async def _read(db: AsyncSessionDep, action: CorrectiveAction) -> CorrectiveActionRead:
    [read] = await corrective_action_service.to_reads(db, [action])
    return read


async def _detail(
    db: AsyncSessionDep, action: CorrectiveAction
) -> CorrectiveActionDetailRead:
    base = await _read(db, action)
    events = list(
        (
            await db.exec(
                select(CorrectiveActionEvent)
                .where(CorrectiveActionEvent.corrective_action_id == action.id)
                .order_by(col(CorrectiveActionEvent.created_at).asc())
            )
        ).all()
    )
    documents = list(
        (
            await db.exec(
                select(CorrectiveActionDocument)
                .where(CorrectiveActionDocument.corrective_action_id == action.id)
                .order_by(col(CorrectiveActionDocument.created_at).desc())
            )
        ).all()
    )
    actor_ids = {e.actor_user_id for e in events if e.actor_user_id is not None}
    actors: dict[int, str] = {}
    if actor_ids:
        users = (await db.exec(select(User).where(col(User.id).in_(actor_ids)))).all()
        actors = {u.id: user_display_name(u) for u in users}
    task = await corrective_action_service.find_follow_up_task(db, action)

    event_reads = []
    for e in events:
        read = CorrectiveActionEventRead.model_validate(e, from_attributes=True)
        read.actor_name = actors.get(e.actor_user_id) if e.actor_user_id else None
        event_reads.append(read)
    return CorrectiveActionDetailRead(
        **base.model_dump(),
        events=event_reads,
        documents=[
            CorrectiveActionDocumentRead.model_validate(d, from_attributes=True)
            for d in documents
        ],
        follow_up_task_id=task.id if task else None,
    )


# ---------------------------------------------------------------------------
# Reads (agent:compliance)
# ---------------------------------------------------------------------------


@router.get(
    "/corrective-actions",
    response_model=FleetPage[CorrectiveActionRead],
    dependencies=[Depends(require_carrier_permission(_VIEW))],
    operation_id="list_corrective_actions",
    openapi_extra=agent_brief(
        "Lists corrective actions recorded on FMCSA crashes, inspections and violations: review, action, who, follow-up, status. Totals for an audit: get_safety_report.",
        params={
            "subject_type": "Only actions about this kind of record: crash, inspection or violation.",
            "crash_id": "Only actions about this crash; find it with get_crashes.",
            "inspection_id": "Only actions about this inspection or one of its violations; find it with get_inspections.",
            "violation_id": "Only actions about this violation; find it with get_inspection_violations.",
            "driver_id": "Only actions naming this driver.",
            "status_filter": "Only actions in this status: open, in_progress, completed or cancelled.",
            "outstanding": "True for open and in-progress actions only (work still owed).",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_corrective_actions(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: _SortParams = Depends(),
    subject_type: CorrectiveActionSubjectType | None = None,
    crash_id: int | None = None,
    inspection_id: int | None = None,
    violation_id: int | None = None,
    driver_id: int | None = None,
    status_filter: CorrectiveActionStatus | None = None,
    outstanding: bool | None = None,
) -> Any:
    stmt = select(CorrectiveAction).where(CorrectiveAction.client_id == client.id)
    if subject_type is not None:
        stmt = stmt.where(CorrectiveAction.subject_type == subject_type)
    if crash_id is not None:
        stmt = stmt.where(CorrectiveAction.crash_id == crash_id)
    if inspection_id is not None:
        stmt = stmt.where(CorrectiveAction.inspection_id == inspection_id)
    if violation_id is not None:
        stmt = stmt.where(CorrectiveAction.violation_id == violation_id)
    if driver_id is not None:
        stmt = stmt.where(CorrectiveAction.driver_id == driver_id)
    if status_filter is not None:
        stmt = stmt.where(CorrectiveAction.status == status_filter)
    if outstanding is True:
        stmt = stmt.where(col(CorrectiveAction.status).in_(OUTSTANDING_STATUSES))
    elif outstanding is False:
        stmt = stmt.where(col(CorrectiveAction.status).not_in(OUTSTANDING_STATUSES))
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns=_SORT_COLUMNS,
        default_column=CorrectiveAction.created_at,
        nulls_last=frozenset({"follow_up_date", "subject_date"}),
    )

    async def transform(items: list[CorrectiveAction]) -> list[CorrectiveActionRead]:
        return await corrective_action_service.to_reads(db, list(items))

    return await paginate(db, stmt, transformer=transform)


@router.get(
    "/corrective-actions/{action_id}",
    response_model=CorrectiveActionDetailRead,
    dependencies=[Depends(require_carrier_permission(_VIEW))],
    operation_id="get_corrective_action",
    openapi_extra=agent_brief(
        "One corrective action in full: review, action, responsible person, follow-up, outcome, evidence files and history. Many at once: list_corrective_actions.",
        params={
            "action_id": "Id of the corrective action; find it with list_corrective_actions.",
        },
    ),
)
async def get_corrective_action(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
) -> Any:
    action = await _get_action_or_404(db, client.id, action_id)
    return await _detail(db, action)


@router.get(
    "/corrective-actions/{action_id}/documents/{document_id}/download",
    dependencies=[Depends(require_carrier_permission(_VIEW))],
    operation_id="download_corrective_action_document",
    openapi_extra=agent_brief(
        "Returns a temporary download link for one evidence file of a corrective action. Read-only; the link expires. Files: get_corrective_action.",
        params={
            "action_id": "Id of the corrective action; find it with list_corrective_actions.",
            "document_id": "Id of the evidence file; listed by get_corrective_action.",
            "disposition": "'attachment' (default, downloads the file) or 'inline' (opens in the browser).",
        },
    ),
)
async def download_corrective_action_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
    document_id: int,
    disposition: str = Query("attachment", pattern="^(attachment|inline)$"),
) -> Any:
    action = await _get_action_or_404(db, client.id, action_id)
    doc = (
        await db.exec(
            select(CorrectiveActionDocument).where(
                CorrectiveActionDocument.id == document_id,
                CorrectiveActionDocument.corrective_action_id == action.id,
            )
        )
    ).one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    url = get_s3_service().get_presigned_download_url(
        doc.s3_key,
        filename=doc.filename,
        content_type=doc.mime_type,
        disposition=disposition,
    )
    if url is None:
        logger.error(
            "corrective_action_document_download_url_failed",
            document_id=document_id,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate download URL",
        )
    return {"url": url}


@router.get(
    "/safety-report",
    response_model=SafetyReportRead,
    dependencies=[Depends(require_carrier_permission(_VIEW))],
    operation_id="get_safety_report",
    openapi_extra=agent_brief(
        "Audit-readiness report for a period: top violations, corrective actions completed/outstanding/overdue, and crashes or inspections with no action yet.",
        params={
            "period_start": "First day of the period, ISO date YYYY-MM-DD (default: 12 months before period_end).",
            "period_end": "Last day of the period, ISO date YYYY-MM-DD (default: today).",
        },
    ),
)
async def get_safety_report(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    period_start: date | None = None,
    period_end: date | None = None,
) -> Any:
    today = datetime.now(UTC).date()
    end = period_end or today
    start = period_start or (end - timedelta(days=365))
    if start > end:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="period_start must be on or before period_end",
        )
    if (end - start).days > _MAX_REPORT_DAYS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The period can be at most three years",
        )
    return await safety_report_service.build_safety_report(
        db,
        client_id=client.id,
        period_start=start,
        period_end=end,
        dot_number=client.usdot_number or None,
        today=today,
    )


# ---------------------------------------------------------------------------
# Writes (untagged — see the module docstring)
# ---------------------------------------------------------------------------


@write_router.post(
    "/corrective-actions",
    response_model=CorrectiveActionRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission(_MANAGE))],
    operation_id="create_corrective_action",
)
async def create_corrective_action(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: CorrectiveActionCreate,
) -> Any:
    """Record the safety review and corrective action on a crash, inspection or
    violation. A person (reviewer, responsible) is a member's user id or a typed
    email; a follow-up date opens a task for the responsible person."""
    try:
        action = await corrective_action_service.create_corrective_action(
            db, client_id=client.id, actor=current_user, data=body
        )
    except corrective_action_service.CorrectiveActionError as exc:
        _raise_for(exc)
    return await _read(db, action)


@write_router.patch(
    "/corrective-actions/{action_id}",
    response_model=CorrectiveActionRead,
    dependencies=[Depends(require_carrier_permission(_MANAGE))],
    operation_id="update_corrective_action",
)
async def update_corrective_action(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
    body: CorrectiveActionUpdate,
) -> Any:
    """Change the fields sent (``null`` clears one). 409 once completed or
    cancelled."""
    action = await _get_action_or_404(db, client.id, action_id)
    try:
        action = await corrective_action_service.update_corrective_action(
            db, action=action, actor=current_user, data=body
        )
    except corrective_action_service.CorrectiveActionError as exc:
        _raise_for(exc)
    return await _read(db, action)


@write_router.post(
    "/corrective-actions/{action_id}/complete",
    response_model=CorrectiveActionRead,
    dependencies=[Depends(require_carrier_permission(_MANAGE))],
    operation_id="complete_corrective_action",
)
async def complete_corrective_action(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
    body: CorrectiveActionCompleteRequest,
) -> Any:
    """Close out with an outcome. ``not_effective`` keeps the action outstanding
    and moves its follow-up to ``next_follow_up_date``."""
    action = await _get_action_or_404(db, client.id, action_id)
    try:
        action = await corrective_action_service.complete_corrective_action(
            db, action=action, actor=current_user, request=body
        )
    except corrective_action_service.CorrectiveActionError as exc:
        _raise_for(exc)
    return await _read(db, action)


@write_router.post(
    "/corrective-actions/{action_id}/cancel",
    response_model=CorrectiveActionRead,
    dependencies=[Depends(require_carrier_permission(_MANAGE))],
    operation_id="cancel_corrective_action",
)
async def cancel_corrective_action(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
    body: CorrectiveActionCancelRequest,
) -> Any:
    """Cancel (kept in the history; the record counts as needing an action
    again)."""
    action = await _get_action_or_404(db, client.id, action_id)
    try:
        action = await corrective_action_service.cancel_corrective_action(
            db, action=action, actor=current_user, reason=body.reason
        )
    except corrective_action_service.CorrectiveActionError as exc:
        _raise_for(exc)
    return await _read(db, action)


@write_router.post(
    "/corrective-actions/{action_id}/dismiss-dataq",
    response_model=CorrectiveActionRead,
    dependencies=[Depends(require_carrier_permission(_MANAGE))],
    operation_id="dismiss_corrective_action_dataq",
)
async def dismiss_corrective_action_dataq(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
) -> Any:
    """ "Not now" on the DataQ suggestion: it is not offered again for this
    action."""
    action = await _get_action_or_404(db, client.id, action_id)
    action = await corrective_action_service.dismiss_dataq_suggestion(
        db, action=action, actor=current_user
    )
    return await _read(db, action)


@write_router.post(
    "/corrective-actions/{action_id}/documents/upload",
    response_model=CorrectiveActionDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission(_MANAGE))],
    operation_id="upload_corrective_action_document",
)
async def upload_corrective_action_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    action_id: int,
    file: UploadFile = File(...),
) -> Any:
    """Attach an evidence file (max 25 MB), stored server-side."""
    action = await _get_action_or_404(db, client.id, action_id)
    # Read before the upload: a failed write below expires the ORM objects.
    client_id, action_pk = client.id, action.id

    content = await read_upload(file, max_bytes=_MAX_EVIDENCE_BYTES)
    content_type = resolve_content_type(
        content, file.content_type or "application/octet-stream", file.filename
    )
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported file type"
        )
    safe_name = sanitize_filename(file.filename or "")
    s3_key = (
        f"clients/{client_id}/corrective-actions/{action_pk}/documents/"
        f"{uuid.uuid4().hex[:12]}/{safe_name}"
    )
    storage_type, storage_disposition = storage_headers(content_type)
    if not get_s3_service().upload_file(
        file_content=content,
        object_name=s3_key,
        content_type=storage_type,
        content_disposition=storage_disposition,
    ):
        logger.error(
            "corrective_action_document_upload_failed",
            corrective_action_id=action_pk,
            s3_key=s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )
    return await corrective_action_service.add_document(
        db,
        action=action,
        actor=current_user,
        s3_key=s3_key,
        filename=safe_name,
        mime_type=content_type,
        size_bytes=len(content),
    )


@write_router.get(
    "/crashes/reviews",
    response_model=list[CrashReviewRead],
    dependencies=[Depends(require_carrier_permission(_VIEW))],
    operation_id="list_crash_reviews",
)
async def list_crash_reviews(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    crash_id: list[int] = Query(
        default=[],
        max_length=corrective_action_service.CRASH_REVIEW_LIMIT,
    ),
) -> Any:
    """Each crash's corrective actions and DataQ request, for a table page.

    Repeat ``crash_id`` for each row. The request is left out for a reader
    without ``compliance.disputes.view``, the permission ``list_disputes``
    asks for.
    """
    return await corrective_action_service.crash_reviews(
        db,
        client_id=client.id,
        crash_ids=crash_id,
        include_disputes=await has_carrier_permission(
            db, current_user, client.id, "compliance.disputes.view"
        ),
    )


@write_router.post(
    "/crashes/{crash_id}/disputes",
    response_model=DisputeRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="open_crash_dispute",
)
async def open_crash_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    crash_id: int,
    body: CrashDisputeCreate,
) -> Any:
    """Open a DataQ request about a crash in Fleetmule (it does not file with
    FMCSA). ``corrective_action_id`` copies that action's evidence onto it."""
    crash = await db.get(FmcsaCrash, crash_id)
    if crash is None or crash.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Crash not found"
        )

    evidence: list[CorrectiveActionDocument] = []
    if body.corrective_action_id is not None:
        action = await _get_action_or_404(db, client.id, body.corrective_action_id)
        if action.crash_id != crash.id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="That corrective action is about a different record",
            )
        evidence = list(
            (
                await db.exec(
                    select(CorrectiveActionDocument).where(
                        CorrectiveActionDocument.corrective_action_id == action.id
                    )
                )
            ).all()
        )

    client_id = client.id
    try:
        dispute = await dispute_service.open_crash_dispute(
            db,
            client_id=client_id,
            crash=crash,
            actor=current_user,
            request_type=body.request_type,
            summary=body.summary,
            initial_note=body.initial_note,
            due_date=body.due_date,
        )
    except dispute_service.DisputeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # A copy, not a shared key: deleting the file from one record must not take
    # it from the other. A copy that fails is logged and skipped; the request is
    # already open and the file is still on the corrective action.
    s3 = get_s3_service()
    for doc in evidence:
        dest = (
            f"clients/{client_id}/disputes/{dispute.id}/documents/"
            f"{uuid.uuid4().hex[:12]}/{doc.filename}"
        )
        if not s3.copy_object(doc.s3_key, dest):
            logger.warning(
                "crash_dispute_evidence_copy_failed",
                dispute_id=dispute.id,
                corrective_action_document_id=doc.id,
            )
            continue
        await dispute_service.add_document(
            db,
            dispute=dispute,
            actor=current_user,
            s3_key=dest,
            filename=doc.filename,
            mime_type=doc.mime_type,
            size_bytes=doc.size_bytes,
        )
    await db.refresh(dispute)
    return DisputeRead.model_validate(dispute, from_attributes=True)
