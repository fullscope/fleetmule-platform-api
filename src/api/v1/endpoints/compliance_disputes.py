"""Compliance dispute and lawyer endpoints.

Mounted under ``/api/v1/carriers/{client_id}/compliance`` alongside the
existing compliance routes. Covers:

- Lawyer contact CRUD
- Dispute lifecycle (open → update → escalate → resolve)
- Dispute documents (presign + record + list + download)
- Dispute event/audit trail
"""

import importlib.util
import uuid
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.dispute import (
    Dispute,
    DisputeDocument,
    DisputeEvent,
    DisputeStatus,
    Lawyer,
)
from fleetmule_core.models.fmcsa import FmcsaCrash, FmcsaInspection, FmcsaViolation
from fleetmule_core.schemas.dispute import (
    DisputeCreate,
    DisputeDetailRead,
    DisputeDocumentRead,
    DisputeEscalateRequest,
    DisputeEventRead,
    DisputeRead,
    DisputeResolveRequest,
    DisputeUpdate,
    FmcsaInspectionRead,
    FmcsaViolationRead,
    LawyerCreate,
    LawyerRead,
    LawyerUpdate,
)
from fleetmule_core.services import audit_service, dispute_service
from sqlalchemy import false
from sqlmodel import select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser, get_uc_dispatcher
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.document import _ALLOWED_CONTENT_TYPES
from src.services.dispute_lawyer_notification import (
    notify_lawyer_after_escalation,
)
from src.utils.filenames import (
    resolve_content_type,
    sanitize_filename,
    storage_headers,
)
from src.utils.uploads import read_upload

_MAX_DISPUTE_DOC_BYTES = 25 * 1024 * 1024  # 25 MB

#: A dispute can name a crash only from the fleetmule-core release carrying
#: corrective actions (``Dispute.crash_id``). At an older pin there are no crash
#: disputes, so the crash filter matches nothing and the detail has no crash.
_CRASH_DISPUTES_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.corrective_action_service")
    is not None
)
if _CRASH_DISPUTES_IN_CORE:
    from fleetmule_core.schemas.dispute import FmcsaCrashRead

logger = structlog.get_logger(__name__)


def _invalidate_basics_cache(client: Carrier) -> None:
    """Resolved disputes change the adjusted CSA view — drop the BASIC cache."""
    from src.api.v1.endpoints.compliance import invalidate_basics_cache

    invalidate_basics_cache(
        usdot_number=client.usdot_number,
        client_id=client.id,
    )


router = APIRouter()


# ---------------------------------------------------------------------------
# Lawyers
# ---------------------------------------------------------------------------


@router.get(
    "/lawyers",
    response_model=FleetPage[LawyerRead],
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
    operation_id="list_lawyers",
    openapi_extra=agent_brief(
        "Lists the carrier's lawyer contacts (name, firm, email, phone, active). Source of the lawyer_id escalate_dispute needs.",
        params={
            "is_active": "True for active lawyers only, false for deactivated only; omit for all.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_lawyers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    is_active: bool | None = None,
) -> Any:
    stmt = select(Lawyer).where(Lawyer.client_id == client.id)
    if is_active is not None:
        stmt = stmt.where(Lawyer.is_active == is_active)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Lawyer.created_at,
            "name": Lawyer.name,
        },
        default_column=Lawyer.created_at,
    )
    return await paginate(db, stmt)


@router.post(
    "/lawyers",
    response_model=LawyerRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.lawyers.manage"))],
    operation_id="create_lawyer",
    openapi_extra=agent_action(
        "other",
        brief="Adds a lawyer to the carrier's contacts for dispute escalation; sends nothing. Undo: update_lawyer with is_active=false or delete_lawyer. Not a driver or user.",
        params={
            "name": "Lawyer's full name.",
            "email": "Lawyer's email address. Required: escalate_dispute emails this address.",
            "firm": "Law firm name.",
            "phone": "Lawyer's phone number; if set, escalate_dispute also texts it. Include area code, e.g. '+15125550123'.",
            "bar_number": "State bar number.",
            "notes": "Free-text notes about the lawyer.",
            "is_active": "False hides the lawyer from escalation (default true).",
        },
    ),
)
async def create_lawyer(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    lawyer_in: LawyerCreate,
) -> Any:
    lawyer = Lawyer(client_id=client.id, **lawyer_in.model_dump())
    await lawyer.save(db)
    await audit_service.record(
        db,
        actor=current_user,
        action="lawyer.created",
        target_type="lawyer",
        target_id=lawyer.id,
        client_id=client.id,
        metadata={"name": lawyer.name, "email": lawyer.email},
    )
    return lawyer


async def _get_lawyer_or_404(
    db: AsyncSessionDep, client_id: int, lawyer_id: int
) -> Lawyer:
    result = await db.exec(
        select(Lawyer).where(Lawyer.id == lawyer_id, Lawyer.client_id == client_id)
    )
    lawyer = result.one_or_none()
    if lawyer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Lawyer not found"
        )
    return lawyer


@router.patch(
    "/lawyers/{lawyer_id}",
    response_model=LawyerRead,
    dependencies=[Depends(require_carrier_permission("compliance.lawyers.manage"))],
    operation_id="update_lawyer",
    openapi_extra=agent_action(
        "other",
        brief="Edits a lawyer contact's details or active flag; sends nothing. Only the fields sent change. Removing from use: delete_lawyer or is_active=false.",
        params={
            "lawyer_id": "Id of the lawyer; find it with list_lawyers.",
            "name": "Lawyer's full name.",
            "email": "Lawyer's email address; escalate_dispute emails it.",
            "firm": "Law firm name.",
            "phone": "Lawyer's phone number, e.g. '+15125550123'; if set, escalations also text it.",
            "bar_number": "State bar number.",
            "notes": "Free-text notes about the lawyer.",
            "is_active": "False deactivates the lawyer so they cannot be escalated to; true reactivates.",
        },
    ),
)
async def update_lawyer(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    lawyer_id: int,
    lawyer_in: LawyerUpdate,
) -> Any:
    lawyer = await _get_lawyer_or_404(db, client.id, lawyer_id)
    updates = lawyer_in.model_dump(exclude_unset=True)
    for k, v in updates.items():
        setattr(lawyer, k, v)
    await lawyer.save(db)
    await audit_service.record(
        db,
        actor=current_user,
        action="lawyer.updated",
        target_type="lawyer",
        target_id=lawyer.id,
        client_id=client.id,
        metadata={"fields": sorted(updates.keys())},
    )
    return lawyer


@router.delete(
    "/lawyers/{lawyer_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("compliance.lawyers.manage"))],
    operation_id="delete_lawyer",
    openapi_extra=agent_action(
        "delete_record",
        brief="Deactivates a lawyer (kept for past disputes, no longer offered for escalation); sends nothing. Undo: update_lawyer is_active=true. Confirm first.",
        params={"lawyer_id": "Id of the lawyer; list_lawyers."},
    ),
)
async def delete_lawyer(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    lawyer_id: int,
) -> None:
    lawyer = await _get_lawyer_or_404(db, client.id, lawyer_id)
    # Soft-delete via is_active to preserve historical dispute associations.
    lawyer.is_active = False
    await lawyer.save(db)
    await audit_service.record(
        db,
        actor=current_user,
        action="lawyer.deactivated",
        target_type="lawyer",
        target_id=lawyer.id,
        client_id=client.id,
    )


# ---------------------------------------------------------------------------
# Disputes
# ---------------------------------------------------------------------------


async def _get_dispute_or_404(
    db: AsyncSessionDep, client_id: int, dispute_id: int
) -> Dispute:
    result = await db.exec(
        select(Dispute).where(Dispute.id == dispute_id, Dispute.client_id == client_id)
    )
    dispute = result.one_or_none()
    if dispute is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Dispute not found"
        )
    return dispute


async def _get_violation_for_carrier(
    db: AsyncSessionDep, client_id: int, violation_id: int
) -> FmcsaViolation:
    result = await db.exec(
        select(FmcsaViolation)
        .join(FmcsaInspection, FmcsaViolation.inspection_id == FmcsaInspection.id)
        .where(
            FmcsaViolation.id == violation_id,
            FmcsaInspection.client_id == client_id,
        )
    )
    violation = result.one_or_none()
    if violation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Violation not found"
        )
    return violation


@router.get(
    "/disputes",
    response_model=FleetPage[DisputeRead],
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
    operation_id="list_disputes",
    openapi_extra=agent_brief(
        "Lists the carrier's violation and crash disputes (DataQs-style challenges tracked in Fleetmule), newest first, filterable. Details and history: get_dispute.",
        params={
            "status_filter": "Only disputes in this status: open, under_review, awaiting_response, escalated, resolved, rejected or withdrawn.",
            "violation_id": "Only disputes about this violation; find the id with get_violations.",
            "crash_id": "Only disputes about this crash; find the id with get_crashes.",
            "inspection_id": "Only disputes about violations of this inspection; find the id with get_inspections.",
            "lawyer_id": "Only disputes escalated to this lawyer; find the id with list_lawyers.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_disputes(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status_filter: DisputeStatus | None = None,
    violation_id: int | None = None,
    inspection_id: int | None = None,
    lawyer_id: int | None = None,
    crash_id: int | None = None,
) -> Any:
    stmt = select(Dispute).where(Dispute.client_id == client.id)
    if crash_id is not None:
        crash_column = getattr(Dispute, "crash_id", None)
        stmt = stmt.where(
            crash_column == crash_id if crash_column is not None else false()
        )
    if status_filter is not None:
        stmt = stmt.where(Dispute.status == status_filter)
    if violation_id is not None:
        stmt = stmt.where(Dispute.violation_id == violation_id)
    if inspection_id is not None:
        stmt = stmt.where(Dispute.inspection_id == inspection_id)
    if lawyer_id is not None:
        stmt = stmt.where(Dispute.lawyer_id == lawyer_id)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "opened_at": Dispute.opened_at,
            "created_at": Dispute.created_at,
            "status": Dispute.status,
            "due_date": Dispute.due_date,
        },
        default_column=Dispute.opened_at,
    )

    async def transform(items: list[Dispute]) -> list[DisputeRead]:
        if not items:
            return []
        # violation_id is nullable (ON DELETE SET NULL — see models/dispute.py)
        # so a violation pruned by a later sync doesn't orphan the dispute.
        violation_ids = {d.violation_id for d in items if d.violation_id is not None}
        violation_map: dict[int, tuple[str, int]] = {}
        if violation_ids:
            violations_result = await db.exec(
                select(
                    FmcsaViolation.id,
                    FmcsaViolation.violation_code,
                    FmcsaViolation.inspection_id,
                ).where(FmcsaViolation.id.in_(violation_ids))
            )
            violation_map = {
                v_id: (v_code, insp_id)
                for v_id, v_code, insp_id in violations_result.all()
            }

        inspection_ids = {insp_id for _, insp_id in violation_map.values()}
        inspection_map: dict[int, str] = {}
        if inspection_ids:
            inspections_result = await db.exec(
                select(FmcsaInspection.id, FmcsaInspection.report_number).where(
                    FmcsaInspection.id.in_(inspection_ids)
                )
            )
            inspection_map = dict(inspections_result.all())

        enriched: list[DisputeRead] = []
        for d in items:
            data = DisputeRead.model_validate(d, from_attributes=True).model_dump()
            v = violation_map.get(d.violation_id) if d.violation_id else None
            if v is not None:
                violation_code, inspection_id = v
                data["violation_code"] = violation_code
                data["inspection_id"] = inspection_id
                data["inspection_report_number"] = inspection_map.get(inspection_id)
            else:
                # Live violation/inspection is gone (or never existed on
                # this dispute) — fall back to the dispute's own snapshot
                # columns so the UI still has code + report number.
                data["violation_code"] = d.violation_code
                data["inspection_id"] = d.inspection_id
                data["inspection_report_number"] = d.inspection_report_number
            enriched.append(DisputeRead.model_validate(data))
        return enriched

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/violations/{violation_id}/disputes",
    response_model=DisputeRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="open_dispute",
    openapi_extra=agent_action(
        "other",
        brief="Opens a dispute record on one violation in Fleetmule; sends nothing and does NOT file with FMCSA. Lawyer hand-off: escalate_dispute. Close: resolve_dispute.",
        params={
            "violation_id": "Id of the violation to dispute; find it with get_violations or get_inspection_violations.",
            "summary": "Short statement of why the violation is wrong or what is challenged.",
            "initial_note": "First note stored in the dispute history.",
            "due_date": "Target date for the dispute, ISO format YYYY-MM-DD.",
        },
    ),
)
async def open_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    violation_id: int,
    body: DisputeCreate,
) -> Any:
    violation = await _get_violation_for_carrier(db, client.id, violation_id)
    dispute = await dispute_service.open_dispute(
        db,
        client_id=client.id,
        violation=violation,
        actor=current_user,
        summary=body.summary,
        initial_note=body.initial_note,
        due_date=body.due_date,
    )
    return dispute


@router.get(
    "/disputes/{dispute_id}",
    response_model=DisputeDetailRead,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
    operation_id="get_dispute",
    openapi_extra=agent_brief(
        "One dispute in full: status, resolution, lawyer, linked violation and inspection (or crash), event history and documents. Many at once: list_disputes.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
        },
    ),
)
async def get_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)

    events_result = await db.exec(
        select(DisputeEvent)
        .where(DisputeEvent.dispute_id == dispute.id)
        .order_by(DisputeEvent.created_at.asc())
    )
    events = list(events_result.all())

    docs_result = await db.exec(
        select(DisputeDocument)
        .where(DisputeDocument.dispute_id == dispute.id)
        .order_by(DisputeDocument.created_at.desc())
    )
    documents = list(docs_result.all())

    lawyer = None
    if dispute.lawyer_id is not None:
        lawyer_result = await db.exec(
            select(Lawyer).where(Lawyer.id == dispute.lawyer_id)
        )
        lawyer = lawyer_result.one_or_none()

    # violation_id is nullable (ON DELETE SET NULL) — a violation pruned by
    # a later sync doesn't orphan the dispute; fall back to the dispute's
    # own snapshot columns (already present via model_validate below).
    violation: FmcsaViolation | None = None
    if dispute.violation_id is not None:
        violation_result = await db.exec(
            select(FmcsaViolation).where(FmcsaViolation.id == dispute.violation_id)
        )
        violation = violation_result.one_or_none()

    inspection: FmcsaInspection | None = None
    if violation is not None:
        inspection_result = await db.exec(
            select(FmcsaInspection).where(
                FmcsaInspection.id == violation.inspection_id,
                FmcsaInspection.client_id == client.id,
            )
        )
        inspection = inspection_result.one_or_none()

    crash_extra: dict[str, Any] = {}
    crash_id = getattr(dispute, "crash_id", None)
    if _CRASH_DISPUTES_IN_CORE and crash_id is not None:
        crash = (
            await db.exec(
                select(FmcsaCrash).where(
                    FmcsaCrash.id == crash_id, FmcsaCrash.client_id == client.id
                )
            )
        ).one_or_none()
        crash_extra["crash"] = (
            FmcsaCrashRead.model_validate(crash, from_attributes=True)
            if crash
            else None
        )

    dispute_data = DisputeRead.model_validate(
        dispute, from_attributes=True
    ).model_dump()
    if violation is not None:
        dispute_data["violation_code"] = violation.violation_code
        dispute_data["inspection_id"] = violation.inspection_id
        if inspection is not None:
            dispute_data["inspection_report_number"] = inspection.report_number

    return DisputeDetailRead(
        **dispute_data,
        lawyer=LawyerRead.model_validate(lawyer, from_attributes=True)
        if lawyer
        else None,
        events=[
            DisputeEventRead.model_validate(e, from_attributes=True) for e in events
        ],
        documents=[
            DisputeDocumentRead.model_validate(d, from_attributes=True)
            for d in documents
        ],
        violation=FmcsaViolationRead.model_validate(violation, from_attributes=True)
        if violation
        else None,
        inspection=FmcsaInspectionRead.model_validate(inspection, from_attributes=True)
        if inspection
        else None,
        **crash_extra,
    )


@router.patch(
    "/disputes/{dispute_id}",
    response_model=DisputeRead,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="update_dispute",
    openapi_extra=agent_action(
        "other",
        brief="Edits a dispute's status, summary or due date, or adds a history note; sends nothing. Closing with an outcome: resolve_dispute. Lawyer: escalate_dispute.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
            "status": "New status: open, under_review, awaiting_response, escalated, resolved, rejected or withdrawn. Moving off resolved clears the recorded resolution.",
            "summary": "New summary text; replaces the old one.",
            "due_date": "New due date, ISO format YYYY-MM-DD.",
            "note": "Note stored in the dispute history (with the status change, if any).",
        },
    ),
)
async def update_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    body: DisputeUpdate,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    try:
        dispute = await dispute_service.update_dispute(
            db,
            dispute=dispute,
            actor=current_user,
            status=body.status,
            summary=body.summary,
            due_date=body.due_date,
            note=body.note,
        )
    except dispute_service.InvalidDisputeTransition as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    _invalidate_basics_cache(client)
    return dispute


@router.post(
    "/disputes/{dispute_id}/escalate",
    response_model=DisputeRead,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.escalate"))],
    operation_id="escalate_dispute",
    openapi_extra=agent_action(
        "other",
        brief="Escalates a dispute to a lawyer: sets status escalated, EMAILS the lawyer (texts if a phone is on file), adds a follow-up task for you. Not for resolved ones.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
            "lawyer_id": "Id of an ACTIVE lawyer of this carrier; find it with list_lawyers.",
            "message_to_lawyer": "Message sent to the lawyer and saved in the dispute history, e.g. what to challenge and the deadline.",
            "due_date": "Follow-up deadline, ISO date YYYY-MM-DD; also sets the dispute's due date.",
        },
    ),
)
async def escalate_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    body: DisputeEscalateRequest,
    dispatcher=Depends(get_uc_dispatcher),
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    lawyer = await _get_lawyer_or_404(db, client.id, body.lawyer_id)
    try:
        dispute, _task = await dispute_service.escalate_to_lawyer(
            db,
            dispute=dispute,
            lawyer=lawyer,
            actor=current_user,
            message_to_lawyer=body.message_to_lawyer,
            due_date=body.due_date,
        )
    except dispute_service.InvalidDisputeTransition as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e

    # Notification is best-effort and routed through UnifiedInbox so the
    # outbound thread shows up in the carrier's inbox queue. Failures here
    # do NOT undo the escalation — they're logged inside the service.
    await notify_lawyer_after_escalation(
        db,
        dispatcher,
        carrier=client,
        current_user=current_user,
        dispute=dispute,
        lawyer=lawyer,
        message_to_lawyer=body.message_to_lawyer,
    )

    return dispute


@router.post(
    "/disputes/{dispute_id}/resolve",
    response_model=DisputeRead,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="resolve_dispute",
    openapi_extra=agent_action(
        "other",
        brief="Closes a dispute with an outcome (removed, modified, upheld, partially_removed); sends nothing. Reopen: update_dispute with a new status. Not for escalation.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
            "resolution": "Outcome: removed, modified, upheld or partially_removed.",
            "notes": "Explanation stored in the dispute history.",
        },
    ),
)
async def resolve_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    body: DisputeResolveRequest,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    # A crash determination arrives with the core release carrying crash
    # disputes; at an older pin the request schema has no such field.
    determination = (
        {"crash_determination": body.crash_determination}
        if _CRASH_DISPUTES_IN_CORE
        else {}
    )
    try:
        dispute = await dispute_service.resolve_dispute(
            db,
            dispute=dispute,
            actor=current_user,
            resolution=body.resolution,
            notes=body.notes,
            **determination,
        )
    except dispute_service.InvalidDisputeTransition as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    _invalidate_basics_cache(client)
    return dispute


# ---------------------------------------------------------------------------
# Dispute documents
# ---------------------------------------------------------------------------


@router.get(
    "/disputes/{dispute_id}/documents",
    response_model=list[DisputeDocumentRead],
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
    operation_id="list_dispute_documents",
    openapi_extra=agent_brief(
        "Lists the files attached to one dispute (name, type, size, whether the lawyer's), newest first. For a link to open one: download_dispute_document.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
        },
    ),
)
async def list_dispute_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    result = await db.exec(
        select(DisputeDocument)
        .where(DisputeDocument.dispute_id == dispute.id)
        .order_by(DisputeDocument.created_at.desc())
    )
    return list(result.all())


# Replaces the prior browser→S3 presigned-POST flow, so the upload does not
# depend on the bucket's CORS configuration.
@router.post(
    "/disputes/{dispute_id}/documents/upload",
    response_model=DisputeDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="upload_dispute_document",
    openapi_extra=agent_action(
        "file_document",
        brief="Attaches a file (PDF, image or similar, max 25 MB) to a dispute for the record; sends nothing to anyone. Not for inspection or driver documents.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
            "file": "The file to attach, as multipart upload.",
            "is_lawyer_doc": "True if the file comes from or is for the lawyer (default false).",
        },
    ),
)
async def upload_dispute_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    file: UploadFile = File(...),
    is_lawyer_doc: bool = Form(False),
) -> Any:
    """Upload a dispute document file directly through the backend.

    Stores the file server-side and records it against the dispute.
    """
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)

    file_content = await read_upload(file, max_bytes=_MAX_DISPUTE_DOC_BYTES)
    file_size = len(file_content)

    # Pass the filename so a saved HTML *fragment* (one opening with
    # ``<table>`` rather than ``<html>``) is typed from its extension instead
    # of slipping through as whatever the browser declared.
    content_type = resolve_content_type(
        file_content, file.content_type or "application/octet-stream", file.filename
    )
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(file.filename or "")
    uid = uuid.uuid4().hex[:12]
    s3_key = f"clients/{client.id}/disputes/{dispute.id}/documents/{uid}/{safe_name}"

    # A no-op for the allowed types, kept so the "inert at rest" rule holds
    # here too if the allowlist ever grows a renderable type.
    storage_type, storage_disposition = storage_headers(content_type)

    s3 = get_s3_service()
    if not s3.upload_file(
        file_content=file_content,
        object_name=s3_key,
        content_type=storage_type,
        content_disposition=storage_disposition,
    ):
        logger.error(
            "dispute_document_upload_failed",
            dispute_id=dispute.id,
            s3_key=s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )

    doc = await dispute_service.add_document(
        db,
        dispute=dispute,
        actor=current_user,
        s3_key=s3_key,
        filename=safe_name,
        mime_type=content_type,
        size_bytes=file_size,
        is_lawyer_doc=is_lawyer_doc,
    )
    return doc


@router.get(
    "/disputes/{dispute_id}/documents/{document_id}/download",
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
    operation_id="download_dispute_document",
    openapi_extra=agent_brief(
        "Returns a temporary download link for one dispute document. Read-only; the link expires. Documents of a dispute: list_dispute_documents.",
        params={
            "dispute_id": "Id of the dispute; find it with list_disputes.",
            "document_id": "Id of the dispute document; find it with list_dispute_documents.",
            "disposition": "'attachment' (default, downloads the file) or 'inline' (opens in the browser).",
        },
    ),
)
async def download_dispute_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    document_id: int,
    disposition: str = "attachment",
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    result = await db.exec(
        select(DisputeDocument).where(
            DisputeDocument.id == document_id,
            DisputeDocument.dispute_id == dispute.id,
        )
    )
    doc = result.one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    s3 = get_s3_service()
    url = s3.get_presigned_download_url(
        doc.s3_key,
        filename=doc.filename,
        content_type=doc.mime_type,
        disposition=disposition,
    )
    if url is None:
        logger.error(
            "dispute_document_download_url_failed",
            document_id=doc.id,
            s3_key=doc.s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate download URL",
        )
    return {"url": url}
