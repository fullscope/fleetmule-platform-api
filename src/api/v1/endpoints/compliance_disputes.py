"""Compliance dispute and lawyer endpoints.

Mounted under ``/api/v1/carriers/{client_id}/compliance`` alongside the
existing compliance routes. Covers:

- Lawyer contact CRUD
- Dispute lifecycle (open → update → escalate → resolve)
- Dispute documents (presign + record + list + download)
- Dispute event/audit trail
"""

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
from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation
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
from sqlmodel import select

from src.api.agent_action import agent_action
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

_MAX_DISPUTE_DOC_BYTES = 25 * 1024 * 1024  # 25 MB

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
    openapi_extra=agent_action("other"),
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
    openapi_extra=agent_action("other"),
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
    openapi_extra=agent_action("delete_record"),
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
) -> Any:
    stmt = select(Dispute).where(Dispute.client_id == client.id)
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
    openapi_extra=agent_action("other"),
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
    )


@router.patch(
    "/disputes/{dispute_id}",
    response_model=DisputeRead,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="update_dispute",
    openapi_extra=agent_action("other"),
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
    openapi_extra=agent_action("other"),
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
    openapi_extra=agent_action("other"),
)
async def resolve_dispute(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    body: DisputeResolveRequest,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    try:
        dispute = await dispute_service.resolve_dispute(
            db,
            dispute=dispute,
            actor=current_user,
            resolution=body.resolution,
            notes=body.notes,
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


@router.post(
    "/disputes/{dispute_id}/documents/upload",
    response_model=DisputeDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
    operation_id="upload_dispute_document",
    openapi_extra=agent_action("file_document"),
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

    The backend streams the file to S3 server-side and persists the
    DisputeDocument record. Replaces the prior browser→S3 presigned-POST
    flow so the upload doesn't depend on S3 bucket CORS.
    """
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)

    file_content = await file.read()
    file_size = len(file_content)
    if file_size > _MAX_DISPUTE_DOC_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"File size exceeds maximum allowed size of "
                f"{_MAX_DISPUTE_DOC_BYTES // (1024 * 1024)}MB"
            ),
        )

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
