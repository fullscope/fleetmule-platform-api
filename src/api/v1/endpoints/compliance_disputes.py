"""Compliance dispute and lawyer endpoints.

Mounted under ``/api/v1/carriers/{client_id}/compliance`` alongside the
existing compliance routes. Covers:

- Lawyer contact CRUD
- Dispute lifecycle (open → update → escalate → resolve)
- Dispute documents (presign + record + list + download)
- Dispute event/audit trail
"""

import re
import uuid
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.integrations.s3.s3_service import get_s3_service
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
    DisputeDocumentPresignRequest,
    DisputeDocumentRead,
    DisputeDocumentRecordRequest,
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

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser, get_uc_dispatcher
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.document import _ALLOWED_CONTENT_TYPES
from src.services.dispute_lawyer_notification import (
    notify_lawyer_after_escalation,
)
from src.utils.filenames import sanitize_filename

logger = structlog.get_logger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Lawyers
# ---------------------------------------------------------------------------


@router.get(
    "/lawyers",
    response_model=FleetPage[LawyerRead],
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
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
)
async def list_disputes(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status_filter: DisputeStatus | None = None,
    violation_id: int | None = None,
    lawyer_id: int | None = None,
) -> Any:
    stmt = select(Dispute).where(Dispute.client_id == client.id)
    if status_filter is not None:
        stmt = stmt.where(Dispute.status == status_filter)
    if violation_id is not None:
        stmt = stmt.where(Dispute.violation_id == violation_id)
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
    return await paginate(db, stmt)


@router.post(
    "/violations/{violation_id}/disputes",
    response_model=DisputeRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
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

    return DisputeDetailRead(
        **DisputeRead.model_validate(dispute, from_attributes=True).model_dump(),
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
    return dispute


@router.post(
    "/disputes/{dispute_id}/escalate",
    response_model=DisputeRead,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.escalate"))],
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
        carrier_id=client.id,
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
    return dispute


# ---------------------------------------------------------------------------
# Dispute documents
# ---------------------------------------------------------------------------


@router.get(
    "/disputes/{dispute_id}/documents",
    response_model=list[DisputeDocumentRead],
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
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
    "/disputes/{dispute_id}/documents/presign",
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
)
async def presign_dispute_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    body: DisputeDocumentPresignRequest,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    if body.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )
    safe_name = sanitize_filename(body.filename)
    uid = uuid.uuid4().hex[:12]
    s3_key = f"clients/{client.id}/disputes/{dispute.id}/documents/{uid}/{safe_name}"

    s3 = get_s3_service()
    result = s3.generate_presigned_url(s3_key, body.content_type)
    if not result:
        logger.error(
            "dispute_document_presign_failed",
            dispute_id=dispute.id,
            s3_key=s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate presigned URL",
        )
    return {
        "upload_url": result["url"],
        "fields": result["fields"],
        "key": s3_key,
        "filename": safe_name,
    }


@router.post(
    "/disputes/{dispute_id}/documents",
    response_model=DisputeDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("compliance.disputes.manage"))],
)
async def record_dispute_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    dispute_id: int,
    body: DisputeDocumentRecordRequest,
) -> Any:
    dispute = await _get_dispute_or_404(db, client.id, dispute_id)
    expected_prefix = f"clients/{client.id}/disputes/{dispute.id}/documents/"
    if not body.s3_key.startswith(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key — must match the presigned upload path",
        )

    raw_suffix = body.s3_key[len(expected_prefix) :]
    parts = raw_suffix.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key format — expected {prefix}{uid}/{filename}",
        )
    uid_segment = parts[0]
    if not re.fullmatch(r"[a-f0-9]{8,32}", uid_segment):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key format — uid segment is not valid",
        )
    safe_filename = sanitize_filename(parts[1])
    canonical_s3_key = f"{expected_prefix}{uid_segment}/{safe_filename}"

    if body.mime_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    doc = await dispute_service.add_document(
        db,
        dispute=dispute,
        actor=current_user,
        s3_key=canonical_s3_key,
        filename=sanitize_filename(body.filename),
        mime_type=body.mime_type,
        size_bytes=body.size_bytes,
        is_lawyer_doc=body.is_lawyer_doc,
    )
    return doc


@router.get(
    "/disputes/{dispute_id}/documents/{document_id}/download",
    dependencies=[Depends(require_carrier_permission("compliance.disputes.view"))],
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
