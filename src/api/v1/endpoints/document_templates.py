"""Document template CRUD and document generation endpoints."""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.document_template import (
    DocumentTemplate,
    DocumentTemplateCategory,
    DocumentTemplateStatus,
)
from fleetmule_core.services import audit_service
from fleetmule_core.services.docs.templates import (
    template_service,
    visible_templates_stmt,
)
from sqlalchemy.orm import selectinload
from sqlmodel import select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DocumentTemplateDep,
    get_admin_user,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission, require_system_permission
from src.schemas.document import EntityDocumentRead
from src.schemas.document_template import (
    DocumentTemplateRead,
    DocumentTemplateSummary,
    DocumentTemplateUpdate,
    GenerateDocumentRequest,
)
from src.utils.filenames import sanitize_filename

logger = structlog.get_logger()

# Top-level admin router: /document-templates. Reads are gated on
# ``system.audit.view``; writes on ``admin``/``super_admin``, because
# ``manager`` holds that key too. /document-templates is outside
# /api/v1/carriers, so AuditMiddleware never sees these writes: each records
# its own entry.
template_router = APIRouter()

# Client-scoped generation router — registered under /carriers/{client_id}/documents
generate_router = APIRouter()

# Client-scoped template router — registered under
# /carriers/{client_id}/document-templates. Separate from generate_router
# rather than another path on it: /carriers/{client_id}/documents already
# hosts documents.router, whose /{document_id} route would shadow a sibling
# literal segment mounted after it.
carrier_template_router = APIRouter()


# ---------------------------------------------------------------------------
# Template management (top-level, admin)
# ---------------------------------------------------------------------------


@template_router.get(
    "/",
    response_model=FleetPage[DocumentTemplateRead],
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def list_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    sort: SortParams = Depends(),
    category: DocumentTemplateCategory | None = None,
    status: DocumentTemplateStatus | None = None,
    client_id: int | None = None,
) -> Any:
    """List document templates with optional filters."""
    stmt = select(DocumentTemplate)

    if category is not None:
        stmt = stmt.where(DocumentTemplate.category == category)
    if status is not None:
        stmt = stmt.where(DocumentTemplate.status == status)
    if client_id is not None:
        stmt = stmt.where(DocumentTemplate.client_id == client_id)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={"created_at": DocumentTemplate.created_at},
        default_column=DocumentTemplate.created_at,
    )

    return await paginate(db, stmt)


@template_router.post(
    "/",
    response_model=DocumentTemplateRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(get_admin_user)],
)
async def upload_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    file: UploadFile = File(...),
    name: str = Form(...),
    category: DocumentTemplateCategory = Form(...),
    description: str | None = Form(default=None),
    client_id: int | None = Form(default=None),
) -> Any:
    """Upload a new .docx template and convert it to HTML."""
    filename = sanitize_filename(file.filename or "", fallback="template.docx")
    if not filename.lower().endswith(".docx"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .docx files are supported",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    MAX_TEMPLATE_SIZE = 10 * 1024 * 1024  # 10MB
    if len(file_bytes) > MAX_TEMPLATE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File size exceeds maximum allowed size of {MAX_TEMPLATE_SIZE // (1024 * 1024)}MB",
        )

    s3_service = get_s3_service()
    try:
        template = await template_service.upload_template(
            db=db,
            file_bytes=file_bytes,
            filename=filename,
            name=name,
            category=category,
            description=description,
            created_by=current_user.id,
            client_id=client_id,
            s3_service=s3_service,
        )
    except Exception as exc:
        logger.error("template_upload_failed", error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Template upload failed. Please try again or contact support.",
        ) from exc

    await audit_service.record(
        db,
        actor=current_user,
        action="document_template.created",
        target_type="document_template",
        target_id=template.id,
        metadata={"name": template.name, "category": template.category},
        client_id=template.client_id,
    )
    return template


@template_router.get(
    "/{template_id}",
    response_model=DocumentTemplateRead,
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def get_template(
    template: DocumentTemplateDep,
) -> Any:
    """Get document template details."""
    return template


@template_router.patch(
    "/{template_id}",
    response_model=DocumentTemplateRead,
    dependencies=[Depends(get_admin_user)],
)
async def update_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template: DocumentTemplateDep,
    update_in: DocumentTemplateUpdate,
) -> Any:
    """Update document template metadata."""
    update_data = update_in.model_dump(exclude_unset=True)
    changed = sorted(f for f, v in update_data.items() if getattr(template, f) != v)
    for field, value in update_data.items():
        setattr(template, field, value)
    db.add(template)
    if changed:
        await audit_service.record(
            db,
            actor=current_user,
            action="document_template.updated",
            target_type="document_template",
            target_id=template.id,
            metadata={"name": template.name, "fields": changed},
            client_id=template.client_id,
        )
    else:
        await db.commit()
    await db.refresh(template)
    logger.info("template_updated", template_id=template.id)
    return template


@template_router.delete(
    "/{template_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(get_admin_user)],
)
async def archive_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template: DocumentTemplateDep,
) -> None:
    """Soft-delete a template by setting its status to archived."""
    if template.status != DocumentTemplateStatus.archived:
        template.status = DocumentTemplateStatus.archived
        db.add(template)
        await audit_service.record(
            db,
            actor=current_user,
            action="document_template.archived",
            target_type="document_template",
            target_id=template.id,
            metadata={"name": template.name},
            client_id=template.client_id,
        )
    logger.info("template_archived", template_id=template.id)


@template_router.get(
    "/{template_id}/placeholders",
    response_model=list[str],
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def get_template_placeholders(
    template: DocumentTemplateDep,
) -> Any:
    """Return the list of detected placeholders for a template."""
    return template.placeholders or []


# ---------------------------------------------------------------------------
# Template discovery (client-scoped)
# ---------------------------------------------------------------------------


@carrier_template_router.get(
    "/",
    response_model=FleetPage[DocumentTemplateSummary],
    tags=["agent:docs_esign"],
    dependencies=[Depends(require_carrier_permission("templates.view"))],
    operation_id="list_carrier_document_templates",
    openapi_extra=agent_brief(
        "Lists active templates that generate_document_from_template can fill (leases, policies, forms), by name. E-sign templates are separate: list_esign_templates.",
        params={
            "category": "Only templates of this category: employment, independent_contractor, owner_operator_lease, equipment_lease, trailer_interchange, safety_acknowledgment, drug_alcohol_policy, vehicle_use, fuel_card, payroll_deduction, direct_deposit, escrow_reserve or other.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_carrier_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    category: DocumentTemplateCategory | None = None,
) -> Any:
    """List the document templates this carrier can generate from.

    The one way to obtain a ``template_id`` without a system-tier role, and
    the reason the generate route can be on the agent surface at all: a tool
    whose required argument cannot be looked up is a tool whose caller guesses,
    and a guessed id is a request to render someone else's document.

    Only active templates are listed. An archived one still generates if its
    id is supplied — archiving is a curation decision about what staff should
    reach for next, not a revocation of documents already in flight — so this
    hides them from the picker without changing what the generate route
    accepts.
    """
    stmt = visible_templates_stmt(client.id).where(
        DocumentTemplate.status == DocumentTemplateStatus.active
    )
    if category is not None:
        stmt = stmt.where(DocumentTemplate.category == category)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": DocumentTemplate.created_at,
            "name": DocumentTemplate.name,
        },
        default_column=DocumentTemplate.name,
    )

    return await paginate(db, stmt)


# ---------------------------------------------------------------------------
# Document generation (client-scoped)
# ---------------------------------------------------------------------------


@generate_router.post(
    "/generate",
    response_model=EntityDocumentRead,
    status_code=status.HTTP_201_CREATED,
    tags=["agent:docs_esign"],
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="generate_document_from_template",
    openapi_extra=agent_action(
        "file_document",
        brief="Fills a carrier document template (lease, policy...) with driver/vehicle/company data and files the PDF on the driver, else vehicle, else carrier. Sends nothing",
        params={
            "template_id": "Id of the document template; find it with list_carrier_document_templates.",
            "driver_id": "Driver whose data fills the {{driver.*}} placeholders; the PDF is then filed on this driver. Find it with list_drivers.",
            "vehicle_id": "Vehicle whose data fills the {{vehicle.*}} placeholders; the PDF is filed on it when no driver_id is given. Find it with list_vehicles.",
            "financial_fields": "Values for the template's {{financial.<name>}} placeholders, such as rates or deductions: {name: text}.",
            "custom_fields": "Values for the template's {{custom.<name>}} placeholders: {name: text}. Keep values short; markup is escaped.",
        },
    ),
)
async def generate_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: GenerateDocumentRequest,
) -> Any:
    """Generate a filled PDF document from a template and save it as an EntityDocument."""
    s3_service = get_s3_service()
    try:
        document = await template_service.generate_document(
            db=db,
            template_id=body.template_id,
            client_id=client.id,
            driver_id=body.driver_id,
            vehicle_id=body.vehicle_id,
            financial_fields=body.financial_fields,
            custom_fields=body.custom_fields,
            s3_service=s3_service,
            user_id=current_user.id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(
            "document_generation_failed",
            template_id=body.template_id,
            client_id=client.id,
            error=str(exc),
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document generation failed. Please try again or contact support.",
        ) from exc

    # Reload with the files relationship to satisfy response_model
    from fleetmule_core.models.document import EntityDocument

    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return result.one()
