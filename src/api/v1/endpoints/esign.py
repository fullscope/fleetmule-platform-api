import asyncio
import base64
import copy
import threading
import zipfile
from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import Any
from uuid import uuid4

import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models import Driver
from fleetmule_core.models.driver import AssignmentStatus, Vehicle, VehicleAssignment
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignArtifactType,
    EsignEvent,
    EsignEventType,
    EsignPackage,
    EsignPackageStatus,
    EsignSigner,
    EsignSignerStatus,
    EsignStatus,
    EsignTemplate,
    EsignTemplatePackage,
    EsignTemplatePackageItem,
    RendererType,
)
from fleetmule_core.models.user import User
from fleetmule_core.services import audit_service
from fleetmule_core.services.docs.esign import (
    build_sample_values,
    compile_esign_html,
    preprocess_overlay_field_values,
    resolve_auto_fill_values,
    validate_sender_required_fields,
)
from fleetmule_core.services.docs.pdf import normalize_signature_image
from fleetmule_core.services.docs.pdf.utils import format_field_label
from PIL import Image
from sqlalchemy import delete as sa_delete
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import lazyload, selectinload
from sqlmodel import SQLModel, or_, select
from starlette.responses import StreamingResponse

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    get_admin_user,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission, require_system_permission
from src.schemas.common import DownloadUrlResponse
from src.schemas.esign import (
    EsignAgreementCreate,
    EsignAgreementListRead,
    EsignAgreementRead,
    EsignAgreementUpdate,
    EsignAttachmentItem,
    EsignAttachmentUploadResponse,
    EsignBulkLinkToEntityResponse,
    EsignLinkToEntityRequest,
    EsignLinkToEntityResponse,
    EsignPackageAgreementRead,
    EsignPackageCreate,
    EsignPackageListRead,
    EsignPackageRead,
    EsignPreviewPdfRequest,
    EsignSendPreview,
    EsignSendPreviewField,
    EsignSendPreviewSection,
    EsignSignerRead,
    EsignSigningLinkResponse,
    EsignTemplateCreate,
    EsignTemplateListRead,
    EsignTemplatePackageCreate,
    EsignTemplatePackageListRead,
    EsignTemplatePackageRead,
    EsignTemplatePackageTemplateRead,
    EsignTemplatePackageUpdate,
    EsignTemplateRead,
    EsignTemplateUpdate,
    MyAgreementRead,
    MyAgreementStatsRead,
    MyPackageAgreementRead,
    MyPackageRead,
    OverlayAIConfigResponse,
    OverlayAIDetectJobStatus,
    OverlayAIDetectRequest,
    TemplatePdfPagesRequest,
    TemplatePdfPagesResponse,
)
from src.services.esign_package_turns import (
    package_signing_url,
    recipient_documents,
    waiting_recipients,
)
from src.services.esign_storage_keys import (
    GLOBAL_TEMPLATE_PREFIX,
    TemplateFileCopyError,
    copy_template_file_for_carrier,
    is_readable_key,
    require_own_key,
    require_own_template_keys,
    safe_attachments,
    safe_template_key,
)
from src.settings import settings
from src.utils.filenames import (
    content_disposition_filename,
    detect_content_type,
    sanitize_filename,
    sanitize_s3_segment,
)
from src.utils.search_terms import match_all_terms

# Content types an e-sign attachment may actually be, checked against the
# bytes rather than the client-supplied header.
_ESIGN_ATTACHMENT_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "image/png",
        "image/jpeg",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
)

logger = structlog.get_logger()

global_router = APIRouter()
# Routes kept off the agent:* surface. Designer page insert/delete: overlay
# page remapping lives in the browser, and a model that called this then saved
# the new s3_key would silently shift every later placement. Package download
# and template preview: they return a zip and a PDF, which the agent REST
# transport would read as text.
pages_router = APIRouter()

# "Notify Again" reminder emails are rate-limited to once per this window,
# tracked via `last_notified_at` on EsignAgreement / EsignPackage.
NOTIFY_RATE_LIMIT = timedelta(minutes=15)
_PDF_PAGE_MUTATE_TIMEOUT_SECONDS = 45.0
_MAX_MUTATE_PDF_BYTES = 50 * 1024 * 1024


# Same bounds the signer-side signature capture is held to.
_SENDER_SIGNATURE_MAX_LENGTH = 500_000
_SENDER_SIGNATURE_PREFIX = "data:image/"
# normalize_signature_image's own source bound; larger images come back raw.
_SENDER_SIGNATURE_MAX_DIMENSION = 8000
_SENDER_SIGNATURE_FORMATS = ("PNG", "JPEG")


def _prepare_sender_signature(value: str) -> str | None:
    """Return *value* normalized to a PNG data URI, or None if it isn't an image.

    normalize_signature_image never raises — on failure it returns its input
    unchanged — so it cannot be the validator. Decode the image here first.
    """
    header, sep, payload = value.partition(",")
    if (
        not sep
        or not header.startswith(_SENDER_SIGNATURE_PREFIX)
        or not header.endswith(";base64")
    ):
        return None
    try:
        with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as img:
            if (
                img.format not in _SENDER_SIGNATURE_FORMATS
                or img.width > _SENDER_SIGNATURE_MAX_DIMENSION
                or img.height > _SENDER_SIGNATURE_MAX_DIMENSION
            ):
                return None
            img.verify()
    except (ValueError, OSError, Image.DecompressionBombError):
        return None
    return normalize_signature_image(value)


def _drop_non_sender_signature_values(
    fields_definition: dict | None,
    field_values: dict[str, str],
) -> dict[str, str]:
    """Return *field_values* without signature/initials owned by a signer.

    A signer's signature slot is filled only when that signer signs. A value
    the sender supplies under its id — e.g. a package-wide ``sig_1`` that is
    the sender's signature in one template and the driver's in another —
    would be stamped as the signer's signature, so it is dropped (not
    rejected: the rest of the request is still valid).
    """
    if not fields_definition or not field_values:
        return field_values
    signer_owned = {
        field.get("id")
        for section in fields_definition.get("sections", [])
        for field in section.get("fields", [])
        if field.get("type") in ("signature", "initials")
        and field.get("filled_by") != "sender"
    }
    return {k: v for k, v in field_values.items() if k not in signer_owned}


async def _normalize_sender_signature_values(
    fields_definition: dict | None,
    field_values: dict[str, str],
) -> list[dict]:
    """Validate and normalize sender-captured signature/initials images in place.

    A sender-filled signature field carries the image drawn on the send
    screen as a data URI. Returns the fields whose value is not a usable
    image (empty list = valid); blank values are left to the required check.
    """
    invalid: list[dict] = []
    if not fields_definition:
        return invalid
    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            if (
                field.get("type") not in ("signature", "initials")
                or field.get("filled_by") != "sender"
            ):
                continue
            fid = field.get("id")
            value = field_values.get(fid) if fid else None
            if not value:
                continue
            normalized = None
            if isinstance(value, str) and len(value) <= _SENDER_SIGNATURE_MAX_LENGTH:
                normalized = await asyncio.get_running_loop().run_in_executor(
                    None, _prepare_sender_signature, value
                )
            if normalized is None:
                invalid.append(
                    {
                        "field_id": fid,
                        "label": field.get("label", fid),
                        "type": field.get("type"),
                    }
                )
                continue
            field_values[fid] = normalized
    return invalid


def _pdf_page_count(pdf_bytes: bytes) -> int:
    from io import BytesIO

    from pypdf import PdfReader

    return len(PdfReader(BytesIO(pdf_bytes)).pages)


def _overlay_ai_http_error(exc: Exception) -> HTTPException:
    from src.services.overlay_ai_jobs import OverlayAiJobError
    from src.services.overlay_ai_service import OverlayAiPageLimitExceeded

    if isinstance(exc, OverlayAiJobError):
        return HTTPException(status_code=exc.status_code, detail=exc.detail)
    if isinstance(exc, OverlayAiPageLimitExceeded):
        return HTTPException(status_code=413, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


def _enforce_notify_rate_limit(last_notified_at: datetime | None) -> None:
    """Raise 429 if a reminder was sent within NOTIFY_RATE_LIMIT.

    No-op when ``last_notified_at`` is None (never notified). Treats
    tz-naive datetimes (e.g. from SQLite in tests) as UTC.
    """
    if last_notified_at is None:
        return

    last_notified = last_notified_at
    if last_notified.tzinfo is None:
        last_notified = last_notified.replace(tzinfo=UTC)

    elapsed = datetime.now(UTC) - last_notified
    if elapsed < NOTIFY_RATE_LIMIT:
        remaining = NOTIFY_RATE_LIMIT - elapsed
        remaining_minutes = max(1, -(-int(remaining.total_seconds()) // 60))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "A reminder was already sent in the last 15 minutes. "
                f"Please wait about {remaining_minutes} minute(s) before "
                "notifying again."
            ),
        )


async def _mutate_template_pdf_pages(
    request: TemplatePdfPagesRequest,
    *,
    new_s3_prefix: str,
    tenant_prefixes: tuple[str, ...] | None,
) -> TemplatePdfPagesResponse:
    """Download a template PDF, insert or delete a page, and upload the result.

    All S3 I/O and pypdf work run in a worker thread (``asyncio.to_thread``)
    so this request cannot stall the FastAPI event loop. The loop only
    awaits that one future, bounded by ``_PDF_PAGE_MUTATE_TIMEOUT_SECONDS``.
    """
    from src.services.overlay_ai_jobs import OverlayAiJobError, validate_s3_key

    try:
        validate_s3_key(request.s3_key, tenant_prefixes=tenant_prefixes)
    except OverlayAiJobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    cancel = threading.Event()
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _mutate_template_pdf_sync,
                request.s3_key,
                request.action,
                request.page_index,
                new_s3_prefix,
                cancel,
            ),
            timeout=_PDF_PAGE_MUTATE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        cancel.set()
        logger.warning(
            "esign_pdf_pages_timeout",
            action=request.action,
            page_index=request.page_index,
            timeout_seconds=_PDF_PAGE_MUTATE_TIMEOUT_SECONDS,
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Updating the PDF took too long. Try again with a smaller file.",
        ) from None


def _mutate_template_pdf_sync(
    s3_key: str,
    action: str,
    page_index: int,
    new_s3_prefix: str,
    cancel: threading.Event,
) -> TemplatePdfPagesResponse:
    """Blocking S3 + pypdf rewrite. Call only from ``asyncio.to_thread``."""
    from botocore.exceptions import ClientError
    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.services.docs.pdf.pdf_pages import (
        PdfPageEditError,
        delete_pdf_page,
        insert_blank_pdf_page,
    )

    s3_service = get_s3_service()
    try:
        pdf_bytes = s3_service.download_file(s3_key)
    except ClientError as exc:
        logger.exception("esign_pdf_pages_s3_error", stage="download", s3_key=s3_key)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Storage error while updating the PDF",
        ) from exc
    if cancel.is_set():
        logger.warning(
            "esign_pdf_pages_abandoned", stage="after_download", s3_key=s3_key
        )
        raise TimeoutError
    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PDF not found in storage",
        )
    if len(pdf_bytes) > _MAX_MUTATE_PDF_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                "PDF is too large to edit pages in the designer "
                f"(max {_MAX_MUTATE_PDF_BYTES // (1024 * 1024)}MB)."
            ),
        )

    try:
        if action == "insert":
            mutated = insert_blank_pdf_page(pdf_bytes, page_index)
        else:
            mutated = delete_pdf_page(pdf_bytes, page_index)
    except PdfPageEditError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if cancel.is_set():
        logger.warning(
            "esign_pdf_pages_abandoned", stage="before_upload", s3_key=s3_key
        )
        raise TimeoutError

    original_name = sanitize_filename(s3_key.rsplit("/", 1)[-1] or "template.pdf")
    new_s3_key = f"{new_s3_prefix.rstrip('/')}/{uuid4()}/{original_name}"
    try:
        uploaded = s3_service.upload_file(
            file_content=mutated,
            object_name=new_s3_key,
            content_type="application/pdf",
        )
    except ClientError as exc:
        logger.exception("esign_pdf_pages_s3_error", stage="upload", s3_key=new_s3_key)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Storage error while updating the PDF",
        ) from exc
    if not uploaded:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save updated PDF",
        )

    try:
        url = s3_service.get_presigned_download_url(
            object_name=new_s3_key,
            expiration=3600,
            filename=content_disposition_filename(
                original_name, fallback="template.pdf"
            ),
            disposition="inline",
            content_type="application/pdf",
        )
    except ClientError as exc:
        logger.exception("esign_pdf_pages_s3_error", stage="presign", s3_key=new_s3_key)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Storage error while updating the PDF",
        ) from exc
    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for updated PDF",
        )

    return TemplatePdfPagesResponse(
        s3_key=new_s3_key,
        page_count=_pdf_page_count(mutated),
        url=url,
    )


class EsignTemplatePreviewRequest(SQLModel):
    """Optional override values for template preview."""

    custom_values: dict[str, str] | None = None


class EsignTemplatePreviewResponse(SQLModel):
    """Compiled HTML preview with field metadata."""

    html: str
    fields: list[dict]


router = APIRouter()


# Global templates are the platform's library carriers import from. Their
# reads stay on ``system.audit.view``; every write is ``admin``/``super_admin``
# only, as the admin pages are. ``system.audit.view`` is also held by
# ``manager``, so as a write gate it let a retired staff role rewrite the
# library.
#
# /esign is outside /api/v1/carriers, so AuditMiddleware never sees these
# writes: each records its own entry, which commits the change with it.


async def _audit_global_template(
    db: AsyncSession,
    actor: User,
    template: EsignTemplate,
    action: str,
    metadata: dict | None = None,
) -> None:
    db.add(template)
    await db.flush()
    await audit_service.record(
        db,
        actor=actor,
        action=f"esign_global_template.{action}",
        target_type="esign_template",
        target_id=template.id,
        metadata={"name": template.name, **(metadata or {})},
    )
    await db.refresh(template)


@global_router.post(
    "/global-templates/upload",
    operation_id="upload_global_esign_template",
    dependencies=[Depends(get_admin_user)],
)
async def upload_global_template_pdf(
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> Any:
    """Upload a PDF file for use as a global eSign template base document."""
    from uuid import uuid4

    from fleetmule_core.integrations.s3 import get_s3_service

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are allowed",
        )

    s3_service = get_s3_service()
    file_bytes = await file.read()

    MAX_TEMPLATE_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    if len(file_bytes) > MAX_TEMPLATE_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File size exceeds maximum allowed size of {MAX_TEMPLATE_FILE_SIZE // (1024 * 1024)}MB",
        )

    safe_name = sanitize_filename(file.filename or "template.pdf")
    s3_key = f"esign/templates/global/{uuid4()}/{safe_name}"

    success = s3_service.upload_file(
        file_content=file_bytes,
        object_name=s3_key,
        content_type="application/pdf",
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file",
        )

    return {"s3_key": s3_key, "filename": safe_name, "size_bytes": len(file_bytes)}


@global_router.get(
    "/global-templates/{template_id}",
    response_model=EsignTemplateRead,
    operation_id="get_global_esign_template",
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def get_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> Any:
    """Get a single global eSign template with full content (including content_html)."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or not template.is_global:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Global template not found"
        )
    return template


@global_router.post(
    "/global-templates",
    response_model=EsignTemplateRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_global_esign_template",
    dependencies=[Depends(get_admin_user)],
)
async def create_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_in: EsignTemplateCreate,
) -> Any:
    """Create a new global eSign template."""
    if (
        not template_in.s3_key
        and not template_in.content_html
        and not template_in.overlay_config
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either s3_key (PDF upload), content_html (form-based), or overlay_config (PDF overlay) is required",
        )
    template = EsignTemplate(
        client_id=None,
        is_global=True,
        **template_in.model_dump(exclude={"is_global"}),
    )
    await _audit_global_template(db, current_user, template, "created")
    return template


@global_router.patch(
    "/global-templates/{template_id}",
    response_model=EsignTemplateRead,
    operation_id="update_global_esign_template",
    dependencies=[Depends(get_admin_user)],
)
async def update_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    template_in: EsignTemplateUpdate,
) -> Any:
    """Update a global eSign template."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or not template.is_global:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Global template not found"
        )
    if template.locked_at is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Template is locked and cannot be modified. Copy it first to make changes.",
        )
    changed = []
    for key, value in template_in.model_dump(exclude_unset=True).items():
        if getattr(template, key) != value:
            changed.append(key)
        setattr(template, key, value)
    if changed:
        await _audit_global_template(
            db, current_user, template, "updated", {"fields": sorted(changed)}
        )
    else:
        await template.save(db)
    return template


@global_router.delete(
    "/global-templates/{template_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="delete_global_esign_template",
    dependencies=[Depends(get_admin_user)],
)
async def delete_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> Response:
    """Soft-delete (archive) a global eSign template."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or not template.is_global:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Global template not found"
        )
    if template.status != EsignStatus.archived:
        template.status = EsignStatus.archived
        await _audit_global_template(db, current_user, template, "archived")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@global_router.post(
    "/global-templates/{template_id}/lock",
    response_model=EsignTemplateRead,
    operation_id="lock_global_esign_template",
    dependencies=[Depends(get_admin_user)],
)
async def lock_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> Any:
    """Lock a global template to prevent further edits or deletion. Idempotent."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or not template.is_global:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Global template not found"
        )
    if template.locked_at is None:
        template.locked_at = datetime.now(UTC)
        template.locked_by_id = current_user.id
        await _audit_global_template(db, current_user, template, "locked")
    return template


@global_router.post(
    "/global-templates/{template_id}/copy",
    response_model=EsignTemplateRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="copy_global_esign_template",
    dependencies=[Depends(get_admin_user)],
)
async def copy_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> Any:
    """Deep-copy a global template. The copy is always global and unlocked."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or not template.is_global:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Global template not found"
        )
    new_template = EsignTemplate(
        client_id=None,
        is_global=True,
        is_importable=template.is_importable,
        name=f"{template.name} (Copy)",
        description=template.description,
        category=template.category,
        s3_key=template.s3_key,
        status=EsignStatus.active,
        content_html=template.content_html,
        fields_definition=copy.deepcopy(template.fields_definition),
        renderer_type=template.renderer_type,
        overlay_config=copy.deepcopy(template.overlay_config),
        attachments=copy.deepcopy(template.attachments),
        locked_at=None,
        locked_by_id=None,
    )
    await _audit_global_template(
        db, current_user, new_template, "copied", {"source_template_id": template.id}
    )
    return new_template


@global_router.get(
    "/global-templates/{template_id}/download",
    response_model=DownloadUrlResponse,
    operation_id="download_global_esign_template",
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def download_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> Any:
    """Download a global template PDF via presigned URL."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or not template.is_global:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Global template not found"
        )

    if not template.s3_key:
        raise HTTPException(
            status_code=404, detail="Template has no downloadable PDF file"
        )

    from fleetmule_core.integrations.s3 import get_s3_service

    s3_service = get_s3_service()

    if not s3_service.object_exists(template.s3_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in storage",
        )

    url = s3_service.get_presigned_download_url(
        object_name=template.s3_key,
        expiration=3600,
        filename=content_disposition_filename(
            f"{template.name}.pdf", fallback=f"template-{template.id}.pdf"
        ),
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for template",
        )

    return {"url": url}


@global_router.get(
    "/global-templates",
    response_model=list[EsignTemplateListRead],
    operation_id="list_global_esign_templates",
    dependencies=[Depends(require_system_permission("system.audit.view"))],
)
async def list_global_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    importable: bool | None = Query(default=None),
) -> Any:
    """List all global eSign templates. When importable=True, only importable templates are returned."""
    filters = [
        EsignTemplate.is_global == True,  # noqa: E712
        EsignTemplate.status == EsignStatus.active,
    ]
    if importable is True:
        filters.append(EsignTemplate.is_importable == True)  # noqa: E712
    result = await db.exec(
        select(EsignTemplate).where(*filters).order_by(EsignTemplate.name)
    )
    templates = result.all()
    return [
        EsignTemplateListRead(
            **{
                k: v
                for k, v in t.model_dump().items()
                if k
                not in (
                    "content_html",
                    "fields_definition",
                    "attachments",
                    "renderer_type",
                )
            },
            is_form_based=bool(t.content_html),
            signer_count=len(
                (t.fields_definition or {}).get("signers")
                or (t.fields_definition or {}).get("signer_roles")
                or []
            ),
            signer_roles=(t.fields_definition or {}).get("signer_roles") or None,
        )
        for t in templates
    ]


@global_router.get(
    "/overlay-ai-config",
    response_model=OverlayAIConfigResponse,
    operation_id="global_get_esign_overlay_ai_config",
    openapi_extra=agent_brief(
        "PLATFORM ADMIN: page limit and batch size of AI field detection, the same values get_esign_overlay_ai_config gives a carrier.",
    ),
    dependencies=[Depends(require_system_permission("system.audit.view"))],
    tags=["agent:esign"],
)
async def global_get_overlay_ai_config() -> OverlayAIConfigResponse:
    """Return overlay AI limits for the template editor (global/admin route)."""
    from src.services.overlay_ai_service import get_overlay_ai_config

    return OverlayAIConfigResponse(**get_overlay_ai_config())


@global_router.post(
    "/global-templates/pdf-pages",
    response_model=TemplatePdfPagesResponse,
    operation_id="mutate_global_esign_template_pdf_pages",
    dependencies=[Depends(get_admin_user)],
)
async def mutate_global_template_pdf_pages(
    request: TemplatePdfPagesRequest,
    current_user: CurrentUser,
) -> TemplatePdfPagesResponse:
    """Insert a blank page after ``page_index`` or delete that page (global templates)."""
    logger.info(
        "global_template_pdf_pages",
        admin_user_id=current_user.id,
        action=request.action,
        page_index=request.page_index,
    )
    return await _mutate_template_pdf_pages(
        request,
        new_s3_prefix="esign/templates/global",
        tenant_prefixes=("esign/templates/global/",),
    )


@global_router.post(
    "/ai-detect-overlay",
    response_model=OverlayAIDetectJobStatus,
    operation_id="global_ai_detect_esign_overlay",
    openapi_extra=agent_action(
        "spend_credits",
        brief="PLATFORM ADMIN: starts an AI field-detection job on a GLOBAL library template PDF (uses AI credits). A carrier's own PDF: ai_detect_esign_overlay_fields.",
        params={
            "s3_key": "Storage key of the global template's PDF in storage. PDF only, up to 20 MB.",
            "fields_definition": "Optional hint: the template's fields_definition (signer roles, sections with field ids and labels) so detected boxes are matched to those fields. Omit to let the AI name them.",
        },
    ),
    dependencies=[Depends(get_admin_user)],
    tags=["agent:esign"],
)
async def global_ai_detect_overlay_fields(
    request: OverlayAIDetectRequest,
    current_user: CurrentUser,
    background_tasks: BackgroundTasks,
) -> Any:
    """Queue AI overlay field detection for a PDF (global/admin route).

    Returns a job immediately. Poll ``GET /ai-detect-overlay/{job_id}``
    for per-page progress and the finished overlay_config.
    """
    from src.services.overlay_ai_jobs import (
        OverlayAiJobError,
        public_job,
        submit_overlay_ai_detect_job,
    )

    logger.info(
        "global_ai_detect_overlay_access",
        admin_user_id=current_user.id,
        s3_key=request.s3_key,
    )
    try:
        job = await submit_overlay_ai_detect_job(
            s3_key=request.s3_key,
            fields_definition=request.fields_definition,
            user_id=current_user.id,
            client_id=0,
            background_tasks=background_tasks,
            # The detected fields are read off the file, so the global library's
            # files only; a carrier's PDF goes through that carrier's route.
            tenant_prefixes=(GLOBAL_TEMPLATE_PREFIX,),
        )
    except OverlayAiJobError as exc:
        raise _overlay_ai_http_error(exc) from exc
    return OverlayAIDetectJobStatus.model_validate(public_job(job))


@global_router.get(
    "/ai-detect-overlay/{job_id}",
    response_model=OverlayAIDetectJobStatus,
    operation_id="global_get_esign_overlay_ai_job",
    openapi_extra=agent_brief(
        "PLATFORM ADMIN: polls a global-template AI field-detection job you started. A carrier's job: get_esign_overlay_ai_job.",
        params={
            "job_id": "Id of the AI detection job, as returned by global_ai_detect_esign_overlay.",
        },
    ),
    dependencies=[Depends(require_system_permission("system.audit.view"))],
    tags=["agent:esign"],
)
async def global_get_ai_detect_overlay_job(
    job_id: str,
    current_user: CurrentUser,
) -> Any:
    """Poll a global overlay AI detection job started by the current admin."""
    from src.services.overlay_ai_jobs import (
        OverlayAiJobError,
        get_overlay_ai_job,
        public_job,
    )

    try:
        job = await get_overlay_ai_job(
            job_id=job_id,
            user_id=current_user.id,
            client_id=0,
        )
    except OverlayAiJobError as exc:
        raise _overlay_ai_http_error(exc) from exc
    return OverlayAIDetectJobStatus.model_validate(public_job(job))


@global_router.post(
    "/preview-pdf",
    operation_id="preview_esign_pdf",
    dependencies=[Depends(get_admin_user)],
)
async def preview_pdf(
    request: EsignPreviewPdfRequest,
    current_user: CurrentUser,
) -> Response:
    """Generate a preview PDF for the global template editor (platform admins).

    A base PDF named by ``s3_key`` must be a global template's file; a
    carrier's template previews through ``preview_carrier_esign_pdf``.
    """
    return await _render_preview_pdf(request, client_id=None)


@pages_router.post(
    "/preview-pdf",
    operation_id="preview_carrier_esign_pdf",
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def preview_carrier_pdf(
    request: EsignPreviewPdfRequest,
    current_user: CurrentUser,
    client: ClientDep,
) -> Response:
    """Generate a preview PDF for a carrier's template editor.

    A base PDF named by ``s3_key`` must be the carrier's own file or a global
    template's file, the rule template downloads apply.
    """
    return await _render_preview_pdf(request, client_id=client.id)


async def _render_preview_pdf(
    request: EsignPreviewPdfRequest, *, client_id: int | None
) -> Response:
    """Compile the editor's template with sample values and render it as a PDF.

    Compiles the provided HTML with sample field values built from
    ``fields_definition``, replaces any remaining ``{{...}}`` placeholders
    with readable labels, and delegates to ``pdf_service.generate_preview_pdf``
    which builds mock signers internally. ``client_id`` is the carrier whose
    files ``s3_key`` may name; ``None`` admits global template files only.
    """
    import asyncio
    import re as _re

    from fleetmule_core.services.docs.pdf import pdf_service

    logger.info(
        "esign_preview_pdf_request",
        client_id=client_id,
        renderer_type=str(request.renderer_type),
        has_overlay_config=request.overlay_config is not None,
        overlay_config_keys=list(request.overlay_config.keys())
        if isinstance(request.overlay_config, dict)
        else None,
        s3_key=request.s3_key,
        has_content_html=bool(request.content_html),
    )

    # Build sample values and compile HTML
    sample_values = build_sample_values(request.fields_definition)
    compiled_html = compile_esign_html(request.content_html, sample_values)

    # Replace any remaining unfilled placeholders with readable labels
    def _label_replacer(m: _re.Match) -> str:
        key = m.group(1) if m.lastindex else m.group(0).strip("{}")
        return format_field_label(key)

    compiled_html = _re.sub(r"\{\{([^}]+)\}\}", _label_replacer, compiled_html)

    if request.renderer_type == RendererType.weasyprint:
        # WeasyPrint: render full HTML+CSS document directly
        try:
            pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                pdf_service.generate_weasyprint_pdf,
                compiled_html,
            )
        except RuntimeError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Failed to render document. Check the HTML/CSS syntax.",
            ) from None
    elif request.renderer_type == RendererType.pdf_overlay:
        # PDF overlay: stamp values onto base PDF
        if request.overlay_config is None:
            logger.warning("esign_preview_pdf_missing_overlay_config")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="overlay_config is required for pdf_overlay renderer",
            )
        from fleetmule_core.services.docs.pdf.signed_document_pdf import (
            EXAMPLE_SIGNATURE_B64,
        )

        # Inject sample signature into overlay signature fields for preview.
        # Always override — build_sample_values may have set an HTML
        # placeholder which would fail base64 decoding in the renderer.
        sig_fields = request.overlay_config.get("signatures", {})
        if sig_fields and EXAMPLE_SIGNATURE_B64:
            for field_id in sig_fields:
                sample_values[field_id] = EXAMPLE_SIGNATURE_B64

        preprocessed_values = preprocess_overlay_field_values(
            sample_values, request.overlay_config
        )

        base_pdf_bytes = None
        if request.s3_key:
            # The bytes come back in the response, so the key is held to the
            # same read rule as a template download: no other carrier's file.
            if not is_readable_key(request.s3_key, client_id):
                logger.warning(
                    "esign_preview_pdf_invalid_s3_key",
                    client_id=client_id,
                    s3_key=request.s3_key,
                )
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid PDF reference.",
                )
            from fleetmule_core.integrations.s3 import get_s3_service

            s3_svc = get_s3_service()
            base_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                s3_svc.download_file,
                request.s3_key,
            )

        # Fallback: generate blank placeholder PDF for preview when no base PDF is available
        if base_pdf_bytes is None and not request.overlay_config.get("base_pdf_asset"):
            from io import BytesIO as _BytesIO

            from reportlab.lib.pagesizes import letter as _letter
            from reportlab.pdfgen import canvas as _rl_canvas

            page_count = max(1, int(request.overlay_config.get("page_count", 1)))
            buf = _BytesIO()
            c = _rl_canvas.Canvas(buf, pagesize=_letter)
            for _ in range(page_count):
                # Draw a light border and "Upload PDF" watermark so user knows it's a placeholder
                w, h = _letter
                c.setStrokeColorRGB(0.85, 0.85, 0.85)
                c.setLineWidth(1)
                c.rect(36, 36, w - 72, h - 72)
                c.setFillColorRGB(0.8, 0.8, 0.8)
                c.setFont("Helvetica", 24)
                c.drawCentredString(w / 2, h / 2, "Base PDF Preview")
                c.setFont("Helvetica", 14)
                c.drawCentredString(
                    w / 2, h / 2 - 30, "Upload a PDF to see the final result"
                )
                c.showPage()
            c.save()
            base_pdf_bytes = buf.getvalue()
            buf.close()

        try:
            overlay_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                pdf_service.generate_overlay_pdf,
                request.overlay_config,
                preprocessed_values,
                base_pdf_bytes,
            )
        except (ValueError, FileNotFoundError) as exc:
            logger.warning(
                "esign_preview_pdf_overlay_generation_failed",
                error=str(exc),
                has_s3_key=bool(request.s3_key),
                has_base_pdf_bytes=base_pdf_bytes is not None,
                has_base_pdf_asset=bool(request.overlay_config.get("base_pdf_asset")),
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A base PDF is required. Upload a PDF or set base_pdf_asset in the overlay config.",
            ) from None

        # Build mock signers from signer_roles for the signatures page
        from io import BytesIO
        from types import SimpleNamespace

        from pypdf import PdfReader, PdfWriter

        mock_signer_roles: list[dict] = []
        if request.fields_definition:
            fd = (
                request.fields_definition
                if isinstance(request.fields_definition, dict)
                else (
                    request.fields_definition.model_dump()
                    if hasattr(request.fields_definition, "model_dump")
                    else {}
                )
            )
            mock_signer_roles = fd.get("signer_roles", [])

        mock_signers = []
        for role in mock_signer_roles:
            mock_signers.append(
                SimpleNamespace(
                    name=role.get("label", "Signer"),
                    email=f"{role.get('role', 'signer')}@example.com",
                    signed_at=datetime.now(UTC),
                    ip_address="192.168.1.1",
                    signature_data=EXAMPLE_SIGNATURE_B64,
                )
            )
        if not mock_signers:
            mock_signers.append(
                SimpleNamespace(
                    name="Signer Name",
                    email="signer@example.com",
                    signed_at=datetime.now(UTC),
                    ip_address="192.168.1.1",
                    signature_data=EXAMPLE_SIGNATURE_B64,
                )
            )

        # Generate signatures page and merge with overlay PDF
        sig_page_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_signatures_page_pdf,
            request.template_name or "Preview",
            mock_signers,
        )

        writer = PdfWriter()
        overlay_reader = PdfReader(BytesIO(overlay_pdf_bytes))
        for page in overlay_reader.pages:
            writer.add_page(page)
        sig_reader = PdfReader(BytesIO(sig_page_bytes))
        for page in sig_reader.pages:
            writer.add_page(page)

        output = BytesIO()
        writer.write(output)
        pdf_bytes = output.getvalue()
        output.close()
    else:
        # Default HTML: ReportLab html_to_flowables pipeline
        signer_roles: list[dict] = []
        if request.fields_definition:
            fd = (
                request.fields_definition
                if isinstance(request.fields_definition, dict)
                else (
                    request.fields_definition.model_dump()
                    if hasattr(request.fields_definition, "model_dump")
                    else {}
                )
            )
            signer_roles = fd.get("signer_roles", [])

        pdf_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_preview_pdf,
            compiled_html,
            request.template_name or "Preview",
            signer_roles,
        )
    return Response(content=pdf_bytes, media_type="application/pdf")


@router.post(
    "/attachments/upload",
    tags=["esign", "agent:docs_esign"],
    response_model=EsignAttachmentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    operation_id="upload_esign_attachment",
    openapi_extra=agent_action(
        "file_document",
        brief="Stores a PDF, PNG, JPEG, DOC or DOCX (10 MB max) and returns its s3_key to attach to a template or agreement. Attaches and sends nothing by itself.",
        params={
            "file": "The file to store: an attachment the user sent in this chat. PDF, PNG, JPEG, DOC or DOCX, up to 10 MB.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def upload_esign_attachment(
    client: ClientDep,
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> EsignAttachmentUploadResponse:
    """Upload a file to be used as an eSign template or agreement attachment."""
    try:
        from uuid import uuid4

        from fleetmule_core.integrations.s3 import get_s3_service

        max_size = 10 * 1024 * 1024  # 10MB
        content = await file.read()
        if len(content) > max_size:
            raise HTTPException(
                status_code=413,
                detail="File too large. Maximum size is 10MB.",
            )

        # Validate file magic bytes — Content-Type header is client-controlled and
        # cannot be trusted for security enforcement.
        detected_type = detect_content_type(content)
        # DOCX files have ZIP magic bytes — trust header only for known Office types
        header_content_type = file.content_type or "application/octet-stream"
        if detected_type == "application/zip" and header_content_type in {
            "application/msword",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }:
            detected_type = (
                header_content_type  # trust header for zip-based office formats
            )

        # Check membership, not merely "was something detected": the sniffer
        # recognizes types this endpoint does not accept (HTML, for one), and
        # `is not None` would wave those through.
        if detected_type not in _ESIGN_ATTACHMENT_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail="File content does not match any allowed file type. Allowed: PDF, PNG, JPEG, DOC, DOCX.",
            )
        # Use the server-detected type, not the client-supplied Content-Type header.
        content_type = detected_type

        s3_service = get_s3_service()
        safe_name = sanitize_filename(file.filename or "attachment")
        s3_key = f"esign/attachments/{client.id}/{uuid4()}/{safe_name}"

        uploaded = s3_service.upload_file(
            file_content=content,
            object_name=s3_key,
            content_type=detected_type,
        )
        if not uploaded:
            raise HTTPException(status_code=500, detail="Failed to upload file.")

        logger.info(
            "esign_attachment_uploaded",
            client_id=client.id,
            user_id=current_user.id,
            s3_key=s3_key,
            size_bytes=len(content),
        )

        return EsignAttachmentUploadResponse(
            s3_key=s3_key,
            filename=safe_name,
            content_type=content_type,
            size_bytes=len(content),
        )
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("upload_esign_attachment_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload esign attachment",
        ) from exc


@router.get(
    "/templates",
    response_model=FleetPage[EsignTemplateListRead],
    operation_id="list_esign_templates",
    openapi_extra=agent_brief(
        "Lists the carrier's active e-sign templates (what can be sent), no content. Platform library: list_importable_esign_templates. One in full: get_esign_template.",
        params={
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List eSign templates (excludes content_html for performance)."""
    stmt = select(EsignTemplate).where(
        EsignTemplate.client_id == client.id,
        EsignTemplate.status == EsignStatus.active,
    )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": EsignTemplate.created_at,
            "title": EsignTemplate.name,
        },
        default_column=EsignTemplate.created_at,
    )

    async def transform(items: list) -> list:
        return [
            EsignTemplateListRead(
                **{
                    k: v
                    for k, v in t.model_dump().items()
                    if k
                    not in (
                        "content_html",
                        "fields_definition",
                        "attachments",
                        "renderer_type",
                    )
                },
                is_form_based=bool(t.content_html),
                signer_count=len(
                    (t.fields_definition or {}).get("signers")
                    or (t.fields_definition or {}).get("signer_roles")
                    or []
                ),
                signer_roles=(t.fields_definition or {}).get("signer_roles") or None,
            )
            for t in items
        ]

    try:
        return await paginate(db, stmt, transformer=transform)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("list_templates_failed", client_id=client.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load templates",
        ) from exc


@router.get(
    "/templates/library",
    response_model=list[EsignTemplateListRead],
    operation_id="list_importable_esign_templates",
    openapi_extra=agent_brief(
        "Lists the platform's ready-made e-sign templates this carrier may import. The carrier's own: list_esign_templates; to import: import_esign_global_template.",
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def list_importable_templates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List global templates available for import into this carrier."""
    result = await db.exec(
        select(EsignTemplate)
        .where(
            EsignTemplate.is_global == True,  # noqa: E712
            EsignTemplate.is_importable == True,  # noqa: E712
            EsignTemplate.status == EsignStatus.active,
        )
        .order_by(EsignTemplate.name)
    )
    templates = result.all()
    return [
        EsignTemplateListRead(
            **{
                k: v
                for k, v in t.model_dump().items()
                if k
                not in (
                    "content_html",
                    "fields_definition",
                    "attachments",
                    "renderer_type",
                )
            },
            is_form_based=bool(t.content_html),
            signer_count=len(
                (t.fields_definition or {}).get("signers")
                or (t.fields_definition or {}).get("signer_roles")
                or []
            ),
            signer_roles=(t.fields_definition or {}).get("signer_roles") or None,
        )
        for t in templates
    ]


@router.get(
    "/templates/overlay-ai-config",
    response_model=OverlayAIConfigResponse,
    operation_id="get_esign_overlay_ai_config",
    openapi_extra=agent_brief(
        "Returns the page limit and batch size of AI field detection on PDF templates. Check the PDF fits before ai_detect_esign_overlay_fields.",
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
    tags=["agent:esign"],
)
async def get_overlay_ai_config_endpoint() -> OverlayAIConfigResponse:
    """Return overlay AI limits for the template editor."""
    from src.services.overlay_ai_service import get_overlay_ai_config

    return OverlayAIConfigResponse(**get_overlay_ai_config())


@pages_router.post(
    "/templates/pdf-pages",
    response_model=TemplatePdfPagesResponse,
    operation_id="mutate_esign_template_pdf_pages",
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def mutate_template_pdf_pages(
    request: TemplatePdfPagesRequest,
    current_user: CurrentUser,
    client: ClientDep,
) -> TemplatePdfPagesResponse:
    """Insert a blank page after ``page_index`` or delete that page."""
    logger.info(
        "template_pdf_pages",
        user_id=current_user.id,
        client_id=client.id,
        action=request.action,
        page_index=request.page_index,
    )
    return await _mutate_template_pdf_pages(
        request,
        new_s3_prefix=f"esign/attachments/{client.id}",
        tenant_prefixes=(
            f"esign/attachments/{client.id}/",
            f"esign/{client.id}/",
        ),
    )


@router.get(
    "/templates/{template_id}",
    response_model=EsignTemplateRead,
    operation_id="get_esign_template",
    openapi_extra=agent_brief(
        "One template in full, including content_html, fields_definition and attachments, which list_esign_templates leaves out.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates.",
        },
    ),
)
async def get_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Any:
    """Get a single eSign template with full content (including content_html)."""
    try:
        template = await EsignTemplate.find(db, template_id)
        if template is None or template.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
            )
        return template
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("get_template_failed", template_id=template_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load template",
        ) from exc


@router.post(
    "/templates",
    response_model=EsignTemplateRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_esign_template",
    openapi_extra=agent_action(
        "other",
        brief="Creates an e-sign template from HTML, PDF (s3_key) or overlay_config. Content comes from the user, never a placeholder. Sends nothing: create_esign_agreement.",
        params={
            "name": "Template name shown in lists; also the default title of agreements sent from it.",
            "description": "Short description shown in the template list.",
            "category": "Kind of document: onboarding, safety, contract or pev. Default onboarding.",
            "content_html": "HTML body of a form-based template, with {{field_id}} placeholders for its fields. Give this, s3_key or overlay_config.",
            "s3_key": "Storage key of the template's PDF, as returned by upload_esign_attachment. For PDF templates.",
            "fields_definition": "JSON describing the signer roles and the sections of fields (id, label, type, required, signer_role, filled_by, auto_fill) the sender or signer fills. Default empty.",
            "renderer_type": "How the document is built: html (form-based, default), pdf_overlay (fields placed over an uploaded PDF) or weasyprint.",
            "overlay_config": "Field boxes (page, position, size, type) placed over the PDF for pdf_overlay; produced by AI detection (get_esign_overlay_ai_job result) or the editor.",
            "is_importable": "Whether the platform library may offer it for import. Only matters for global templates; leave the default.",
            "attachments": "Extra files bundled with the document, a list of {s3_key, filename, content_type, size_bytes}; upload each with upload_esign_attachment first and pass what it returns. They go out with every agreement from this template.",
        },
        server_owned={
            "is_global": "The server always creates a carrier template and ignores this flag; only platform admins manage global templates.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def create_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_in: EsignTemplateCreate,
    client: ClientDep,
) -> Any:
    """Create a new eSign template."""
    try:
        if (
            not template_in.s3_key
            and not template_in.content_html
            and not template_in.overlay_config
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Either s3_key (PDF upload), content_html (form-based), or overlay_config (PDF overlay) is required",
            )
        require_own_template_keys(
            client.id,
            s3_key=template_in.s3_key,
            attachments=template_in.attachments,
        )
        template = EsignTemplate(
            client_id=client.id,
            is_global=False,
            **template_in.model_dump(exclude={"is_global"}),
        )
        await template.save(db)
        return template
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("create_template_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create template",
        ) from exc


@router.patch(
    "/templates/{template_id}",
    response_model=EsignTemplateRead,
    operation_id="update_esign_template",
    openapi_extra=agent_action(
        "other",
        brief="Edits a template: name, category, content, fields, signing options or status (archived hides it). Refused when locked: copy_esign_template first. Sends nothing.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates.",
            "name": "New template name.",
            "description": "New short description.",
            "category": "Kind of document: onboarding, safety, contract or pev.",
            "status": "active or archived. archived hides the template from sending (delete_esign_template does the same).",
            "content_html": "New HTML body with {{field_id}} placeholders, for a form-based template. Replaces the old body.",
            "s3_key": "Storage key of a replacement PDF, as returned by upload_esign_attachment.",
            "fields_definition": "JSON describing the signer roles and the sections of fields (id, label, type, required, signer_role, filled_by, auto_fill) the sender or signer fills. Replaces the old definition.",
            "is_importable": "Whether the platform library may offer it for import. Only matters for global templates; leave alone.",
            "renderer_type": "How the document is built: html, pdf_overlay or weasyprint.",
            "overlay_config": "Field boxes placed over the PDF for pdf_overlay, e.g. from get_esign_overlay_ai_job. Replaces the old config.",
            "attachments": "Extra files bundled with the document, a list of {s3_key, filename, content_type, size_bytes}; upload each with upload_esign_attachment first and pass what it returns. Replaces the old list.",
            "signing_mode": "What signers see: guided (step-by-step), inline (document with fields on it) or choice (signer picks).",
            "default_signer_order_mode": "Default signing order for agreements from this template: sequential (one after another) or parallel (all at once).",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def update_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    template_in: EsignTemplateUpdate,
    client: ClientDep,
) -> Any:
    """Update an eSign template."""
    try:
        template = await EsignTemplate.find(db, template_id)
        if template is None or template.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
            )
        if template.locked_at is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Template is locked and cannot be modified. Copy it first to make changes.",
            )
        changes = template_in.model_dump(exclude_unset=True)
        require_own_template_keys(
            client.id,
            s3_key=changes.get("s3_key"),
            attachments=changes.get("attachments"),
            existing_s3_key=template.s3_key,
            existing_attachments=template.attachments,
        )
        for key, value in changes.items():
            setattr(template, key, value)
        await template.save(db)
        return template
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_template_failed", template_id=template_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update template",
        ) from exc


@router.get(
    "/templates/{template_id}/download",
    response_model=DownloadUrlResponse,
    operation_id="download_esign_template",
    openapi_extra=agent_brief(
        "Returns a one-hour download link for the PDF uploaded to a template (PDF templates only). The signed copy of a sent agreement: download_esign_agreement.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates.",
        },
    ),
)
async def download_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Any:
    """Download template PDF via presigned URL."""
    template = await EsignTemplate.find(db, template_id)
    if template is None or template.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
        )

    if not template.s3_key:
        raise HTTPException(
            status_code=404, detail="Template has no downloadable PDF file"
        )

    # A row saved before the key check may hold another company's key. Answer
    # exactly as for a missing file, before any storage call, so the response
    # never shows whether that key exists.
    safe_key = safe_template_key(template)
    if safe_key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in storage",
        )

    from fleetmule_core.integrations.s3 import get_s3_service

    s3_service = get_s3_service()

    if not s3_service.object_exists(safe_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in storage",
        )

    url = s3_service.get_presigned_download_url(
        object_name=safe_key,
        expiration=3600,
        filename=content_disposition_filename(
            f"{template.name}.pdf", fallback=f"template-{template.id}.pdf"
        ),
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for template",
        )

    return {"url": url}


@router.post(
    "/templates/{template_id}/preview",
    response_model=EsignTemplatePreviewResponse,
    operation_id="preview_esign_template",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Renders a form-based template's HTML with sample values. Sends and saves nothing. Not for PDF-only templates. A driver's real data: send_esign_preview.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates.",
            "body": "Optional {custom_values: {field_id: text}} that replaces generated sample values for those fields.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def preview_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
    preview_in: EsignTemplatePreviewRequest | None = None,
) -> Any:
    """Preview a template's compiled HTML with sample data.

    Replaces ``{{field_id}}`` placeholders with generated sample values based
    on each field's type.  An optional ``custom_values`` dict in the request
    body can override individual sample values.
    """
    try:
        template = await EsignTemplate.find(db, template_id)
        if template is None or template.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
            )

        if not template.content_html:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Template has no HTML content for preview",
            )

        # Collect all field defs for the response
        fields_definition = template.fields_definition or {}
        all_fields: list[dict] = []
        for section in fields_definition.get("sections", []):
            all_fields.extend(section.get("fields", []))

        # Build sample values, then apply any caller-supplied overrides
        sample_values = build_sample_values(fields_definition)
        if preview_in and preview_in.custom_values:
            sample_values.update(preview_in.custom_values)

        compiled_html = compile_esign_html(template.content_html, sample_values)

        return EsignTemplatePreviewResponse(html=compiled_html, fields=all_fields)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "preview_template_failed", template_id=template_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to preview template",
        ) from exc


@router.delete(
    "/templates/{template_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="delete_esign_template",
    openapi_extra=agent_action(
        "delete_record",
        brief="Archives (soft-deletes) an e-sign template so it is no longer offered; agreements already sent are untouched.",
        params={"template_id": "Id of the e-sign template; list_esign_templates."},
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def delete_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Response:
    """Soft-delete (archive) a template."""
    try:
        template = await EsignTemplate.find(db, template_id)
        if template is None or template.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
            )
        template.status = EsignStatus.archived
        await template.save(db)
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "delete_template_failed", template_id=template_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete template",
        ) from exc


@router.post(
    "/templates/{template_id}/lock",
    response_model=EsignTemplateRead,
    operation_id="lock_esign_template",
    openapi_extra=agent_action(
        "other",
        brief="Locks a template so it can no longer be edited; safe to repeat. No unlock exists: copy_esign_template makes an editable copy. Sent agreements are unaffected.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def lock_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Any:
    """Lock a template to prevent further edits or deletion.

    Idempotent — if already locked, returns the current state without error.
    """
    try:
        template = await EsignTemplate.find(db, template_id)
        if template is None or template.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
            )
        if template.locked_at is None:
            template.locked_at = datetime.now(UTC)
            template.locked_by_id = current_user.id
            await template.save(db)
        return template
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "lock_template_failed", template_id=template_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to lock template",
        ) from exc


async def _copy_file_for_carrier(
    template: EsignTemplate, dest_client_id: int
) -> str | None:
    """Give a template copied into a carrier its own copy of the PDF file."""
    if not template.s3_key:
        return None
    from fleetmule_core.integrations.s3 import get_s3_service

    try:
        return await asyncio.to_thread(
            copy_template_file_for_carrier,
            get_s3_service(),
            template.s3_key,
            source_client_id=template.client_id,
            dest_client_id=dest_client_id,
        )
    except TemplateFileCopyError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not copy the template file. Try again later.",
        ) from exc


@router.post(
    "/templates/{template_id}/copy",
    response_model=EsignTemplateRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="copy_esign_template",
    openapi_extra=agent_action(
        "other",
        brief="Duplicates a template as a new, unlocked '(Copy)' template with its fields. Use it to change a locked template. Nothing is sent; the original is untouched.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates. Library templates can be copied too.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def copy_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
    client: ClientDep,
) -> Any:
    """Deep-copy a client-scoped template (including fields/schema JSON).

    The copy is always unlocked regardless of the source template's lock state
    and is always scoped to the current client (never global) — copying a
    global template via this endpoint produces a client-scoped copy, not
    another global. Creating/managing global templates is a separate
    super-admin flow and requires ESIGN_GLOBAL_MANAGE.
    """
    try:
        template = await EsignTemplate.find(db, template_id)
        if template is None or (
            template.client_id != client.id and not template.is_global
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
            )

        new_s3_key = await _copy_file_for_carrier(template, client.id)
        new_template = EsignTemplate(
            client_id=client.id,
            # Copies are always client-scoped; see docstring. Prevents a holder of
            # ESIGN_MANAGE from minting a new global template without
            # ESIGN_GLOBAL_MANAGE.
            is_global=False,
            is_importable=template.is_importable,
            name=f"{template.name} (Copy)",
            description=template.description,
            category=template.category,
            s3_key=new_s3_key,
            status=EsignStatus.active,
            content_html=template.content_html,
            fields_definition=copy.deepcopy(template.fields_definition),
            renderer_type=template.renderer_type,
            overlay_config=copy.deepcopy(template.overlay_config),
            # The copy is never locked
            locked_at=None,
            locked_by_id=None,
        )
        await new_template.save(db)
        return new_template
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("copy_template_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to copy template",
        ) from exc


@router.get(
    "/templates/{template_id}/send-preview",
    response_model=EsignSendPreview,
    operation_id="send_esign_preview",
    openapi_extra=agent_brief(
        "Shows what sending a template would pre-fill from a driver and which fields the sender must still supply. Sends NOTHING; sending is create_esign_agreement.",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates. Library templates work too.",
            "entity_type": "Who the document is for: driver (default), employer or candidate. Only 'driver' with an entity_id pre-fills.",
            "entity_id": "Id of the driver to pre-fill from (find it with list_drivers); 0 (default) pre-fills nothing from a driver.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def send_preview(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    template_id: int,
    entity_type: EsignAgreementEntityType = Query(
        default=EsignAgreementEntityType.driver
    ),
    entity_id: int = Query(default=0),
) -> EsignSendPreview:
    """Return a send-preview for a template, enriched with auto-fill values.

    Walks all fields in the template and resolves auto-fill values from the
    entity context (driver + client).  Also marks which fields are required
    to be filled by the sender before sending.
    """
    # 1. Load template — accept both client-owned and global templates
    template = await EsignTemplate.find(db, template_id)
    if template is None or (template.client_id != client.id and not template.is_global):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Template not found"
        )

    # 2. Build auto-fill context from entity (driver) + client
    driver: Driver | None = None
    if entity_type == EsignAgreementEntityType.driver and entity_id > 0:
        result = await db.exec(
            select(Driver).where(
                Driver.id == entity_id,
                Driver.client_id == client.id,
            )
        )
        driver = result.one_or_none()

    # Load driver application for address/extra fields
    driver_application: DriverApplication | None = None
    vehicle: Vehicle | None = None
    if driver is not None:
        app_result = await db.exec(
            select(DriverApplication)
            .where(DriverApplication.driver_id == driver.id)
            .options(
                lazyload(DriverApplication.employment_history),
                lazyload(DriverApplication.address_history),
                lazyload(DriverApplication.violations),
                lazyload(DriverApplication.accidents),
                lazyload(DriverApplication.unemployment_periods),
                lazyload(DriverApplication.driving_experience),
            )
        )
        driver_application = app_result.one_or_none()

        # Load actively-assigned vehicle
        assignment_result = await db.exec(
            select(VehicleAssignment)
            .where(
                VehicleAssignment.driver_id == driver.id,
                VehicleAssignment.client_id == client.id,
                VehicleAssignment.status == AssignmentStatus.active,
            )
            .limit(1)
        )
        assignment = assignment_result.one_or_none()
        if assignment:
            vehicle_result = await db.exec(
                select(Vehicle).where(Vehicle.id == assignment.vehicle_id)
            )
            vehicle = vehicle_result.one_or_none()

    auto_fill_context: dict = {}
    from fleetmule_core.services.docs.templates import template_service

    auto_fill_context = template_service.build_context(
        client=client,
        driver=driver,
        driver_application=driver_application,
        vehicle=vehicle,
    )

    # 3. Resolve auto-fill values
    auto_fill_values = resolve_auto_fill_values(
        template.fields_definition,
        auto_fill_context,
    )

    # 4. Walk all fields and build preview sections
    fields_definition = template.fields_definition or {}
    preview_sections: list[EsignSendPreviewSection] = []
    total_fields = 0
    sender_required_count = 0

    for section in fields_definition.get("sections", []):
        preview_fields: list[EsignSendPreviewField] = []
        for field in section.get("fields", []):
            field_id = field.get("id", "")
            filled_by = field.get("filled_by") or "signer"
            required = field.get("required", False)
            is_sender_required = filled_by == "sender" and required
            af_key = field.get("auto_fill")
            auto_fill_value = auto_fill_values.get(field_id)
            auto_fill_source = af_key if af_key and auto_fill_value else None

            preview_fields.append(
                EsignSendPreviewField(
                    id=field_id,
                    label=field.get("label", field_id),
                    type=field.get("type", "text"),
                    required=required,
                    filled_by=filled_by,
                    sender_required=is_sender_required,
                    placeholder=field.get("placeholder"),
                    options=field.get("options"),
                    default_value=field.get("default_value"),
                    auto_fill_value=auto_fill_value,
                    auto_fill_source=auto_fill_source,
                    signer_role=field.get("signer_role"),
                    description=field.get("description"),
                )
            )
            total_fields += 1
            if is_sender_required:
                sender_required_count += 1

        preview_sections.append(
            EsignSendPreviewSection(
                id=section.get("id", ""),
                title=section.get("title", ""),
                description=section.get("description"),
                fields=preview_fields,
            )
        )

    return EsignSendPreview(
        template_id=template.id,
        template_name=template.name,
        sections=preview_sections,
        total_fields_count=total_fields,
        sender_required_fields_count=sender_required_count,
    )


@router.post(
    "/templates/import/{global_template_id}",
    response_model=EsignTemplateRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="import_esign_global_template",
    openapi_extra=agent_action(
        "other",
        brief="Copies a platform library template into this carrier as its own editable template. Nothing is sent. Browse the library with list_importable_esign_templates.",
        params={
            "global_template_id": "Id of the platform library template to import; find it with list_importable_esign_templates.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def import_global_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    global_template_id: int,
    client: ClientDep,
) -> Any:
    """Import a global template into this client's scope."""
    try:
        template = await EsignTemplate.find(db, global_template_id)
        if not template or not template.is_global:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Global template not found",
            )
        if not template.is_importable:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Global template not found",
            )

        new_s3_key = await _copy_file_for_carrier(template, client.id)
        new_template = EsignTemplate(
            client_id=client.id,
            name=template.name,
            description=template.description,
            category=template.category,
            s3_key=new_s3_key,
            content_html=template.content_html,
            fields_definition=template.fields_definition,
            renderer_type=template.renderer_type,
            overlay_config=template.overlay_config,
            status=EsignStatus.active,
            is_global=False,
            is_importable=False,
        )
        await new_template.save(db)
        return new_template
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "import_global_template_failed",
            global_template_id=global_template_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to import global template",
        ) from exc


# ---------------------------------------------------------------------------
# Template Packages (reusable groups of templates)
# ---------------------------------------------------------------------------


def _build_template_package_read(
    pkg: EsignTemplatePackage,
) -> EsignTemplatePackageRead:
    templates = [
        EsignTemplatePackageTemplateRead(
            id=item.template.id,
            name=item.template.name,
            category=item.template.category,
            order=item.order,
        )
        for item in sorted(pkg.items, key=lambda i: i.order)
        if item.template is not None
    ]
    return EsignTemplatePackageRead(
        id=pkg.id,
        client_id=pkg.client_id,
        name=pkg.name,
        description=pkg.description,
        status=pkg.status,
        templates=templates,
        created_at=pkg.created_at,
        updated_at=pkg.updated_at,
    )


async def _load_template_package_for_read(
    db: AsyncSessionDep,
    *,
    package_id: int,
    client_id: int,
) -> EsignTemplatePackage | None:
    """Fetch a template package with `items` and `items.template` eagerly
    loaded so `_build_template_package_read` can walk the nested relationship
    without triggering a lazy-load in the async session (which would raise
    `MissingGreenlet`).

    Uses `populate_existing=True` so loader options apply even when the
    instance is already in the session's identity map — otherwise
    `create`/`update` would hand back the stale in-session pkg with its
    pre-mutation `items` collection and the response would silently lose
    freshly-added items.
    """
    result = await db.exec(
        select(EsignTemplatePackage)
        .where(
            EsignTemplatePackage.id == package_id,
            EsignTemplatePackage.client_id == client_id,
        )
        .options(
            selectinload(EsignTemplatePackage.items).selectinload(
                EsignTemplatePackageItem.template
            )
        )
        .execution_options(populate_existing=True)
    )
    return result.one_or_none()


def _build_template_package_list_read(
    pkg: EsignTemplatePackage,
) -> EsignTemplatePackageListRead:
    return EsignTemplatePackageListRead(
        id=pkg.id,
        client_id=pkg.client_id,
        name=pkg.name,
        description=pkg.description,
        status=pkg.status,
        template_count=len(pkg.items),
        created_at=pkg.created_at,
        updated_at=pkg.updated_at,
    )


async def _validate_template_ids_for_client(
    db: AsyncSessionDep,
    template_ids: list[int],
    client_id: int,
) -> None:
    """Validate that every id in `template_ids` exists and is either owned by
    the given client or marked as a global template.

    Rejects empty input, duplicate ids, and missing/foreign ids in a single DB
    round-trip. Raises HTTPException on any failure.
    """
    if not template_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one template_id is required",
        )
    if len(set(template_ids)) != len(template_ids):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Duplicate template_ids are not allowed",
        )

    result = await db.execute(
        select(EsignTemplate.id).where(
            EsignTemplate.id.in_(template_ids),
            or_(
                EsignTemplate.client_id == client_id,
                EsignTemplate.is_global.is_(True),
            ),
        )
    )
    found_ids = {row[0] for row in result.all()}
    missing = [tid for tid in template_ids if tid not in found_ids]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template(s) not found: {missing}",
        )


@router.post(
    "/template-packages",
    response_model=EsignTemplatePackageRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_esign_template_package",
    openapi_extra=agent_action(
        "other",
        brief="Saves a named, ordered bundle of existing templates for reuse. Sends nothing; sending one is create_esign_package. archive_esign_template_package removes it.",
        params={
            "name": "Name of the bundle, shown in lists.",
            "description": "Short description of what the bundle is for.",
            "template_ids": "Ids of the templates in the bundle, in signing order; they must be this carrier's or library templates (list_esign_templates).",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def create_template_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    package_in: EsignTemplatePackageCreate,
) -> Any:
    """Create a reusable template package."""
    try:
        await _validate_template_ids_for_client(db, package_in.template_ids, client.id)

        pkg = EsignTemplatePackage(
            client_id=client.id,
            name=package_in.name,
            description=package_in.description,
        )
        await pkg.save(db)

        for order_idx, template_id in enumerate(package_in.template_ids, start=1):
            item = EsignTemplatePackageItem(
                package_id=pkg.id,
                template_id=template_id,
                order=order_idx,
            )
            db.add(item)
        await db.commit()

        # Re-fetch with eager-loaded `items.template` so the response model can
        # walk into each template without a lazy-load (MissingGreenlet).
        loaded_pkg = await _load_template_package_for_read(
            db, package_id=pkg.id, client_id=client.id
        )
        assert loaded_pkg is not None  # we just created it
        return _build_template_package_read(loaded_pkg)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("create_template_package_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create template package",
        ) from exc


@router.get(
    "/template-packages",
    response_model=FleetPage[EsignTemplatePackageListRead],
    operation_id="list_esign_template_packages",
    openapi_extra=agent_brief(
        "Lists saved template bundles (not sent documents), with template counts. Sent packages: list_esign_packages. Single templates: list_esign_templates.",
        params={
            "search": "Matches the bundle's name (substring, case-insensitive).",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def list_template_packages(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    search: str | None = Query(None, max_length=256),
) -> Any:
    """List template packages for the client."""
    stmt = (
        select(EsignTemplatePackage)
        .where(
            EsignTemplatePackage.client_id == client.id,
            EsignTemplatePackage.status == EsignStatus.active,
        )
        .options(selectinload(EsignTemplatePackage.items))
    )
    if search:
        pattern = f"%{escape_ilike(search)}%"
        stmt = stmt.where(EsignTemplatePackage.name.ilike(pattern))

    # Correlated count of package items so the "Templates" column is sortable
    # server-side (template_count = number of templates in the package).
    template_count_expr = (
        select(func.count(EsignTemplatePackageItem.id))
        .where(EsignTemplatePackageItem.package_id == EsignTemplatePackage.id)
        .correlate(EsignTemplatePackage)
        .scalar_subquery()
    )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": EsignTemplatePackage.created_at,
            "name": EsignTemplatePackage.name,
            "template_count": template_count_expr,
        },
        default_column=EsignTemplatePackage.created_at,
    )

    async def transform(items: list) -> list:
        return [_build_template_package_list_read(pkg) for pkg in items]

    try:
        return await paginate(db, stmt, transformer=transform)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "list_template_packages_failed", client_id=client.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load template packages",
        ) from exc


@router.get(
    "/template-packages/{template_package_id}",
    response_model=EsignTemplatePackageRead,
    operation_id="get_esign_template_package",
    openapi_extra=agent_brief(
        "One template package (reusable bundle) with its templates in signing order. A bundle that was sent is an e-sign package: get_esign_package.",
        params={
            "template_package_id": "Id of the template package (a reusable bundle of templates); find it with list_esign_template_packages.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def get_template_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    template_package_id: int,
) -> Any:
    """Get a template package with its templates."""
    pkg = await _load_template_package_for_read(
        db, package_id=template_package_id, client_id=client.id
    )
    if pkg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Template package not found",
        )
    return _build_template_package_read(pkg)


@router.patch(
    "/template-packages/{template_package_id}",
    response_model=EsignTemplatePackageRead,
    operation_id="update_esign_template_package",
    openapi_extra=agent_action(
        "other",
        brief="Edits a template bundle's name, description or template list (template_ids replaces the whole ordered list). Sends nothing; already sent packages are untouched.",
        params={
            "template_package_id": "Id of the template package (a reusable bundle of templates); find it with list_esign_template_packages.",
            "name": "New name of the bundle.",
            "description": "New short description.",
            "template_ids": "New ordered list of template ids (signing order); replaces the whole list. Omit to keep the current templates.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def update_template_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    template_package_id: int,
    package_in: EsignTemplatePackageUpdate,
) -> Any:
    """Update a template package (name, description, and/or templates)."""
    try:
        pkg = await _load_template_package_for_read(
            db, package_id=template_package_id, client_id=client.id
        )
        if pkg is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Template package not found",
            )

        update_data = package_in.model_dump(exclude_unset=True)
        template_ids = update_data.pop("template_ids", None)

        for key, value in update_data.items():
            setattr(pkg, key, value)

        if template_ids is not None:
            await _validate_template_ids_for_client(db, template_ids, client.id)
            # Replace items in a single statement, then re-insert
            await db.execute(
                sa_delete(EsignTemplatePackageItem).where(
                    EsignTemplatePackageItem.package_id == pkg.id
                )
            )
            await db.flush()
            for order_idx, template_id in enumerate(template_ids, start=1):
                item = EsignTemplatePackageItem(
                    package_id=pkg.id,
                    template_id=template_id,
                    order=order_idx,
                )
                db.add(item)

        await db.commit()
        # Re-fetch with nested relationships loaded so the response can serialize
        # the new items + their templates without a lazy-load.
        loaded_pkg = await _load_template_package_for_read(
            db, package_id=pkg.id, client_id=client.id
        )
        assert loaded_pkg is not None  # we just updated it
        return _build_template_package_read(loaded_pkg)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_template_package_failed",
            template_package_id=template_package_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update template package",
        ) from exc


@router.delete(
    "/template-packages/{template_package_id}",
    response_model=EsignTemplatePackageRead,
    operation_id="archive_esign_template_package",
    openapi_extra=agent_action(
        "other",
        brief="Archives (soft-deletes) a template package so it is no longer offered. Packages already sent are untouched; archive_esign_package archives a sent one.",
        params={
            "template_package_id": "Id of the template package (a reusable bundle of templates); find it with list_esign_template_packages."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def archive_template_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    template_package_id: int,
) -> Any:
    """Archive a template package (soft delete)."""
    try:
        pkg = await _load_template_package_for_read(
            db, package_id=template_package_id, client_id=client.id
        )
        if pkg is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Template package not found",
            )
        pkg.status = EsignStatus.archived
        await db.commit()
        # Do NOT call db.refresh(pkg) here — bare refresh expires the `items`
        # relationship, which would force a lazy-load inside
        # `_build_template_package_read` and raise MissingGreenlet. The only
        # thing we mutated is `status`, which is already persisted, and the
        # already-loaded items are still valid in the session.
        return _build_template_package_read(pkg)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "delete_template_package_failed",
            template_package_id=template_package_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete template package",
        ) from exc


@router.get(
    "/agreements",
    response_model=FleetPage[EsignAgreementListRead],
    operation_id="list_esign_agreements",
    openapi_extra=agent_brief(
        "Lists sent agreements (one document each), newest first, with status and signers. Documents sent together: list_esign_packages. Templates: list_esign_templates.",
        params={
            "archived": "true lists archived agreements instead of active ones (default false).",
            "standalone": "true lists only agreements sent on their own, not those belonging to a package (default false).",
            "status": "Only agreements in this status: pending, partially_signed, completed or voided.",
            "search": "Matches agreement name, template name, or a signer's name or email (substring, case-insensitive).",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def list_agreements(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    archived: bool = False,
    standalone: bool = False,
    status: EsignAgreementStatus | None = None,
    search: str | None = Query(None, max_length=256),
) -> Any:
    """List eSign agreements for the client."""
    stmt = (
        select(EsignAgreement)
        .where(EsignAgreement.client_id == client.id)
        .options(
            selectinload(EsignAgreement.signers),
            selectinload(EsignAgreement.template),
        )
    )
    if archived:
        stmt = stmt.where(EsignAgreement.archived_at.is_not(None))
    else:
        stmt = stmt.where(EsignAgreement.archived_at.is_(None))
    if standalone:
        stmt = stmt.where(EsignAgreement.package_id.is_(None))
    if status:
        stmt = stmt.where(EsignAgreement.status == status)
    if search:
        pattern = f"%{escape_ilike(search)}%"
        matching_ids = (
            select(EsignAgreement.id)
            .outerjoin(
                EsignTemplate,
                EsignTemplate.id == EsignAgreement.template_id,
            )
            .outerjoin(
                EsignSigner,
                EsignSigner.agreement_id == EsignAgreement.id,
            )
            .where(
                EsignAgreement.client_id == client.id,
                or_(
                    EsignAgreement.name.ilike(pattern),
                    EsignTemplate.name.ilike(pattern),
                    EsignSigner.name.ilike(pattern),
                    EsignSigner.email.ilike(pattern),
                ),
            )
            .distinct()
        )
        stmt = stmt.where(EsignAgreement.id.in_(matching_ids))

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": EsignAgreement.created_at,
            "title": EsignAgreement.name,
            "status": EsignAgreement.status,
        },
        default_column=EsignAgreement.created_at,
    )

    async def transform(items: list) -> list:
        response = []
        for agreement in items:
            data = agreement.model_dump(exclude={"field_values", "attachments"})
            data["template_name"] = (
                agreement.template.name if agreement.template else None
            )
            data["signers"] = [
                {"name": s.name, "email": s.email, "status": s.status}
                for s in agreement.signers
            ]
            response.append(data)
        return response

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/agreements",
    response_model=EsignAgreementRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_esign_agreement",
    openapi_extra=agent_action(
        "send_agreement",
        brief="Creates one agreement and EMAILS the signing link (first signer if sequential, all if parallel). Stop: void_esign_agreement. Many files: create_esign_package",
        params={
            "template_id": "Id of the e-sign template; find it with list_esign_templates.",
            "entity_type": "Who the document is about: driver, employer or candidate. Only 'driver' with a valid entity_id pre-fills driver and vehicle data.",
            "entity_id": "Id of the driver the document is about (find it with list_drivers); 0 when it is not tied to a record.",
            "signers": "People who sign: a list of {name, email, role, order}. role is 'signer' (default) or 'viewer'; order is the signing order, 1, 2, ... At least one signer is required. A signer whose email is the driver's gets the driver's name.",
            "name": "Title shown to signers and in lists. Defaults to the template's name.",
            "field_values": "Sender-supplied field values, {field_id: text}, which override auto-filled ones. Field ids and the sender-required fields are listed by send_esign_preview.",
            "attachments": "Extra files bundled with the document, a list of {s3_key, filename, content_type, size_bytes}; upload each with upload_esign_attachment first and pass what it returns. Keys must be this carrier's own uploads.",
            "signer_order_mode": "sequential: signers sign one after another and only the first is emailed now; parallel: all are emailed at once. Omit to use the template's default.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def create_agreement(
    request: Request,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_in: EsignAgreementCreate,
    client: ClientDep,
) -> Any:
    """Create and send an agreement for signing."""
    try:
        from fleetmule_core.integrations.email import get_email_service

        from src.settings.settings import get_settings

        # ── Throttle guard: prevent duplicate sends within 2 minutes ──
        throttle_window = datetime.now(UTC) - timedelta(seconds=120)
        recent_stmt = select(EsignAgreement.id).where(
            EsignAgreement.client_id == client.id,
            EsignAgreement.template_id == agreement_in.template_id,
            EsignAgreement.entity_id == agreement_in.entity_id,
            EsignAgreement.entity_type == agreement_in.entity_type,
            EsignAgreement.created_at >= throttle_window,
        )
        recent_result = await db.execute(recent_stmt)
        if recent_result.scalar_one_or_none() is not None:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="An identical agreement was sent less than 2 minutes ago. "
                "Please wait before sending another.",
            )

        # 1. Resolve entity data (driver) for name enrichment and auto-fill
        driver: Driver | None = None
        if (
            agreement_in.entity_type == EsignAgreementEntityType.driver
            and agreement_in.entity_id > 0
        ):
            result = await db.exec(
                select(Driver).where(
                    Driver.id == agreement_in.entity_id,
                    Driver.client_id == client.id,
                )
            )
            driver = result.one_or_none()
            # Signing names this person in the carrier's notification and may
            # advance them, so an id outside the carrier is refused rather
            # than stored.
            if driver is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"{agreement_in.entity_type.value} with id "
                    f"{agreement_in.entity_id} not found",
                )

        # Load driver application + vehicle for auto-fill
        driver_application: DriverApplication | None = None
        vehicle: Vehicle | None = None
        if driver is not None:
            app_result = await db.exec(
                select(DriverApplication)
                .where(DriverApplication.driver_id == driver.id)
                .options(
                    lazyload(DriverApplication.employment_history),
                    lazyload(DriverApplication.address_history),
                    lazyload(DriverApplication.violations),
                    lazyload(DriverApplication.accidents),
                    lazyload(DriverApplication.unemployment_periods),
                    lazyload(DriverApplication.driving_experience),
                )
            )
            driver_application = app_result.one_or_none()

            assignment_result = await db.exec(
                select(VehicleAssignment)
                .where(
                    VehicleAssignment.driver_id == driver.id,
                    VehicleAssignment.client_id == client.id,
                    VehicleAssignment.status == AssignmentStatus.active,
                )
                .limit(1)
            )
            assignment = assignment_result.one_or_none()
            if assignment:
                vehicle_result = await db.exec(
                    select(Vehicle).where(Vehicle.id == assignment.vehicle_id)
                )
                vehicle = vehicle_result.one_or_none()

        # 2. Build auto-fill context from entity data when available
        auto_fill_context: dict = {}
        if driver is not None or client is not None:
            from fleetmule_core.services.docs.templates import template_service

            auto_fill_context = template_service.build_context(
                client=client,
                driver=driver,
                driver_application=driver_application,
                vehicle=vehicle,
            )

        # 3. Resolve auto-fill field values from the template's fields_definition
        template_for_autofill = await EsignTemplate.find(db, agreement_in.template_id)
        if not template_for_autofill:
            raise HTTPException(status_code=404, detail="Template not found")
        if (
            template_for_autofill.client_id != client.id
            and not template_for_autofill.is_global
        ):
            raise HTTPException(status_code=404, detail="Template not found")
        pre_filled_values: dict[str, str] = resolve_auto_fill_values(
            template_for_autofill.fields_definition if template_for_autofill else None,
            auto_fill_context,
        )

        # Merge sender-provided field values (override auto-fill where present)
        if agreement_in.field_values:
            pre_filled_values.update(
                _drop_non_sender_signature_values(
                    template_for_autofill.fields_definition, agreement_in.field_values
                )
            )

        invalid_signatures = await _normalize_sender_signature_values(
            template_for_autofill.fields_definition, pre_filled_values
        )
        if invalid_signatures:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "message": "Sender signature is not a valid image",
                    "invalid_fields": invalid_signatures,
                },
            )

        # Validate that all required sender fields have been supplied
        missing = validate_sender_required_fields(
            template_for_autofill.fields_definition if template_for_autofill else None,
            pre_filled_values,
        )
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "message": "Required sender fields are missing",
                    "missing_fields": missing,
                },
            )

        if pre_filled_values:
            logger.info(
                "esign_create_agreement_auto_fill",
                template_id=agreement_in.template_id,
                filled_count=len(pre_filled_values),
            )

        # 4. Create Agreement with pre-filled values
        # Strip empty/blank values so they don't lock fields for the signer
        pre_filled_values = {
            k: v for k, v in pre_filled_values.items() if v and str(v).strip()
        }
        agreement_data = agreement_in.model_dump(
            exclude={"signers", "field_values", "attachments", "signer_order_mode"}
        )
        # Default name to template name when not explicitly provided
        if not agreement_data.get("name") and template_for_autofill:
            agreement_data["name"] = template_for_autofill.name

        # Resolve signer_order_mode: use request value if provided, else inherit
        # from the template's default_signer_order_mode.
        effective_signer_order_mode: str = agreement_in.signer_order_mode or (
            template_for_autofill.default_signer_order_mode
            if template_for_autofill
            else "sequential"
        )
        agreement_data["signer_order_mode"] = effective_signer_order_mode

        # Inherit template attachments, then merge with request-level attachments.
        # A template saved before the key check may hold a foreign key, so its
        # attachments are filtered too: such an entry is skipped and logged.
        template_attachments: list[dict] = (
            safe_attachments(
                template_for_autofill.attachments,
                client.id,
                source="agreement_from_template",
            )
            if template_for_autofill
            else []
        )
        request_attachments: list[EsignAttachmentItem] = agreement_in.attachments or []

        # Validate that every request attachment s3_key belongs to this carrier.
        for att in request_attachments:
            require_own_key(att.s3_key, client.id)

        # Convert typed attachment items to plain dicts for JSON column storage.
        request_attachment_dicts = [att.model_dump() for att in request_attachments]
        merged_attachments = template_attachments + request_attachment_dicts

        agreement = EsignAgreement(
            client_id=client.id,
            field_values=pre_filled_values if pre_filled_values else {},
            attachments=merged_attachments if merged_attachments else None,
            **agreement_data,
        )
        await agreement.save(db)

        # 5. Add Signers — resolve name from driver when email matches
        settings = get_settings()
        email_service = get_email_service()

        first_signer = None
        # Track every created signer so we can delete them on email-bounce cleanup.
        created_signers: list[EsignSigner] = []

        for signer_data in sorted(
            agreement_in.signers, key=lambda x: x.get("order", 1)
        ):
            resolved_signer_data = dict(signer_data)

            # Resolve signer name from driver entity when email matches
            if driver is not None:
                signer_email = resolved_signer_data.get("email", "")
                if signer_email and signer_email == driver.email:
                    driver_full_name = (
                        f"{driver.first_name or ''} {driver.last_name or ''}".strip()
                    )
                    if driver_full_name:
                        resolved_signer_data["name"] = driver_full_name
                        logger.info(
                            "esign_create_agreement_signer_name_resolved",
                            email=signer_email,
                            resolved_name=driver_full_name,
                        )

            # Fallback: if name is not provided or is just the email prefix, keep as-is
            signer = EsignSigner(agreement_id=agreement.id, **resolved_signer_data)
            await signer.save(db)
            created_signers.append(signer)
            if first_signer is None:
                first_signer = signer

        # 6. Trigger email(s):
        #    - sequential: email only the first signer (current behaviour).
        #    - parallel: email ALL signers simultaneously so they can sign in any order.
        if created_signers:
            template = await EsignTemplate.find(db, agreement.template_id)
            agreement_title = template.name if template else "Document"
            from agentmail.messages.errors.message_rejected_error import (
                MessageRejectedError,
            )

            signers_to_email = (
                created_signers
                if effective_signer_order_mode == "parallel"
                else ([first_signer] if first_signer else [])
            )

            for signer_to_email in signers_to_email:
                signing_url = f"{settings.FRONTEND_BASE_URL}/sign/{agreement.uuid}/{signer_to_email.token}"
                try:
                    email_service.send_esign_request(
                        signer_name=signer_to_email.name,
                        signer_email=signer_to_email.email,
                        agreement_title=agreement_title,
                        signing_url=signing_url,
                        client_name=client.name,
                        idempotency_key=(
                            f"esign:agr:{agreement.id}:sgn:{signer_to_email.id}:req"
                        ),
                    )
                except MessageRejectedError as exc:
                    logger.warning(
                        "esign_email_bounced",
                        signer_email=signer_to_email.email,
                        error_body=str(exc.body),
                    )
                    # Clean up the already-committed signers and agreement so the
                    # 422 response leaves no orphaned rows.  Audit events are created
                    # AFTER the email send (below), so nothing else needs cleanup here.
                    # Wrap cleanup in its own try/except: a cleanup failure must not
                    # suppress the 422 — the caller still gets the actionable error.
                    try:
                        for s in created_signers:
                            await s.delete(db)
                        await agreement.delete(db)
                    except Exception as cleanup_exc:
                        logger.warning(
                            "esign_email_bounce_cleanup_failed",
                            agreement_id=agreement.id,
                            error=str(cleanup_exc),
                        )
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            f"Email could not be delivered to {signer_to_email.email} — recipient "
                            "address has bounced. Please update the driver's email address."
                        ),
                    ) from exc
                email_event = EsignEvent(
                    agreement_id=agreement.id,
                    type=EsignEventType.email_sent,
                    description=f"Sent for signature to {signer_to_email.name} ({signer_to_email.email}) from {current_user.email}",
                    ip_address=request.client.host if request.client else None,
                )
                await email_event.save(db)

        # Refresh to load signers and template relationships
        await db.refresh(agreement, attribute_names=["signers", "template"])
        data = agreement.model_dump()
        data["template_name"] = agreement.template.name if agreement.template else None
        data["signers"] = [
            EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
        ]
        return data
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("create_agreement_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create agreement",
        ) from exc


@router.get(
    "/agreements/{agreement_id}",
    response_model=EsignAgreementRead,
    operation_id="get_esign_agreement",
    openapi_extra=agent_brief(
        "One agreement in full: status, signers with status, field values, attachments. list_esign_agreements gives summaries only. Package members: get_esign_package.",
        params={
            "agreement_id": "Id of the e-sign agreement (one document sent for signature); find it with list_esign_agreements.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def get_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Get agreement details."""
    try:
        stmt = (
            select(EsignAgreement)
            .where(EsignAgreement.id == agreement_id)
            .options(
                selectinload(EsignAgreement.signers),
                selectinload(EsignAgreement.template),
            )
        )
        result = await db.exec(stmt)
        agreement = result.one_or_none()
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )
        data = agreement.model_dump()
        data["template_name"] = agreement.template.name if agreement.template else None
        data["signers"] = [
            EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
        ]
        return data
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "get_agreement_failed", agreement_id=agreement_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load agreement",
        ) from exc


@router.post(
    "/agreements/{agreement_id}/void",
    response_model=EsignAgreementRead,
    operation_id="void_esign_agreement",
    openapi_extra=agent_action(
        "other",
        brief="Voids a sent agreement so it can no longer be signed. Not archive (hides it) or delete (permanent). Confirm with the user first.",
        params={
            "agreement_id": "Id of the e-sign agreement to void; find it with list_esign_agreements."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def void_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Void/cancel an agreement."""
    try:
        stmt = (
            select(EsignAgreement)
            .where(EsignAgreement.id == agreement_id)
            .options(
                selectinload(EsignAgreement.signers),
                selectinload(EsignAgreement.template),
            )
        )
        result = await db.exec(stmt)
        agreement = result.one_or_none()
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )

        if agreement.status in (
            EsignAgreementStatus.completed,
            EsignAgreementStatus.voided,
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot void an agreement that is already {agreement.status.value}",
            )

        agreement.status = EsignAgreementStatus.voided
        await agreement.save(db)

        data = agreement.model_dump()
        data["template_name"] = agreement.template.name if agreement.template else None
        data["signers"] = [
            EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
        ]
        return data
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("void_agreement_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to void agreement",
        ) from exc


@router.post(
    "/agreements/{agreement_id}/notify",
    operation_id="notify_esign_agreement",
    openapi_extra=agent_action(
        "send_agreement",
        brief="EMAILS a reminder to the signer(s) still to sign (the next one if sequential, all if parallel); once per 15 minutes. Package members: notify_esign_package.",
        params={
            "agreement_id": "Id of the e-sign agreement (one document sent for signature); find it with list_esign_agreements. It must not belong to a package.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def notify_esign_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
    request: Request,
) -> Any:
    """Re-send the signing email to the pending signer(s) of an agreement.

    Rate-limited to once per NOTIFY_RATE_LIMIT via ``last_notified_at``.
    Sends the exact same email content/URL as agreement creation, with a
    distinct idempotency key so the email provider does not dedupe it.
    """
    try:
        from fleetmule_core.integrations.email import get_email_service

        from src.settings.settings import get_settings

        stmt = (
            select(EsignAgreement)
            .where(EsignAgreement.id == agreement_id)
            .options(
                selectinload(EsignAgreement.signers),
                selectinload(EsignAgreement.template),
            )
        )
        result = await db.exec(stmt)
        agreement = result.one_or_none()
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )

        if agreement.status in (
            EsignAgreementStatus.completed,
            EsignAgreementStatus.voided,
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot notify an agreement that is already {agreement.status.value}",
            )
        if agreement.archived_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot notify an archived agreement",
            )
        if agreement.package_id is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "This agreement belongs to a package. Use the package "
                    "notify action instead."
                ),
            )

        pending_signers = [
            s
            for s in sorted(agreement.signers, key=lambda s: s.order)
            if s.status != EsignSignerStatus.signed
        ]
        if not pending_signers:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No pending signers to notify",
            )

        _enforce_notify_rate_limit(agreement.last_notified_at)

        settings = get_settings()
        email_service = get_email_service()
        agreement_title = agreement.template.name if agreement.template else "Document"

        signers_to_email = (
            pending_signers
            if agreement.signer_order_mode == "parallel"
            else pending_signers[:1]
        )

        from agentmail.messages.errors.message_rejected_error import (
            MessageRejectedError,
        )

        notified_count = 0
        for signer_to_email in signers_to_email:
            signing_url = f"{settings.FRONTEND_BASE_URL}/sign/{agreement.uuid}/{signer_to_email.token}"
            ts = int(datetime.now(UTC).timestamp())
            try:
                email_service.send_esign_request(
                    signer_name=signer_to_email.name,
                    signer_email=signer_to_email.email,
                    agreement_title=agreement_title,
                    signing_url=signing_url,
                    client_name=client.name,
                    idempotency_key=(
                        f"esign:agr:{agreement.id}:sgn:{signer_to_email.id}:notify:{ts}"
                    ),
                )
            except MessageRejectedError as exc:
                logger.warning(
                    "esign_notify_email_bounced",
                    signer_email=signer_to_email.email,
                    error_body=str(exc.body),
                )
                # Persist any reminders that already went out earlier in this
                # batch (and the rate-limit stamp set alongside the first
                # one) before surfacing the bounce — an immediate retry
                # after a 422 must not re-notify signers who were already
                # emailed.
                if notified_count > 0:
                    await db.commit()
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Email could not be delivered to {signer_to_email.email} — recipient "
                        "address has bounced. Please update the driver's email address."
                    ),
                ) from exc

            if notified_count == 0:
                # Stamp the rate limit alongside the first successful send so
                # a later bounce in the same batch can't leave already-
                # notified signers without the rate-limit guard.
                agreement.last_notified_at = datetime.now(UTC)
                db.add(agreement)

            email_event = EsignEvent(
                agreement_id=agreement.id,
                type=EsignEventType.email_sent,
                description=f"Reminder sent to {signer_to_email.name} ({signer_to_email.email}) by {current_user.email}",
                ip_address=request.client.host if request.client else None,
            )
            db.add(email_event)
            notified_count += 1

        await db.commit()
        await db.refresh(agreement)

        return {"detail": f"Reminder sent to {notified_count} signer(s)"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("notify_agreement_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to notify agreement",
        ) from exc


@router.get(
    "/agreements/{agreement_id}/download",
    response_model=DownloadUrlResponse,
    operation_id="download_esign_agreement",
    openapi_extra=agent_brief(
        "Returns a one-hour download link for the SIGNED PDF of a completed agreement; fails until it is completed. The unsigned template PDF: download_esign_template.",
        params={
            "agreement_id": "Id of the e-sign agreement (one document sent for signature); find it with list_esign_agreements.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def download_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Download completed agreement PDF."""
    agreement = await EsignAgreement.find(db, agreement_id)
    if agreement is None or agreement.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
        )

    if agreement.status != EsignAgreementStatus.completed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Agreement not completed yet",
        )

    from fleetmule_core.models.esign import EsignArtifact

    result = await db.exec(
        select(EsignArtifact).where(
            EsignArtifact.agreement_id == agreement.id,
            EsignArtifact.type == EsignArtifactType.final_pdf,
        )
    )
    artifact = result.one_or_none()

    if not artifact:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found"
        )

    from fleetmule_core.integrations.s3 import get_s3_service

    s3_service = get_s3_service()

    if not s3_service.object_exists(artifact.s3_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in storage",
        )

    url = s3_service.get_presigned_download_url(
        object_name=artifact.s3_key,
        expiration=3600,
        # Sanitized here, not where the artifact is written, so agreements
        # completed before this fix download too.
        filename=content_disposition_filename(
            artifact.filename or "", fallback=f"agreement-{agreement.uuid}.pdf"
        ),
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for document",
        )

    return {"url": url}


#: A package is a handful of signed forms; this only stops a pathological one
#: from being assembled in the API's memory.
_PACKAGE_ZIP_MAX_BYTES = 100 * 1024**2
_PACKAGE_ZIP_MISSING_NOTE = "Missing documents.txt"


def _agreement_label(agreement: EsignAgreement) -> str:
    """The name the MuleSign list shows for an agreement."""
    if agreement.name:
        return agreement.name
    if agreement.template and agreement.template.name:
        return agreement.template.name
    return f"Agreement {agreement.id}"


def _package_zip_entry_name(label: str, taken: set[str]) -> str:
    """A unique, traversal-safe ``<label>.pdf`` for one agreement in the zip."""
    # A slash in a document name ("W-4/W-9") is part of the name, not a path.
    stem = sanitize_s3_segment(
        label.replace("/", "-").replace("\\", "-"), fallback="Signed document"
    )
    stem = stem[:100].rstrip(". ") or "Signed document"
    name = f"{stem}.pdf"
    n = 2
    # Compared case-insensitively: Windows and macOS extract "W-9.pdf" and
    # "w-9.pdf" onto one file, the second overwriting the first.
    while name.lower() in taken:
        name = f"{stem} ({n}).pdf"
        n += 1
    taken.add(name.lower())
    return name


def _package_zip_filename(package: EsignPackage) -> str:
    # ASCII only, and no quotes: it goes into the Content-Disposition header.
    base = sanitize_s3_segment(package.name, fallback="")
    base = base.encode("ascii", "ignore").decode().strip()
    return f"{base or f'signing-package-{package.id}'}.zip"


# Bytes, so off the agent:* router for the reason binder PDFs are: the agent
# REST transport returns ``response.text``, and a tool built from this route
# would pour the zip into the model's context.
@pages_router.get(
    "/packages/{package_id}/download",
    operation_id="download_esign_package",
    response_class=StreamingResponse,
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def download_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Zip the signed PDF of every completed agreement in a package.

    Agreements that are not completed are left out, as "Link All to Entity"
    leaves them out. A completed one whose PDF cannot be fetched is named in a
    note inside the zip rather than dropped silently.
    """
    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.models.esign import EsignArtifact

    result = await db.exec(
        select(EsignPackage)
        .where(EsignPackage.id == package_id, EsignPackage.client_id == client.id)
        .options(
            selectinload(EsignPackage.agreements).selectinload(EsignAgreement.template)
        )
    )
    package = result.one_or_none()
    if package is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
        )

    completed = [
        agreement
        for agreement in sorted(
            package.agreements or [], key=lambda a: a.package_order or 0
        )
        if agreement.status == EsignAgreementStatus.completed
    ]
    if not completed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents in this package have been signed yet",
        )

    artifact_result = await db.exec(
        select(EsignArtifact).where(
            EsignArtifact.agreement_id.in_([a.id for a in completed]),
            EsignArtifact.type == EsignArtifactType.final_pdf,
        )
    )
    s3_keys = {a.agreement_id: a.s3_key for a in artifact_result.all()}

    s3_service = get_s3_service()
    buffer = BytesIO()
    taken: set[str] = set()
    missing: list[EsignAgreement] = []
    total_bytes = 0
    # Stored, not deflated: signed PDFs are compressed already.
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as zf:
        for agreement in completed:
            s3_key = s3_keys.get(agreement.id)
            payload = (
                await asyncio.to_thread(s3_service.download_file, s3_key)
                if s3_key
                else None
            )
            if payload is None:
                missing.append(agreement)
                continue
            total_bytes += len(payload)
            if total_bytes > _PACKAGE_ZIP_MAX_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=(
                        "This package is too large to download at once. "
                        "Download its documents one at a time."
                    ),
                )
            zf.writestr(
                _package_zip_entry_name(_agreement_label(agreement), taken), payload
            )

        if missing:
            logger.warning(
                "esign_package_download_missing_pdfs",
                package_id=package.id,
                client_id=client.id,
                agreement_ids=[a.id for a in missing],
            )
            if len(missing) == len(completed):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Signed documents not found in storage",
                )
            zf.writestr(
                _PACKAGE_ZIP_MISSING_NOTE,
                "These documents are marked signed, but their signed PDFs could "
                "not be retrieved, so they are not in this download:\n\n"
                + "".join(f"- {_agreement_label(a)}\n" for a in missing)
                + f'\nContact support and mention the package "{package.name}".\n',
            )

    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{_package_zip_filename(package)}"'
            ),
            "Cache-Control": "private, no-store",
        },
    )


async def _validate_link_entity(
    db: AsyncSessionDep, client: ClientDep, body: EsignLinkToEntityRequest
) -> Any:
    """Validate that the target entity exists and belongs to this client.

    Returns the resolved entity object. Raises HTTPException on any failure.
    """
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.document import EntityType
    from fleetmule_core.models.driver import Vehicle

    entity_model_map: dict[EntityType, type] = {
        EntityType.driver: Driver,
        EntityType.vehicle: Vehicle,
        EntityType.carrier: Client,
    }
    model_cls = entity_model_map.get(body.entity_type)
    if model_cls is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported entity_type: {body.entity_type}",
        )

    entity = await model_cls.find(db, body.entity_id)
    if entity is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{body.entity_type.value} with id {body.entity_id} not found",
        )
    if body.entity_type == EntityType.carrier:
        if entity.id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Carrier with id {body.entity_id} not found for this client",
            )
    else:
        if getattr(entity, "client_id", None) != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"{body.entity_type.value} with id {body.entity_id} not found for this client",
            )

    return entity


async def _create_linked_document(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    agreement: EsignAgreement,
    artifact: Any,
    body: EsignLinkToEntityRequest,
) -> Any:
    """Create EntityDocument + EntityDocumentFile records linking an agreement artifact.

    Returns the saved EntityDocument instance.
    """
    from fleetmule_core.models.document import (
        DocumentStatus,
        EntityDocument,
        EntityDocumentFile,
    )

    agreement_name = agreement.name or (
        agreement.template.name if agreement.template else f"Agreement #{agreement.id}"
    )
    document = EntityDocument(
        client_id=client.id,
        entity_type=body.entity_type,
        entity_id=body.entity_id,
        document_type=body.document_type,
        status=DocumentStatus.valid,
        notes=f"Linked from eSign agreement: {agreement_name}",
    )
    await document.save(db)

    file_record = EntityDocumentFile(
        document_id=document.id,
        s3_key=artifact.s3_key,
        filename=artifact.filename or f"agreement-{agreement.uuid}.pdf",
        mime_type="application/pdf",
        size_bytes=artifact.size_bytes or 0,
        is_primary=True,
        uploaded_by_id=str(current_user.id),
    )
    await file_record.save(db)

    return document


@router.post(
    "/agreements/{agreement_id}/link-to-entity",
    response_model=EsignLinkToEntityResponse,
    operation_id="link_esign_agreement_to_entity",
    openapi_extra=agent_action(
        "link_record",
        brief="Files a COMPLETED agreement's signed PDF as a new document on a driver, candidate, vehicle or the carrier. Each call adds another copy. Not for sending.",
        params={
            "agreement_id": "Id of the e-sign agreement (one document sent for signature); find it with list_esign_agreements. It must be completed.",
            "entity_type": "Record to file the signed PDF under: driver, candidate, vehicle or carrier (the carrier must be this one). A driver still in hiring is a candidate.",
            "entity_id": "Id of that driver, candidate, vehicle or carrier.",
            "document_type": "Document type to file it under (default 'eSign Agreement'), e.g. 'Lease Agreement'.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def link_agreement_to_entity(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
    body: EsignLinkToEntityRequest,
) -> Any:
    """Link a completed agreement's signed PDF to an entity's documents.

    Creates an EntityDocument + EntityDocumentFile record referencing the
    agreement's final PDF artifact so it appears in the entity's documents tab.
    """
    try:
        from fleetmule_core.models.esign import EsignArtifact

        agreement = await EsignAgreement.find(db, agreement_id)
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )

        if agreement.status != EsignAgreementStatus.completed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Agreement is not completed yet",
            )

        # Find the final PDF artifact
        result = await db.exec(
            select(EsignArtifact).where(
                EsignArtifact.agreement_id == agreement.id,
                EsignArtifact.type == EsignArtifactType.final_pdf,
            )
        )
        artifact = result.one_or_none()
        if not artifact:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Signed PDF artifact not found for this agreement",
            )

        # Validate target entity exists and belongs to this client
        await _validate_link_entity(db, client, body)

        # Create the EntityDocument + EntityDocumentFile records
        document = await _create_linked_document(
            db, client, current_user, agreement, artifact, body
        )

        logger.info(
            "esign_agreement_linked_to_entity",
            agreement_id=agreement.id,
            document_id=document.id,
            entity_type=body.entity_type.value,
            entity_id=body.entity_id,
        )

        return {
            "document_id": document.id,
            "agreement_id": agreement.id,
            "entity_type": body.entity_type.value,
            "entity_id": body.entity_id,
            "message": f"Agreement linked to {body.entity_type.value} #{body.entity_id}",
        }
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "link_agreement_to_entity_failed", agreement_id=agreement_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to link agreement to entity",
        ) from exc


@router.post(
    "/packages/{package_id}/link-to-entity",
    response_model=EsignBulkLinkToEntityResponse,
    operation_id="link_esign_package_to_entity",
    openapi_extra=agent_action(
        "link_record",
        brief="Files the signed PDFs of a package's completed agreements as new documents on one record; unfinished ones are skipped. Each call adds copies again.",
        params={
            "package_id": "Id of the e-sign package (several documents sent in one signing session); find it with list_esign_packages.",
            "entity_type": "Record to file the signed PDF under: driver, candidate, vehicle or carrier (the carrier must be this one). A driver still in hiring is a candidate.",
            "entity_id": "Id of that driver, candidate, vehicle or carrier.",
            "document_type": "Document type to file it under (default 'eSign Agreement'), e.g. 'Lease Agreement'.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def link_package_to_entity(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
    body: EsignLinkToEntityRequest,
) -> Any:
    """Bulk-link all completed agreements in a package to an entity's documents.

    Iterates every agreement in the package. Completed agreements that have a
    final PDF artifact are linked (EntityDocument + EntityDocumentFile created).
    Non-completed agreements or those without a final artifact are skipped and
    counted in `skipped_count`.
    """
    try:
        from fleetmule_core.models.esign import EsignArtifact

        # Load the package with all agreements (and their templates for name resolution)
        result = await db.exec(
            select(EsignPackage)
            .where(EsignPackage.id == package_id, EsignPackage.client_id == client.id)
            .options(
                selectinload(EsignPackage.agreements).selectinload(
                    EsignAgreement.template
                )
            )
        )
        package = result.one_or_none()
        if package is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
            )

        # Validate the target entity once up-front for all agreements
        await _validate_link_entity(db, client, body)

        agreements = package.agreements or []
        linked_count = 0
        skipped_count = 0

        for agreement in agreements:
            if agreement.status != EsignAgreementStatus.completed:
                skipped_count += 1
                continue

            # Look up the final PDF artifact for this agreement
            artifact_result = await db.exec(
                select(EsignArtifact).where(
                    EsignArtifact.agreement_id == agreement.id,
                    EsignArtifact.type == EsignArtifactType.final_pdf,
                )
            )
            artifact = artifact_result.one_or_none()
            if not artifact:
                skipped_count += 1
                continue

            await _create_linked_document(
                db, client, current_user, agreement, artifact, body
            )
            linked_count += 1

        total = len(agreements)
        logger.info(
            "esign_package_bulk_linked_to_entity",
            package_id=package.id,
            entity_type=body.entity_type.value,
            entity_id=body.entity_id,
            linked_count=linked_count,
            skipped_count=skipped_count,
            total=total,
        )

        return {
            "linked_count": linked_count,
            "skipped_count": skipped_count,
            "total": total,
            "message": (
                f"Linked {linked_count} of {total} agreements to"
                f" {body.entity_type.value} #{body.entity_id}"
            ),
        }
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "link_package_to_entity_failed", package_id=package_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to link package to entity",
        ) from exc


@router.delete(
    "/agreements/{agreement_id}",
    operation_id="delete_esign_agreement",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes an e-sign agreement. No undo. Not archive_esign_agreement (hides) or void_esign_agreement (stops signing). Confirm first.",
        params={"agreement_id": "Id of the e-sign agreement; list_esign_agreements."},
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def delete_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Delete an agreement permanently."""
    try:
        agreement = await EsignAgreement.find(db, agreement_id)
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )

        await agreement.delete(db)
        return {"detail": "Agreement deleted"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "delete_agreement_failed", agreement_id=agreement_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete agreement",
        ) from exc


@router.post(
    "/agreements/{agreement_id}/archive",
    operation_id="archive_esign_agreement",
    openapi_extra=agent_action(
        "other",
        brief="Archives an e-sign agreement (hidden, restore_esign_agreement undoes it). Not void_esign_agreement (stops signing) or delete_esign_agreement (permanent).",
        params={
            "agreement_id": "Id of the e-sign agreement; find it with list_esign_agreements."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def archive_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Archive an agreement."""
    try:
        agreement = await EsignAgreement.find(db, agreement_id)
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )
        if agreement.archived_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Agreement is already archived",
            )
        agreement.archived_at = datetime.now(UTC)
        await agreement.save(db)
        return {"detail": "Agreement archived"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "archive_agreement_failed", agreement_id=agreement_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to archive agreement",
        ) from exc


@router.post(
    "/agreements/{agreement_id}/restore",
    operation_id="restore_esign_agreement",
    openapi_extra=agent_action(
        "other",
        brief="Restores an archived e-sign agreement to the list. Does not reopen a voided agreement.",
        params={
            "agreement_id": "Id of the ARCHIVED e-sign agreement; find it with list_esign_agreements."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def restore_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    client: ClientDep,
) -> Any:
    """Restore an archived agreement."""
    try:
        agreement = await EsignAgreement.find(db, agreement_id)
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )
        if agreement.archived_at is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Agreement is not archived",
            )
        agreement.archived_at = None
        await agreement.save(db)
        return {"detail": "Agreement restored"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "restore_agreement_failed", agreement_id=agreement_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to restore agreement",
        ) from exc


@router.patch(
    "/agreements/{agreement_id}",
    response_model=EsignAgreementRead,
    operation_id="update_esign_agreement",
    openapi_extra=agent_action(
        "other",
        brief="Renames an agreement; nothing else changes (signers, fields, status). To stop signing use void_esign_agreement. Sends nothing.",
        params={
            "agreement_id": "Id of the e-sign agreement (one document sent for signature); find it with list_esign_agreements.",
            "name": "New title for the agreement, shown to signers and in lists.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def update_agreement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    agreement_id: int,
    agreement_in: EsignAgreementUpdate,
    client: ClientDep,
) -> Any:
    """Update an agreement's mutable fields (e.g. name)."""
    try:
        stmt = (
            select(EsignAgreement)
            .where(EsignAgreement.id == agreement_id)
            .options(
                selectinload(EsignAgreement.signers),
                selectinload(EsignAgreement.template),
            )
        )
        result = await db.exec(stmt)
        agreement = result.one_or_none()
        if agreement is None or agreement.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Agreement not found"
            )

        for key, value in agreement_in.model_dump(exclude_unset=True).items():
            setattr(agreement, key, value)
        await agreement.save(db)

        data = agreement.model_dump()
        data["template_name"] = agreement.template.name if agreement.template else None
        data["signers"] = [
            EsignSignerRead.model_validate(s).model_dump() for s in agreement.signers
        ]
        return data
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_agreement_failed", agreement_id=agreement_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update agreement",
        ) from exc


# ---------------------------------------------------------------------------
# Package endpoints
# ---------------------------------------------------------------------------


def _build_package_read(package: EsignPackage) -> dict:
    """Build the EsignPackageRead response dict from a loaded EsignPackage."""
    agreements_data = []
    for agreement in sorted(
        package.agreements or [], key=lambda a: a.package_order or 0
    ):
        agreements_data.append(
            EsignPackageAgreementRead(
                id=agreement.id,
                uuid=agreement.uuid,
                template_id=agreement.template_id,
                template_name=agreement.template.name if agreement.template else None,
                name=agreement.name,
                status=agreement.status,
                package_order=agreement.package_order or 0,
                completed_at=agreement.completed_at,
            ).model_dump()
        )
    data = package.model_dump()
    data["agreements"] = agreements_data
    return data


@router.post(
    "/packages",
    response_model=EsignPackageRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="create_esign_package",
    openapi_extra=agent_action(
        "send_agreement",
        brief="Sends several templates as one signing session and EMAILS the signer (each if parallel). Stop: void_esign_package. One document: create_esign_agreement.",
        params={
            "template_ids": "Ids of the templates to send, in signing order; find them with list_esign_templates. Give this or template_package_id, not both.",
            "template_package_id": "Id of the template package (a reusable bundle of templates); find it with list_esign_template_packages. Sends all its templates in its order. Give this or template_ids, not both.",
            "entity_type": "Who the document is about: driver, employer or candidate. Only 'driver' with a valid entity_id pre-fills driver and vehicle data.",
            "entity_id": "Id of the driver the document is about (find it with list_drivers); 0 when it is not tied to a record.",
            "signers": "People who sign: a list of {name, email, role, order}. role is 'signer' (default) or 'viewer'; order is the signing order, 1, 2, ... At least one signer is required. The first by order is the package signer who gets the package email.",
            "name": "Package title. Defaults to 'Signing Package for <signer name>'.",
            "field_values": "Sender-supplied values per document: {template_id as text: {field_id: value}}.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def create_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_in: EsignPackageCreate,
    client: ClientDep,
) -> Any:
    """Create and send an eSign package (multiple documents in one signing session)."""
    try:
        from fleetmule_core.integrations.email import get_email_service

        from src.settings.settings import get_settings

        # Reject ambiguous input: caller must pick one input mode, not both.
        if package_in.template_ids and package_in.template_package_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Provide exactly one of `template_ids` or `template_package_id`"
                ),
            )

        # Resolve the effective template id list. We deliberately store it in a
        # local variable instead of mutating `package_in` so the inbound DTO stays
        # unchanged for any downstream introspection / logging.
        resolved_template_ids: list[int] = list(package_in.template_ids or [])
        if package_in.template_package_id:
            result = await db.exec(
                select(EsignTemplatePackage)
                .where(
                    EsignTemplatePackage.id == package_in.template_package_id,
                    EsignTemplatePackage.client_id == client.id,
                    EsignTemplatePackage.status == EsignStatus.active,
                )
                .options(selectinload(EsignTemplatePackage.items))
            )
            tpl_pkg = result.one_or_none()
            if tpl_pkg is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Template package not found",
                )
            resolved_template_ids = [
                item.template_id
                for item in sorted(tpl_pkg.items, key=lambda i: i.order)
            ]

        if not resolved_template_ids:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Either template_ids or template_package_id is required",
            )

        if not package_in.signers:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one signer is required",
            )

        # ── Throttle guard: prevent duplicate package sends within 2 minutes ──
        sorted_signers = sorted(package_in.signers, key=lambda x: x.get("order", 1))
        first_signer_email = (
            sorted_signers[0].get("email", "") if sorted_signers else ""
        )
        if first_signer_email:
            throttle_window = datetime.now(UTC) - timedelta(seconds=120)
            recent_pkg_stmt = select(EsignPackage.id).where(
                EsignPackage.client_id == client.id,
                EsignPackage.entity_id == package_in.entity_id,
                EsignPackage.entity_type == package_in.entity_type,
                EsignPackage.signer_email == first_signer_email,
                EsignPackage.created_at >= throttle_window,
            )
            recent_result = await db.execute(recent_pkg_stmt)
            if recent_result.scalar_one_or_none() is not None:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="An identical signing package was sent less than 2 minutes ago. "
                    "Please wait before sending another.",
                )

        settings = get_settings()
        email_service = get_email_service()

        # 1. Validate ALL templates upfront (fail fast before creating any records)
        #    Batch-load all templates in a single query instead of N+1 individual finds.
        template_result = await db.exec(
            select(EsignTemplate).where(EsignTemplate.id.in_(resolved_template_ids))
        )
        template_map = {t.id: t for t in template_result.all()}
        validated_templates: list[EsignTemplate] = []
        for template_id in resolved_template_ids:
            template_for_autofill = template_map.get(template_id)
            if template_for_autofill is None or (
                template_for_autofill.client_id != client.id
                and not template_for_autofill.is_global
            ):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Template {template_id} not found",
                )
            validated_templates.append(template_for_autofill)

        # 2. Resolve driver entity for name enrichment and auto-fill
        driver = None
        if (
            package_in.entity_type == EsignAgreementEntityType.driver
            and package_in.entity_id > 0
        ):
            result = await db.exec(
                select(Driver).where(
                    Driver.id == package_in.entity_id,
                    Driver.client_id == client.id,
                )
            )
            driver = result.one_or_none()
            # Signing names this person in the carrier's notification and may
            # advance them, so an id outside the carrier is refused rather
            # than stored.
            if driver is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"{package_in.entity_type.value} with id "
                    f"{package_in.entity_id} not found",
                )

        # Load driver application + vehicle for auto-fill
        driver_application: DriverApplication | None = None
        vehicle: Vehicle | None = None
        if driver is not None:
            app_result = await db.exec(
                select(DriverApplication)
                .where(DriverApplication.driver_id == driver.id)
                .options(
                    lazyload(DriverApplication.employment_history),
                    lazyload(DriverApplication.address_history),
                    lazyload(DriverApplication.violations),
                    lazyload(DriverApplication.accidents),
                    lazyload(DriverApplication.unemployment_periods),
                    lazyload(DriverApplication.driving_experience),
                )
            )
            driver_application = app_result.one_or_none()

            assignment_result = await db.exec(
                select(VehicleAssignment)
                .where(
                    VehicleAssignment.driver_id == driver.id,
                    VehicleAssignment.client_id == client.id,
                    VehicleAssignment.status == AssignmentStatus.active,
                )
                .limit(1)
            )
            assignment = assignment_result.one_or_none()
            if assignment:
                vehicle_result = await db.exec(
                    select(Vehicle).where(Vehicle.id == assignment.vehicle_id)
                )
                vehicle = vehicle_result.one_or_none()

        # 3. Build auto-fill context once
        auto_fill_context: dict = {}
        if driver is not None or client is not None:
            from fleetmule_core.services.docs.templates import template_service

            auto_fill_context = template_service.build_context(
                client=client,
                driver=driver,
                driver_application=driver_application,
                vehicle=vehicle,
            )

        # 4. Determine signer info (primary signer — first signer entry)
        first_signer_data = sorted_signers[0] if sorted_signers else {}
        signer_name = first_signer_data.get("name", "")
        signer_email = first_signer_data.get("email", "")

        # Resolve name from driver when email matches
        if driver is not None and signer_email and signer_email == driver.email:
            driver_full_name = (
                f"{driver.first_name or ''} {driver.last_name or ''}".strip()
            )
            if driver_full_name:
                signer_name = driver_full_name

        # 5. Create EsignPackage
        package_name = package_in.name
        if not package_name:
            package_name = (
                f"Signing Package for {signer_name}"
                if signer_name
                else "Signing Package"
            )

        # Use flush (not commit) for all intermediate records so the entire
        # package + agreements + signers creation is atomic.  If any step fails
        # (e.g. sender-field validation raises HTTP 422), the transaction rolls
        # back and no orphaned package is left with 0 agreements.
        package = EsignPackage(
            client_id=client.id,
            name=package_name,
            entity_type=package_in.entity_type,
            entity_id=package_in.entity_id,
            signer_name=signer_name,
            signer_email=signer_email,
        )
        db.add(package)
        await db.flush()  # assigns package.id without committing

        # 6. Create one EsignAgreement per template_id (in order)
        template_names: list[str] = []
        for order_idx, template_for_autofill in enumerate(validated_templates, start=1):
            template_id = template_for_autofill.id

            # Resolve auto-fill field values for this template
            pre_filled_values: dict[str, str] = resolve_auto_fill_values(
                template_for_autofill.fields_definition,
                auto_fill_context,
            )

            # Merge per-template sender-provided field values
            if package_in.field_values:
                template_field_vals = package_in.field_values.get(str(template_id), {})
                if template_field_vals:
                    pre_filled_values.update(
                        _drop_non_sender_signature_values(
                            template_for_autofill.fields_definition,
                            template_field_vals,
                        )
                    )

            invalid_signatures = await _normalize_sender_signature_values(
                template_for_autofill.fields_definition, pre_filled_values
            )
            if invalid_signatures:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail={
                        "message": "Sender signature is not a valid image",
                        "invalid_fields": invalid_signatures,
                        "template_id": template_id,
                    },
                )

            # Validate that all required sender fields have been supplied
            missing = validate_sender_required_fields(
                template_for_autofill.fields_definition,
                pre_filled_values,
            )
            if missing:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail={
                        "message": "Required sender fields are missing",
                        "missing_fields": missing,
                        "template_id": template_id,
                    },
                )

            # Strip empty/blank values so they don't lock fields for the signer
            pre_filled_values = {
                k: v for k, v in pre_filled_values.items() if v and str(v).strip()
            }

            # Inherit template attachments for each agreement in the package
            template_attachments = safe_attachments(
                template_for_autofill.attachments,
                client.id,
                source="package_from_template",
            )
            merged_attachments = template_attachments if template_attachments else None

            agreement = EsignAgreement(
                client_id=client.id,
                template_id=template_id,
                name=template_for_autofill.name,
                entity_type=package_in.entity_type,
                entity_id=package_in.entity_id,
                field_values=pre_filled_values if pre_filled_values else {},
                attachments=merged_attachments,
                package_id=package.id,
                package_order=order_idx,
                signer_order_mode=package_in.signer_order_mode,
            )
            db.add(agreement)
            await db.flush()  # assigns agreement.id for signer FK

            # Create signers for this agreement
            for signer_data in sorted_signers:
                resolved_signer_data = dict(signer_data)
                # Resolve name from driver when email matches
                if driver is not None:
                    s_email = resolved_signer_data.get("email", "")
                    if s_email and s_email == driver.email:
                        driver_full_name = f"{driver.first_name or ''} {driver.last_name or ''}".strip()
                        if driver_full_name:
                            resolved_signer_data["name"] = driver_full_name
                signer = EsignSigner(agreement_id=agreement.id, **resolved_signer_data)
                db.add(signer)

            template_names.append(template_for_autofill.name)

        # 7. Send email(s):
        #    - sequential: one package-level email to the first signer (current behaviour).
        #    - parallel: email EACH signer their individual per-agreement signing link so
        #      they can all sign simultaneously without waiting for each other.
        is_parallel = package_in.signer_order_mode == "parallel"

        if is_parallel:
            from agentmail.messages.errors.message_rejected_error import (
                MessageRejectedError,
            )

            # Flush so all agreements and signers have DB-assigned ids and tokens.
            await db.flush()

            # Reload all agreements with their signers and templates for the package.
            pkg_agreements_result = await db.exec(
                select(EsignAgreement)
                .where(EsignAgreement.package_id == package.id)
                .options(
                    selectinload(EsignAgreement.template),
                    selectinload(EsignAgreement.signers),
                )
            )
            pkg_agreements_all = pkg_agreements_result.all()

            for pkg_agr in pkg_agreements_all:
                agr_title = pkg_agr.template.name if pkg_agr.template else package_name
                agr_signers = pkg_agr.signers

                for agr_signer in agr_signers:
                    individual_signing_url = f"{settings.FRONTEND_BASE_URL}/sign/{pkg_agr.uuid}/{agr_signer.token}"
                    try:
                        email_service.send_esign_request(
                            signer_name=agr_signer.name,
                            signer_email=agr_signer.email,
                            agreement_title=agr_title,
                            signing_url=individual_signing_url,
                            client_name=client.name,
                            idempotency_key=(
                                f"esign:agr:{pkg_agr.id}:sgn:{agr_signer.id}:req"
                            ),
                        )
                    except MessageRejectedError as exc:
                        logger.warning(
                            "esign_package_email_bounced",
                            signer_email=agr_signer.email,
                            error_body=str(exc.body),
                        )
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=(
                                f"Email could not be delivered to {agr_signer.email} — recipient "
                                "address has bounced. Please update the driver's email address."
                            ),
                        ) from exc
                    email_event = EsignEvent(
                        agreement_id=pkg_agr.id,
                        type=EsignEventType.email_sent,
                        description=f"Package signing request (parallel) emailed to {agr_signer.email}",
                    )
                    db.add(email_event)
        else:
            # Sequential: send one package-level email to the first signer
            signing_url = (
                f"{settings.FRONTEND_BASE_URL}/sign/package"
                f"/{package.uuid}/{package.signer_token}"
            )
            if signer_email:
                from agentmail.messages.errors.message_rejected_error import (
                    MessageRejectedError,
                )

                try:
                    email_service.send_esign_package_request(
                        signer_name=signer_name,
                        signer_email=signer_email,
                        package_name=package_name,
                        document_count=len(resolved_template_ids),
                        document_names=template_names,
                        signing_url=signing_url,
                        client_name=client.name,
                        idempotency_key=f"esign:pkg:{package.id}:req",
                    )
                except MessageRejectedError as exc:
                    logger.warning(
                        "esign_package_email_bounced",
                        signer_email=signer_email,
                        error_body=str(exc.body),
                    )
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            f"Email could not be delivered to {signer_email} — recipient "
                            "address has bounced. Please update the driver's email address."
                        ),
                    ) from exc
                # Log email_sent event for each agreement in the package
                await db.flush()  # ensure all agreements are visible for the query
                pkg_agreements_result = await db.exec(
                    select(EsignAgreement).where(
                        EsignAgreement.package_id == package.id
                    )
                )
                for pkg_agr in pkg_agreements_result.all():
                    email_event = EsignEvent(
                        agreement_id=pkg_agr.id,
                        type=EsignEventType.email_sent,
                        description=f"Package signing request emailed to {signer_email}",
                    )
                    db.add(email_event)

        # 8. Commit the entire transaction (package + agreements + signers + events)
        await db.commit()

        # 9. Reload package with agreements (templates loaded via selectin on agreements)
        await db.refresh(package, attribute_names=["agreements"])

        return _build_package_read(package)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("create_package_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create package",
        ) from exc


@router.get(
    "/packages",
    response_model=FleetPage[EsignPackageListRead],
    operation_id="list_esign_packages",
    openapi_extra=agent_brief(
        "Lists sent packages (several documents, one signing session), newest first, with each document's status. Single documents: list_esign_agreements.",
        params={
            "archived": "true lists archived packages instead of active ones (default false).",
            "search": "Matches package name, signer name or signer email (substring, case-insensitive).",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def list_packages(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    archived: bool = False,
    search: str | None = Query(None, max_length=256),
) -> Any:
    """List eSign packages for the client."""
    stmt = (
        select(EsignPackage)
        .where(EsignPackage.client_id == client.id)
        .options(
            selectinload(EsignPackage.agreements).selectinload(EsignAgreement.template)
        )
    )
    if archived:
        stmt = stmt.where(EsignPackage.archived_at.is_not(None))
    else:
        stmt = stmt.where(EsignPackage.archived_at.is_(None))
    if search:
        pattern = f"%{escape_ilike(search)}%"
        stmt = stmt.where(
            or_(
                EsignPackage.name.ilike(pattern),
                EsignPackage.signer_name.ilike(pattern),
                EsignPackage.signer_email.ilike(pattern),
            )
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": EsignPackage.created_at,
            "title": EsignPackage.name,
            "status": EsignPackage.status,
        },
        default_column=EsignPackage.created_at,
    )

    async def transform(items: list) -> list:
        return [_build_package_read(package) for package in items]

    try:
        return await paginate(db, stmt, transformer=transform)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("list_packages_failed", client_id=client.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load packages",
        ) from exc


@router.get(
    "/packages/{package_id}",
    response_model=EsignPackageListRead,
    operation_id="get_esign_package",
    openapi_extra=agent_brief(
        "One package: signer, status and its documents with each one's status. The secret signing URL: get_esign_package_signing_link. All packages: list_esign_packages.",
        params={
            "package_id": "Id of the e-sign package (several documents sent in one signing session); find it with list_esign_packages.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def get_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Get a single eSign package with its agreements."""
    result = await db.exec(
        select(EsignPackage)
        .where(EsignPackage.id == package_id, EsignPackage.client_id == client.id)
        .options(
            selectinload(EsignPackage.agreements).selectinload(EsignAgreement.template)
        )
    )
    package = result.one_or_none()
    if package is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
        )
    return _build_package_read(package)


@router.get(
    "/packages/{package_id}/signing-link",
    response_model=EsignSigningLinkResponse,
    operation_id="get_esign_package_signing_link",
    openapi_extra=agent_brief(
        "Returns a package's secret signing URL so you can hand it over yourself. Anyone holding it can sign, so give it only to the signer. Sends nothing.",
        params={
            "package_id": "Id of the e-sign package (several documents sent in one signing session); find it with list_esign_packages.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def get_package_signing_link(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Return the signing link components for an existing package.

    `signer_token` is intentionally excluded from the package list and
    detail endpoints to keep the secret out of generic read flows. This
    dedicated endpoint exists so authorized managers can fetch the link
    on demand for sharing/copying without us having to leak the token
    everywhere a package is rendered.
    """
    result = await db.exec(
        select(EsignPackage).where(
            EsignPackage.id == package_id,
            EsignPackage.client_id == client.id,
        )
    )
    package = result.one_or_none()
    if package is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
        )

    # A sequential package's link is for whoever it is waiting on, so a link
    # copied after the first recipient finished does not reach them again.
    agreements = package.agreements or []
    is_parallel = any(a.signer_order_mode == "parallel" for a in agreements)
    waiting = [] if is_parallel else waiting_recipients(package, agreements)
    signer_token = waiting[0].token if waiting else package.signer_token

    base = settings.FRONTEND_BASE_URL.rstrip("/")
    signing_url = f"{base}/sign/package/{package.uuid}/{signer_token}"

    logger.info(
        "esign.signing_link.fetched",
        package_id=package.id,
        client_id=client.id,
        user_id=current_user.id,
    )

    return EsignSigningLinkResponse(
        package_uuid=package.uuid,
        signer_token=signer_token,
        signing_url=signing_url,
    )


@router.post(
    "/packages/{package_id}/notify",
    operation_id="notify_esign_package",
    openapi_extra=agent_action(
        "send_agreement",
        brief="EMAILS a reminder for a package in signing (package signer if sequential, each pending signer if parallel); max once per 15 min. One: notify_esign_agreement",
        params={
            "package_id": "Id of the e-sign package (several documents sent in one signing session); find it with list_esign_packages.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def notify_esign_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
    request: Request,
) -> Any:
    """Re-send the signing email(s) for a pending/in-progress package.

    Rate-limited to once per NOTIFY_RATE_LIMIT via ``last_notified_at``.
    Sequential packages re-send one package-level email to the recipient
    whose turn it is; parallel packages re-send an individual email per
    pending signer of each non-completed/voided child agreement.
    """
    try:
        from fleetmule_core.integrations.email import get_email_service

        from src.settings.settings import get_settings

        result = await db.exec(
            select(EsignPackage)
            .where(EsignPackage.id == package_id, EsignPackage.client_id == client.id)
            .options(
                selectinload(EsignPackage.agreements).selectinload(
                    EsignAgreement.template
                ),
                selectinload(EsignPackage.agreements).selectinload(
                    EsignAgreement.signers
                ),
            )
        )
        package = result.one_or_none()
        if package is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
            )

        if package.status in (EsignPackageStatus.completed, EsignPackageStatus.voided):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot notify a package that is already {package.status.value}",
            )
        if package.archived_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot notify an archived package",
            )

        pkg_agreements = sorted(
            package.agreements or [], key=lambda a: a.package_order or 0
        )
        is_parallel = bool(
            pkg_agreements and pkg_agreements[0].signer_order_mode == "parallel"
        )

        settings = get_settings()
        email_service = get_email_service()

        from agentmail.messages.errors.message_rejected_error import (
            MessageRejectedError,
        )

        notified_count = 0

        if is_parallel:
            active_agreements = [
                a
                for a in pkg_agreements
                if a.status
                not in (EsignAgreementStatus.completed, EsignAgreementStatus.voided)
            ]
            pending_pairs: list[tuple[EsignAgreement, EsignSigner]] = []
            for agr in active_agreements:
                for signer in sorted(agr.signers, key=lambda s: s.order):
                    if signer.status != EsignSignerStatus.signed:
                        pending_pairs.append((agr, signer))

            if not pending_pairs:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No pending signers to notify",
                )

            _enforce_notify_rate_limit(package.last_notified_at)

            for agr, signer in pending_pairs:
                agr_title = agr.template.name if agr.template else package.name
                individual_signing_url = (
                    f"{settings.FRONTEND_BASE_URL}/sign/{agr.uuid}/{signer.token}"
                )
                ts = int(datetime.now(UTC).timestamp())
                try:
                    email_service.send_esign_request(
                        signer_name=signer.name,
                        signer_email=signer.email,
                        agreement_title=agr_title,
                        signing_url=individual_signing_url,
                        client_name=client.name,
                        idempotency_key=(
                            f"esign:agr:{agr.id}:sgn:{signer.id}:notify:{ts}"
                        ),
                    )
                except MessageRejectedError as exc:
                    logger.warning(
                        "esign_notify_package_email_bounced",
                        signer_email=signer.email,
                        error_body=str(exc.body),
                    )
                    # Persist any reminders that already went out earlier in
                    # this batch (and the rate-limit stamp set alongside the
                    # first one) before surfacing the bounce — an immediate
                    # retry after a 422 must not re-notify signers who were
                    # already emailed.
                    if notified_count > 0:
                        await db.commit()
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            f"Email could not be delivered to {signer.email} — recipient "
                            "address has bounced. Please update the driver's email address."
                        ),
                    ) from exc

                if notified_count == 0:
                    # Stamp the rate limit alongside the first successful
                    # send so a later bounce in the same batch can't leave
                    # already-notified signers without the rate-limit guard.
                    package.last_notified_at = datetime.now(UTC)
                    db.add(package)

                email_event = EsignEvent(
                    agreement_id=agr.id,
                    type=EsignEventType.email_sent,
                    description=f"Reminder sent to {signer.name} ({signer.email}) by {current_user.email}",
                    ip_address=request.client.host if request.client else None,
                )
                db.add(email_event)
                notified_count += 1
        else:
            # Remind whoever the package is waiting on now — after the first
            # recipient has signed everything, that is the next one, not them.
            waiting = waiting_recipients(package, pkg_agreements)
            if not waiting:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No pending signers to notify",
                )

            _enforce_notify_rate_limit(package.last_notified_at)

            ts = int(datetime.now(UTC).timestamp())
            for recipient in waiting:
                open_docs = [
                    agr
                    for agr, signer in recipient_documents(pkg_agreements, recipient)
                    if agr.status != EsignAgreementStatus.voided
                    and signer.status != EsignSignerStatus.signed
                ]
                try:
                    email_service.send_esign_package_request(
                        signer_name=recipient.name,
                        signer_email=recipient.email,
                        package_name=package.name,
                        document_count=len(open_docs),
                        document_names=[
                            a.template.name if a.template else a.name for a in open_docs
                        ],
                        signing_url=package_signing_url(
                            settings.FRONTEND_BASE_URL, package, recipient
                        ),
                        client_name=client.name,
                        idempotency_key=(
                            f"esign:pkg:{package.id}:notify:{recipient.token}:{ts}"
                        ),
                    )
                except MessageRejectedError as exc:
                    logger.warning(
                        "esign_notify_package_email_bounced",
                        signer_email=recipient.email,
                        error_body=str(exc.body),
                    )
                    # Keep reminders already sent in this batch, and the
                    # rate-limit stamp with them (see the parallel branch).
                    if notified_count > 0:
                        await db.commit()
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            f"Email could not be delivered to {recipient.email} — recipient "
                            "address has bounced. Please update the driver's email address."
                        ),
                    ) from exc

                if notified_count == 0:
                    package.last_notified_at = datetime.now(UTC)
                    db.add(package)
                for agr in open_docs:
                    db.add(
                        EsignEvent(
                            agreement_id=agr.id,
                            type=EsignEventType.email_sent,
                            description=f"Reminder sent to {recipient.name} ({recipient.email}) by {current_user.email}",
                            ip_address=request.client.host if request.client else None,
                        )
                    )
                notified_count += 1

        await db.commit()
        await db.refresh(package)

        return {"detail": f"Reminder sent to {notified_count} signer(s)"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("notify_package_failed", package_id=package_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to notify package",
        ) from exc


@router.post(
    "/packages/{package_id}/void",
    response_model=EsignPackageListRead,
    operation_id="void_esign_package",
    openapi_extra=agent_action(
        "other",
        brief="Voids a package and every agreement in it not yet completed; signed ones stay. Not archive or delete. Confirm with the user first.",
        params={
            "package_id": "Id of the e-sign package to void; find it with list_esign_packages."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def void_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Void a package and all its non-completed child agreements."""
    try:
        result = await db.exec(
            select(EsignPackage)
            .where(EsignPackage.id == package_id, EsignPackage.client_id == client.id)
            .options(
                selectinload(EsignPackage.agreements).selectinload(
                    EsignAgreement.template
                )
            )
        )
        package = result.one_or_none()
        if package is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
            )

        if package.status in (EsignPackageStatus.completed, EsignPackageStatus.voided):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot void a package that is already {package.status.value}",
            )

        package.status = EsignPackageStatus.voided
        await package.save(db)

        for agreement in package.agreements or []:
            if agreement.status != EsignAgreementStatus.completed:
                agreement.status = EsignAgreementStatus.voided
                await agreement.save(db)

        return _build_package_read(package)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("void_package_failed", package_id=package_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to void package",
        ) from exc


@router.delete(
    "/packages/{package_id}",
    operation_id="delete_esign_package",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes an e-sign package. No undo. Not archive_esign_package (hides) or void_esign_package (stops signing). Confirm first.",
        params={"package_id": "Id of the e-sign package; list_esign_packages."},
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def delete_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Delete a package permanently."""
    try:
        result = await db.exec(
            select(EsignPackage).where(
                EsignPackage.id == package_id, EsignPackage.client_id == client.id
            )
        )
        package = result.one_or_none()
        if package is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
            )

        await package.delete(db)
        return {"detail": "Package deleted"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("delete_package_failed", package_id=package_id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete package",
        ) from exc


@router.post(
    "/packages/{package_id}/archive",
    operation_id="archive_esign_package",
    openapi_extra=agent_action(
        "other",
        brief="Archives an e-sign package and all its agreements (restorable). Not void_esign_package (stops signing) or delete_esign_package (permanent).",
        params={
            "package_id": "Id of the e-sign package; find it with list_esign_packages."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def archive_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Archive a package and all its child agreements."""
    try:
        result = await db.exec(
            select(EsignPackage).where(
                EsignPackage.id == package_id, EsignPackage.client_id == client.id
            )
        )
        package = result.one_or_none()
        if package is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
            )
        if package.archived_at is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Package is already archived",
            )
        now = datetime.now(UTC)
        package.archived_at = now
        await package.save(db)
        # Cascade archived_at to child agreements via direct query
        child_result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.package_id == package_id)
        )
        for agreement in child_result.all():
            agreement.archived_at = now
            await agreement.save(db)
        return {"detail": "Package archived"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "archive_package_failed", package_id=package_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to archive package",
        ) from exc


@router.post(
    "/packages/{package_id}/restore",
    operation_id="restore_esign_package",
    openapi_extra=agent_action(
        "other",
        brief="Restores an archived e-sign package and all its agreements.",
        params={
            "package_id": "Id of the ARCHIVED e-sign package; find it with list_esign_packages."
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
)
async def restore_package(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    package_id: int,
    client: ClientDep,
) -> Any:
    """Restore an archived package and all its child agreements."""
    try:
        result = await db.exec(
            select(EsignPackage).where(
                EsignPackage.id == package_id, EsignPackage.client_id == client.id
            )
        )
        package = result.one_or_none()
        if package is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Package not found"
            )
        if package.archived_at is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Package is not archived",
            )
        package.archived_at = None
        await package.save(db)
        # Cascade archived_at clear to child agreements via direct query
        child_result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.package_id == package_id)
        )
        for agreement in child_result.all():
            agreement.archived_at = None
            await agreement.save(db)
        return {"detail": "Package restored"}
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "restore_package_failed", package_id=package_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to restore package",
        ) from exc


@router.post(
    "/templates/ai-detect-overlay",
    response_model=OverlayAIDetectJobStatus,
    operation_id="ai_detect_esign_overlay_fields",
    openapi_extra=agent_action(
        "spend_credits",
        brief="Starts an AI job that finds the fields on a template PDF (uses Document AI credits). Returns a job_id to poll with get_esign_overlay_ai_job. Saves nothing.",
        params={
            "s3_key": "Storage key of the template's PDF, as returned by upload_esign_attachment (esign/attachments/<carrier>/...). PDF only, up to 20 MB.",
            "fields_definition": "Optional hint: the template's fields_definition (signer roles, sections with field ids and labels) so detected boxes are matched to those fields. Omit to let the AI name them.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
    tags=["agent:esign"],
)
async def ai_detect_overlay_fields(
    request: OverlayAIDetectRequest,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Queue AI overlay field detection for a PDF template.

    Validates the PDF and returns a job immediately. Poll
    ``GET /templates/ai-detect-overlay/{job_id}`` for per-page progress
    and the finished overlay_config. Detection runs two pages per Claude
    vision batch in the background so the editor is not blocked by the
    model round-trip.
    """
    from src.services.overlay_ai_jobs import (
        OverlayAiJobError,
        public_job,
        submit_overlay_ai_detect_job,
        tenant_prefixes_for_client,
    )

    try:
        job = await submit_overlay_ai_detect_job(
            s3_key=request.s3_key,
            fields_definition=request.fields_definition,
            user_id=current_user.id,
            client_id=client.id,
            background_tasks=background_tasks,
            tenant_prefixes=tenant_prefixes_for_client(client.id),
            db=db,
            check_usage=True,
        )
    except OverlayAiJobError as exc:
        raise _overlay_ai_http_error(exc) from exc
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("ai_detect_overlay_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to detect overlay fields",
        ) from exc
    return OverlayAIDetectJobStatus.model_validate(public_job(job))


@router.get(
    "/templates/ai-detect-overlay/{job_id}",
    response_model=OverlayAIDetectJobStatus,
    operation_id="get_esign_overlay_ai_job",
    openapi_extra=agent_brief(
        "Polls an AI field-detection job you started: status, per-page progress and, when done, the overlay_config. Applying it to a template is update_esign_template.",
        params={
            "job_id": "Id of the AI detection job, as returned by ai_detect_esign_overlay_fields.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("esign.manage"))],
    tags=["agent:esign"],
)
async def get_ai_detect_overlay_job(
    job_id: str,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Poll an overlay AI detection job started by the current user."""
    from src.services.overlay_ai_jobs import (
        OverlayAiJobError,
        get_overlay_ai_job,
        public_job,
    )

    try:
        job = await get_overlay_ai_job(
            job_id=job_id,
            user_id=current_user.id,
            client_id=client.id,
        )
    except OverlayAiJobError as exc:
        raise _overlay_ai_http_error(exc) from exc
    return OverlayAIDetectJobStatus.model_validate(public_job(job))


# ---------------------------------------------------------------------------
# Cross-carrier MuleSign endpoints (not scoped to a specific carrier)
# ---------------------------------------------------------------------------


async def _my_carrier_ids(
    db: AsyncSessionDep,
    user_id: int,
    carrier_id: int | None,
) -> list[int]:
    """The carriers a cross-carrier MuleSign read covers for *user_id*.

    The caller's own memberships, narrowed to ``carrier_id`` when one is given.
    A carrier the caller does not belong to narrows to nothing rather than
    raising, so the answer is the same empty result a carrier with no
    agreements gets and says nothing about whether it exists.
    """
    from fleetmule_core.models.user_carrier_role import UserCarrierRole

    result = await db.execute(
        select(UserCarrierRole.carrier_id).where(UserCarrierRole.user_id == user_id)
    )
    carrier_ids = {row[0] for row in result.all()}
    if carrier_id is not None:
        return [carrier_id] if carrier_id in carrier_ids else []
    return list(carrier_ids)


def _my_agreements_where(
    carrier_ids: list[int],
    *,
    archived: bool,
    search: str | None,
) -> list[Any]:
    """WHERE clauses shared by ``/my-agreements`` and ``/my-stats``.

    One definition, so the KPI cards count exactly the rows the list pages
    through for the same carrier and search.
    """
    from fleetmule_core.models.carrier import Carrier

    clauses: list[Any] = [
        EsignAgreement.client_id.in_(carrier_ids),
        EsignAgreement.archived_at.is_not(None)
        if archived
        else EsignAgreement.archived_at.is_(None),
    ]

    search_clause = match_all_terms(
        search,
        [
            EsignAgreement.name,
            EsignTemplate.name,
            Carrier.name,
            EsignSigner.name,
            EsignSigner.email,
        ],
    )
    if search_clause is not None:
        matching_ids = (
            select(EsignAgreement.id)
            .outerjoin(
                EsignTemplate,
                EsignTemplate.id == EsignAgreement.template_id,
            )
            .outerjoin(
                EsignSigner,
                EsignSigner.agreement_id == EsignAgreement.id,
            )
            .outerjoin(
                Carrier,
                Carrier.id == EsignAgreement.client_id,
            )
            .where(EsignAgreement.client_id.in_(carrier_ids), search_clause)
            .distinct()
        )
        clauses.append(EsignAgreement.id.in_(matching_ids))

    return clauses


@global_router.get(
    "/my-agreements",
    response_model=FleetPage[MyAgreementRead],
    operation_id="list_my_esign_agreements",
    tags=["esign"],
)
async def list_my_agreements(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    sort: SortParams = Depends(),
    agreement_status: list[EsignAgreementStatus] | None = Query(
        default=None,
        description=(
            "Only agreements in these statuses. Repeat the parameter for more "
            "than one: pending and partially_signed together are the MuleSign "
            "'Out for signature' tab."
        ),
    ),
    carrier_id: int | None = Query(
        default=None,
        description=(
            "Only this carrier's agreements. A carrier the caller does not "
            "belong to returns an empty page."
        ),
    ),
    archived: bool = Query(default=False),
    search: str | None = Query(None, max_length=256),
) -> Any:
    """List eSign agreements across ALL carriers the current user has membership in.

    Requires the user to have at least one carrier role membership. Results are
    filtered to the user's own carrier memberships so no cross-tenant data leaks.
    Optionally narrow to one ``carrier_id``, to ``agreement_status``, and by a
    free-text ``search`` query matched against the agreement name, template
    name, carrier name, and signer name/email. Totals for the KPI cards come
    from ``/my-stats`` with the same ``carrier_id`` and ``search`` — never from
    paging through this list.
    """
    from fleetmule_core.models.carrier import Carrier

    carrier_ids = await _my_carrier_ids(db, current_user.id, carrier_id)

    if not carrier_ids:
        # Return a properly structured empty page consistent with FleetPage
        return await paginate(
            db,
            select(EsignAgreement).where(EsignAgreement.id == -1),
        )

    stmt = (
        select(EsignAgreement)
        .where(*_my_agreements_where(carrier_ids, archived=archived, search=search))
        .options(
            selectinload(EsignAgreement.template),
        )
    )

    if agreement_status:
        stmt = stmt.where(EsignAgreement.status.in_(agreement_status))

    # ``id`` breaks ties: agreements sent together share a created_at, and
    # without a total order an offset page can repeat or skip them.
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": (EsignAgreement.created_at, EsignAgreement.id),
            "status": (EsignAgreement.status, EsignAgreement.id),
        },
        default_column=(EsignAgreement.created_at, EsignAgreement.id),
    )

    # Build a carrier name lookup
    carrier_result = await db.execute(
        select(Carrier.id, Carrier.name).where(Carrier.id.in_(carrier_ids))
    )
    carrier_names: dict[int, str] = {row[0]: row[1] for row in carrier_result.all()}

    async def transform(items: list) -> list:
        # Fetch primary signers for the agreements on this page in one query.
        # We cannot rely on agreement.signers (lazy relationship) because
        # fastapi_pagination uses session.execute() which does not trigger
        # ORM-level lazy loading on returned instances. Instead we issue one
        # explicit SELECT, keep only the lowest-order signer per agreement,
        # and map agreement_id → primary EsignSigner.
        agreement_ids = [a.id for a in items]
        primary_signers: dict[int, EsignSigner] = {}
        if agreement_ids:
            signer_result = await db.execute(
                select(EsignSigner).where(EsignSigner.agreement_id.in_(agreement_ids))
            )
            for row in signer_result.scalars().all():
                existing = primary_signers.get(row.agreement_id)
                if existing is None or row.order < existing.order:
                    primary_signers[row.agreement_id] = row

        out = []
        for agreement in items:
            primary_signer = primary_signers.get(agreement.id)
            out.append(
                MyAgreementRead(
                    id=agreement.id,
                    carrier_id=agreement.client_id,
                    carrier_name=carrier_names.get(agreement.client_id),
                    name=agreement.name,
                    template_name=agreement.template.name
                    if agreement.template
                    else None,
                    status=agreement.status,
                    entity_type=agreement.entity_type,
                    entity_id=agreement.entity_id,
                    package_id=agreement.package_id,
                    archived_at=agreement.archived_at,
                    completed_at=agreement.completed_at,
                    created_at=agreement.created_at,
                    updated_at=agreement.updated_at,
                    signer_name=primary_signer.name if primary_signer else None,
                    signer_email=primary_signer.email if primary_signer else None,
                )
            )
        return out

    return await paginate(db, stmt, transformer=transform)


@global_router.get(
    "/my-stats",
    response_model=MyAgreementStatsRead,
    operation_id="get_my_esign_stats",
    tags=["esign"],
)
async def get_my_agreement_stats(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_id: int | None = Query(
        default=None,
        description=(
            "Only this carrier's agreements. A carrier the caller does not "
            "belong to counts as zero."
        ),
    ),
    search: str | None = Query(None, max_length=256),
) -> Any:
    """Return aggregate agreement counts across all of the user's carriers.

    Takes the same ``carrier_id`` and ``search`` as ``/my-agreements`` and
    counts the same rows, in one GROUP BY, so MuleSign's KPI cards match the
    list without fetching it.
    """
    carrier_ids = await _my_carrier_ids(db, current_user.id, carrier_id)

    if not carrier_ids:
        return MyAgreementStatsRead()

    result = await db.execute(
        select(EsignAgreement.status, func.count(EsignAgreement.id))
        .where(*_my_agreements_where(carrier_ids, archived=False, search=search))
        .group_by(EsignAgreement.status)
    )
    rows = result.all()

    stats = MyAgreementStatsRead()
    total = 0
    for row_status, row_count in rows:
        total += row_count
        if row_status == EsignAgreementStatus.pending:
            stats.pending = row_count
            stats.out_for_signature += row_count
        elif row_status == EsignAgreementStatus.partially_signed:
            stats.partially_signed = row_count
            stats.out_for_signature += row_count
        elif row_status == EsignAgreementStatus.completed:
            stats.completed = row_count
        elif row_status == EsignAgreementStatus.voided:
            stats.voided = row_count
            stats.dismissed = row_count
    stats.total = total
    # drafts is always 0 — there is no draft/unsent state in this model;
    # every EsignAgreement is created already in "pending" (sent) state.
    stats.drafts = 0

    return stats


@global_router.get(
    "/my-packages",
    response_model=FleetPage[MyPackageRead],
    operation_id="list_my_esign_packages",
    tags=["esign"],
)
async def list_my_packages(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    sort: SortParams = Depends(),
    carrier_id: int | None = Query(
        default=None,
        description=(
            "Only this carrier's packages. A carrier the caller does not "
            "belong to returns an empty page."
        ),
    ),
    archived: bool = Query(default=False),
    search: str | None = Query(None, max_length=256),
) -> Any:
    """List eSign packages across ALL carriers the current user has membership in.

    Each package includes its agreements with per-agreement status so MuleSign can
    render the signing progress without extra round-trips.  Results are filtered to
    the user's own carrier memberships — no cross-tenant data ever leaks — and
    optionally narrowed to one ``carrier_id``.
    """
    from fleetmule_core.models.carrier import Carrier

    carrier_ids = await _my_carrier_ids(db, current_user.id, carrier_id)

    if not carrier_ids:
        return await paginate(
            db,
            select(EsignPackage).where(EsignPackage.id == -1),
        )

    stmt = (
        select(EsignPackage)
        .where(EsignPackage.client_id.in_(carrier_ids))
        .options(
            selectinload(EsignPackage.agreements).selectinload(EsignAgreement.template)
        )
        .execution_options(populate_existing=True)
    )

    if archived:
        stmt = stmt.where(EsignPackage.archived_at.is_not(None))
    else:
        stmt = stmt.where(EsignPackage.archived_at.is_(None))

    search_clause = match_all_terms(
        search,
        [EsignPackage.name, EsignPackage.signer_name, EsignPackage.signer_email],
    )
    if search_clause is not None:
        stmt = stmt.where(search_clause)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": (EsignPackage.created_at, EsignPackage.id),
            "title": (EsignPackage.name, EsignPackage.id),
            "status": (EsignPackage.status, EsignPackage.id),
        },
        default_column=(EsignPackage.created_at, EsignPackage.id),
    )

    # Build a carrier name lookup for all the user's carriers
    carrier_result = await db.execute(
        select(Carrier.id, Carrier.name).where(Carrier.id.in_(carrier_ids))
    )
    carrier_names: dict[int, str] = {row[0]: row[1] for row in carrier_result.all()}

    async def transform(items: list) -> list:
        out = []
        for package in items:
            agreements_data = [
                MyPackageAgreementRead(
                    id=agreement.id,
                    uuid=agreement.uuid,
                    template_id=agreement.template_id,
                    template_name=agreement.template.name
                    if agreement.template
                    else None,
                    name=agreement.name,
                    status=agreement.status,
                    package_order=agreement.package_order or 0,
                    completed_at=agreement.completed_at,
                )
                for agreement in sorted(
                    package.agreements or [], key=lambda a: a.package_order or 0
                )
            ]
            out.append(
                MyPackageRead(
                    id=package.id,
                    uuid=package.uuid,
                    carrier_id=package.client_id,
                    carrier_name=carrier_names.get(package.client_id),
                    name=package.name,
                    entity_type=package.entity_type,
                    entity_id=package.entity_id,
                    signer_name=package.signer_name,
                    signer_email=package.signer_email,
                    status=package.status,
                    completed_at=package.completed_at,
                    archived_at=package.archived_at,
                    created_at=package.created_at,
                    updated_at=package.updated_at,
                    agreements=agreements_data,
                )
            )
        return out

    return await paginate(db, stmt, transformer=transform)
