import html
import importlib
import inspect
import secrets
import uuid
from collections.abc import Awaitable, Callable, Iterable
from datetime import timedelta
from importlib.util import find_spec
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fleetmule_core.constants.required_documents import (
    global_applies_to,
    global_display_name,
    is_cdl_slot,
    is_global_doc_type,
    normalize_doc_type,
)

try:  # SR-16: needs the fleetmule-core release carrying these; exact match before.
    from fleetmule_core.constants.required_documents import (
        known_document_types,
        stored_types_for_request,
    )
except ImportError:  # pragma: no cover - older core pin
    known_document_types = None  # type: ignore[assignment]
    stored_types_for_request = None  # type: ignore[assignment]

from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
    normalize_entity_type,
)
from fleetmule_core.models.document_request import (
    DocumentRequest,
    DocumentRequestStatus,
)
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.services.telegram_share_service import TelegramShareService
from sqlalchemy import distinct, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DocumentDep,
    DriverDep,
    VehicleDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.bulk_intake import BulkIntakeResponse
from src.schemas.common import DownloadUrlResponse
from src.schemas.document import (
    CdlLicenseNumberUpdate,
    DocumentLabelAdd,
    DocumentLinkRequest,
    EntityDocumentCountRead,
    EntityDocumentCreate,
    EntityDocumentFileCreate,
    EntityDocumentFileRead,
    EntityDocumentFileUpdate,
    EntityDocumentRead,
    EntityDocumentUpdate,
    PresignedUrlRequest,
    PresignedUrlResponse,
    TelegramShareResponse,
)
from src.schemas.document_request import DocumentRequestCreate, DocumentRequestRead
from src.services.compliance_rescan import dispatch_compliance_rescan
from src.services.document_names import entity_names
from src.services.examiner_verification import attach_examiner_verification
from src.settings import get_settings
from src.utils.filenames import (
    content_disposition_filename,
    is_inline_unsafe,
    resolve_content_type,
    sanitize_filename,
    sanitize_s3_segment,
    storable_mime_type,
    storage_headers,
)
from src.utils.s3_keys import is_carrier_s3_key, may_download_document_key
from src.utils.telegram_link import (
    telegram_delivery_target,
    telegram_link_is_dead,
)
from src.utils.uploads import read_upload

logger = structlog.get_logger(__name__)

router = APIRouter()
# Mounted beside ``router`` under the same prefix but without its ``agent:*``
# tags, so nothing on it is an agent tool (see
# ``correct_cdl_license_number`` for why that route is not one).
cdl_correction_router = APIRouter()

# Pin-window guard: ``correct_cdl_license_number`` arrives with a later
# fleetmule-core release than the tag pinned in pyproject.toml. Its module,
# ``services/docs/cdl.py``, is older than the function, so ``find_spec``
# alone cannot tell the two cores apart and the attribute is what decides.
# Resolved per request rather than once at import — after the first call
# both lookups are a ``sys.modules`` hit — so the route answers 503 on an
# older core instead of failing to import, and turns on with the pin bump
# and nothing else. Delete this once the pin carries the function.
_CDL_SERVICE_MODULE = "fleetmule_core.services.docs.cdl"


def _cdl_license_correction() -> Callable[..., Awaitable[Any]] | None:
    """Core's ``correct_cdl_license_number``, or ``None`` on a core without it."""
    if find_spec(_CDL_SERVICE_MODULE) is None:
        return None
    module = importlib.import_module(_CDL_SERVICE_MODULE)
    return getattr(module, "correct_cdl_license_number", None)


def _entity_type_str(entity_type: Any) -> str:
    """Normalize an EntityType enum member or plain string to its string value."""
    return entity_type.value if hasattr(entity_type, "value") else str(entity_type)


def _reject_global_type_for_entity_upload(entity_type: Any, document_type: str) -> None:
    """Block uploading a global-prefixed document type directly on a
    driver/vehicle entity (ENG-310).

    Global documents are uploaded exactly once, from the Carrier Documents
    tab (``entity_type == "carrier"``); the same file is then surfaced
    read-only on every matching driver/vehicle listing (see
    ``_fetch_global_documents_for_entity`` below). Allowing a second,
    per-entity upload of a global type would create an out-of-band copy
    that never gets surfaced anywhere else, so it's rejected here.
    """
    et = _entity_type_str(entity_type)
    normalized_doc_type = document_type.strip() if document_type else document_type
    if is_global_doc_type(normalized_doc_type) and et in ("driver", "vehicle"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Global documents must be uploaded from the Carrier Documents tab",
        )


async def _fetch_global_documents_for_entity(
    db: AsyncSession,
    client: Client,
    entity_type: str,
    entity_id: int,
) -> list[EntityDocumentRead]:
    """Return the carrier's global-typed documents that apply to the given
    driver/vehicle (ENG-310), pre-serialized to ``EntityDocumentRead``
    with ``is_global=True`` / ``global_source_entity_type`` set.

    Global documents are stored once at the carrier level
    (``entity_type == "carrier"``); this surfaces the SAME row onto the
    matching entity's listing so the frontend can render it read-only
    alongside the entity's own documents. We build ``EntityDocumentRead``
    instances directly (rather than mutating the ``EntityDocument`` ORM rows)
    because ``is_global``/``global_source_entity_type`` are read-schema-only
    fields — SQLModel table models reject assignment of undeclared attributes.
    """
    if entity_type not in ("driver", "vehicle"):
        return []

    vehicle_type: str | None = None
    if entity_type == "vehicle":
        vehicle = await Vehicle.find(db, entity_id)
        if vehicle is None or vehicle.client_id != client.id:
            return []
        vehicle_type = (
            vehicle.type.value if hasattr(vehicle.type, "value") else vehicle.type
        )

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == EntityType.carrier,
            EntityDocument.entity_id == client.id,
        )
        .options(selectinload(EntityDocument.files))
    )
    result = await db.exec(stmt)
    carrier_docs = list(result.all())

    matches: list[EntityDocumentRead] = []
    for doc in carrier_docs:
        if not is_global_doc_type(doc.document_type):
            continue
        if not global_applies_to(
            doc.document_type, entity_type, vehicle_type=vehicle_type
        ):
            continue
        read_doc = EntityDocumentRead.model_validate(doc)
        read_doc.is_global = True
        read_doc.global_source_entity_type = EntityType.carrier.value
        matches.append(read_doc)
    return matches


async def _with_examiner_verification(
    db: AsyncSession, document: EntityDocument
) -> EntityDocumentRead:
    """One document as a read, carrying its latest National Registry result."""
    reads = await attach_examiner_verification(
        db, client_id=document.client_id, documents=[document]
    )
    return reads[0]


def _dispatch_cdl_extraction(document_id: int, client_id: int) -> None:
    """Queue the read of a CDL just filed (``tasks/cdl_extraction``).

    Best-effort: a broker outage must not fail an upload that already
    succeeded, and the CDL is then read by the daily backfill instead — an
    order placed before that goes unchecked, as every order did before.
    """
    try:
        from src.utils.broker_dispatch import dispatch_off_request
        from src.workers.tasks.cdl_extraction import extract_cdl_document

        dispatch_off_request(
            "cdl_extraction", extract_cdl_document.delay, document_id, client_id
        )
    except Exception:
        logger.warning(
            "cdl_extraction_dispatch_failed",
            document_id=document_id,
            client_id=client_id,
            exc_info=True,
        )


async def _files_of_carrier(
    db: AsyncSession, files: Iterable[EntityDocumentFile], client_id: int
) -> list[EntityDocumentFile]:
    """``files`` the download route would serve to this carrier.

    File keys were taken from request bodies before ``create_document_file``
    checked them, and sending to Telegram downloads each one.
    """
    return [
        f for f in files if await may_download_document_key(db, f.s3_key, client_id)
    ]


async def _require_entity_of_carrier(
    db: AsyncSession, client_id: int, entity_type: EntityType, entity_id: int
) -> None:
    """404 unless ``entity_id`` names a record of ``entity_type`` in this carrier.

    A missing record and another carrier's answer alike, so the check confirms
    nothing about ids outside the carrier. Every way a document gets its
    entity goes through here: the document's own reads are scoped by
    ``client_id``, but the upload notification and AI extraction load the
    entity by id.
    """
    if entity_type == EntityType.carrier:
        found = entity_id == client_id
    else:
        model = {
            EntityType.driver: Driver,  # a candidate's documents included
            EntityType.vehicle: Vehicle,
            EntityType.inspection: FmcsaInspection,
        }[entity_type]
        result = await db.exec(
            select(model.id).where(model.id == entity_id, model.client_id == client_id)
        )
        found = result.first() is not None
    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{entity_type.value} with id {entity_id} not found",
        )


async def _dispatch_examiner_verification(
    db: AsyncSession, document: EntityDocument, *, source: str
) -> None:
    """Queue the National Registry check of a medical card just read.

    Best-effort: never fails the request. The document is refreshed first
    because extraction writes ``extracted_data`` through its own load of the row.
    """
    try:
        from src.services.examiner_verification import (
            dispatch_examiner_verification,
        )

        await db.refresh(document, ["extracted_data", "document_type"])
        dispatch_examiner_verification(document, source=source, off_request=True)
    except Exception:
        logger.warning(
            "examiner_verification_dispatch_failed",
            document_id=getattr(document, "id", None),
            exc_info=True,
        )


def _document_event_facts(document_id: int | None, document_type: str | None):
    """``document_id`` / ``document_type`` for ``notify_document_uploaded``.

    Core puts them on the ``document_uploaded`` domain event (P4R-13) so a
    trigger can say "when a Medical Card is uploaded". Pin-window guard: the
    keywords only exist from the core release that carries that change, and an
    older pin must keep working with no facts rather than fail the upload's
    notice.
    """
    from fleetmule_core.services.notification_service import (
        notify_document_uploaded,
    )

    if "document_id" not in inspect.signature(notify_document_uploaded).parameters:
        return {}
    return {"document_id": document_id, "document_type": document_type}


async def _resolve_entity_display_name(
    db: AsyncSession,
    entity_type: str,
    entity_id: int,
    client_id: int,
) -> str:
    """Resolve a human-readable name for a document's parent entity.

    Only an entity of ``client_id`` is named; anything else falls back to
    ``"<type> #<id>"`` rather than reading another carrier's record.
    """
    try:
        if normalize_entity_type(entity_type) == "driver":
            from fleetmule_core.models.driver import Driver

            drv = await Driver.find(db, entity_id)
            if drv and drv.client_id == client_id:
                return f"{drv.first_name} {drv.last_name or ''}".strip()
        elif entity_type == "vehicle":
            from fleetmule_core.models.driver import Vehicle

            veh = await Vehicle.find(db, entity_id)
            if veh and veh.client_id == client_id:
                return veh.unit_number or f"Vehicle #{entity_id}"
    except Exception:
        pass
    return f"{entity_type} #{entity_id}"


@router.get(
    "/required-types",
    response_model=dict[str, list[str]],
    operation_id="get_required_document_types",
    openapi_extra=agent_brief(
        "Returns which document types the carrier requires per kind of record (driver, vehicle, ...): its own setting, else defaults. What is on file: list_documents.",
    ),
)
async def get_required_document_types(
    client: ClientDep,
) -> Any:
    """Return the required document types for each entity type.

    Returns client-specific overrides if configured, otherwise
    falls back to the global defaults.

    No carrier-tier permission gate — any authenticated user with carrier
    access (via ``ClientDep``) can read required types. This is intentional:
    required-types is a navigation aid needed by all roles (recruiters,
    fleet managers, etc.) to display missing-document indicators.
    """
    from fleetmule_core.constants.required_documents import (
        get_configured_required_documents,
    )

    return get_configured_required_documents(client.settings)


@router.get(
    "/",
    response_model=FleetPage[EntityDocumentRead],
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="list_documents",
    openapi_extra=agent_brief(
        "Lists document records with their files, newest first, for the carrier or one driver/vehicle/etc. Filter by document_type. Tallies: get_document_counts.",
        params={
            "entity_type": "Only documents of this kind of record: driver, vehicle, candidate, carrier or inspection. Use with entity_id.",
            "entity_id": "Only documents of the record with this id; use with entity_type.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    entity_type: str | None = None,
    entity_id: int | None = None,
    document_type: str | None = Query(
        default=None,
        description=(
            "Only documents of this type, as the slot names it (e.g. "
            '"IRP apportioned registration cab card"); case is ignored. Also '
            'returns files filed under the slot aliases (e.g. "Vehicle '
            'Registration"). An unknown type is a 422 listing the known ones.'
        ),
    ),
) -> Any:
    """List documents for a specific entity or all client documents. Pass
    ``document_type`` to list one type's copies only — current and expired —
    rather than paging through an entity's whole history.

    A candidate's documents are listed under ``entity_type=driver``, the same
    as a hired driver's; ``candidate`` is accepted as a deprecated alias.
    """
    if entity_type:
        entity_type = normalize_entity_type(entity_type)
    stmt = (
        select(EntityDocument)
        .where(EntityDocument.client_id == client.id)
        .options(selectinload(EntityDocument.files))
    )

    if entity_type:
        stmt = stmt.where(EntityDocument.entity_type == entity_type)
    if entity_id:
        stmt = stmt.where(EntityDocument.entity_id == entity_id)
    # The stored type is compared lowered and trimmed, as the compliance scan
    # compares a slot's, so the copies listed are the ones its alerts read.
    # Blank means no filter, the same as absent.
    wanted_type = normalize_doc_type(document_type or "")
    wanted_types: set[str] = {wanted_type} if wanted_type else set()
    if wanted_type and stored_types_for_request is not None:
        # SR-16: a slot name also finds files filed under its aliases or a
        # phrase it contains, through the matcher readiness uses.  An exact
        # match stays in the set.
        stored_stmt = select(distinct(EntityDocument.document_type)).where(
            EntityDocument.client_id == client.id
        )
        # Known-or-unknown is a question about the carrier's types, not this
        # record's: scoped to ``entity_id``, a type the carrier uses but this
        # record lacks read as "not a known document type" (422) when the true
        # answer is "none on file". The listing below keeps its entity filter.
        if entity_type:
            stored_stmt = stored_stmt.where(EntityDocument.entity_type == entity_type)
        stored_names = [
            n
            for n in (await db.execute(stored_stmt)).scalars().all()
            if isinstance(n, str)
        ]
        known = known_document_types(client.settings, entity_type)
        matched = stored_types_for_request(stored_names, document_type or "", known)
        if matched is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"{document_type!r} is not a known document type. "
                    f"Known types: {', '.join(known) or 'none'}."
                ),
            )
        wanted_types.update(normalize_doc_type(m) for m in matched)
    if wanted_types:
        stmt = stmt.where(
            func.lower(func.trim(EntityDocument.document_type)).in_(wanted_types)
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": EntityDocument.created_at,
            "document_type": EntityDocument.document_type,
        },
        default_column=EntityDocument.created_at,
    )
    page = await paginate(db, stmt)

    # ENG-310: surface the carrier's matching "global" documents (uploaded
    # once at the carrier level) onto this driver/vehicle listing,
    # read-only. Only applies when listing a specific entity — not the
    # unscoped/carrier listing, which already sees its own rows normally.
    # Only prepend on the first page: with >50 entity-owned docs, prepending
    # on every page would duplicate the same global rows across pages and
    # make `total`/`size`/`pages` inconsistent with the actual item count.
    if entity_type and entity_id and page.page == 1:
        global_docs = await _fetch_global_documents_for_entity(
            db, client, entity_type, entity_id
        )
        if wanted_types:
            # A global row is stored under its prefixed type and shown under
            # its display name; asking for either finds it.
            global_docs = [
                d
                for d in global_docs
                if wanted_types
                & {
                    normalize_doc_type(d.document_type),
                    normalize_doc_type(global_display_name(d.document_type)),
                }
            ]
        if global_docs:
            existing_ids = {item.id for item in page.items}
            new_globals = [d for d in global_docs if d.id not in existing_ids]
            if new_globals:
                page.items = [*new_globals, *page.items]
                page.total = (page.total or 0) + len(new_globals)

    page.items = await attach_examiner_verification(
        db, client_id=client.id, documents=list(page.items)
    )
    return page


@router.get(
    "/unlinked",
    response_model=FleetPage[EntityDocumentRead],
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="list_unlinked_documents",
    openapi_extra=agent_brief(
        "Lists documents filed under no driver, vehicle or other record yet, newest first. Attach one to a record with link_document.",
        params={
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_unlinked_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List all documents with no linked entity (entity_id IS NULL) for this client."""
    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_id.is_(None),  # type: ignore[union-attr]
        )
        .options(selectinload(EntityDocument.files))
    )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": EntityDocument.created_at,
            "document_type": EntityDocument.document_type,
        },
        default_column=EntityDocument.created_at,
    )
    return await paginate(db, stmt)


# Exists because there was no way to answer "which drivers have documents"
# except one list_documents call per driver. An agent asked exactly that,
# found no aggregate, said so, and swept anyway until the run hit its token
# limit. Kept out of the docstring below: that text is model context, not
# documentation, and the two surfaces that carry it do not carry the same
# amount. MCP passes the whole docstring; the generated manifest that
# fleetmule-agents builds its tools from keeps only the lead paragraph and
# caps it at 400 characters (scripts/generate_agent_tool_manifest.py). The
# sub-agent that swept is on the second surface, so everything needed to
# choose this tool over a sweep is in that lead paragraph, inside the cap.
# What follows it reaches an MCP caller and the API docs, and no sub-agent —
# which is where the ranking that keeps it short comes from, not from it
# being unread.
@router.get(
    "/counts",
    response_model=FleetPage[EntityDocumentCountRead],
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="get_document_counts",
    openapi_extra=agent_brief(
        "Tallies documents and files per driver, vehicle, etc., busiest first: for 'who has documents', not list_documents per record. Records with none are absent.",
        params={
            "entity_type": "Which kind of record to tally: driver, vehicle, candidate, carrier or inspection.",
            "has_files": "true counts only records with at least one document that has a file attached (default false).",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def get_document_counts(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    entity_type: EntityType,
    has_files: bool = False,
) -> Any:
    """Document and file tallies, one row per entity of one type, busiest
    first. Use this instead of one `list_documents` call per record: page 1's
    `total` is how many hold at least one. `has_files=true` narrows which
    entities appear, not which documents count — `file_count`, not
    `document_count`, is the file tally. A null `entity_name` means the name
    was unavailable, never that it has none.

    Answering "who has documents" this way is a single call. The sweep it
    replaces is a few hundred calls returning whole document rows on a carrier
    with a few hundred drivers, and it will not finish. Entities with no
    documents are absent rather than listed with zero, and `has_files=true` is
    the stricter reading of "has documents" — at least one document with a
    file attached.

    `entity_name` is null in three cases, and they are not the same answer:
    the entity type has no display name (inspections); the row points at a
    record outside this carrier; or the caller may see documents but not the
    entity itself — vehicle names need fleet access. A null is never evidence
    that a record is unnamed, so report the tally and say the name was not
    available rather than describing the entity as having none.
    """
    file_count = func.count(EntityDocumentFile.id)
    document_count = func.count(distinct(EntityDocument.id))

    stmt = (
        select(
            EntityDocument.entity_id.label("entity_id"),  # type: ignore[union-attr]
            document_count.label("document_count"),
            file_count.label("file_count"),
        )
        .outerjoin(
            EntityDocumentFile,
            EntityDocumentFile.document_id == EntityDocument.id,  # type: ignore[arg-type]
        )
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == entity_type,
            EntityDocument.entity_id.is_not(None),  # type: ignore[union-attr]
        )
        .group_by(EntityDocument.entity_id)  # type: ignore[arg-type]
    )
    if has_files:
        stmt = stmt.having(file_count > 0)
    # Busiest first, then by id so a page boundary is stable across calls.
    stmt = stmt.order_by(document_count.desc(), EntityDocument.entity_id)

    page = await paginate(db, stmt)

    # One lookup for the whole page rather than one per row: the answer is
    # per entity_type, and the page is already bounded by the page size.
    names = await entity_names(
        db,
        client,
        current_user,
        entity_type,
        [row.entity_id for row in page.items],
    )
    page.items = [
        EntityDocumentCountRead(
            entity_id=row.entity_id,
            entity_name=names.get(row.entity_id),
            document_count=row.document_count,
            file_count=row.file_count,
        )
        for row in page.items
    ]
    return page


# NO_SIDE_EFFECT on purpose: this only signs a URL. Nothing is filed until
# ``create_document`` records the upload, and that route is governed as
# ``file_document``.
@router.post(
    "/presign",
    response_model=PresignedUrlResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="generate_presigned_url",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Returns a short-lived storage upload URL; stores and files nothing. A file the user sent in chat is filed with upload_document instead. Rarely needed.",
        params={
            "filename": "File name with extension, e.g. 'medical-card.pdf'.",
            "content_type": "MIME type of the file, e.g. application/pdf or image/jpeg; only common document and image types are accepted.",
            "entity_type": "What the documents belong to: driver, vehicle, candidate, carrier or inspection.",
            "entity_id": "Id of that driver, vehicle, candidate, carrier or inspection.",
            "document_type": "What the document is, e.g. 'CDL Front', 'Medical Card', 'Insurance'. Max 50 chars.",
        },
    ),
)
async def generate_presigned_url(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    request: PresignedUrlRequest,
    client: ClientDep,
) -> Any:
    """Generate a presigned S3 URL for upload."""
    _reject_global_type_for_entity_upload(request.entity_type, request.document_type)

    # A ``uid`` segment, as on direct uploads: two presigned uploads with one
    # name would otherwise write the same object.
    s3_key = (
        f"clients/{client.id}/{request.entity_type.value}/{request.entity_id}"
        f"/{sanitize_s3_segment(request.document_type)}/{uuid.uuid4().hex[:12]}"
        f"/{request.filename}"
    )

    # Markup is signed with an inert content type and an attachment
    # disposition, both pinned as policy conditions — a client-driven upload
    # cannot store HTML that some other code path could then render.
    storage_type, storage_disposition = storage_headers(request.content_type)

    s3_service = get_s3_service()
    response = s3_service.generate_presigned_url(
        object_name=s3_key,
        content_type=storage_type,
        content_disposition=storage_disposition,
    )

    if not response:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate presigned URL",
        )

    return {"upload_url": response["url"], "fields": response["fields"], "key": s3_key}


@router.post(
    "/",
    response_model=EntityDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="create_document",
    openapi_extra=agent_action(
        "file_document",
        brief="Creates an empty document record for a driver, vehicle, candidate, carrier or inspection (no file). To file a file use upload_document.",
        params={
            "document_type": "What the document is, e.g. 'CDL Front', 'Medical Card', 'Insurance'.",
            "entity_type": "What it belongs to: driver, vehicle, candidate, carrier or inspection.",
            "entity_id": "Id of that driver, vehicle, candidate, carrier or inspection.",
            "expiry_date": "Expiry printed on this document, ISO date (a Medical Card's is the medical's, not the CDL's).",
            "issue_date": "Issue date printed on this document, ISO date.",
            "notes": "Free-text note about the document.",
            "requirement_id": "Id of the document requirement this satisfies. Usually leave unset.",
        },
    ),
)
async def create_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document_in: EntityDocumentCreate,
    client: ClientDep,
) -> Any:
    """Record a document upload in the database."""
    try:
        _reject_global_type_for_entity_upload(
            document_in.entity_type, document_in.document_type
        )
        await _require_entity_of_carrier(
            db, client.id, document_in.entity_type, document_in.entity_id
        )

        # Create document record
        document = EntityDocument(client_id=client.id, **document_in.model_dump())
        await document.save(db)

        # In-app notification for document upload (skip for eSign template docs)
        _doc_type_lower = (document_in.document_type or "").lower()
        if not _doc_type_lower.startswith("esign"):
            try:
                from fleetmule_core.services.notification_service import (
                    notify_document_uploaded,
                )

                _et_str = (
                    document_in.entity_type.value
                    if hasattr(document_in.entity_type, "value")
                    else str(document_in.entity_type)
                )
                await notify_document_uploaded(
                    client_id=client.id,
                    entity_type=_et_str,
                    entity_id=document_in.entity_id,
                    entity_name=await _resolve_entity_display_name(
                        db, _et_str, document_in.entity_id, client.id
                    ),
                    doc_name=document_in.document_type or "Document",
                    db=db,
                    **_document_event_facts(document.id, document_in.document_type),
                )
            except Exception:
                logger.exception(
                    "document_uploaded_notification_failed",
                    client_id=client.id,
                )

            # Auto-close any open AI task tracking this document (best-effort).
            try:
                from fleetmule_core.services.task_autoclose_service import (
                    maybe_autoclose_for_entity,
                )

                await maybe_autoclose_for_entity(
                    db,
                    client_id=client.id,
                    entity_type=_et_str,
                    entity_id=document_in.entity_id,
                    signal=f"document:{(document_in.document_type or '').strip()}",
                )
            except Exception:
                logger.exception(
                    "document_create_task_autoclose_failed",
                    client_id=client.id,
                )

        # Trigger OCR (async)
        # ocr_service.process_document.delay(document.id)

        # Opportunistic compliance rescan so a newly-recorded document that
        # satisfies a required-document check resolves any stale "missing"/expiry
        # alert promptly instead of waiting for an unrelated trigger (SUP-55).
        dispatch_compliance_rescan(client.id)

        # Reload with files relationship to avoid MissingGreenlet on serialization
        result = await db.exec(
            select(EntityDocument)
            .where(EntityDocument.id == document.id)
            .options(selectinload(EntityDocument.files))
        )
        return await _with_examiner_verification(db, result.one())
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_document_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create document",
        ) from exc


# An MVR/PSP screening review is dispatched for every upload whatever
# ``use_ai`` says (best-effort, in its own try/except, via
# ``link_and_dispatch_screening_review``): the review task downloads the PDF
# itself, so it does not need extraction to have run first. A typed "MVR
# Report"/"PSP Report" upload with ``use_ai`` off still gets an immediate
# review instead of waiting up to 24h for the backfill; a generic "Other"
# upload only links once extraction (from ``use_ai`` or a later
# backfill/manual "Extract") detects and promotes the type. Exactly one
# dispatch happens per upload.
@router.post(
    "/upload",
    response_model=EntityDocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="upload_document",
    openapi_extra=agent_action(
        "file_document",
        brief="Files an attached file on a driver, candidate, vehicle or carrier. use_ai also reads it (uses credits). Editing a filed one: update_document.",
        params={
            "file": "The file to store: an attachment the user sent in this chat.",
            "entity_type": "What the document belongs to: driver, candidate, vehicle, carrier or inspection.",
            "entity_id": "Id of that driver, candidate, vehicle, carrier or inspection.",
            "document_type": "What the document is, e.g. 'CDL Front', 'CDL Back', 'Medical Card', 'MVR', 'Insurance'. Max 50 chars; defaults to 'Other'. A medical card is 'Medical Card', never a CDL.",
            "use_ai": "True reads the file with AI and fills dates and labels (uses credits). Default false.",
        },
    ),
)
async def upload_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    file: UploadFile = File(...),
    entity_type: str = Form(...),
    entity_id: int = Form(...),
    document_type: str = Form("Other", max_length=50),
    use_ai: bool = Form(False),
) -> Any:
    """Upload a document file directly to the backend.

    Stores the file, creates the document and file records, and returns the
    full document with file info.

    When ``use_ai`` is ``True``, AI extraction runs automatically after the
    upload completes. Extraction is best-effort — if it fails the upload still
    succeeds and the error is logged as a warning. The returned document will
    include ``labels``, ``summary``, and ``extracted_data`` when extraction
    succeeds. Defaults to ``False``: a CDL Front/Back is then read in the
    background straight away, and other documents are picked up by the daily
    "Document Analysis" automation. A document uploaded as an MVR or PSP report
    is reviewed straight away either way.
    """
    # Validate entity_type
    from fleetmule_core.models.document import EntityType as ET

    try:
        et = ET(entity_type)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid entity_type: {entity_type}. Must be one of: {[e.value for e in ET]}",
        ) from e

    _reject_global_type_for_entity_upload(et, document_type)
    await _require_entity_of_carrier(db, client.id, et, entity_id)

    file_content = await read_upload(file, max_bytes=25 * 1024 * 1024)
    file_size = len(file_content)

    filename = sanitize_filename(file.filename or "")
    safe_doc_type_segment = sanitize_s3_segment(document_type, fallback="Other")
    content_type = storable_mime_type(
        resolve_content_type(
            file_content, file.content_type or "application/octet-stream", file.filename
        )
    )

    # Build S3 key.  The ``uid`` segment keeps a second upload with the same
    # name from overwriting the object an earlier row still points at.
    uid = uuid.uuid4().hex[:12]
    s3_key = (
        f"clients/{client.id}/{et.value}/{entity_id}/{safe_doc_type_segment}"
        f"/{uid}/{filename}"
    )

    # Upload to S3.  Markup is stored as inert text with an attachment
    # disposition on the object itself, so no URL minted for it anywhere in the
    # codebase can render it in a browser (see ``storage_headers``).
    storage_type, storage_disposition = storage_headers(content_type)
    s3_service = get_s3_service()
    success = s3_service.upload_file(
        file_content=file_content,
        object_name=s3_key,
        content_type=storage_type,
        content_disposition=storage_disposition,
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage",
        )

    # Create document record — store the original document_type (with spaces
    # preserved) so the frontend can match it against required-document lists.
    document = EntityDocument(
        client_id=client.id,
        entity_type=et,
        entity_id=entity_id,
        document_type=document_type.strip() or "Other",
        notes=f"Uploaded: {filename}",
    )
    await document.save(db)

    # Create file record
    file_record = EntityDocumentFile(
        document_id=document.id,
        s3_key=s3_key,
        filename=filename,
        mime_type=content_type,
        size_bytes=file_size,
        uploaded_by_id=str(current_user.id),
    )
    await file_record.save(db)

    # In-app notification for document upload (skip for eSign template docs)
    if not document_type.lower().startswith("esign"):
        try:
            from fleetmule_core.services.notification_service import (
                notify_document_uploaded,
            )

            await notify_document_uploaded(
                client_id=client.id,
                entity_type=et.value,
                entity_id=entity_id,
                entity_name=await _resolve_entity_display_name(
                    db, et.value, entity_id, client.id
                ),
                doc_name=filename,
                db=db,
                **_document_event_facts(document.id, document_type),
            )
        except Exception:
            logger.exception(
                "document_uploaded_notification_failed",
                client_id=client.id,
            )

        # Auto-close any open AI task tracking this document (e.g. "upload CDL").
        # Best-effort — a task-close must never fail the upload.
        try:
            from fleetmule_core.services.task_autoclose_service import (
                maybe_autoclose_for_entity,
            )

            await maybe_autoclose_for_entity(
                db,
                client_id=client.id,
                entity_type=et.value,
                entity_id=entity_id,
                signal=f"document:{document_type.strip()}",
            )
        except Exception:
            logger.exception(
                "document_upload_task_autoclose_failed",
                client_id=client.id,
                entity_type=et.value,
                entity_id=entity_id,
            )

    # Auto-extract with AI when requested (best-effort, never fails the upload)
    if use_ai:
        try:
            from fleetmule_core.services.docs.documents import extract_document_data

            await extract_document_data(db, document.id)
        except Exception as exc:
            import structlog

            structlog.get_logger(__name__).warning(
                "auto_extraction_failed", document_id=document.id, error=str(exc)
            )
        else:
            await _dispatch_examiner_verification(db, document, source="upload")
    elif is_cdl_slot(document_type):
        # An MVR or PSP order is checked against the number read off the CDL
        # on file, so a CDL is read now rather than whenever the backfill
        # reaches it — off the request, since a read takes tens of seconds.
        _dispatch_cdl_extraction(document.id, client.id)

    # Always link + dispatch the MVR/PSP screening review, independently of
    # ``use_ai`` — the review task downloads the PDF itself, so a typed
    # "MVR Report"/"PSP Report" upload gets an immediate review even when
    # extraction wasn't requested. Own best-effort block, never fails the
    # upload, and runs exactly once per upload regardless of the branch above.
    try:
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        await link_and_dispatch_screening_review(db, document)
    except Exception as exc:
        logger.warning(
            "screening_review_link_dispatch_failed",
            document_id=document.id,
            error=str(exc),
        )

    # Opportunistic compliance rescan so a newly-uploaded document that
    # satisfies a required-document check resolves any stale "missing"/expiry
    # alert promptly instead of waiting for an unrelated trigger (SUP-55).
    dispatch_compliance_rescan(client.id)

    # Reload with files relationship
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


@router.post(
    "/{document_id}/extract",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="extract_document_data_endpoint",
    openapi_extra=agent_action(
        "spend_credits",
        brief="Re-reads a document's attached file with AI and saves the dates, labels and data it finds (uses credits). Needs a file. Manual edits: update_document.",
        params={
            "document_id": "Id of the document record; find it with list_documents. It must have a file attached.",
        },
    ),
)
async def extract_document_data_endpoint(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    document_id: int,
) -> Any:
    """Run AI extraction on an existing document and save results to extracted_data.

    Always dispatches the screening review with ``force=True`` — an explicit
    re-analysis request should re-review even if a review already covers
    this document.
    """
    from fleetmule_core.services.docs.documents import extract_document_data

    # Validate document exists and belongs to this client
    document = await EntityDocument.find(db, document_id)
    if document is None or document.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    # Ensure there is at least one file to extract from
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document_id)
        .options(selectinload(EntityDocument.files))
    )
    document_with_files = result.one()
    if not document_with_files.files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document has no attached files to extract from",
        )

    try:
        await extract_document_data(db, document_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    from src.services.screening_document_link_service import (
        link_and_dispatch_screening_review,
    )

    await link_and_dispatch_screening_review(db, document_with_files, force=True)

    # Extraction is what dates a document. An upload without ``use_ai`` was
    # scanned while the new copy was still undated, so the old copy beside it
    # keeps its expiry alert until something rescans after this (ENG-928).
    dispatch_compliance_rescan(client.id)

    # Reload with files relationship
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document_id)
        .options(selectinload(EntityDocument.files))
    )
    reloaded = result.one()
    # A medical card that now carries a registry number is verified in the
    # background (best-effort; the Celery task is idempotent per triple).
    await _dispatch_examiner_verification(db, reloaded, source="upload")
    return await _with_examiner_verification(db, reloaded)


@router.post(
    "/{document_id}/labels",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="add_document_label",
    openapi_extra=agent_action(
        "file_document",
        brief="Adds a manual label (e.g. 'Name Mismatch', 'Verified') with a severity to a document. Edit: update_document_label; remove: delete_document_label.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "name": "Label text, e.g. 'Name Mismatch', 'CDL Expiring Soon', 'Verified'.",
            "severity": "info (neutral or positive, default), warning (needs attention) or danger (critical, needs action).",
            "category": "Optional grouping of the label, e.g. 'expiration'.",
        },
    ),
)
async def add_document_label(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    label_in: DocumentLabelAdd,
) -> Any:
    """Add a manual label to a document.

    Labels flag issues or highlight important information about documents
    (e.g. 'CDL Expiring Soon', 'Name Mismatch', 'Verified').

    Severity levels:

    - ``info``: neutral or positive observation
    - ``warning``: needs attention
    - ``danger``: critical issue requiring action
    """
    from datetime import UTC, datetime

    current_labels = list(document.labels or [])
    current_labels.append(
        {
            "name": label_in.name,
            "severity": label_in.severity,
            "category": label_in.category,
            "source": "manual",
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    document.labels = current_labels
    flag_modified(document, "labels")
    await document.save(db)

    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


@router.patch(
    "/{document_id}/labels/{label_index}",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="update_document_label",
    openapi_extra=agent_action(
        "file_document",
        brief="Edits one label on a document by 0-based position (name, severity, category); its source is kept. Add: add_document_label; remove: delete_document_label.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "label_index": "0-based position of the label in the document's labels list, as get_document returns them.",
            "name": "New label text.",
            "severity": "info (neutral or positive, default), warning (needs attention) or danger (critical, needs action).",
            "category": "Optional grouping of the label, e.g. 'expiration'.",
        },
    ),
)
async def update_document_label(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    label_index: int,
    label_in: DocumentLabelAdd,
) -> Any:
    """Update an existing label by its position index (0-based).

    Only the provided fields are updated. The ``source`` field is preserved
    from the original label.
    """
    current_labels = list(document.labels or [])
    if label_index < 0 or label_index >= len(current_labels):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Label index {label_index} out of range (0–{len(current_labels) - 1})",
        )

    existing = dict(current_labels[label_index])  # copy to avoid shared-ref mutation
    update_data = label_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        existing[field] = value
    current_labels[label_index] = existing
    document.labels = current_labels
    flag_modified(document, "labels")  # force SQLAlchemy to emit UPDATE for JSON column
    await document.save(db)

    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


@router.delete(
    "/{document_id}/labels/{label_index}",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="delete_document_label",
    openapi_extra=agent_action(
        "file_document",
        brief="Removes one label from a document by position. The label is lost; the document stays.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "label_index": "0-based position of the label in the document's labels list, as get_document returns them.",
        },
    ),
)
async def delete_document_label(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    label_index: int,
) -> Any:
    """Remove a label from the document by its position index (0-based)."""
    current_labels = list(document.labels or [])
    if label_index < 0 or label_index >= len(current_labels):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Label index {label_index} out of range (0–{len(current_labels) - 1})",
        )

    label = current_labels.pop(label_index)
    document.labels = current_labels
    flag_modified(document, "labels")
    await document.save(db)
    logger.info(
        "document_label_deleted",
        label=label,
        document_id=document.id,
        user_id=current_user.id,
    )

    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


@router.post(
    "/request",
    response_model=DocumentRequestRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("documents.request"))],
    operation_id="request_documents_from_driver",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Sends the driver (email, else SMS) a 30-day upload link for the listed document types. Cannot be recalled. Filing a file yourself: upload_document.",
        params={
            "driver_id": "Id of the driver to ask; find it with list_drivers.",
        },
    ),
)
async def request_documents_from_driver(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: DocumentRequestCreate,
) -> Any:
    """Request specific document types from a driver via a personalized upload link.

    Creates a ``DocumentRequest`` record, generates a tokenized upload link
    using the driver's existing ``application_token`` (the same token used in
    the candidate application flow so the driver lands on a familiar interface),
    and sends the link to the driver via their available contact channel.

    Notification channel priority:
    1. Email  — when ``driver.email`` is set and the email service is configured.
    2. SMS    — when ``driver.phone`` is set and the SMS service is configured,
                but only if email was not sent successfully.
    3. None   — ``sent_via`` is set to ``"none"`` and the link is still returned
                so staff can share it manually.

    The endpoint always returns the created request record.  A best-effort send
    is attempted — if the notification fails the request is still persisted
    (``status=pending``) and ``sent_via`` is set to ``"none"``.
    """
    from datetime import UTC, datetime

    # Validate driver belongs to this carrier
    driver = await Driver.find(db, body.driver_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Driver not found",
        )

    # The upload link is the record's own, which the public pages refuse for
    # a record that is closed — and sending used to re-open it for thirty
    # days, on a merged-away duplicate too.
    if driver.merged_into_driver_id is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "This record was merged into record "
                f"#{driver.merged_into_driver_id}; request the documents from "
                "that record"
            ),
        )
    if driver.status in (
        DriverStatus.archived,
        DriverStatus.terminated,
        DriverStatus.inactive,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"This driver is {driver.status.value}; documents cannot be "
                "requested through a link"
            ),
        )

    settings = get_settings()
    now = datetime.now(UTC)

    # Ensure driver has an application_token (active drivers may not have one
    # if they were created before the tokenized-link feature).
    if not driver.application_token:
        driver.application_token = secrets.token_urlsafe(32)

    # Set both fields in one go, then save once
    driver.application_token_expires_at = now + timedelta(days=30)
    await driver.save(db)

    upload_link = (
        f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}/documents"
    )

    # Create the request record
    doc_request = DocumentRequest(
        client_id=client.id,
        driver_id=driver.id,
        requested_by_user_id=current_user.id,
        document_types=body.document_types,
        token=driver.application_token,
        expires_at=driver.application_token_expires_at,
    )
    await doc_request.save(db)

    # ── Attempt notification — best-effort, never fails the endpoint ────────
    sent_via = "none"
    sent_at = None

    # Try email first
    if driver.email:
        try:
            from fleetmule_core.integrations.email import get_email_service

            email_service = get_email_service()
            safe_first_name = html.escape(driver.first_name or "")
            safe_client_name = html.escape(client.name or "")
            safe_link = html.escape(upload_link)
            doc_list_html = "".join(
                f"<li>{html.escape(dt)}</li>" for dt in body.document_types
            )
            body_html = (
                f"<p>Hello {safe_first_name},</p>"
                f"<p>{safe_client_name} is requesting the following document(s):</p>"
                f"<ul>{doc_list_html}</ul>"
                f"<p>Please upload them using the link below:</p>"
                f"<p><a href='{safe_link}'>Upload Documents</a></p>"
                f"<p>This link will expire in 30 days.</p>"
            )
            # Strip newlines/carriage-returns to prevent email header injection
            safe_subject_name = (
                (client.name or "").replace("\n", " ").replace("\r", " ")
            )
            email_service._send_email_raw(
                to=driver.email,
                subject=f"Action Required: Documents Requested by {safe_subject_name}",
                html=body_html,
                from_email=email_service.get_inbox("default"),
            )
            sent_via = "email"
            sent_at = now
        except Exception:
            logger.warning(
                "document_request_email_failed",
                driver_id=driver.id,
                client_id=client.id,
                document_request_id=doc_request.id,
            )

    # Fall back to SMS if email was not sent
    if sent_via == "none" and driver.phone:
        try:
            from fleetmule_core.integrations.sms import get_sms_service
            from fleetmule_core.integrations.sms.base import SmsNotConfiguredError

            sms_service = get_sms_service()
            if sms_service.is_configured():
                doc_types_str = ", ".join(body.document_types)
                message_body = (
                    f"Hi {driver.first_name}! {client.name} is requesting the "
                    f"following documents: {doc_types_str}. "
                    f"Please upload them here: {upload_link}"
                )
                # NOTE: _send is the private raw-send method; no suitable public
                # single-message API exists on the SMS service base class yet.
                await sms_service._send(driver.phone, message_body)
                sent_via = "sms"
                sent_at = now
        except SmsNotConfiguredError:
            pass
        except Exception:
            logger.warning(
                "document_request_sms_failed",
                driver_id=driver.id,
                client_id=client.id,
                document_request_id=doc_request.id,
            )

    # Update the request record with the send outcome
    doc_request.sent_via = sent_via
    doc_request.sent_at = sent_at
    doc_request.status = (
        DocumentRequestStatus.sent
        if sent_via != "none"
        else DocumentRequestStatus.pending
    )
    await doc_request.save(db)

    logger.info(
        "document_request_created",
        document_request_id=doc_request.id,
        driver_id=driver.id,
        client_id=client.id,
        sent_via=sent_via,
        document_types=body.document_types,
        requested_by=current_user.id,
    )

    return doc_request


@router.get(
    "/{document_id}",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="get_document",
    openapi_extra=agent_brief(
        "One document record by id: type, status, dates, labels, extracted data and its files. Find ids with list_documents; link a file with download_document_file.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
        },
    ),
)
async def get_document(
    db: AsyncSessionDep,
    document: DocumentDep,
) -> Any:
    """Get document details."""
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


@router.patch(
    "/{document_id}",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="update_document",
    openapi_extra=agent_action(
        "file_document",
        brief="Edits a document's own data: type, issue/expiry dates, status, notes; not the file. Its expiry is that document's own (Medical Card, not CDL).",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "document_type": "What the document is, e.g. 'CDL Front', 'Medical Card'. Changing it moves which requirement it satisfies.",
            "expiry_date": "Expiry printed on THIS document, ISO date. For a Medical Card it is the medical certificate's expiry; for a CDL it is the licence's. The driver's license_expiry is separate (update_driver).",
            "issue_date": "Issue date printed on this document, ISO date.",
            "status": "Review state: pending_review, valid (a person checked it), rejected, expired or unlinked. Set valid/rejected only on the user's say-so.",
            "notes": "Free-text note about the document. Replaces the existing note.",
            "requirement_id": "Id of the document requirement this satisfies. Usually leave unset.",
            "labels": "Labels the document reader attached. Leave to the system unless the user dictates them.",
            "summary": "Short plain-text summary of the document. Usually written by the document reader.",
        },
        server_owned={
            "reviewed_by_id": "It records which person reviewed the document, and an agent is not a reviewer. A person marks documents reviewed.",
            "validation_errors": "It holds what the document reader found wrong with the file. It is written by the system.",
        },
    ),
)
async def update_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    document_in: EntityDocumentUpdate,
) -> Any:
    """Update document metadata (type, status, dates, notes)."""
    update_data = document_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(document, field, value)
    await document.save(db)

    # Opportunistic compliance rescan: an edited expiry_date/status can
    # resolve or reopen a document alert (SUP-94 / SUP-55 / SUP-117).
    dispatch_compliance_rescan(document.client_id)

    # Reload with files relationship
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


# Not an agent tool: on ``cdl_correction_router``, which ``api.py`` mounts
# without an ``agent:*`` tag, and held there by ``CRITICAL_OPERATION_IDS``.
# The number this writes is the one fm-core's ``verify_license_against_cdl``
# compares every paid MVR/PSP order against (ENG-952). That check refuses
# an order with 409 ``license_mismatch`` so that a *person* decides which
# number is right; a model able to call this could settle the mismatch by
# rewriting the CDL to agree with the order, and unlike
# ``confirm_license_number`` — which waives the check for one order, on
# that order — the rewrite is silent and lasts for every order after it.
# A correction to what the AI read off a licence comes from somebody
# looking at the licence. The web app's mismatch dialog is the caller.
@cdl_correction_router.patch(
    "/{document_id}/cdl-license-number",
    response_model=EntityDocumentRead,
    # ``documents.upload`` is the carrier-tier key every document write in
    # this file uses — metadata, labels, files, links — and there is no
    # narrower "edit document data" key to reach for. It is held by the roles
    # that file CDLs and order MVRs (owner, admin, recruiter, driver_ops) and
    # not by ``viewer``. ``hiring.manage`` would be the wrong axis: this edits
    # a stored document, which outlives any one hire, and a driver_ops user
    # correcting a CDL on a working driver has no reason to hold it.
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="correct_cdl_license_number",
)
async def correct_cdl_license_number(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    document: DocumentDep,
    data: CdlLicenseNumberUpdate,
) -> Any:
    """Correct the license number AI extraction read off a CDL document.

    Used when an MVR/PSP order is refused with 409 ``license_mismatch``
    because the CDL was misread: the corrected number is what later orders
    are checked against. 400 when the document is not a CDL or the number
    is not one core accepts; 404 when the document is not this carrier's;
    503 on a deployment whose fleetmule-core predates the correction.
    """
    correct = _cdl_license_correction()
    if correct is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Correcting a CDL's license number is not available on this "
                "deployment yet."
            ),
        )

    # Read before the write: a failed flush rolls back and expires every ORM
    # attribute, so ``document.id`` inside an ``except`` would raise instead
    # of answering (see CLAUDE.md, "Database").
    client_id = client.id
    document_id = document.id
    try:
        await correct(
            db,
            client_id=client_id,
            document_id=document_id,
            license_number=data.license_number,
            actor=current_user,
        )
    except DomainNotFound as exc:
        # ``DocumentDep`` has already scoped the document to this carrier, so
        # this is core finding it gone between the two reads, or core's own
        # tenant check — the same answer either way.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc) or "Document not found",
        ) from exc
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    # The core function as written commits itself (its audit entry's
    # ``audit_service.record`` commits, and it logs
    # ``cdl_license_number_corrected``), so this is normally a no-op. It is
    # here so the route does not rest on that: a core service that only
    # flushes — the usual contract, as with ``process_bulk_intake`` above —
    # would otherwise have its correction rolled back silently when the
    # request's session closes, behind a 200.
    await db.commit()

    # ``populate_existing``: core may write through a statement rather than
    # the instance ``DocumentDep`` loaded, and with ``expire_on_commit=False``
    # the identity map would otherwise hand back the pre-correction reading.
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document_id)
        .options(selectinload(EntityDocument.files))
        .execution_options(populate_existing=True)
    )
    return await _with_examiner_verification(db, result.one())


@router.post(
    "/{document_id}/files",
    response_model=EntityDocumentFileRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="create_document_file",
    openapi_extra=agent_action(
        "file_document",
        brief="Attaches an already-stored file (S3 key) to a document record. Not for new uploads from chat: use upload_document.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "s3_key": "Storage key of the file already uploaded. Never invent one.",
            "filename": "Original file name, e.g. 'medical-card.pdf'.",
            "mime_type": "File MIME type, e.g. application/pdf or image/jpeg.",
            "size_bytes": "File size in bytes. Optional.",
            "page_count": "Number of pages for a PDF. Optional.",
            "is_primary": "True makes this the file shown first for the document.",
        },
    ),
)
async def create_document_file(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    file_in: EntityDocumentFileCreate,
) -> Any:
    """Record a file uploaded to S3 for a document."""
    if not is_carrier_s3_key(file_in.s3_key, document.client_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file reference."
        )
    file_record = EntityDocumentFile(
        document_id=document.id,
        uploaded_by_id=str(current_user.id),
        **file_in.model_dump(),
    )
    await file_record.save(db)

    return file_record


@router.get(
    "/{document_id}/files/{file_id}/download",
    response_model=DownloadUrlResponse,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="download_document_file",
    openapi_extra=agent_brief(
        "Returns a temporary download link for one stored file of a document; 410 if the stored file is missing. A link, not the content. Rename: rename_document_file.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "file_id": "Id of the file within the document, from the files list of get_document.",
            "disposition": "attachment (download, default) or inline (open in the browser; markup files are always attachment).",
        },
    ),
)
async def download_document_file(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    file_id: int,
    disposition: str = "attachment",
) -> Any:
    """Get a presigned S3 download URL for the file."""
    if disposition not in ("attachment", "inline"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="disposition must be 'attachment' or 'inline'",
        )

    file_record = await EntityDocumentFile.find(db, file_id)
    # A row pointing at another carrier's object answers like a missing one,
    # and before the existence check, which would otherwise say whether that
    # object exists. Rows the server files itself (generated documents, permit
    # documents, linked eSign agreements) sit outside ``clients/{id}/``.
    if (
        file_record is None
        or file_record.document_id != document.id
        or not await may_download_document_key(
            db, file_record.s3_key, document.client_id
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="File not found"
        )

    s3_service = get_s3_service()

    # Defensive existence check — the presigned URL generator doesn't verify
    # the key actually exists in S3, so phantom rows (e.g. seed data that
    # created EntityDocumentFile rows without uploading real bytes, or rows
    # whose keys were migrated into a different bucket) silently produce
    # "valid" presigned URLs that return 404 on fetch.  The Telegram bot's
    # send_document_to_chat tool catches that 404 as a ModelRetry with the
    # unhelpful message "URL may have expired" — surface a real 410 Gone
    # here so callers (including the MCP-driven agent) can reason about it.
    if not s3_service.object_exists(file_record.s3_key):
        logger.warning(
            "document_download_s3_object_missing",
            document_id=document.id,
            file_id=file_id,
            s3_key=file_record.s3_key,
            bucket=s3_service.bucket_name,
        )
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail=(
                "The underlying file is missing from object storage. "
                "This file record exists in the database but the S3 object "
                "is not present — the file may need to be re-uploaded."
            ),
        )

    # HTML (and other markup) is never handed out inline: a presigned URL that
    # renders carrier-supplied markup in the browser is stored XSS, which is
    # exactly what the upload MIME allowlist exists to prevent.  Previews fetch
    # the bytes and sanitize client-side instead.
    if is_inline_unsafe(file_record.mime_type):
        disposition = "attachment"

    download_url = s3_service.get_presigned_download_url(
        file_record.s3_key,
        # Linked e-sign PDFs keep the template name, em dashes and all; S3
        # rejects a non-Latin-1 Content-Disposition (ENG-1170).
        filename=content_disposition_filename(
            file_record.filename, fallback=f"document-{file_record.id}"
        )
        if file_record.filename
        else None,
        content_type=file_record.mime_type,
        disposition=disposition,
    )

    if not download_url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL",
        )

    return {"url": download_url}


@router.patch(
    "/{document_id}/files/{file_id}",
    response_model=EntityDocumentFileRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="rename_document_file",
    openapi_extra=agent_action(
        "file_document",
        brief="Renames one stored file of a document (its display name; path characters are stripped). The document's type or dates: update_document.",
        params={
            "document_id": "Id of the document record; find it with list_documents.",
            "file_id": "Id of the file within the document, from the files list of get_document.",
            "filename": "New file name with extension, e.g. 'medical-card-2026.pdf'.",
        },
    ),
)
async def rename_document_file(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    document: DocumentDep,
    file_id: int,
    file_in: EntityDocumentFileUpdate,
) -> Any:
    """Rename a document file."""
    file_record = await EntityDocumentFile.find(db, file_id)
    if file_record is None or file_record.document_id != document.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="File not found"
        )

    # Sanitize on the way in: the stored name is echoed back in download
    # headers and shown in the UI, so it must not carry path components or
    # control characters.
    file_record.filename = sanitize_filename(file_in.filename)
    await file_record.save(db)

    return file_record


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="delete_document",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a document record and its files' records. No undo. Not for a wrong type or date (update_document). Confirm with the user first.",
        params={
            "document_id": "Id of the document record; find it with list_documents."
        },
    ),
)
async def delete_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    document: DocumentDep,
) -> None:
    """Hard delete the document record and its associated EntityDocumentFile rows."""
    try:
        await document.delete(db)
        logger.info(
            "document_deleted",
            document_id=document.id,
            user_id=current_user.id,
            client_id=client.id,
        )

        # Opportunistic compliance rescan: deleting a document can re-trigger a
        # "missing document" alert (or leave a stale expiry alert dangling) —
        # nothing previously re-ran generate_client_alerts() after a delete, so
        # deleted documents' alerts sat unresolved indefinitely (SUP-94).
        dispatch_compliance_rescan(client.id)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "delete_document_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document",
        ) from exc


@router.patch(
    "/{document_id}/link",
    response_model=EntityDocumentRead,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="link_document",
    openapi_extra=agent_action(
        "link_record",
        brief="Attaches an unlinked document to a driver, candidate, vehicle, carrier or inspection. Changes who it belongs to; doesn't edit the file.",
        params={
            "document_id": "Id of the unlinked document; find it with list_unlinked_documents.",
            "entity_type": "What it will belong to: driver, vehicle, candidate, carrier or inspection.",
            "entity_id": "Id of that driver, vehicle, candidate, carrier or inspection.",
        },
    ),
)
async def link_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    document_id: int,
    body: DocumentLinkRequest,
) -> Any:
    """Link an unlinked document to an entity: a driver (candidates included), vehicle or carrier."""
    # Fetch document and verify it belongs to this client
    document = await EntityDocument.find(db, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    if document.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document does not belong to this client",
        )

    # Verify target entity exists and belongs to the same client
    if body.entity_type == EntityType.inspection:
        result = await db.exec(
            select(FmcsaInspection).where(
                FmcsaInspection.id == body.entity_id,
                FmcsaInspection.client_id == client.id,
            )
        )
        if not result.one_or_none():
            raise HTTPException(status_code=404, detail="Inspection not found")
        # Skip the generic entity validation below
        entity = None
    else:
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
        # For carrier, the entity IS the client; for others, check client_id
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

    # Update the document
    document.entity_type = body.entity_type
    document.entity_id = body.entity_id
    document.status = DocumentStatus.pending_review
    await document.save(db)

    # Opportunistic compliance rescan: reassigning an unlinked document to a
    # driver/vehicle/carrier can resolve a "missing document" alert
    # for that entity (SUP-55).
    dispatch_compliance_rescan(document.client_id)

    # Reload with files relationship
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document.id)
        .options(selectinload(EntityDocument.files))
    )
    return await _with_examiner_verification(db, result.one())


def _validate_telegram_config(
    current_user: CurrentUser, settings: Any
) -> tuple[str, str]:
    """Return (chat_id, bot_token) or raise HTTPException(400).

    Validates that the current user has a *reachable* Telegram link — a chat
    id whose account was deleted or that blocked the bot counts as no link —
    and that the server has a bot token set. Raises HTTP 400 with a
    descriptive message on the first missing value.
    """
    chat_id = telegram_delivery_target(current_user)
    if not chat_id:
        # Two states, two next steps: somebody who never connected has to, and
        # somebody whose link went dead has to reconnect — and may need to
        # unblock the bot first. Saying "not configured" to the second sends
        # them looking for a setting that is already set.
        if telegram_link_is_dead(current_user):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your Telegram connection is no longer reachable. "
                "Reconnect Telegram in your account settings.",
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No Telegram account connected to your profile. "
            "Connect Telegram in your account settings first.",
        )
    bot_token = settings.TELEGRAM_BOT_TOKEN.get_secret_value()
    if not bot_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Telegram document sharing isn't available for this account yet. Contact Fleetmule support.",
        )
    return chat_id, bot_token


@router.post(
    "/send-telegram",
    response_model=TelegramShareResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="send_documents_to_telegram",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Sends the carrier's company-level documents to YOUR OWN connected Telegram chat, not to anyone else. Driver files: send_driver_documents_to_telegram.",
    ),
)
async def send_documents_to_telegram(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Send all carrier-level documents to the current user's Telegram chat.

    Only sends documents with entity_type='carrier' (the company-level
    documents shown on the Documents page). Driver and vehicle documents
    have their own dedicated send-telegram endpoints.

    Requires the user to have a working Telegram connection on their profile
    and APP_TELEGRAM_BOT_TOKEN to be configured. A connection Telegram has
    permanently refused — a deleted account, a blocked bot — counts as no
    connection, and answers 400 asking them to reconnect rather than sending
    into a chat that cannot receive it.
    """
    settings = get_settings()
    chat_id, bot_token = _validate_telegram_config(current_user, settings)

    # Fetch carrier-level EntityDocumentFile records only
    stmt = (
        select(EntityDocumentFile)
        .join(EntityDocument, EntityDocumentFile.document_id == EntityDocument.id)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == EntityType.carrier,
        )
    )
    result = await db.exec(stmt)
    doc_files = await _files_of_carrier(db, result.all(), client.id)

    s3_service = get_s3_service()
    tg_service = TelegramShareService(bot_token=bot_token)
    try:
        share_result = await tg_service.send_all_client_documents(
            chat_id=chat_id,
            documents=doc_files,
            s3_service=s3_service,
        )
    except Exception as exc:
        logger.error(
            "telegram_share_failed",
            client_id=client.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail="Telegram document sharing service is unavailable",
        ) from None

    return TelegramShareResponse(
        sent_count=share_result.sent_count,
        failed_count=share_result.failed_count,
        errors=share_result.errors,
    )


@router.post(
    "/drivers/{driver_id}/send-telegram",
    response_model=TelegramShareResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="send_driver_documents_to_telegram",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Sends every filed document of one driver or candidate to YOUR OWN connected Telegram chat, not to the driver. Company files: send_documents_to_telegram.",
        params={
            "driver_id": "Id of the driver or candidate whose documents to send; find it with list_drivers.",
        },
    ),
)
async def send_driver_documents_to_telegram(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver: DriverDep,
) -> Any:
    """Send all documents for a specific driver to the current user's Telegram chat.

    Fetches every EntityDocumentFile whose parent EntityDocument has
    entity_type 'driver' (a candidate's included) and entity_id matching the
    given driver, scoped to the current client. Each file is downloaded from
    S3 and forwarded to the
    Telegram chat associated with the authenticated user's account.

    Requires:
    - The user must have a working Telegram connection on their profile.
      One Telegram has permanently refused answers 400 asking them to
      reconnect, rather than sending into a chat that cannot receive it.
    - APP_TELEGRAM_BOT_TOKEN must be configured on the server.
    - The driver must belong to the client identified by client_id.

    Returns a summary with the number of documents sent, failed, and any
    per-file error messages.
    """
    settings = get_settings()
    chat_id, bot_token = _validate_telegram_config(current_user, settings)

    stmt = (
        select(EntityDocumentFile)
        .join(EntityDocument, EntityDocumentFile.document_id == EntityDocument.id)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == driver.id,
        )
    )
    result = await db.exec(stmt)
    doc_files = await _files_of_carrier(db, result.all(), client.id)

    s3_service = get_s3_service()
    tg_service = TelegramShareService(bot_token=bot_token)
    try:
        share_result = await tg_service.send_all_client_documents(
            chat_id=chat_id,
            documents=doc_files,
            s3_service=s3_service,
        )
    except Exception as exc:
        logger.error(
            "telegram_share_failed",
            client_id=client.id,
            driver_id=driver.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail="Telegram document sharing service is unavailable",
        ) from None

    return TelegramShareResponse(
        sent_count=share_result.sent_count,
        failed_count=share_result.failed_count,
        errors=share_result.errors,
    )


@router.post(
    "/vehicles/{vehicle_id}/send-telegram",
    response_model=TelegramShareResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="send_vehicle_documents_to_telegram",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Sends every filed document of one vehicle to YOUR OWN connected Telegram chat, not to anyone else. Driver files: send_driver_documents_to_telegram.",
        params={
            "vehicle_id": "Id of the vehicle whose documents to send; find it with list_vehicles.",
        },
    ),
)
async def send_vehicle_documents_to_telegram(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """Send all documents for a specific vehicle to the current user's Telegram chat.

    Fetches every EntityDocumentFile whose parent EntityDocument has
    entity_type='vehicle' and entity_id matching the given vehicle, scoped to
    the current client. Each file is downloaded from S3 and forwarded to the
    Telegram chat associated with the authenticated user's account.

    Requires:
    - The user must have a working Telegram connection on their profile.
      One Telegram has permanently refused answers 400 asking them to
      reconnect, rather than sending into a chat that cannot receive it.
    - APP_TELEGRAM_BOT_TOKEN must be configured on the server.
    - The vehicle must belong to the client identified by client_id.

    Returns a summary with the number of documents sent, failed, and any
    per-file error messages.
    """
    settings = get_settings()
    chat_id, bot_token = _validate_telegram_config(current_user, settings)

    stmt = (
        select(EntityDocumentFile)
        .join(EntityDocument, EntityDocumentFile.document_id == EntityDocument.id)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.entity_type == EntityType.vehicle,
            EntityDocument.entity_id == vehicle.id,
        )
    )
    result = await db.exec(stmt)
    doc_files = await _files_of_carrier(db, result.all(), client.id)

    s3_service = get_s3_service()
    tg_service = TelegramShareService(bot_token=bot_token)
    try:
        share_result = await tg_service.send_all_client_documents(
            chat_id=chat_id,
            documents=doc_files,
            s3_service=s3_service,
        )
    except Exception as exc:
        logger.error(
            "telegram_share_failed",
            client_id=client.id,
            vehicle_id=vehicle.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail="Telegram document sharing service is unavailable",
        ) from None

    return TelegramShareResponse(
        sent_count=share_result.sent_count,
        failed_count=share_result.failed_count,
        errors=share_result.errors,
    )


@router.post(
    "/bulk-intake",
    response_model=BulkIntakeResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_carrier_permission("documents.bulk_intake"))],
    operation_id="bulk_document_intake",
    openapi_extra=agent_action(
        "spend_credits",
        brief="AI reads up to 20 uploaded files, types each and files it; CREATES new active drivers/vehicles when none match (uses credits). One known file: upload_document.",
    ),
)
async def bulk_document_intake(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    files: list[UploadFile] = File(..., description="Up to 20 document files"),
) -> Any:
    """Bulk document intake with AI auto-creation.

    Accepts up to 20 files. For each file, the system:
    1. Detects the document type using AI vision
    2. Extracts relevant data
    3. Creates or links to the corresponding entity (Driver, Vehicle)
    4. Stores the file and creates document records

    Supports: CDL, Driver License, Vehicle Registration, Vehicle Title,
    Insurance Certificate, Medical Card, W-9, Agreements, and general documents.
    """
    if len(files) > 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 20 files per batch",
        )

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file is required",
        )

    # Enforce usage limits before processing files.
    # Usage service is guarded: enforcement activates once the
    # feat/usage-limits core branch is merged and the module is installed.
    try:
        from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
            CATEGORY_DOCUMENT_AI,
            SOURCE_BULK_INTAKE,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            check_count_limit,
            check_credit_limit,
        )

        _usage_available = True
    except ImportError:
        _usage_available = False

    if _usage_available:
        _credit_allowed, _, _ = await check_credit_limit(
            db, client.id, CATEGORY_DOCUMENT_AI
        )
        if not _credit_allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Monthly Document AI credit limit reached.",
            )

        _count_allowed, _used, _limit = await check_count_limit(
            db, client.id, SOURCE_BULK_INTAKE
        )
        if not _count_allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Monthly bulk intake upload limit reached ({_limit} uploads).",
            )

    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    file_data: list[tuple[str, bytes, str]] = []
    for f in files:
        # An empty file fails on its own inside the batch, not the whole batch.
        content = await read_upload(
            f,
            max_bytes=MAX_FILE_SIZE,
            too_large_detail=f"File '{f.filename}' exceeds 10MB limit",
            allow_empty=True,
        )
        # Typed from the bytes, and markup reduced to inert text: bulk intake
        # stores the object with this type, and the header is the client's.
        sniffed = resolve_content_type(
            content, f.content_type or "application/octet-stream", f.filename
        )
        storage_type, _ = storage_headers(storable_mime_type(sniffed))
        file_data.append((sanitize_filename(f.filename or ""), content, storage_type))

    from fleetmule_core.services.bulk_intake import process_bulk_intake

    try:
        result = await process_bulk_intake(
            client_id=client.id,
            files=file_data,
            user_id=current_user.id,
            db=db,
        )
    except Exception as exc:
        logger.error(
            "bulk_intake_failed",
            client_id=client.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail="Document processing service encountered an error",
        ) from None
    await db.commit()
    return result
