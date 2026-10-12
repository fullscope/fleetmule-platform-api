import html as html_module
import re
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import httpx
import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fleetmule_core.constants.required_documents import (
    CDL_BACK_DOC_TYPE,
    CDL_FRONT_DOC_TYPE,
)
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.integrations.searchmule import search_employer_carriers
from fleetmule_core.models.application import ApplicationSignature
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Activity, AlertSeverity, Carrier
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.document_request import (
    DocumentRequest,
    DocumentRequestStatus,
)
from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    Driver,
    DriverStatus,
    HiringSource,
)
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignArtifact,
    EsignArtifactType,
    EsignEvent,
    EsignEventType,
    EsignSigner,
    EsignSignerStatus,
    EsignTemplate,
    RendererType,
)
from fleetmule_core.services import driver_archive, referral_service
from fleetmule_core.services.docs.esign import (
    apply_signed_dates,
    is_signature_date_field,
)
from fleetmule_core.services.docs.esign import (
    expand_repeat_blocks as _expand_repeat_blocks,
)
from fleetmule_core.services.docs.esign import (
    preprocess_overlay_field_values as _core_preprocess_overlay,
)
from fleetmule_core.services.docs.pdf import normalize_signature_image
from fleetmule_core.services.employment_validation import (
    compute_employment_validation,
    employment_effective_end,
)
from fleetmule_core.services.psp_employment_service import (
    compare_employers,
    extract_psp_employers,
    psp_employment_has_submit_blockers,
    psp_employment_incomplete_entries_payload,
    psp_employment_submit_blocker_message,
    sync_psp_employment_to_application,
)
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlmodel import select
from starlette.responses import StreamingResponse

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.schemas.application import ApplicationSignatureCreate
from src.schemas.application_link import (
    PublicApplyConfig,
    UniversalApplicationStart,
    UniversalLandingInfo,
)
from src.schemas.driver_application import (
    AccidentCreate,
    AddressHistoryCreate,
    ApplicationScanResult,
    ConsentSubmission,
    DriverApplicationUpdate,
    DrivingExperienceCreate,
    EmploymentHistoryCreate,
    UnemploymentPeriodCreate,
    ViolationCreate,
)
from src.schemas.esign import (
    _SIGNATURE_DATA_MAX_LENGTH,
    EsignSignatureCreate,
    PublicPreviewPdfRequest,
)
from src.schemas.research import CarrierSuggestion
from src.services.document_request_types import (
    MEDICAL_CARD_DOC_TYPE,
    canonical_request_types,
    filed_type,
    request_type_key,
)
from src.services.esign_package_turns import (
    package_signing_url,
    recipient_documents,
    recipient_for_token,
    recipients_now_due,
)
from src.settings import get_settings
from src.utils.address import build_client_full_address
from src.utils.filenames import sanitize_filename

if TYPE_CHECKING:
    from fleetmule_core.services.docs.documents import (
        ExtractedCDLData,
        ExtractedMedicalCardData,
    )

router = APIRouter()
logger = structlog.get_logger()

MAX_MEDIA_SIZE = 25 * 1024 * 1024  # 25 MB

# Matches ISO 8601 date strings produced by HTML date inputs (YYYY-MM-DD).
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _token_is_expired(expires_at: datetime | None) -> bool:
    """Return True if *expires_at* is set and is in the past.

    Normalises both sides to naive UTC before comparing so that the check
    works correctly in both PostgreSQL (where ``DateTime(timezone=True)``
    returns an aware datetime) and SQLite (which always returns naive
    datetimes, stripping timezone info on read-back).
    """
    if expires_at is None:
        return False
    now_naive = datetime.now(UTC).replace(tzinfo=None)
    expires_naive = (
        expires_at.replace(tzinfo=None) if expires_at.tzinfo is not None else expires_at
    )
    return expires_naive < now_naive


MAX_CHAT_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Log-only guardrail for signed/final PDFs (ENG-387). No hard cap — a
# legally-completed signature must never be blocked by this check.
_SIGNED_PDF_WARN_BYTES = 10 * 1024 * 1024


def _warn_if_pdf_large(pdf_bytes: bytes, *, agreement_id: int, s3_key: str) -> None:
    """Log a warning (never raise) when a signed/final PDF exceeds 10 MB."""
    if len(pdf_bytes) > _SIGNED_PDF_WARN_BYTES:
        logger.warning(
            "signed_pdf_size_exceeds_threshold",
            agreement_id=agreement_id,
            s3_key=s3_key,
            size_bytes=len(pdf_bytes),
        )


class ConsentType(StrEnum):
    fcra = "fcra"
    psp = "psp"
    clearinghouse = "clearinghouse"
    drug_alcohol = "drug_alcohol"
    mvr_release = "mvr_release"
    license_compliance = "license_compliance"
    other_compensated_work = "other_compensated_work"
    investigation_release = "investigation_release"
    drug_alcohol_policy_receipt = "drug_alcohol_policy_receipt"
    sms_consent = "sms_consent"
    all = "all"


# ──────────────────────────────────────────────
# Universal application link — public intake
# ──────────────────────────────────────────────


async def _get_carrier_by_public_token(db: AsyncSession, carrier_token: str) -> Carrier:
    """Look up a carrier by its public_application_token.

    Raises 404 if not found, 403 if the link is disabled.
    """
    result = await db.exec(
        select(Carrier).where(Carrier.public_application_token == carrier_token)
    )
    carrier = result.one_or_none()
    if not carrier:
        raise HTTPException(status_code=404, detail="Application link not found")
    if not carrier.public_application_enabled:
        raise HTTPException(
            status_code=403,
            detail="This application link is not currently active.",
        )
    return carrier


@router.get("/apply/config", response_model=PublicApplyConfig)
async def get_public_apply_config() -> Any:
    """Where the legacy universal link forwards to — the driver portal origin.

    Declared before ``/apply/start/{carrier_token}`` — and it does not clash
    with ``/apply/{token}`` because that route is registered later — but the
    ordering is kept explicit anyway so a future edit doesn't let a dynamic
    route shadow this static one.

    Unauthenticated and carrier-agnostic on purpose; see
    :class:`PublicApplyConfig`.
    """
    settings = get_settings()
    return PublicApplyConfig(
        driver_portal_base_url=settings.DRIVER_PORTAL_BASE_URL.rstrip("/"),
    )


@router.get("/apply/start/{carrier_token}", response_model=UniversalLandingInfo)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_universal_application_landing(
    request: Request,
    db: AsyncSessionDep,
    carrier_token: str,
) -> Any:
    """Public landing page info for the universal application link.

    Returns the carrier name so the frontend can render a branded intake form.
    """
    carrier = await _get_carrier_by_public_token(db, carrier_token)
    return UniversalLandingInfo(client_name=carrier.name)


@router.post("/apply/start/{carrier_token}", status_code=status.HTTP_201_CREATED)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def start_universal_application(
    request: Request,
    db: AsyncSessionDep,
    carrier_token: str,
    body: UniversalApplicationStart,
) -> Any:
    """Create a new lead via the universal application link.

    Creates a Driver in the ``lead`` stage tagged ``source=universal_link``,
    sets the fields required for the existing ``GET /apply/{token}`` gate to
    pass, checks for duplicates, and returns the driver's application_token
    so the frontend can redirect into the standard application flow.
    """
    carrier = await _get_carrier_by_public_token(db, carrier_token)

    now = datetime.now(UTC)
    notes_lines: list[str] = []

    # ── Duplicate detection ──────────────────────────────────────────────
    active_hiring_stages = {
        DriverStatus.lead,
        DriverStatus.screening,
        DriverStatus.background_check,
        DriverStatus.offer,
        DriverStatus.onboarding,
    }

    duplicate_ids: list[int] = []
    if body.email:
        result = await db.exec(
            select(Driver).where(
                Driver.client_id == carrier.id,
                Driver.email == body.email,
                Driver.status.in_(active_hiring_stages),  # type: ignore[attr-defined]
            )
        )
        for dup in result.all():
            if dup.id not in duplicate_ids:
                duplicate_ids.append(dup.id)

    if body.phone:
        result = await db.exec(
            select(Driver).where(
                Driver.client_id == carrier.id,
                Driver.phone == body.phone,
                Driver.status.in_(active_hiring_stages),  # type: ignore[attr-defined]
            )
        )
        for dup in result.all():
            if dup.id not in duplicate_ids:
                duplicate_ids.append(dup.id)

    if duplicate_ids:
        ids_str = ", ".join(f"#{did}" for did in duplicate_ids)
        notes_lines.append(
            f"Possible duplicate of candidate {ids_str} (email/phone match)"
        )

    # ── Create the new lead ──────────────────────────────────────────────
    driver = Driver(
        client_id=carrier.id,
        first_name=body.first_name,
        last_name=body.last_name,
        email=body.email,
        phone=body.phone,
        status=DriverStatus.lead,
        source=HiringSource.universal_link,
        application_status=ApplicationStatus.not_started,
        application_token_expires_at=now + timedelta(days=30),
        application_link_last_sent_at=now,
        application_link_sent_count=1,
        application_link_last_sent_via="universal_link",
        notes="\n".join(notes_lines) if notes_lines else None,
    )

    # Where they came from, as the link said. Stamped before the first save so
    # it lands in the same row rather than as a follow-up write, and so the
    # coarse ``source`` bucket above is corrected from `universal_link` to
    # `job_board`/`referral` where the tags say so.
    attribution = await referral_service.resolve_attribution(
        db, body.attribution_params()
    )
    referral_service.stamp(driver, attribution)

    # Handle IntegrityError on the unique application_token defensively:
    # regenerate and retry once.
    import secrets

    for attempt in range(2):
        try:
            await driver.save(db)
            break
        except IntegrityError:
            await db.rollback()
            if attempt == 0:
                driver.application_token = secrets.token_urlsafe(32)
            else:
                raise HTTPException(
                    status_code=500,
                    detail="Failed to generate a unique application token. Please try again.",
                ) from None

    # ── Activity: applied via universal link ──────────────────────────────
    safe_first = html_module.escape(driver.first_name)
    safe_last = html_module.escape(driver.last_name)

    candidate_activity = CandidateActivity(
        driver_id=driver.id,
        type="applied_via_universal_link",
        description=(
            f"Applied via universal application link: <b>{safe_first} {safe_last}</b>"
        ),
        metadata_={
            "source": "universal_link",
            "carrier_token": carrier_token,
            "email": body.email,
            "phone": body.phone,
            "sms_consent": body.sms_consent,
        },
    )
    await candidate_activity.save(db)

    # Client-wide activity
    client_activity = Activity(
        client_id=carrier.id,
        text=(f"New application via universal link: {safe_first} {safe_last}"),
        type="universal_link_application",
        category="hiring",
        severity=AlertSeverity.info,
        entity_type="driver",
        entity_id=driver.id,
        entity_name=f"{safe_first} {safe_last}",
        metadata_={
            "source": "universal_link",
            "email": body.email,
            "phone": body.phone,
        },
    )
    await client_activity.save(db)

    # ── Duplicate flag activity ──────────────────────────────────────────
    if duplicate_ids:
        ids_str = ", ".join(f"#{did}" for did in duplicate_ids)
        dup_activity = CandidateActivity(
            driver_id=driver.id,
            type="possible_duplicate_detected",
            description=(
                f"Possible duplicate of candidate {ids_str} "
                f"(email/phone match via universal link)"
            ),
            metadata_={
                "duplicate_candidate_ids": duplicate_ids,
                "match_type": "email/phone",
            },
        )
        await dup_activity.save(db)

    await _announce_new_lead(db, driver)

    return {"application_token": driver.application_token}


async def _announce_new_lead(db: AsyncSession, driver: Driver) -> None:
    """Tell the carrier's hiring team a lead started an application.

    Best-effort, after the lead has committed, and in a savepoint: the lead
    exists whatever happens here, and a failed notice rolls back only itself —
    it must neither 500 the request nor take anything else with it.
    """
    from fleetmule_core.services import notification_service

    driver_id = driver.id
    client_id = driver.client_id
    try:
        async with db.begin_nested():
            await notification_service.notify_lead_created(
                client_id=client_id,
                candidate_id=driver_id,
                candidate_name=f"{driver.first_name} {driver.last_name}",
                db=db,
                intake="universal_link",
                # This form asks no pre-qualification questions.
                prequal_summary=None,
                prequal_mismatch_count=None,
            )
        await db.commit()
    except Exception:
        logger.warning(
            "lead_created_notification_failed",
            driver_id=driver_id,
            client_id=client_id,
            exc_info=True,
        )


@router.get("/apply/{token}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_application(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Validate token and return application info.

    This validates the token exists and the driver is in a valid state.
    It does NOT gate on application_link_last_sent_at, so that consents
    and application pages can independently decide access.
    """
    result = await db.exec(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    # Only block if driver is truly invalid
    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    # Rejected/withdrawn applications should surface a clear error to the candidate
    if driver.application_status == ApplicationStatus.rejected:
        raise HTTPException(
            status_code=410,
            detail="Application has been rejected. Please contact the carrier.",
        )
    if driver.application_status == ApplicationStatus.withdrawn:
        raise HTTPException(
            status_code=410,
            detail="Application link has been withdrawn. Please contact the carrier.",
        )

    # Gate: candidate can only access if at least one link was sent
    if (
        driver.application_link_last_sent_at is None
        and driver.application_consent_last_sent_at is None
    ):
        raise HTTPException(status_code=404, detail="Application not found")

    app = await driver.get_application(db)
    _, _, missing_fields = app.get_progress()

    return {
        "id": driver.id,
        "driver_id": driver.id,
        "driver_name": f"{driver.first_name} {driver.last_name}",
        "client_name": driver.client.name,
        "token": driver.application_token,
        "status": driver.application_status,
        "progress_percentage": driver.application_progress,
        "application_progress": driver.application_progress,
        "missing_fields": missing_fields,
        "application_link_sent": driver.application_link_last_sent_at is not None,
        "consent_link_sent": driver.application_consent_last_sent_at is not None,
    }


async def _get_driver_by_token(db: AsyncSessionDep, token: str) -> Driver:
    """Lookup driver by application token with basic validation."""
    result = await db.exec(select(Driver).where(Driver.application_token == token))
    driver = result.one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    return driver


def _application_documents_open(driver: Driver) -> bool:
    """Whether an application link reaches the record's documents: only while
    the record is a candidate.

    A candidate's documents are filed under ``driver`` with everything else
    about the person (ENG-947), so after hire the same rows are the driver's
    compliance file, which a link that never expires on hire must not reach —
    the old ``candidate`` filter kept it out the same way.
    """
    return driver.status in driver_archive.HIRING_STATUSES


# ── Document requests (B7-04 / B7-05 / B7-31) ──────────────────────────────
#
# ``POST /carriers/{cid}/documents/request`` emails the driver
# ``/apply/{token}/documents``. While a request is usable that link may upload
# the types it names, whatever the record's status, but it never reads the
# record's documents back: after hire those are the driver's compliance file.

_INACTIVE_UPLOAD_LINK = "This upload link is no longer active"

_USABLE_REQUEST_STATUSES = (
    DocumentRequestStatus.pending,
    DocumentRequestStatus.sent,
    DocumentRequestStatus.completed,
)


def _refuse_closed_record(driver: Driver) -> None:
    """410 for a record archive or merge closed. Its token outlives both, and
    a document request sent before either still carries it."""
    if driver.status == DriverStatus.archived or driver.merged_into_driver_id:
        raise HTTPException(status_code=410, detail=_INACTIVE_UPLOAD_LINK)


def _wanted_keys(request: DocumentRequest) -> set[str]:
    """The type keys *request* asked for. Rows written before the request
    route canonicalised hold the dialog's ids (``["cdl"]``), so they are
    canonicalised here too."""
    return {
        request_type_key(t) for t in canonical_request_types(request.document_types)
    }


async def _usable_document_requests(
    db: AsyncSession, driver: Driver
) -> list[DocumentRequest]:
    """The driver's requests this link still answers, oldest first.

    Usable means pending, sent or completed — a completed request still takes
    a second CDL side or a corrected file for the rest of its life; only a
    cancelled one is shut — not past ``expires_at``, and minted for the token
    the driver holds now: a request from a token since replaced is not
    reachable through the new one. Expiry is compared in Python because SQLite
    hands back naive datetimes (see ``_token_is_expired``).
    """
    rows = await db.exec(
        select(DocumentRequest)
        .where(
            DocumentRequest.driver_id == driver.id,
            DocumentRequest.client_id == driver.client_id,
            DocumentRequest.token == driver.application_token,
            DocumentRequest.status.in_(_USABLE_REQUEST_STATUSES),
        )
        .order_by(DocumentRequest.created_at, DocumentRequest.id)
    )
    return [r for r in rows.all() if not _token_is_expired(r.expires_at)]


async def _document_upload_gate(
    db: AsyncSession, driver: Driver, document_types: list[str]
) -> list[DocumentRequest]:
    """Whether this link may file *document_types*, before anything is stored
    or any paid extraction runs; returns the usable requests to settle after.

    An archived or merged record: 410. A candidate: any type, as the
    application has always allowed. Anyone else only through a usable request
    (410 without one), and only the types it asked for (422 otherwise), so a
    hired driver's link cannot file arbitrary documents into the compliance
    file.
    """
    _refuse_closed_record(driver)
    requests = await _usable_document_requests(db, driver)
    if _application_documents_open(driver):
        return requests
    if not requests:
        raise HTTPException(status_code=410, detail=_INACTIVE_UPLOAD_LINK)
    wanted = set().union(*(_wanted_keys(r) for r in requests))
    refused = [t for t in document_types if request_type_key(t) not in wanted]
    if refused:
        asked: list[str] = []
        for r in requests:
            asked.extend(canonical_request_types(r.document_types))
        asked = canonical_request_types(asked)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f'"{refused[0]}" was not requested. This link uploads only the '
                f"documents asked for: {', '.join(asked)}."
            ),
        )
    return requests


def _naive_utc(value: datetime) -> datetime:
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


async def _uploads_since(
    db: AsyncSession, client_id: int, driver_id: int, since: datetime
) -> list[tuple[str, datetime]]:
    """``(type key, created_at)`` of the driver's documents created at or after
    *since* — types and times only, never ids or contents."""
    rows = await db.execute(
        select(EntityDocument.document_type, EntityDocument.created_at).where(
            EntityDocument.client_id == client_id,
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == driver_id,
            EntityDocument.created_at >= since,
        )
    )
    return [
        (request_type_key(doc_type), _naive_utc(created))
        for doc_type, created in rows.all()
        if isinstance(doc_type, str) and created is not None
    ]


def _uploaded_keys(made: datetime, uploads: list[tuple[str, datetime]]) -> set[str]:
    """The type keys uploaded at or after a request made at *made*."""
    made = _naive_utc(made)
    return {key for key, created in uploads if created >= made}


async def _notify_requested_upload(
    db: AsyncSession,
    *,
    client_id: int,
    driver_id: int,
    driver_name: str,
    action_url: str,
    requester_ids: list[int],
    doc_id: int,
    doc_type: str,
) -> None:
    """Tell each person who asked for this document type that it arrived.

    One notice per requester per document, to that person only. A requester
    who no longer holds a role at the carrier is not told (the notice names
    the driver); when nobody who asked can be told, the carrier's document
    roles hear instead, so an answered request is never silent.

    Best-effort, and the last thing the upload does: the document and the
    request's status are committed before it runs. Plain values come in rather
    than ORM rows because a failure here rolls the session back, which expires
    every row it holds.
    """
    from fleetmule_core.models.notification import NotificationType
    from fleetmule_core.models.notification_preferences import (
        NotificationEventType,
    )
    from fleetmule_core.models.user import User
    from fleetmule_core.models.user_carrier_role import UserCarrierRole
    from fleetmule_core.services import notification_service

    try:
        async with db.begin_nested():
            reachable: list[int] = []
            if requester_ids:
                rows = await db.exec(
                    select(UserCarrierRole.user_id)
                    .join(User, User.id == UserCarrierRole.user_id)
                    .where(
                        UserCarrierRole.carrier_id == client_id,
                        UserCarrierRole.user_id.in_(requester_ids),
                        User.is_active.is_(True),
                    )
                    .distinct()
                )
                reachable = sorted(set(rows.all()))
            for user_id in reachable:
                await notification_service._notify_named_person(
                    db,
                    client_id=client_id,
                    recipient_id=user_id,
                    event_type=NotificationEventType.document_uploaded,
                    notification_type=NotificationType.document_uploaded,
                    title="Requested document uploaded",
                    message=f"{driver_name} uploaded {doc_type}.",
                    entity_type="driver",
                    entity_id=driver_id,
                    entity_name=driver_name,
                    action_url=action_url,
                    dedup_key=f"docreq-upload:{client_id}:{doc_id}",
                    log_event="document_request_upload_notification",
                    log_ids={"driver_id": driver_id, "document_id": doc_id},
                )
            if not reachable:
                await notification_service.notify_document_uploaded(
                    client_id=client_id,
                    entity_type="driver",
                    entity_id=driver_id,
                    entity_name=driver_name,
                    doc_name=doc_type,
                    db=db,
                )
        await db.commit()
    except Exception:
        # A failed commit leaves the session unusable until rolled back; the
        # upload itself was committed before this ran, so nothing is lost.
        await db.rollback()
        logger.warning(
            "document_request_upload_notification_failed",
            driver_id=driver_id,
            client_id=client_id,
            document_id=doc_id,
            exc_info=True,
        )


async def _settle_document_requests(
    db: AsyncSession,
    driver: Driver,
    requests: list[DocumentRequest],
    docs: list[EntityDocument],
) -> None:
    """After an upload through the link (the documents already committed):
    complete each request whose every type is now in, then tell whoever asked
    for each uploaded type. A request already completed still hears about a
    later upload of its types; its ``completed_at`` stays the first one."""
    if not requests or not docs:
        return
    # Everything the notices need is read now, before any commit or rollback
    # can expire the rows.
    client_id = driver.client_id
    driver_id = driver.id
    driver_name = f"{driver.first_name or ''} {driver.last_name or ''}".strip()
    driver_name = driver_name or "The driver"
    action_url = (
        f"/carriers/{client_id}/hiring/candidates/{driver_id}"
        if driver.status in driver_archive.HIRING_STATUSES
        else f"/carriers/{client_id}/drivers/{driver_id}"
    )
    asks = [(r, _wanted_keys(r), r.requested_by_user_id) for r in requests]
    uploaded = [(d.id, d.document_type) for d in docs]

    uploads = await _uploads_since(
        db, client_id, driver_id, min(r.created_at for r in requests)
    )
    now = datetime.now(UTC)
    completed: list[int] = []
    for req, wanted, _ in asks:
        if req.status == DocumentRequestStatus.completed:
            continue
        if wanted and wanted <= _uploaded_keys(req.created_at, uploads):
            req.status = DocumentRequestStatus.completed
            req.completed_at = now
            db.add(req)
            completed.append(req.id)
    if completed:
        await db.commit()
        logger.info(
            "document_request_completed",
            driver_id=driver_id,
            document_request_ids=completed,
        )

    for doc_id, doc_type in uploaded:
        key = request_type_key(doc_type)
        requester_ids = sorted(
            {uid for _, wanted, uid in asks if uid and key in wanted}
        )
        if not any(key in wanted for _, wanted, _ in asks):
            continue
        await _notify_requested_upload(
            db,
            client_id=client_id,
            driver_id=driver_id,
            driver_name=driver_name,
            action_url=action_url,
            requester_ids=requester_ids,
            doc_id=doc_id,
            doc_type=doc_type,
        )


async def _get_app_by_token(db: AsyncSessionDep, token):
    driver = await _get_driver_by_token(db, token)

    if driver.application_status == ApplicationStatus.rejected:
        raise HTTPException(
            status_code=410,
            detail="Application has been rejected. Please contact the carrier.",
        )
    if driver.application_status == ApplicationStatus.withdrawn:
        raise HTTPException(
            status_code=410,
            detail="Application link has been withdrawn. Please contact the carrier.",
        )
    if driver.application_status in {
        ApplicationStatus.submitted,
        ApplicationStatus.approved,
    }:
        raise HTTPException(status_code=400, detail="Application already submitted")

    if driver.application_status in {None, ApplicationStatus.not_started}:
        driver.application_status = ApplicationStatus.in_progress
        await driver.save(db)

    app = await driver.get_application(db)

    if not app:
        raise HTTPException(status_code=404, detail="Driver application data not found")

    return driver, app


def _validate_employment_no_overlap(all_entries, entry_being_saved) -> None:
    """Validate that the entry being saved does not overlap any other entry.

    Checks both end_date >= start_date sanity and pairwise overlap against all
    other entries that have complete date ranges.  Raises HTTPException(422) on
    any violation so the caller can short-circuit before persisting.

    Only entries with BOTH start_date AND (end_date OR is_current=True) are
    considered — incomplete entries are skipped to avoid false positives during
    incremental form saves.
    """
    today = date.today()

    # Validate the entry itself first: end_date must not precede start_date.
    if entry_being_saved.start_date and entry_being_saved.end_date:
        if entry_being_saved.end_date < entry_being_saved.start_date:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Employment entry for '{entry_being_saved.employer_name or 'unknown'}': "
                    f"end_date ({entry_being_saved.end_date}) cannot be before "
                    f"start_date ({entry_being_saved.start_date})"
                ),
            )

    # The entry being saved must have a complete range to check overlaps.
    saved_start = entry_being_saved.start_date
    saved_end = employment_effective_end(entry_being_saved, today)
    if not saved_start or not saved_end:
        return  # Incomplete entry — nothing to check yet.

    for other in all_entries:
        # Skip the entry itself (identified by id, if already persisted).
        if entry_being_saved.id is not None and other.id == entry_being_saved.id:
            continue

        other_start = other.start_date
        other_end = employment_effective_end(other, today)
        if not other_start or not other_end:
            continue  # Other entry is incomplete — skip.

        # Two ranges [a, b] and [c, d] overlap when a <= d AND c <= b.
        if saved_start <= other_end and other_start <= saved_end:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Employment date ranges overlap: "
                    f"'{entry_being_saved.employer_name or 'unknown'}' "
                    f"({saved_start} – {saved_end}) overlaps with "
                    f"'{other.employer_name or 'unknown'}' "
                    f"({other_start} – {other_end})"
                ),
            )


def _build_psp_employment_status(driver: Driver, app) -> dict:
    """Build PSP employment comparison block for apply UI (Branch 2)."""
    entries = list(app.employment_history)
    incomplete_psp_entries = psp_employment_incomplete_entries_payload(entries)
    psp_refs = extract_psp_employers(driver.psp_raw_response)
    if not psp_refs:
        return {
            "available": False,
            "matches": None,
            "mismatches": {
                "missing_from_application": [],
                "extra_on_application": [],
            },
            "incomplete_psp_entries": incomplete_psp_entries,
        }

    comparison = compare_employers(psp_refs, entries)
    return {
        "available": True,
        "matches": comparison.matches,
        "mismatches": {
            "missing_from_application": [
                {"dot": ref.dot, "carrier_name": ref.carrier_name}
                for ref in comparison.missing_from_application
            ],
            "extra_on_application": [
                {
                    "id": e.id,
                    "employer_name": e.employer_name,
                    "employer_dot": e.employer_dot,
                }
                for e in comparison.extra_on_application
            ],
        },
        "incomplete_psp_entries": incomplete_psp_entries,
    }


def _validate_psp_employment_for_submit(driver: Driver, app) -> None:
    """Block submit when PSP employers are missing or PSP rows lack dates."""
    entries = list(app.employment_history)
    psp_refs = extract_psp_employers(driver.psp_raw_response)
    missing_psp, incomplete_dates = psp_employment_has_submit_blockers(
        psp_refs=psp_refs,
        entries=entries,
    )
    if not missing_psp and not incomplete_dates:
        return

    status = _build_psp_employment_status(driver, app)
    raise HTTPException(
        status_code=422,
        detail={
            "message": psp_employment_submit_blocker_message(
                missing_psp=missing_psp,
                incomplete_dates=incomplete_dates,
            ),
            "psp_employment": status,
        },
    )


def _build_app_response(driver, app):
    progress, _, missing_fields = app.get_progress()
    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    if app.ssn_decrypted:
        res["ssn"] = app.ssn_decrypted
    res["application_progress"] = progress
    res["missing_fields"] = missing_fields
    # Only send the last 5 messages, and strip internal pydantic_ai data
    res["messages_history"] = [
        {"role": m["role"], "content": m["content"], "timestamp": m.get("timestamp")}
        for m in (app.messages_history or [])[-5:]
    ]
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]
    res["employment_validation"] = compute_employment_validation(
        app.employment_history, app.unemployment_periods
    )
    res["psp_employment"] = _build_psp_employment_status(driver, app)
    return res


async def _persist_progress(driver, app, db: AsyncSession) -> None:
    """Recalculate application progress and persist it on the driver."""
    progress, _, _ = app.get_progress()
    driver.application_progress = progress
    await driver.save(db)


@router.get("/apply/{token}/consents")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_consent_info(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Validate token for consent pages.

    This only requires application_consent_last_sent_at to be set.
    It does NOT require application_link_last_sent_at, allowing recruiters
    to send consent links independently from application links.
    """
    result = await db.exec(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.one_or_none()

    if not driver or driver.application_consent_last_sent_at is None:
        raise HTTPException(status_code=404, detail="Consent link not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Consent link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    return {
        "id": driver.id,
        "driver_id": driver.id,
        "driver_name": f"{driver.first_name} {driver.last_name}",
        "client_name": driver.client.name,
        "token": driver.application_token,
        "consent_link_sent": True,
    }


@router.get("/apply/{token}/consents/values")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_consent_values(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Return the current consent field values for a driver's application.

    Uses the same token validation as get_consent_info — requires
    application_consent_last_sent_at to be set but does NOT check
    application status, so it works even before the app has been submitted.
    """
    result = await db.exec(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.one_or_none()

    if not driver or driver.application_consent_last_sent_at is None:
        raise HTTPException(status_code=404, detail="Consent link not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Consent link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    app = await driver.get_application(db)

    if not app:
        return {
            "fcra_consent": None,
            "psp_consent": None,
            "drug_alcohol_consent": None,
            "clearinghouse_consent": None,
            "electronic_signature_consent": None,
            "mvr_release_consent": None,
            "license_compliance_consent": None,
            "other_compensated_work_consent": None,
            "investigation_release_consent": None,
            "drug_alcohol_policy_receipt": None,
            "sms_consent": None,
            "signature_name": None,
            "email": None,
            "phone": driver.phone,
        }

    return {
        "fcra_consent": app.fcra_consent,
        "psp_consent": app.psp_consent,
        "drug_alcohol_consent": app.drug_alcohol_consent,
        "clearinghouse_consent": app.clearinghouse_consent,
        "electronic_signature_consent": app.electronic_signature_consent,
        "mvr_release_consent": app.mvr_release_consent,
        "license_compliance_consent": app.license_compliance_consent,
        "other_compensated_work_consent": app.other_compensated_work_consent,
        "investigation_release_consent": app.investigation_release_consent,
        "drug_alcohol_policy_receipt": app.drug_alcohol_policy_receipt,
        "sms_consent": app.sms_consent,
        "signature_name": app.signature_name,
        "email": app.email,
        "phone": driver.phone or app.phone,
    }


@router.patch("/apply/{token}/consents")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def patch_consents(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: ConsentSubmission,
    background_tasks: BackgroundTasks,
) -> Any:
    """Update consent fields for a driver application."""
    result = await db.exec(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.one_or_none()

    if not driver or driver.application_consent_last_sent_at is None:
        raise HTTPException(status_code=404, detail="Consent link not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Consent link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    app = await driver.get_application(db)

    if not app:
        raise HTTPException(status_code=404, detail="Driver application data not found")

    CONSENT_FIELDS = {
        "fcra_consent",
        "psp_consent",
        "drug_alcohol_consent",
        "clearinghouse_consent",
        "electronic_signature_consent",
        "mvr_release_consent",
        "license_compliance_consent",
        "other_compensated_work_consent",
        "investigation_release_consent",
        "drug_alcohol_policy_receipt",
        "sms_consent",
    }

    # Handle phone explicitly — it is a plain string, not subject to the
    # irrevocable-consent rule, and must not be processed by the consent loop.
    if body.phone:
        app.phone = body.phone
        driver.phone = body.phone

    data = body.model_dump(exclude_unset=True, exclude={"send_copy_email", "phone"})

    if data.get("signature_data"):
        import asyncio

        # Normalize (trim/downscale/re-encode as grayscale PNG) to prevent
        # the ~48 MB signed-document bug (ENG-387). Pillow work is CPU-bound.
        data["signature_data"] = await asyncio.get_running_loop().run_in_executor(
            None, normalize_signature_image, data["signature_data"]
        )

    for field, value in data.items():
        if field in CONSENT_FIELDS and getattr(app, field) is True and value is False:
            continue  # irrevocable: True cannot go back to False
        setattr(app, field, value)

    await app.save(db)

    _was_consents_submitted = (
        driver.application_consent_status == ApplicationConsentStatus.submitted
    )
    driver.application_consent_status = ApplicationConsentStatus.submitted
    await _persist_progress(driver, app, db)

    # --- Notification: Consents Completed (only on first submission) ---
    if not _was_consents_submitted:
        try:
            from fleetmule_core.services.notification_service import (
                notify_consents_completed,
            )

            await notify_consents_completed(
                client_id=driver.client_id,
                candidate_id=driver.id,
                candidate_name=f"{driver.first_name} {driver.last_name or ''}".strip(),
                db=db,
            )
        except Exception:
            logger.exception(
                "consents_completed_notification_failed",
                driver_id=driver.id,
            )

    # Auto-advance stage after consent submitted (only on first submission)
    if not _was_consents_submitted:
        try:
            from fleetmule_core.services import hiring_service as _hiring_service

            await _hiring_service.maybe_auto_advance(
                db,
                candidate=driver,
                trigger_step="consent",
            )
        except Exception:
            logger.warning(
                "auto_advance_failed_after_consent_submitted",
                driver_id=driver.id,
                exc_info=True,
            )

    # Send consent confirmation email with PDF in background
    async def _send_consent_email() -> None:
        try:
            app_email = body.send_copy_email
            if not app_email:
                return
            import hashlib

            from fleetmule_core.integrations.email import get_email_service
            from fleetmule_core.services.docs.pdf import pdf_service

            try:
                await db.refresh(driver, ["client"])
                client_name = driver.client.name if driver.client else "your carrier"
            except Exception:
                logger.debug("client_name_lookup_failed", exc_info=True)
                client_name = "your carrier"
            driver_name = f"{driver.first_name} {driver.last_name}"
            # Pin the visible "signed" date to the stored signature record's
            # own timestamp rather than wall-clock time at send time — a
            # fixed per-driver idempotency key (below) combined with
            # `datetime.now(UTC)` here regenerated a different PDF body on
            # every retry within Resend's 24h idempotency window, which
            # Resend rejects as a body mismatch (EMAIL-DELIV-B). `updated_at`
            # only moves when the application row actually changes (e.g. a
            # genuine re-signing); a bare retry of the same submission does
            # not touch it.
            signed_at = app.updated_at or app.created_at or datetime.now(UTC)
            signed_date = signed_at.strftime("%Y-%m-%d")
            pdf_bytes = pdf_service.generate_all_consents_pdf(
                driver_name=driver_name,
                signature_name=app.signature_name or driver_name,
                signature_data=app.signature_data,
                signed_date=signed_date,
                ssn=app.ssn_decrypted,
                license_number=driver.license_number,
                license_state=driver.license_state,
                company_name=client_name,
                license_expiration=(
                    app.license_expiration.strftime("%Y-%m-%d")
                    if app.license_expiration
                    else None
                ),
            )

            # The idempotency key must be a function of the *inputs* that
            # determine the signing, not of the rendered bytes: fleetmule-core's
            # PDF writer currently stamps a wall-clock `/CreationDate` and a
            # per-run `/ID` (confirmed empirically — two calls with identical
            # arguments produce different bytes), so keying on `pdf_bytes`
            # would mint a fresh key on every attempt and defeat idempotency
            # entirely (a genuine retry would never dedupe against itself).
            # Keying on the deterministic fields the PDF is built from means a
            # true retry of the same signing (same `signed_date`, signature,
            # SSN, license, recipient) reuses the same key, and a materially
            # different signing always gets a different one. fleetmule-core is
            # separately making the renderer byte-stable (reportlab
            # `invariant` mode); once that ships, a retry's body will also
            # match and Resend will dedupe cleanly. Until then a genuine retry
            # still hits Resend's body-mismatch rejection exactly as before
            # the fix — no regression, and critically no duplicate SSN-bearing
            # PDF is sent (`is_idempotency_conflict` below still classifies
            # that rejection distinctly from a generic send failure).
            canonical = "\x1f".join(
                [
                    signed_date,
                    app.signature_name or driver_name,
                    app.signature_data or "",
                    app.ssn_decrypted or "",
                    driver.license_number or "",
                    app_email,
                ]
            )
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
            idempotency_key = f"public:consent:{driver.id}:confirm:{digest}"

            get_email_service().send_consents_confirmation(
                driver,
                client_name,
                pdf_bytes,
                to_email=app_email,
                idempotency_key=idempotency_key,
            )
        except Exception as exc:
            from src.utils.email_errors import is_idempotency_conflict

            if is_idempotency_conflict(exc):
                # A body-mismatch rejection means the email was never sent
                # and never retried — data loss, not a generic delivery
                # error. Logged under its own name so it is alertable
                # separately from every other send failure (EMAIL-DELIV-B).
                logger.error(
                    "resend_idempotency_key_collision",
                    driver_id=driver.id,
                    error=str(exc),
                )
            else:
                logger.exception("consent_email_failed", driver_id=driver.id)

    background_tasks.add_task(_send_consent_email)

    # Auto-upload MVR and PSP consent PDFs to driver's Documents tab (fire-and-forget)
    async def _upload_consent_documents() -> None:
        try:
            from fleetmule_core.models.document import EntityType as DocEntityType
            from fleetmule_core.services.docs.documents import upload_system_document
            from fleetmule_core.services.docs.pdf import pdf_service

            try:
                await db.refresh(driver, ["client"])
                client_name = driver.client.name if driver.client else "your carrier"
            except Exception:
                logger.debug("client_name_lookup_failed", exc_info=True)
                client_name = "your carrier"
            driver_name = f"{driver.first_name} {driver.last_name}"
            signed_date = datetime.now(UTC).strftime("%Y-%m-%d")
            signature_name = app.signature_name or driver_name
            signature_data = app.signature_data
            safe_name = driver_name.replace(" ", "_")
        except Exception:
            logger.exception("consent_doc_upload_init_failed", driver_id=driver.id)
            return

        if app.mvr_release_consent is True:
            try:
                mvr_pdf = pdf_service.generate_mvr_release_consent_pdf(
                    driver_name=driver_name,
                    signature_name=signature_name,
                    signature_data=signature_data,
                    signed_date=signed_date,
                    company_name=client_name,
                    license_number=driver.license_number,
                    license_state=driver.license_state,
                )
                await upload_system_document(
                    db,
                    client_id=driver.client_id,
                    entity_type=DocEntityType.driver,
                    entity_id=driver.id,
                    document_type="MVR consent form",
                    pdf_bytes=mvr_pdf,
                    filename=f"{safe_name}_mvr_consent.pdf",
                    skip_if_exists=True,
                    notes="Auto-generated on consent submission",
                )
            except Exception:
                logger.exception("mvr_consent_doc_upload_failed", driver_id=driver.id)

        if app.psp_consent is True:
            try:
                psp_pdf = pdf_service.generate_psp_consent_pdf(
                    driver_name=driver_name,
                    signature_name=signature_name,
                    signature_data=signature_data,
                    signed_date=signed_date,
                    company_name=client_name,
                )
                await upload_system_document(
                    db,
                    client_id=driver.client_id,
                    entity_type=DocEntityType.driver,
                    entity_id=driver.id,
                    document_type="PSP consent form",
                    pdf_bytes=psp_pdf,
                    filename=f"{safe_name}_psp_consent.pdf",
                    skip_if_exists=True,
                    notes="Auto-generated on consent submission",
                )
            except Exception:
                logger.exception("psp_consent_doc_upload_failed", driver_id=driver.id)

    background_tasks.add_task(_upload_consent_documents)

    return {
        "fcra_consent": app.fcra_consent,
        "psp_consent": app.psp_consent,
        "drug_alcohol_consent": app.drug_alcohol_consent,
        "clearinghouse_consent": app.clearinghouse_consent,
        "electronic_signature_consent": app.electronic_signature_consent,
        "mvr_release_consent": app.mvr_release_consent,
        "license_compliance_consent": app.license_compliance_consent,
        "other_compensated_work_consent": app.other_compensated_work_consent,
        "investigation_release_consent": app.investigation_release_consent,
        "drug_alcohol_policy_receipt": app.drug_alcohol_policy_receipt,
        "sms_consent": app.sms_consent,
        "signature_name": app.signature_name,
        "phone": driver.phone or app.phone,
    }


@router.patch("/apply/{token}/application")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def patch_application(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: DriverApplicationUpdate,
) -> Any:
    """Update driver application fields."""
    driver, app = await _get_app_by_token(db, token)

    CONSENT_FIELDS = {
        "promotional_communications_consent",
        "fcra_consent",
        "psp_consent",
        "drug_alcohol_consent",
        "electronic_signature_consent",
        "clearinghouse_consent",
        "mvr_release_consent",
        "license_compliance_consent",
        "other_compensated_work_consent",
        "investigation_release_consent",
        "drug_alcohol_policy_receipt",
        "sms_consent",
    }

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        # Consents are irrevocable — once True, they cannot be set back to False
        if field in CONSENT_FIELDS and getattr(app, field) is True and value is False:
            continue
        if field == "ssn":
            app.ssn_decrypted = value
        else:
            setattr(app, field, value)

    await app.save(db)

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.get("/apply/{token}/carriers/search", response_model=list[CarrierSuggestion])
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_CARRIER_SEARCH)
async def search_carriers_for_application(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    q: str = Query(
        ..., min_length=3, max_length=120, description="Carrier name to search"
    ),
) -> list[CarrierSuggestion]:
    """Search carriers by name for employment history auto-fill.

    SearchMule is primary; FMCSA QCMobile is the fallback when SearchMule
    is unconfigured, errors, or returns no matches.
    """
    await _get_driver_by_token(db, token)
    try:
        results = await search_employer_carriers(q)
    except Exception:
        logger.warning("employer_lookup_unhandled", query=q, exc_info=True)
        return []
    return [CarrierSuggestion.model_validate(c.model_dump()) for c in results]


# --- Employment History CRUD ---


@router.post("/apply/{token}/application/employment")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def add_employment(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: EmploymentHistoryCreate,
) -> Any:
    """Add employment history entry to an application."""
    from fleetmule_core.models.driver_application import EmploymentHistory

    driver, app = await _get_app_by_token(db, token)
    await db.refresh(app, ["employment_history"])
    entry = EmploymentHistory(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    _validate_employment_no_overlap(app.employment_history, entry)
    await entry.save(db)
    await db.refresh(app, ["employment_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.post("/apply/{token}/application/employment/from-psp")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def sync_employment_from_psp(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Pre-fill employment history from stored PSP inspection data (Branch 2).

    Idempotent: skips rows when a matching DOT already exists on the application.
    """
    driver, app = await _get_app_by_token(db, token)
    await sync_psp_employment_to_application(
        db, driver=driver, raw=driver.psp_raw_response
    )
    await db.refresh(app, ["employment_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/employment/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def update_employment(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: EmploymentHistoryCreate,
) -> Any:
    """Update an employment history entry."""
    from fleetmule_core.models.driver_application import EmploymentHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(EmploymentHistory).where(
            EmploymentHistory.id == entry_id,
            EmploymentHistory.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    # exclude_unset so explicit JSON nulls (e.g. clearing USDOT on manual
    # employer name entry) are applied; omitted fields are left alone.
    data = body.model_dump(exclude_unset=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await db.refresh(app, ["employment_history"])
    _validate_employment_no_overlap(app.employment_history, entry)
    await entry.save(db)
    await db.refresh(app, ["employment_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/employment/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def delete_employment(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    """Delete an employment history entry."""
    from fleetmule_core.models.driver_application import EmploymentHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(EmploymentHistory).where(
            EmploymentHistory.id == entry_id,
            EmploymentHistory.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["employment_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


# --- Violations CRUD ---


@router.post("/apply/{token}/application/violations")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def add_violation(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: ViolationCreate,
) -> Any:
    """Add a traffic violation to an application."""
    from fleetmule_core.models.driver_application import Violation

    driver, app = await _get_app_by_token(db, token)
    entry = Violation(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["violations"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/violations/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def update_violation(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: ViolationCreate,
) -> Any:
    """Update a traffic violation entry."""
    from fleetmule_core.models.driver_application import Violation

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(Violation).where(
            Violation.id == entry_id,
            Violation.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["violations"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/violations/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def delete_violation(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    """Delete a traffic violation entry."""
    from fleetmule_core.models.driver_application import Violation

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(Violation).where(
            Violation.id == entry_id,
            Violation.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["violations"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


# --- Accidents CRUD ---


@router.post("/apply/{token}/application/accidents")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def add_accident(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: AccidentCreate,
) -> Any:
    """Add an accident record to an application."""
    from fleetmule_core.models.driver_application import Accident

    driver, app = await _get_app_by_token(db, token)
    entry = Accident(driver_application_id=app.id, **body.model_dump(exclude_none=True))
    await entry.save(db)
    await db.refresh(app, ["accidents"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/accidents/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def update_accident(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: AccidentCreate,
) -> Any:
    """Update an accident record."""
    from fleetmule_core.models.driver_application import Accident

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(Accident).where(
            Accident.id == entry_id,
            Accident.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["accidents"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/accidents/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def delete_accident(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    """Delete an accident record."""
    from fleetmule_core.models.driver_application import Accident

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(Accident).where(
            Accident.id == entry_id,
            Accident.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["accidents"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


# --- Address History CRUD ---


@router.post("/apply/{token}/application/address-history")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def add_address_history(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: AddressHistoryCreate,
) -> Any:
    """Add an address history entry to an application."""
    from fleetmule_core.models.driver_application import AddressHistory

    driver, app = await _get_app_by_token(db, token)
    entry = AddressHistory(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["address_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/address-history/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def update_address_history(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: AddressHistoryCreate,
) -> Any:
    """Update an address history entry."""
    from fleetmule_core.models.driver_application import AddressHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(AddressHistory).where(
            AddressHistory.id == entry_id,
            AddressHistory.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["address_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/address-history/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def delete_address_history(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    """Delete an address history entry."""
    from fleetmule_core.models.driver_application import AddressHistory

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(AddressHistory).where(
            AddressHistory.id == entry_id,
            AddressHistory.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["address_history"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


# --- Unemployment Periods CRUD ---


@router.post("/apply/{token}/application/unemployment")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def add_unemployment(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: UnemploymentPeriodCreate,
) -> Any:
    """Add an unemployment period to an application."""
    from fleetmule_core.models.driver_application import UnemploymentPeriod

    driver, app = await _get_app_by_token(db, token)
    entry = UnemploymentPeriod(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["unemployment_periods"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/unemployment/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def update_unemployment(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: UnemploymentPeriodCreate,
) -> Any:
    """Update an unemployment period."""
    from fleetmule_core.models.driver_application import UnemploymentPeriod

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(UnemploymentPeriod).where(
            UnemploymentPeriod.id == entry_id,
            UnemploymentPeriod.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["unemployment_periods"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/unemployment/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def delete_unemployment(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    """Delete an unemployment period."""
    from fleetmule_core.models.driver_application import UnemploymentPeriod

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(UnemploymentPeriod).where(
            UnemploymentPeriod.id == entry_id,
            UnemploymentPeriod.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["unemployment_periods"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


# --- Driving Experience CRUD ---


@router.post("/apply/{token}/application/driving-experience")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def add_driving_experience(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: DrivingExperienceCreate,
) -> Any:
    """Add driving experience to an application."""
    from fleetmule_core.models.driver_application import DrivingExperience

    driver, app = await _get_app_by_token(db, token)
    entry = DrivingExperience(
        driver_application_id=app.id, **body.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, ["driving_experience"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.put("/apply/{token}/application/driving-experience/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def update_driving_experience(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
    body: DrivingExperienceCreate,
) -> Any:
    """Update a driving experience entry."""
    from fleetmule_core.models.driver_application import DrivingExperience

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(DrivingExperience).where(
            DrivingExperience.id == entry_id,
            DrivingExperience.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    data = body.model_dump(exclude_none=True)
    for field, value in data.items():
        setattr(entry, field, value)

    await entry.save(db)
    await db.refresh(app, ["driving_experience"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.delete("/apply/{token}/application/driving-experience/{entry_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def delete_driving_experience(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    entry_id: int,
) -> Any:
    """Delete a driving experience entry."""
    from fleetmule_core.models.driver_application import DrivingExperience

    driver, app = await _get_app_by_token(db, token)
    result = await db.exec(
        select(DrivingExperience).where(
            DrivingExperience.id == entry_id,
            DrivingExperience.driver_application_id == app.id,
        )
    )
    entry = result.one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    await db.delete(entry)
    await db.commit()
    await db.refresh(app, ["driving_experience"])

    await _persist_progress(driver, app, db)

    return _build_app_response(driver, app)


@router.get("/apply/{token}/application")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_driver_application(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """Get full driver application by token."""
    driver, app = await _get_app_by_token(db, token)
    await db.refresh(
        app,
        [
            "employment_history",
            "unemployment_periods",
            "address_history",
            "violations",
            "accidents",
            "driving_experience",
        ],
    )
    return _build_app_response(driver, app)


@router.post("/apply/{token}/sign")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def sign_application(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    signature_in: ApplicationSignatureCreate,
    background_tasks: BackgroundTasks,
) -> Any:
    """Submit final signature."""
    driver, app_obj = await _get_app_by_token(db, token)

    progress, _, missing_fields = app_obj.get_progress()
    if progress < 100:
        missing_fields_str = ", ".join(missing_fields)
        raise HTTPException(
            status_code=422,
            detail=f"Application incomplete. Missing fields: {missing_fields_str}",
        )

    await db.refresh(app_obj, ["employment_history"])
    _validate_psp_employment_for_submit(driver, app_obj)

    # Normalize the signature image once (trim/downscale/re-encode as
    # grayscale PNG) to prevent the ~48 MB signed-document bug (ENG-387),
    # then reuse the normalized value for both persistence sites below.
    # Pillow work is CPU-bound; run via executor.
    signature_payload = signature_in.model_dump()
    if signature_payload.get("signature_data"):
        import asyncio

        signature_payload[
            "signature_data"
        ] = await asyncio.get_running_loop().run_in_executor(
            None, normalize_signature_image, signature_payload["signature_data"]
        )

    # Save signature (old behavior)
    signature = ApplicationSignature(
        driver_id=driver.id,
        **signature_payload,
        ip_address=request.client.host,  # real IP from FastAPI Request
    )
    await signature.save(db)

    # Save logic to DriverApplication
    app_obj.signature_name = signature_in.signer_name
    app_obj.signature_data = signature_payload["signature_data"]
    app_obj.submitted_at = datetime.now(UTC)
    app_obj.submission_ip = request.client.host
    await app_obj.save(db)

    # Mark as completed
    driver.application_status = ApplicationStatus.submitted
    # driver.application_progress = 100

    # Mirror what was just submitted onto the recruiter-facing candidate row.
    # Until this ran, an applicant's license data lived only on the
    # application: the review screen showed the issuing state while Edit
    # Candidate still showed its empty placeholder, and the screening orders
    # that read the Driver row refused to start for want of a state that had in
    # fact been collected (ENG-768). Never overwrites a recruiter's own entry.
    from fleetmule_core.services.hiring_service import sync_driver_from_application

    synced_fields = sync_driver_from_application(driver, app_obj)
    await driver.save(db)
    if synced_fields:
        logger.info(
            "candidate_synced_from_submitted_application",
            driver_id=driver.id,
            client_id=driver.client_id,
            fields=synced_fields,
        )

    # Log Candidate Activity
    candidate_activity = CandidateActivity(
        driver_id=driver.id,
        type="application_submitted",
        description=f"Driver application submitted by <b>{signature_in.signer_name}</b>",
        metadata_={
            "signer_name": signature_in.signer_name,
            "ip_address": request.client.host,
        },
    )
    await candidate_activity.save(db)

    # Log Client-wide Activity
    client_activity = Activity(
        client_id=driver.client_id,
        text=f"Driver application submitted: {driver.first_name} {driver.last_name}",
        type="driver_application_submitted",
        category="hiring",
        severity=AlertSeverity.info,
        entity_type="driver",
        entity_id=driver.id,
        entity_name=f"{driver.first_name} {driver.last_name}",
        metadata_={
            "signer_name": signature_in.signer_name,
            "ip_address": request.client.host,
        },
    )
    await client_activity.save(db)

    # In-app notifications for client users (fire-and-forget — must not fail the sign)
    try:
        from fleetmule_core.services.notification_service import (
            notify_application_completed,
        )

        await notify_application_completed(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            db=db,
        )
    except Exception:
        logger.warning(
            "failed to send application-completed notification",
            driver_id=driver.id,
            client_id=driver.client_id,
            exc_info=True,
        )

    # Auto-advance stage after application submitted
    try:
        from fleetmule_core.services import hiring_service as _hiring_service

        await _hiring_service.maybe_auto_advance(
            db,
            candidate=driver,
            trigger_step="application",
        )
    except Exception:
        logger.warning(
            "auto_advance_failed_after_application_submitted",
            driver_id=driver.id,
            exc_info=True,
        )

    # TODO: skip pdf generation, we need to generate it when it's requested (like button "Export as PDF")

    # Telegram notification (fire-and-forget)
    async def _send_telegram_notification() -> None:
        try:
            from src.settings.settings import get_settings

            _settings = get_settings()
            bot_token = _settings.TELEGRAM_BOT_TOKEN.get_secret_value()
            chat_id = _settings.TELEGRAM_HIRING_CHAT_ID
            if not bot_token or not chat_id:
                return

            # Resolve client name
            client_name = "Unknown"
            try:
                await db.refresh(driver, ["client"])
                if driver.client:
                    client_name = driver.client.name
            except Exception:
                logger.debug(
                    "driver_client_refresh_failed", driver_id=driver.id, exc_info=True
                )

            text = (
                f"🚛 New Application Submitted!\n"
                f"Driver: {driver.first_name} {driver.last_name}\n"
                f"Client: {client_name}\n"
                f"Phone: {driver.phone or 'N/A'}\n"
                f"Email: {driver.email or 'N/A'}"
            )

            async with httpx.AsyncClient(timeout=30.0) as client_http:
                await client_http.post(
                    f"https://api.telegram.org/bot{bot_token}/sendMessage",
                    json={"chat_id": chat_id, "text": text},
                )
        except Exception:
            logger.warning("telegram_notification_failed", exc_info=True)

    background_tasks.add_task(_send_telegram_notification)

    # Send application confirmation email with PDF in background
    async def _send_application_email() -> None:
        try:
            app_email = signature_in.send_copy_email
            if not app_email:
                return
            import hashlib
            import json

            from fleetmule_core.integrations.email import get_email_service
            from fleetmule_core.services.docs.pdf import pdf_service

            try:
                await db.refresh(driver, ["client"])
                client_name = driver.client.name if driver.client else "your carrier"
            except Exception:
                client_name = "your carrier"
            driver_name = f"{driver.first_name} {driver.last_name}"

            # Build app_data dict (same pattern as export-pdf endpoint)
            await db.refresh(app_obj, ["driving_experience"])
            res = app_obj.model_dump(exclude={"ssn_encrypted", "messages_history"})
            res["client_name"] = client_name
            if driver.client:
                res["client_address"] = build_client_full_address(driver.client)
                res["client_phone"] = driver.client.phone
                res["client_email"] = None
            if app_obj.ssn_decrypted:
                res["ssn"] = app_obj.ssn_decrypted
            res["employment_history"] = [
                x.model_dump() for x in app_obj.employment_history
            ]
            res["address_history"] = [x.model_dump() for x in app_obj.address_history]
            res["violations"] = [x.model_dump() for x in app_obj.violations]
            res["accidents"] = [x.model_dump() for x in app_obj.accidents]
            res["unemployment_periods"] = [
                x.model_dump() for x in app_obj.unemployment_periods
            ]
            res["driving_experience"] = [
                x.model_dump() for x in app_obj.driving_experience
            ]

            pdf_bytes = pdf_service.generate_application_pdf(
                app_data=res, driver_name=driver_name
            )

            # Same reasoning as the consent-confirmation path above
            # (EMAIL-DELIV-B): key on the deterministic inputs the PDF is
            # built from, not on `pdf_bytes` — fleetmule-core's renderer is
            # not currently byte-stable, so a bytes-based key would mint a
            # new key on every attempt and never dedupe. ``created_at`` /
            # ``updated_at`` are stripped from the hashed payload since they
            # are DB bookkeeping, not signing content.
            #
            # Unlike the consent path, this key is NOT pinned to be stable
            # across a retry: `res` carries `app_obj.submitted_at`, which
            # `sign_application` sets fresh to `datetime.now(UTC)` on every
            # call (above, at the top of this endpoint) — there is no stored
            # signing timestamp to pin it to the way `app.updated_at` pins
            # the consent path. So the key moves with the body on every
            # attempt, by construction. That is still safe: the invariant
            # this fix guarantees is "same body -> same key, different body
            # -> different key", never "every retry must dedupe" — a moving
            # key can never produce Resend's body-mismatch rejection (the key
            # is only ever reused when the body is unchanged), it just means
            # a double-submit here sends two emails instead of being
            # deduped. That matches this endpoint's existing double-submit
            # behavior everywhere else (activity log, notifications, etc. all
            # fire again too) rather than being a new regression.
            def _strip_volatile(obj: object) -> object:
                if isinstance(obj, dict):
                    return {
                        k: _strip_volatile(v)
                        for k, v in obj.items()
                        if k not in {"created_at", "updated_at"}
                    }
                if isinstance(obj, list):
                    return [_strip_volatile(v) for v in obj]
                return obj

            canonical = json.dumps(_strip_volatile(res), sort_keys=True, default=str)
            digest = hashlib.sha256(
                (canonical + "\x1f" + app_email).encode("utf-8")
            ).hexdigest()[:32]
            idempotency_key = f"public:app:{driver.id}:confirm:{digest}"

            get_email_service().send_application_confirmation(
                driver,
                client_name,
                pdf_bytes,
                to_email=app_email,
                idempotency_key=idempotency_key,
            )
        except Exception as exc:
            from src.utils.email_errors import is_idempotency_conflict

            if is_idempotency_conflict(exc):
                # See consent-confirmation path above (EMAIL-DELIV-B): a
                # body-mismatch rejection is data loss, not a generic
                # delivery error, and must be alertable on its own.
                logger.error(
                    "resend_idempotency_key_collision",
                    driver_id=driver.id,
                    error=str(exc),
                )
            else:
                logger.exception("application_email_failed", driver_id=driver.id)

    background_tasks.add_task(_send_application_email)

    # Trigger PEV requests for all previous employers (fire-and-forget)
    async def _trigger_pev_requests() -> None:
        try:
            from fleetmule_core.services.pev_service import pev_service

            await pev_service.create_pev_requests_for_application(
                db, driver.id, driver.client_id
            )
        except Exception:
            logger.exception("pev_trigger_failed", driver_id=driver.id)

    background_tasks.add_task(_trigger_pev_requests)

    # Auto-upload application PDF to driver's Documents tab (fire-and-forget)
    async def _upload_application_document() -> None:
        try:
            from fleetmule_core.models.document import EntityType as DocEntityType
            from fleetmule_core.services.docs.documents import upload_system_document
            from fleetmule_core.services.docs.pdf import pdf_service

            try:
                await db.refresh(driver, ["client"])
                client_name = driver.client.name if driver.client else "your carrier"
            except Exception:
                client_name = "your carrier"
            driver_name = f"{driver.first_name} {driver.last_name}"

            await db.refresh(app_obj, ["driving_experience"])
            res = app_obj.model_dump(exclude={"ssn_encrypted", "messages_history"})
            res["client_name"] = client_name
            if driver.client:
                res["client_address"] = build_client_full_address(driver.client)
                res["client_phone"] = driver.client.phone
                res["client_email"] = None
            if app_obj.ssn_decrypted:
                res["ssn"] = app_obj.ssn_decrypted
            res["employment_history"] = [
                x.model_dump() for x in app_obj.employment_history
            ]
            res["address_history"] = [x.model_dump() for x in app_obj.address_history]
            res["violations"] = [x.model_dump() for x in app_obj.violations]
            res["accidents"] = [x.model_dump() for x in app_obj.accidents]
            res["unemployment_periods"] = [
                x.model_dump() for x in app_obj.unemployment_periods
            ]
            res["driving_experience"] = [
                x.model_dump() for x in app_obj.driving_experience
            ]

            pdf_bytes = pdf_service.generate_application_pdf(
                app_data=res, driver_name=driver_name
            )
            safe_name = driver_name.replace(" ", "_")
            await upload_system_document(
                db,
                client_id=driver.client_id,
                entity_type=DocEntityType.driver,
                entity_id=driver.id,
                document_type="Driver application for employment",
                pdf_bytes=pdf_bytes,
                filename=f"{safe_name}_application.pdf",
                skip_if_exists=True,
                notes="Auto-generated on application submission",
            )
        except Exception:
            logger.exception("application_doc_upload_failed", driver_id=driver.id)

    background_tasks.add_task(_upload_application_document)

    return {"status": "success"}


def _get_signer_role(signer: "EsignSigner", fields_definition: dict | None) -> str:
    """Determine the signer's role from the template's signer_roles definition."""
    if not fields_definition:
        return "signer"
    signer_roles = fields_definition.get("signer_roles", [])
    for role_def in signer_roles:
        if role_def.get("order") == signer.order:
            return role_def.get("role", "signer")
    return "signer"


def _build_overlay_roles(overlay_config: dict | None) -> dict[str, str]:
    """Build a field_id -> signer_role map from overlay_config placements.

    For pdf_overlay templates the authoritative role lives on the overlay_config
    placement (``fields``, ``checkboxes``, ``signatures`` sub-dicts), NOT on the
    fields_definition field def.  This helper extracts those roles so callers can
    fall back to them when the def lacks ``signer_role``.

    Radio composite keys use the format ``radio_1::Yes``; we also store the bare
    prefix (``radio_1``) so it matches the field def's ``id``.
    """
    if not overlay_config:
        return {}
    overlay_roles: dict[str, str] = {}
    for section_key in ("fields", "checkboxes", "signatures"):
        for fid, cfg in (overlay_config.get(section_key) or {}).items():
            if not isinstance(cfg, dict):
                continue
            role = cfg.get("signer_role")
            if not role:
                continue
            overlay_roles[fid] = role
            # Strip composite key suffix so radio_1::Yes maps to radio_1 too
            bare = fid.split("::", 1)[0]
            if bare != fid:
                overlay_roles[bare] = role
    return overlay_roles


_SIGNATURE_FIELD_TYPES = ("signature", "initials")


def _signature_field_defs(fields_definition: dict | None) -> dict[str, dict]:
    """Map field id -> def for every signature/initials field."""
    defs: dict[str, dict] = {}
    for section in (fields_definition or {}).get("sections", []):
        for field in section.get("fields", []):
            fid = field.get("id")
            if fid and field.get("type") in _SIGNATURE_FIELD_TYPES:
                defs[fid] = field
    return defs


def _all_signature_value_keys(
    fields_definition: dict | None, overlay_config: dict | None
) -> set[str]:
    """Every field_values key that holds a signature or initials image."""
    keys = set(_signature_field_defs(fields_definition))
    for pid, cfg in ((overlay_config or {}).get("signatures") or {}).items():
        keys.add(pid)
        value_key = cfg.get("value_key") if isinstance(cfg, dict) else None
        if value_key:
            keys.add(value_key)
    return keys


def _signature_value_keys(
    fields_definition: dict | None,
    overlay_config: dict | None,
    signer_role: str,
    *,
    include_unscoped: bool,
    field_types: tuple[str, ...] = _SIGNATURE_FIELD_TYPES,
) -> list[str]:
    """Return the signature/initials field_values keys *signer_role* owns.

    A key is owned when its role is this signer's role. A role that is unset,
    or not one of the template's ``signer_roles``, is owned only when
    *include_unscoped*: the renderers stamp such fields with the first
    signer's signature, so only the first signer may write them. For
    pdf_overlay templates the role and key come from the ``signatures``
    placement (role falling back to the field def, key to ``value_key`` when
    present), matching what ``_inject_overlay_signature_values`` reads; a
    placement with no field def is treated as a signature.
    """
    defs = _signature_field_defs(fields_definition)
    known_roles = {
        r.get("role") for r in (fields_definition or {}).get("signer_roles", [])
    }

    def owned(role: str | None) -> bool:
        if role not in known_roles:
            role = None
        return role == signer_role if role else include_unscoped

    placements = (overlay_config or {}).get("signatures") or {}
    if not placements:
        return [
            fid
            for fid, field in defs.items()
            if field.get("type") in field_types and owned(field.get("signer_role"))
        ]

    keys: list[str] = []
    for pid, cfg in placements.items():
        cfg = cfg if isinstance(cfg, dict) else {}
        value_key = cfg.get("value_key")
        field = defs.get(pid) or defs.get(value_key) or {"type": "signature"}
        if field.get("type") not in field_types:
            continue
        if not owned(cfg.get("signer_role") or field.get("signer_role")):
            continue
        key = value_key or pid
        if key not in keys:
            keys.append(key)
    return keys


def _filter_sections_for_signer(
    fields_definition: dict | None,
    signer_role: str,
    existing_values: dict,
    overlay_config: dict | None = None,
) -> list[dict]:
    """Filter template sections to only include fields for this signer's role.

    For pdf_overlay templates the authoritative role lives on overlay_config, not
    on the field def.  Pass ``overlay_config`` so role-less defs are resolved
    correctly and not leaked to every signer.
    """
    if not fields_definition:
        return []
    overlay_roles = _build_overlay_roles(overlay_config)
    sections = fields_definition.get("sections", [])
    filtered = []
    for section in sections:
        section_fields = []
        for field in section.get("fields", []):
            # Handle repeatable groups separately — they carry their own role info
            if field.get("type") == "repeatable_group":
                group_role = field.get("signer_role") or field.get("filled_by")
                # Resolve via overlay_config when def lacks the role
                if not group_role:
                    group_role = overlay_roles.get(field.get("id", ""))
                if group_role == signer_role or (
                    not group_role and field.get("id") not in existing_values
                ):
                    section_fields.append(field)
                continue

            # Always include sender pre-filled fields (rendered read-only on frontend)
            if (
                field.get("filled_by") == "sender"
                and field.get("id") in existing_values
            ):
                section_fields.append(field)
                continue

            # Skip auto-filled fields not from sender (e.g., date_signed)
            if field.get("auto_filled") and field.get("filled_by") != "sender":
                continue

            # Resolve role: prefer def's own signer_role, fall back to overlay_config
            field_role = field.get("signer_role") or overlay_roles.get(
                field.get("id", "")
            )
            # Include if: field is assigned to this signer's role,
            # OR field has no role (on def AND overlay) and hasn't been filled yet
            if field_role == signer_role or (
                not field_role and field.get("id") not in existing_values
            ):
                section_fields.append(field)
        if section_fields:
            filtered.append(
                {
                    **section,
                    "fields": section_fields,
                }
            )
    return filtered


def _signature_img_html(sig_data: str) -> str:
    """Inline ``<img>`` for a ``data:image/`` signature (caller checks prefix)."""
    safe_sig_data = html_module.escape(sig_data, quote=True)
    return f'<img src="{safe_sig_data}" style="max-height: 50px; max-width: 200px;" />'


def _compile_esign_html_public(
    content_html: str,
    values: dict,
    fields_definition: dict | None = None,
    use_label_fallback: bool = False,
) -> str:
    """Replace {{field_id}} placeholders with values.

    Unfilled placeholders become empty strings by default so PDF preview and
    final documents never show field labels as if they were answers. Pass
    ``use_label_fallback=True`` only for debug/authoring previews that want
    human-readable hints for missing fields.
    """
    from fleetmule_core.services.docs.pdf.utils import format_field_label

    # Phase 1: Expand repeatable group blocks
    content_html = _expand_repeat_blocks(content_html, values)

    # Phase 2: Build field_id -> label lookup and field_id -> type lookup
    label_lookup: dict[str, str] = {}
    type_lookup: dict[str, str] = {}
    # Sender-filled signature/initials store a data-URI image captured at send
    # time. Only these are drawn as images — a data URI in any other field
    # (e.g. one a signer posted for someone else's signature) stays text.
    sender_signature_ids: set[str] = set()
    if fields_definition:
        for section in fields_definition.get("sections", []):
            for field in section.get("fields", []):
                fid = field.get("id", "")
                if fid:
                    label_lookup[fid] = field.get("label", "")
                    type_lookup[fid] = field.get("type", "text")
                    if (
                        field.get("type") in ("signature", "initials")
                        and field.get("filled_by") == "sender"
                    ):
                        sender_signature_ids.add(fid)
                # Index nested sub-fields from repeatable groups too
                if field.get("type") == "repeatable_group":
                    for sub in field.get("fields", []) or []:
                        sid = sub.get("id", "")
                        if sid:
                            # Keys are expanded as group__INDEX__sub — type/label
                            # lookups still use the bare sub-id for non-indexed
                            # refs; indexed keys fall through to format_field_label.
                            label_lookup.setdefault(sid, sub.get("label", ""))
                            type_lookup.setdefault(sid, sub.get("type", "text"))

    def _is_blank(value: object) -> bool:
        return value is None or (isinstance(value, str) and value.strip() == "")

    def replacer(match: re.Match) -> str:
        key = match.group(1)
        value = values.get(key)
        if _is_blank(value):
            if use_label_fallback:
                label = label_lookup.get(key)
                if label:
                    return label
                return format_field_label(key)
            return ""
        # Render checkbox values as human-readable text
        field_type = type_lookup.get(key)
        # Indexed repeatable keys: accidents__0__date → look up "date" type
        if field_type is None and "__" in key:
            field_type = type_lookup.get(key.rsplit("__", 1)[-1])
        if field_type == "checkbox":
            return "Yes" if str(value).lower() in ("true", "1", "yes") else "No"
        # Render ISO dates as human-readable MM/DD/YYYY
        if field_type == "date":
            _val = str(value)
            iso_m = _ISO_DATE_RE.match(_val)
            if iso_m:
                y, mo, d = iso_m.groups()
                return html_module.escape(f"{mo}/{d}/{y}")
        val_str = str(value)
        if key in sender_signature_ids and val_str.startswith("data:image/"):
            return _signature_img_html(val_str)
        if val_str.startswith("<img"):
            return val_str
        return html_module.escape(val_str)

    return re.sub(r"\{\{(\w+)\}\}", replacer, content_html)


def _signature_img_html(data_url: str) -> str:
    safe = html_module.escape(data_url, quote=True)
    return f'<img src="{safe}" style="max-height: 50px; max-width: 200px;" />'


def _wrap_signature_image_values(
    field_values: dict, fields_definition: dict | None
) -> None:
    """Turn stored signature/initials data-URL values into inline <img> HTML.

    Signer-submitted images (e.g. adopted initials) are stored in field_values
    as raw ``data:image/...`` strings; WeasyPrint needs them as ``<img>`` tags
    or the compiled HTML would show the base64 text.
    """
    if not fields_definition:
        return
    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            if field.get("type") not in ("signature", "initials"):
                continue
            fid = field.get("id", "")
            value = field_values.get(fid)
            if isinstance(value, str) and value.startswith("data:image/"):
                field_values[fid] = _signature_img_html(value)


def _inject_signature_field_values(
    field_values: dict,
    signers: list["EsignSigner"],
    fields_definition: dict | None,
    fallback_dates: dict[str, str] | None = None,
) -> None:
    """Inject signer signature images as inline <img> HTML into field_values.

    For WeasyPrint templates, signature fields need to be rendered as <img> tags
    within the HTML rather than as a separate signatures section.  This mutates
    *field_values* in-place, adding entries like ``field_values["signature"] =
    '<img src="data:image/png;base64,..." />'``.

    When *fallback_dates* maps a signature field id to ``MM/DD/YYYY`` (no Date
    Signed field on the template), the date is appended under the image.
    """
    if not fields_definition:
        return

    _wrap_signature_image_values(field_values, fields_definition)

    if not signers:
        return

    # Build role -> signature_data map
    sig_by_role: dict[str, str] = {}
    first_sig: str | None = None
    for s in signers:
        if s.signature_data:
            if first_sig is None:
                first_sig = s.signature_data
            role = str(getattr(s, "role", "signer"))
            sig_by_role[role] = s.signature_data

    if not first_sig:
        return

    dates = fallback_dates or {}
    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            if field.get("type") not in ("signature", "initials"):
                continue
            fid = field.get("id", "")
            if not fid or fid in field_values:
                continue  # already has a value

            role = field.get("signer_role")
            sig_data = sig_by_role.get(role) if role else first_sig
            if not sig_data:
                sig_data = first_sig

            if sig_data:
                if not sig_data.startswith("data:image/"):
                    continue
                img_html = _signature_img_html(sig_data)
                date_str = dates.get(fid)
                if date_str and field.get("type") != "initials":
                    img_html += (
                        f'<div style="font-size: 9pt; margin-top: 2px;">'
                        f"{html_module.escape(date_str)}</div>"
                    )
                field_values[fid] = img_html


# W-9 tax classification select → checkbox mapping
_W9_TAX_CLASS_MAP: dict[str, str] = {
    "Individual/sole proprietor or single-member LLC": "tax_class_individual",
    "C Corporation": "tax_class_c_corp",
    "S Corporation": "tax_class_s_corp",
    "Partnership": "tax_class_partnership",
    "Trust/estate": "tax_class_trust",
    "LLC - C corporation": "tax_class_llc",
    "LLC - S corporation": "tax_class_llc",
    "LLC - Partnership": "tax_class_llc",
    "Other": "tax_class_other",
}

_W9_LLC_CODE_MAP: dict[str, str] = {
    "LLC - C corporation": "C",
    "LLC - S corporation": "S",
    "LLC - Partnership": "P",
}


def _preprocess_overlay_field_values(field_values: dict, overlay_config: dict) -> dict:
    """Preprocess field values for overlay rendering.

    Delegates to the core ``preprocess_overlay_field_values`` first (handles
    radio group expansion, signature stripping, checkbox normalization), then
    applies W-9-specific transforms (tax classification → checkbox mapping,
    SSN/EIN splitting).
    """
    result = _core_preprocess_overlay(field_values, overlay_config)
    tax_class = result.get("tax_classification", "")
    checkbox_id = _W9_TAX_CLASS_MAP.get(tax_class)
    if checkbox_id:
        result[checkbox_id] = "true"
    llc_code = _W9_LLC_CODE_MAP.get(tax_class)
    if llc_code:
        result["llc_tax_code"] = llc_code

    # Split SSN "123-45-6789" into parts for PDF form fields
    ssn = result.get("ssn", "")
    if ssn:
        ssn_digits = ssn.replace("-", "").replace(" ", "")
        if len(ssn_digits) >= 9:
            result["ssn_1"] = ssn_digits[:3]
            result["ssn_2"] = ssn_digits[3:5]
            result["ssn_3"] = ssn_digits[5:9]

    # Split EIN "12-3456789" into parts for PDF form fields
    ein = result.get("ein", "")
    if ein:
        ein_digits = ein.replace("-", "").replace(" ", "")
        if len(ein_digits) >= 9:
            result["ein_1"] = ein_digits[:2]
            result["ein_2"] = ein_digits[2:9]

    return result


def _inject_overlay_signature_values(
    field_values: dict,
    signers: list["EsignSigner"],
    overlay_config: dict,
    fields_definition: dict | None = None,
) -> None:
    """Inject signer signature base64 data into field_values for overlay rendering.

    The overlay renderer's signatures section maps field IDs to position configs
    on the base PDF.  For multi-signer documents each signature config may carry a
    ``signer_role`` key that identifies which signer's image should be stamped on
    that field.  The role is resolved via ``fields_definition["signer_roles"]``,
    which maps role names to signing order numbers.

    When ``signer_role`` is absent the first available signer's signature is used
    for backward compatibility with single-signer templates.
    """
    sig_fields = overlay_config.get("signatures", {})
    if not sig_fields:
        return

    # Build role → order map from fields_definition (if present)
    role_to_order: dict[str, int] = {}
    if fields_definition:
        for role_def in fields_definition.get("signer_roles", []):
            role_name = role_def.get("role")
            order = role_def.get("order")
            if role_name is not None and order is not None:
                role_to_order[role_name] = order

    # Build order → signature_data map from the signers list
    order_to_sig: dict[int, str] = {
        s.order: s.signature_data for s in signers if s.signature_data
    }

    # Fallback: first available signature for fields without signer_role
    first_sig = next((s.signature_data for s in signers if s.signature_data), None)

    for field_id, sig_config in sig_fields.items():
        # Resolve the effective key: value_key when present, otherwise placement id
        target = (
            sig_config.get("value_key") if isinstance(sig_config, dict) else None
        ) or field_id

        # Skip if a value (e.g. sender-provided image) is already stored under target
        if field_values.get(target):
            continue

        signer_role = (
            sig_config.get("signer_role") if isinstance(sig_config, dict) else None
        )
        if signer_role and signer_role in role_to_order:
            order = role_to_order[signer_role]
            sig_data = order_to_sig.get(order)
        else:
            sig_data = first_sig

        if sig_data:
            field_values[target] = sig_data


def _strip_sender_filled_values(
    field_values: dict,
    fields_definition: dict | None,
) -> None:
    """Drop keys owned by sender-filled fields from a signer's payload.

    Sender values are fixed when the agreement is created. The signing page
    echoes them back with the signer's own answers, so they are dropped
    rather than rejected — but a signer must never replace one, least of all
    a sender-captured signature, which renders as an image.
    """
    if not fields_definition:
        return
    for section in fields_definition.get("sections", []):
        for field in section.get("fields", []):
            if field.get("filled_by") != "sender":
                continue
            fid = field.get("id")
            if not fid:
                continue
            field_values.pop(fid, None)
            if field.get("type") == "repeatable_group":
                # Rows are stored flat as <group>__<index>__<sub> (+ __count)
                prefix = f"{fid}__"
                for key in [k for k in field_values if k.startswith(prefix)]:
                    field_values.pop(key, None)


def _strip_client_signature_dates(
    field_values: dict,
    fields_definition: dict | None,
    overlay_config: dict | None,
) -> None:
    """Remove signature-date keys from a client payload before stamping.

    ``apply_signed_dates`` skips non-empty values, so a POSTed ``date_signed``
    would otherwise beat ``signed_at`` — including overwriting another
    signer's already-stamped date. The web client hides these fields; nothing
    legitimate sends them.
    """
    defs_by_id: dict[str, dict] = {}

    def _walk(fields: list) -> None:
        for field in fields or []:
            if not isinstance(field, dict):
                continue
            if field.get("type") == "repeatable_group":
                _walk(field.get("fields") or [])
                continue
            fid = field.get("id")
            if fid:
                defs_by_id[str(fid)] = field

    for section in (fields_definition or {}).get("sections", []) or []:
        if isinstance(section, dict):
            _walk(section.get("fields") or [])

    drop: set[str] = set()
    for key in list(field_values):
        if is_signature_date_field(defs_by_id.get(key), key):
            drop.add(key)

    overlay_fields = (overlay_config or {}).get("fields") or {}
    if isinstance(overlay_fields, dict):
        for fid, cfg in overlay_fields.items():
            fid_str = str(fid)
            target = str(
                (cfg.get("value_key") if isinstance(cfg, dict) else None) or fid_str
            )
            field_for_match = defs_by_id.get(target) or defs_by_id.get(fid_str)
            if is_signature_date_field(
                field_for_match, target
            ) or is_signature_date_field(defs_by_id.get(fid_str), fid_str):
                drop.add(fid_str)
                drop.add(target)

    for key in drop:
        field_values.pop(key, None)


async def _generate_signed_document_pdf(
    template: "EsignTemplate",
    agreement: "EsignAgreement",
    signers: list["EsignSigner"],
) -> bytes:
    """Generate the actual signed document PDF from template HTML + field values + signatures."""
    import asyncio
    from io import BytesIO

    from fleetmule_core.services.docs.pdf import pdf_service
    from pypdf import PdfReader, PdfWriter

    field_values = dict(agreement.field_values or {})
    fallback_dates = apply_signed_dates(
        field_values,
        signers,
        template.fields_definition,
        template.overlay_config,
    )

    if template.renderer_type == RendererType.pdf_overlay:
        if not template.overlay_config:
            raise ValueError("Template missing overlay_config for pdf_overlay renderer")

        # Inject signer's signature image into field_values
        _inject_overlay_signature_values(
            field_values,
            signers,
            template.overlay_config,
            fields_definition=template.fields_definition,
        )

        preprocessed = _preprocess_overlay_field_values(
            field_values, template.overlay_config
        )

        # Download base PDF from S3 if template has s3_key
        base_pdf_bytes = None
        if template.s3_key:
            from fleetmule_core.integrations.s3 import get_s3_service

            s3_svc = get_s3_service()
            base_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                s3_svc.download_file,
                template.s3_key,
            )

        # Generate overlaid PDF (fields + signature stamped on base PDF)
        try:
            overlay_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                pdf_service.generate_overlay_pdf,
                template.overlay_config,
                preprocessed,
                base_pdf_bytes,
                fallback_dates,
            )
        except (ValueError, FileNotFoundError):
            raise HTTPException(
                status_code=400,
                detail="Unable to generate document. Please contact support.",
            ) from None

        # Generate Fleetmule signatures/audit page
        sig_page_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_signatures_page_pdf,
            template.name,
            signers,
        )

        # Merge: overlay PDF pages + signatures page
        writer = PdfWriter()
        overlay_reader = PdfReader(BytesIO(overlay_pdf_bytes))
        for page in overlay_reader.pages:
            writer.add_page(page)
        sig_reader = PdfReader(BytesIO(sig_page_bytes))
        for page in sig_reader.pages:
            writer.add_page(page)

        output = BytesIO()
        writer.write(output)
        return output.getvalue()

    if template.renderer_type == RendererType.weasyprint:
        # Inject signature images as <img> tags into field_values so they
        # get compiled into the HTML inline (WeasyPrint handles the layout).
        _inject_signature_field_values(
            field_values,
            signers,
            template.fields_definition,
            fallback_dates=fallback_dates,
        )
        compiled_html = _compile_esign_html_public(
            template.content_html or "",
            field_values,
            template.fields_definition,
            use_label_fallback=False,
        )
        wp_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_weasyprint_pdf,
            compiled_html,
        )

        # Generate Fleetmule signatures page
        sig_page_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_signatures_page_pdf,
            template.name,
            signers,
        )

        # Merge: WeasyPrint PDF pages + signatures page
        writer = PdfWriter()
        wp_reader = PdfReader(BytesIO(wp_pdf_bytes))
        for page in wp_reader.pages:
            writer.add_page(page)
        sig_reader = PdfReader(BytesIO(sig_page_bytes))
        for page in sig_reader.pages:
            writer.add_page(page)

        output = BytesIO()
        writer.write(output)
        pdf_bytes = output.getvalue()
    else:
        # Default: ReportLab html_to_flowables + appended signatures section
        compiled_html = _compile_esign_html_public(
            template.content_html or "",
            field_values,
            template.fields_definition,
            use_label_fallback=False,
        )
        pdf_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_signed_document_pdf,
            compiled_html,
            template.name,
            signers,
        )

    return pdf_bytes


async def _generate_pdf_type_signed_document(
    template: "EsignTemplate",
    signers: list["EsignSigner"],
) -> bytes:
    """Generate signed document for PDF-type templates by merging original PDF + signatures page."""
    import asyncio
    from io import BytesIO

    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.services.docs.pdf import pdf_service
    from pypdf import PdfReader, PdfWriter

    s3_service = get_s3_service()

    # Download original PDF from S3 (sync call, safe in executor context via run_in_executor)
    original_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
        None,
        s3_service.download_file,
        template.s3_key,
    )
    if not original_pdf_bytes:
        raise HTTPException(
            status_code=400,
            detail="Unable to generate document. The template PDF could not be retrieved.",
        )

    # Generate signatures page
    sig_page_bytes = await asyncio.get_running_loop().run_in_executor(
        None,
        pdf_service.generate_signatures_page_pdf,
        template.name,
        signers,
    )

    # Merge: original PDF pages + signatures page
    writer = PdfWriter()

    original_reader = PdfReader(BytesIO(original_pdf_bytes))
    for page in original_reader.pages:
        writer.add_page(page)

    sig_reader = PdfReader(BytesIO(sig_page_bytes))
    for page in sig_reader.pages:
        writer.add_page(page)

    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@router.get("/sign/{agreement_uuid}/{signer_token}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_esign_document(
    request: Request,
    db: AsyncSessionDep,
    agreement_uuid: UUID,
    signer_token: UUID,
) -> Any:
    """Get agreement info for signing."""
    # 1. Fetch Agreement
    result = await db.exec(
        select(EsignAgreement).where(EsignAgreement.uuid == agreement_uuid)
    )
    agreement = result.one_or_none()
    if not agreement:
        raise HTTPException(status_code=404, detail="Agreement not found")

    if agreement.status == EsignAgreementStatus.voided:
        raise HTTPException(status_code=400, detail="Agreement is voided")

    if agreement.status == EsignAgreementStatus.completed:
        raise HTTPException(status_code=400, detail="Already signed")

    # 2. Fetch Signer
    result = await db.exec(
        select(EsignSigner).where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.token == signer_token,
        )
    )
    signer = result.one_or_none()
    if not signer:
        raise HTTPException(status_code=404, detail="Signer not found")

    if signer.status == EsignSignerStatus.signed:
        raise HTTPException(status_code=400, detail="Already signed")

    # 3. Fetch Template
    template = await EsignTemplate.find(db, agreement.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")

    # Record Viewed Event on first view
    if (
        signer.status == EsignSignerStatus.pending
        or signer.status == EsignSignerStatus.sent
    ):
        signer.status = EsignSignerStatus.viewed
        await signer.save(db)

        event = EsignEvent(
            agreement_id=agreement.id,
            type=EsignEventType.viewed,
            description=f"Viewed by {signer.name} ({signer.email})",
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
        )
        await event.save(db)

        # --- Notification: Agreement Viewed ---
        try:
            from fleetmule_core.services.notification_service import (
                notify_agreement_viewed,
            )

            await notify_agreement_viewed(
                client_id=agreement.client_id,
                agreement_name=template.name,
                signer_name=signer.name or "A signer",
                db=db,
            )
        except Exception:
            logger.exception(
                "agreement_viewed_notification_failed", agreement_id=agreement.id
            )

    from fleetmule_core.integrations.s3 import get_s3_service

    s3_service = get_s3_service()
    download_url = None
    preview_url = None
    if template.s3_key and s3_service.object_exists(template.s3_key):
        download_url = s3_service.get_presigned_download_url(
            object_name=template.s3_key,
            expiration=3600,
            filename=f"{template.name}.pdf",
        )
        # Inline preview URL (no Content-Disposition: attachment)
        preview_url = s3_service.get_presigned_download_url(
            object_name=template.s3_key,
            expiration=3600,
        )

    # Generate presigned URLs for agreement attachments (e.g., PEV consent docs)
    attachment_urls = []
    if agreement.attachments:
        for att in agreement.attachments:
            att_s3_key = att.get("s3_key")
            if att_s3_key and s3_service.object_exists(att_s3_key):
                att_url = s3_service.get_presigned_download_url(
                    object_name=att_s3_key,
                    expiration=3600,
                )
                if att_url:
                    attachment_urls.append(
                        {
                            "url": att_url,
                            "filename": att.get("filename", "attachment.pdf"),
                            "label": att.get("label", "Attachment"),
                            "content_type": att.get("content_type", "application/pdf"),
                        }
                    )

    # Compute new form-based fields
    existing_values = agreement.field_values or {}
    signer_role = _get_signer_role(signer, template.fields_definition)
    sections_for_signer = _filter_sections_for_signer(
        template.fields_definition,
        signer_role,
        existing_values,
        template.overlay_config,
    )

    compiled_html_preview: str | None = None
    if template.content_html:
        compiled_html_preview = _compile_esign_html_public(
            template.content_html,
            existing_values,
            template.fields_definition,
            use_label_fallback=False,
        )

    return {
        "agreement_title": template.name,
        "download_url": download_url,
        "preview_url": preview_url,
        "fields_definition": template.fields_definition,
        "signer_name": signer.name,
        "signer_email": signer.email,
        "status": signer.status,
        # New form-based fields
        "is_form_based": bool(template.content_html)
        or template.renderer_type == RendererType.pdf_overlay,
        "renderer_type": template.renderer_type.value,
        "sections": sections_for_signer,
        "existing_values": existing_values,
        "content_html": compiled_html_preview,
        "signer_role": signer_role,
        "attachments": attachment_urls,
        # Inline signing: per-template signing mode + overlay positions.
        # The c9f1a2b3d4e5 migration runs via the CI migrate job BEFORE the deploy
        # job switches traffic, so the signing_mode column always exists here.
        "signing_mode": template.signing_mode,
        "overlay_config": template.overlay_config
        if template.renderer_type == RendererType.pdf_overlay
        else None,
    }


@router.post("/sign/{agreement_uuid}/{signer_token}/preview-pdf")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def preview_esign_pdf(
    request: Request,
    db: AsyncSessionDep,
    agreement_uuid: str,
    signer_token: str,
    body: PublicPreviewPdfRequest,
) -> Response:
    """Generate a PDF preview for a signer.

    Merges the agreement's stored ``field_values`` with any values supplied in
    the request body, compiles the template HTML, and delegates to
    ``pdf_service.generate_preview_pdf`` which builds mock signers internally.
    The signer's token is validated to ensure the request is authorised.
    """
    import asyncio

    from fleetmule_core.services.docs.pdf import pdf_service

    # 1. Validate agreement UUID
    try:
        agreement_uuid_parsed = UUID(agreement_uuid)
    except ValueError:
        raise HTTPException(status_code=404, detail="Agreement not found") from None

    result = await db.exec(
        select(EsignAgreement).where(EsignAgreement.uuid == agreement_uuid_parsed)
    )
    agreement = result.one_or_none()
    if not agreement:
        raise HTTPException(status_code=404, detail="Agreement not found")

    if agreement.status == EsignAgreementStatus.voided:
        raise HTTPException(status_code=400, detail="Agreement is voided")

    # 2. Validate signer token
    try:
        signer_token_parsed = UUID(signer_token)
    except ValueError:
        raise HTTPException(status_code=404, detail="Signer not found") from None

    result = await db.exec(
        select(EsignSigner).where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.token == signer_token_parsed,
        )
    )
    signer = result.one_or_none()
    if not signer:
        raise HTTPException(status_code=404, detail="Signer not found")

    # 3. Fetch template
    template = await EsignTemplate.find(db, agreement.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")
    if not template.content_html and template.renderer_type != RendererType.pdf_overlay:
        raise HTTPException(status_code=404, detail="Template not found")

    # 4. Merge stored field values with any values from request body
    merged: dict[str, str] = {
        **(agreement.field_values or {}),
        **(body.field_values or {}),
    }

    # 6. Build signer_roles with real names/emails from DB signers so the
    #    preview shows actual signer identities instead of generic labels.
    all_signers_result = await db.exec(
        select(EsignSigner)
        .where(EsignSigner.agreement_id == agreement.id)
        .order_by(EsignSigner.order)
    )
    all_signers = all_signers_result.all()

    signer_roles: list[dict] = []
    role_defs = (template.fields_definition or {}).get("signer_roles", [])
    for role_def in role_defs:
        matching_signer = next(
            (s for s in all_signers if s.order == role_def.get("order")),
            None,
        )
        signer_roles.append(
            {
                **role_def,
                "name": matching_signer.name
                if matching_signer
                else f"{role_def.get('label', 'Signer')} Name",
                "email": matching_signer.email
                if matching_signer
                else f"{role_def.get('role', 'signer')}@example.com",
            }
        )

    # Fall back to the current signer when no roles are defined
    if not signer_roles:
        signer_roles.append(
            {
                "role": "signer",
                "label": "Signer",
                "name": signer.name,
                "email": signer.email,
            }
        )

    from types import SimpleNamespace

    now = datetime.now(UTC)
    preview_signers = [
        SimpleNamespace(
            order=s.order,
            signed_at=s.signed_at or (now if s.id == signer.id else None),
        )
        for s in all_signers
    ]
    fallback_dates = apply_signed_dates(
        merged,
        preview_signers,
        template.fields_definition,
        template.overlay_config,
    )

    if template.renderer_type == RendererType.pdf_overlay:
        if not template.overlay_config:
            raise HTTPException(
                status_code=400,
                detail="Template missing overlay configuration",
            )

        preprocessed = _preprocess_overlay_field_values(merged, template.overlay_config)

        # Download base PDF from S3 if template has s3_key
        base_pdf_bytes = None
        if template.s3_key:
            from fleetmule_core.integrations.s3 import get_s3_service

            s3_svc = get_s3_service()
            base_pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                s3_svc.download_file,
                template.s3_key,
            )

        try:
            pdf_bytes = await asyncio.get_running_loop().run_in_executor(
                None,
                pdf_service.generate_overlay_pdf,
                template.overlay_config,
                preprocessed,
                base_pdf_bytes,
                fallback_dates,
            )
        except (ValueError, FileNotFoundError):
            raise HTTPException(
                status_code=400,
                detail="Unable to generate document preview. Please contact support.",
            ) from None
    elif template.renderer_type == RendererType.weasyprint:
        # Earlier signers' stored initials images render as <img>, not base64 text
        _wrap_signature_image_values(merged, template.fields_definition)
        # 5. Compile HTML — never substitute labels for empty answers (matches final PDF)
        compiled_html = _compile_esign_html_public(
            template.content_html,
            merged,
            template.fields_definition,
            use_label_fallback=False,
        )
        # WeasyPrint: render full HTML+CSS document directly
        pdf_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_weasyprint_pdf,
            compiled_html,
        )
    else:
        # 5. Compile HTML — never substitute labels for empty answers (matches final PDF)
        compiled_html = _compile_esign_html_public(
            template.content_html,
            merged,
            template.fields_definition,
            use_label_fallback=False,
        )
        # Default: ReportLab pipeline with appended mock signatures
        pdf_bytes = await asyncio.get_running_loop().run_in_executor(
            None,
            pdf_service.generate_preview_pdf,
            compiled_html,
            template.name,
            signer_roles,
        )
    return Response(content=pdf_bytes, media_type="application/pdf")


@router.get("/sign/package/{package_uuid}/{signer_token}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_esign_package(
    request: Request,
    db: AsyncSessionDep,
    package_uuid: str,
    signer_token: str,
) -> Any:
    """Get eSign package overview for a signer.

    Returns the package status and per-document signing info so the frontend
    can render the sequential signing UX.
    """
    from fleetmule_core.models.esign import EsignPackage, EsignPackageStatus

    from src.schemas.esign import EsignPackageDocumentInfo, EsignPackagePublicRead

    # 1. Parse UUIDs
    try:
        package_uuid_parsed = UUID(package_uuid)
    except ValueError:
        raise HTTPException(status_code=404, detail="Package not found") from None

    try:
        signer_token_parsed = UUID(signer_token)
    except ValueError:
        raise HTTPException(status_code=404, detail="Package not found") from None

    # 2. Look up package
    result = await db.exec(
        select(EsignPackage).where(EsignPackage.uuid == package_uuid_parsed)
    )
    package = result.one_or_none()
    if not package:
        raise HTTPException(status_code=404, detail="Package not found")

    # 3. Resolve which recipient the link belongs to. The first recipient's
    #    link carries the package token; later recipients' carry their own
    #    signer token (see services/esign_package_turns). Generic message so a
    #    wrong token does not confirm the package exists.
    agreements_sorted = sorted(
        package.agreements or [], key=lambda a: a.package_order or 0
    )
    recipient = recipient_for_token(package, agreements_sorted, signer_token_parsed)
    if recipient is None:
        raise HTTPException(status_code=404, detail="Package not found")

    # 4. Check package is not voided
    if package.status == EsignPackageStatus.voided:
        raise HTTPException(status_code=400, detail="Package has been voided")

    # 5. Build this recipient's document list; determine current document index
    documents: list[EsignPackageDocumentInfo] = []
    recipient_docs = recipient_documents(agreements_sorted, recipient)
    current_document_index = len(recipient_docs)  # default: all done
    completed_documents = 0

    for idx, (agreement, matching_signer) in enumerate(recipient_docs):
        # Use already-loaded template (lazy="selectin" on EsignAgreement.template)
        template_name = agreement.template.name if agreement.template else "Document"

        documents.append(
            EsignPackageDocumentInfo(
                agreement_uuid=str(agreement.uuid),
                signer_token=str(matching_signer.token),
                template_name=template_name,
                order=agreement.package_order or (idx + 1),
                status=matching_signer.status.value,
            )
        )

        # Count by signer status to handle multi-signer agreements correctly.
        # agreement.status stays "pending" until ALL signers sign, so checking
        # it would treat already-signed documents as incomplete for this signer.
        if matching_signer.status == EsignSignerStatus.signed:
            completed_documents += 1
        elif current_document_index == len(recipient_docs):
            # First document this signer has not yet signed
            current_document_index = idx

    # 7. Update package status to in_progress on first view (when pending)
    if package.status == EsignPackageStatus.pending and agreements_sorted:
        package.status = EsignPackageStatus.in_progress
        await package.save(db)

    return EsignPackagePublicRead(
        package_name=package.name,
        signer_name=recipient.name,
        signer_email=recipient.email,
        status=package.status.value,
        documents=documents,
        current_document_index=current_document_index,
        total_documents=len(recipient_docs),
        completed_documents=completed_documents,
    )


async def _queue_package_turn_emails(
    db: AsyncSessionDep,
    *,
    agreement: EsignAgreement,
    signed_by: EsignSigner,
    ip_address: str | None,
) -> list[dict[str, Any]]:
    """Record the package handovers *signed_by*'s signature makes due.

    Returns ``send_esign_package_request`` kwargs, one per recipient whose
    turn has just started, for the caller to send after it commits. Nothing
    while *signed_by* still has documents left in the package.
    """
    from fleetmule_core.models.esign import EsignPackage

    package = (
        await db.exec(
            select(EsignPackage).where(EsignPackage.id == agreement.package_id)
        )
    ).one_or_none()
    if package is None:
        return []

    agreements = (
        await db.exec(
            select(EsignAgreement)
            .where(EsignAgreement.package_id == package.id)
            .options(
                selectinload(EsignAgreement.signers),
                selectinload(EsignAgreement.template),
            )
        )
    ).all()
    due = recipients_now_due(package, agreements, signed_by)
    if not due:
        return []

    carrier = await Carrier.find(db, package.client_id)
    frontend_base_url = get_settings().FRONTEND_BASE_URL
    emails: list[dict[str, Any]] = []
    for recipient in due:
        open_docs = [
            doc
            for doc, doc_signer in recipient_documents(agreements, recipient)
            if doc.status != EsignAgreementStatus.voided
            and doc_signer.status != EsignSignerStatus.signed
        ]
        for doc in open_docs:
            db.add(
                EsignEvent(
                    agreement_id=doc.id,
                    type=EsignEventType.email_sent,
                    description=(
                        "Package signing request emailed to "
                        f"{recipient.name} ({recipient.email})"
                    ),
                    ip_address=ip_address,
                )
            )
        emails.append(
            {
                "signer_name": recipient.name,
                "signer_email": recipient.email,
                "package_name": package.name,
                "document_count": len(open_docs),
                "document_names": [
                    doc.template.name if doc.template else (doc.name or "Document")
                    for doc in open_docs
                ],
                "signing_url": package_signing_url(
                    frontend_base_url, package, recipient
                ),
                "client_name": carrier.name if carrier else None,
                "idempotency_key": f"esign:pkg:{package.id}:turn:{recipient.token}",
            }
        )
    await db.flush()
    return emails


@router.post("/sign/{agreement_uuid}/{signer_token}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def sign_esign_document(
    request: Request,
    db: AsyncSessionDep,
    agreement_uuid: UUID,
    signer_token: UUID,
    signature_in: EsignSignatureCreate,
) -> Any:
    """Submit signature."""
    import asyncio
    from functools import partial

    from fleetmule_core.integrations.email import get_email_service
    from fleetmule_core.integrations.s3 import get_s3_service

    # Imports inside function just to avoid circular dependencies for now
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.services.docs.pdf import pdf_service

    from src.settings.settings import get_settings

    settings = get_settings()
    email_service = get_email_service()
    s3_service = get_s3_service()

    # 1. Fetch Agreement
    result = await db.exec(
        select(EsignAgreement).where(EsignAgreement.uuid == agreement_uuid)
    )
    agreement = result.one_or_none()
    if not agreement:
        raise HTTPException(status_code=404, detail="Agreement not found")

    if agreement.status == EsignAgreementStatus.voided:
        raise HTTPException(status_code=400, detail="Agreement is voided")

    # 2. Fetch Signer
    result = await db.exec(
        select(EsignSigner).where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.token == signer_token,
        )
    )
    signer = result.one_or_none()
    if not signer:
        raise HTTPException(status_code=404, detail="Signer not found")

    # Acquire row-level locks before status checks to prevent race conditions
    # on concurrent signing requests for the same signer.
    from sqlalchemy import select as sa_select

    lock_result = await db.execute(
        sa_select(EsignSigner).where(EsignSigner.id == signer.id).with_for_update()
    )
    signer = lock_result.scalar_one()

    agreement_lock_result = await db.execute(
        sa_select(EsignAgreement)
        .where(EsignAgreement.id == agreement.id)
        .with_for_update()
    )
    agreement = agreement_lock_result.scalar_one()

    if signer.status == EsignSignerStatus.signed:
        raise HTTPException(status_code=400, detail="Already signed")

    if signature_in.signer_name.strip().lower() != signer.name.strip().lower():
        raise HTTPException(status_code=400, detail="Signer name mismatch")

    # Validate turn - in sequential mode, all lower-order signers must have signed first.
    # In parallel mode this check is skipped: all signers can sign simultaneously.
    if agreement.signer_order_mode != "parallel":
        result = await db.exec(
            select(EsignSigner).where(
                EsignSigner.agreement_id == agreement.id,
                EsignSigner.order < signer.order,
                EsignSigner.status != EsignSignerStatus.signed,
            )
        )
        pending_lower_signers = result.all()
        if pending_lower_signers:
            raise HTTPException(status_code=400, detail="Not your turn to sign")

    # 2b. Process field values (for form-based templates)
    form_template = await EsignTemplate.find(db, agreement.template_id)
    if signature_in.field_values is None:
        signature_in.field_values = {}

    signed_at = datetime.now(UTC)
    # This signer's submitted keys only. Merging agreement.field_values into
    # the payload would attribute prior signers' values (and skip required
    # checks) on this signer's filled_fields record.
    own = dict(signature_in.field_values)
    if form_template is not None:
        from types import SimpleNamespace

        _strip_sender_filled_values(own, form_template.fields_definition)
        from sqlalchemy import func

        first_order = (
            await db.exec(
                select(func.min(EsignSigner.order)).where(
                    EsignSigner.agreement_id == agreement.id
                )
            )
        ).one()
        own_sig_keys = _signature_value_keys(
            form_template.fields_definition,
            form_template.overlay_config,
            _get_signer_role(signer, form_template.fields_definition),
            include_unscoped=signer.order == first_order,
        )
        # A signer may write only their own signature/initials fields: the
        # renderers stamp any stored image they find, so a value under another
        # signer's key would replace that signer's signature on the PDF.
        # Clients echo existing_values back, so earlier signers' keys arrive
        # here routinely; dropping them keeps the stored values untouched.
        for key in _all_signature_value_keys(
            form_template.fields_definition, form_template.overlay_config
        ).difference(own_sig_keys):
            own.pop(key, None)
        # Inline per-field captures get the same size cap and normalization as
        # signature_data (ENG-387), since they are embedded in the PDF too.
        for key in own_sig_keys:
            value = own.get(key)
            if not (isinstance(value, str) and value.startswith("data:image/")):
                continue
            if len(value) > _SIGNATURE_DATA_MAX_LENGTH:
                raise HTTPException(
                    status_code=400, detail="Signature image is too large"
                )
            own[key] = await asyncio.get_running_loop().run_in_executor(
                None, normalize_signature_image, value
            )

        _strip_client_signature_dates(
            own,
            form_template.fields_definition,
            form_template.overlay_config,
        )
        existing = dict(agreement.field_values or {})
        merged = {**existing, **own}
        apply_signed_dates(
            merged,
            [SimpleNamespace(order=signer.order, signed_at=signed_at)],
            form_template.fields_definition,
            form_template.overlay_config,
        )
        stamped = {
            k: v for k, v in merged.items() if k not in own and k not in existing
        }
        signature_in.field_values = {**own, **stamped}

        # Stamp the adopted initials into this signer's initials fields, except
        # any they captured inline. html templates render fields as text, so
        # they keep the appended signatures section only.
        if signature_in.initials_data and form_template.renderer_type in (
            RendererType.pdf_overlay,
            RendererType.weasyprint,
        ):
            initials_keys = [
                k
                for k in _signature_value_keys(
                    form_template.fields_definition,
                    form_template.overlay_config,
                    _get_signer_role(signer, form_template.fields_definition),
                    include_unscoped=signer.order == first_order,
                    field_types=("initials",),
                )
                if not own.get(k)
            ]
            if initials_keys:
                initials_image = await asyncio.get_running_loop().run_in_executor(
                    None, normalize_signature_image, signature_in.initials_data
                )
                signature_in.field_values = {
                    **signature_in.field_values,
                    **dict.fromkeys(initials_keys, initials_image),
                }

    if signature_in.field_values:
        # Validate required fields for this signer's role
        if form_template and form_template.fields_definition:
            signer_role = _get_signer_role(signer, form_template.fields_definition)
            # Resolve roles from overlay_config for pdf_overlay templates whose
            # field defs lack signer_role (overlay_config is authoritative)
            submit_overlay_roles = _build_overlay_roles(form_template.overlay_config)
            sections = form_template.fields_definition.get("sections", [])
            for section in sections:
                for field_def in section.get("fields", []):
                    # Handle repeatable groups
                    if field_def.get("type") == "repeatable_group":
                        group_id = field_def["id"]
                        count_key = f"{group_id}__count"
                        field_values = own
                        count_str = field_values.get(count_key, "0")
                        try:
                            count = int(count_str) if count_str else 0
                        except (ValueError, TypeError):
                            count = 0

                        min_rows = field_def.get("min_rows", 0)
                        max_rows = field_def.get("max_rows", 10)

                        if count < min_rows:
                            raise HTTPException(
                                status_code=400,
                                detail=f"At least {min_rows} {field_def['label']} entries required",
                            )
                        if count > max_rows:
                            raise HTTPException(
                                status_code=400,
                                detail=f"Maximum {max_rows} {field_def['label']} entries allowed",
                            )

                        # Validate required sub-fields within each row
                        for sub_field in field_def.get("fields", []):
                            if sub_field.get("required"):
                                for i in range(count):
                                    flat_key = f"{group_id}__{i}__{sub_field['id']}"
                                    if not field_values.get(flat_key):
                                        raise HTTPException(
                                            status_code=400,
                                            detail=f"Required field '{sub_field['label']}' missing in {field_def['label']} row {i + 1}",
                                        )
                        continue  # Skip normal field validation

                    # Resolve role: prefer def's own signer_role, fall back to
                    # overlay_config (authoritative for pdf_overlay templates)
                    field_role = field_def.get(
                        "signer_role"
                    ) or submit_overlay_roles.get(field_def.get("id", ""))
                    if field_role and field_role != signer_role:
                        continue  # Skip fields for other signers
                    if field_def.get("filled_by") == "sender":
                        continue  # Sender fields validated at creation time
                    if field_def.get("type") in ("signature", "initials"):
                        continue  # Signature/initials validated via signature_data, not field_values
                    if is_signature_date_field(field_def):
                        continue  # Stamped from signed_at; signer does not type it
                    if field_def.get("required") and not own.get(field_def["id"]):
                        raise HTTPException(
                            status_code=400,
                            detail=f"Required field '{field_def.get('label', field_def['id'])}' is missing",
                        )

        # Merge field values into agreement
        # IMPORTANT: Create a NEW dict to ensure SQLAlchemy detects the change.
        # In-place mutation of the JSON column dict is invisible to SQLAlchemy's
        # dirty tracking, causing field_values to be silently lost on refresh.
        agreement.field_values = {
            **(agreement.field_values or {}),
            **signature_in.field_values,
        }
        db.add(agreement)
        await db.flush()

        # Record which fields this signer filled (new dict for same reason)
        signer.filled_fields = dict(signature_in.field_values)

    # 3. Process Signature
    signer.status = EsignSignerStatus.signed
    signer.signed_at = signed_at
    signer.ip_address = request.client.host if request.client else None
    if signature_in.signature_data:
        # Normalize (trim/downscale/re-encode as grayscale PNG) to prevent
        # the ~48 MB signed-document bug (ENG-387). Pillow work is CPU-bound.
        signer.signature_data = await asyncio.get_running_loop().run_in_executor(
            None, normalize_signature_image, signature_in.signature_data
        )
    else:
        signer.signature_data = signature_in.signature_data
    if signature_in.send_copy_email:
        signer.send_copy_email = signature_in.send_copy_email
    db.add(signer)
    await db.flush()

    # Record Signed Event
    event = EsignEvent(
        agreement_id=agreement.id,
        type=EsignEventType.signed,
        description=f"Signed by {signer.name} ({signer.email})",
        ip_address=request.client.host if request.client else None,
        user_agent=signature_in.user_agent,
    )
    db.add(event)
    await db.flush()

    # 4. Check if all signers are done
    result = await db.exec(
        select(EsignSigner)
        .where(
            EsignSigner.agreement_id == agreement.id,
            EsignSigner.status != EsignSignerStatus.signed,
        )
        .order_by(EsignSigner.order)
    )
    remaining_signers = result.all()

    if not remaining_signers:
        # Everyone signed -> Complete agreement
        agreement.status = EsignAgreementStatus.completed
        agreement.completed_at = datetime.now(UTC)
        db.add(agreement)
        await db.flush()

        completed_event = EsignEvent(
            agreement_id=agreement.id,
            type=EsignEventType.completed,
            description="The document has been completed.",
        )
        db.add(completed_event)
        await db.flush()

        # Check if this agreement is linked to a PEV request and mark it completed.
        # Use a savepoint so that a PEV-hook failure rolls back only its own
        # changes without invalidating the outer transaction.
        try:
            from fleetmule_core.services.pev_service import pev_service

            async with db.begin_nested():
                await pev_service.handle_pev_completion(db, agreement.id, commit=False)
        except Exception:
            logger.exception("pev_completion_hook_failed", agreement_id=agreement.id)

        # Get all signers and template info
        result = await db.exec(
            select(EsignSigner)
            .where(EsignSigner.agreement_id == agreement.id)
            .order_by(EsignSigner.order)
        )
        all_signers = result.all()

        # Eagerly extract signer data to avoid MissingGreenlet when
        # accessing ORM attributes after subsequent DB operations.
        signer_email_copies: list[dict] = [
            {"id": s.id, "name": s.name, "send_copy_email": s.send_copy_email}
            for s in all_signers
        ]

        template = await EsignTemplate.find(db, agreement.template_id)
        agreement_title = template.name if template else "Signed Document"

        client = await Client.find(db, agreement.client_id)
        client_name = client.name if client else "Fleetmule"

        # Generate the actual signed document PDF (for form-based templates)
        # Track the final PDF bytes across branches for downstream use (e.g. PEV auto-upload)
        signed_pdf_bytes: bytes | None = None

        if template and template.renderer_type == RendererType.pdf_overlay:
            document_pdf_bytes = await _generate_signed_document_pdf(
                template=template,
                agreement=agreement,
                signers=all_signers,
            )

            doc_s3_key = f"esign/agreements/{agreement.uuid}/document.pdf"
            _warn_if_pdf_large(
                document_pdf_bytes, agreement_id=agreement.id, s3_key=doc_s3_key
            )
            doc_upload_ok = s3_service.upload_file(
                file_content=document_pdf_bytes,
                object_name=doc_s3_key,
                content_type="application/pdf",
            )
            if not doc_upload_ok:
                logger.error(
                    "s3_upload_failed",
                    agreement_id=agreement.id,
                    s3_key=doc_s3_key,
                )
                raise HTTPException(
                    status_code=500, detail="Failed to store signed document"
                )

            doc_artifact = EsignArtifact(
                agreement_id=agreement.id,
                type=EsignArtifactType.final_pdf,
                s3_key=doc_s3_key,
                filename=f"{agreement_title.replace(' ', '_')}_signed.pdf",
                size_bytes=len(document_pdf_bytes),
            )
            db.add(doc_artifact)
            await db.flush()
            signed_pdf_bytes = document_pdf_bytes
        elif template and template.content_html:
            document_pdf_bytes = await _generate_signed_document_pdf(
                template=template,
                agreement=agreement,
                signers=all_signers,
            )

            doc_s3_key = f"esign/agreements/{agreement.uuid}/document.pdf"
            _warn_if_pdf_large(
                document_pdf_bytes, agreement_id=agreement.id, s3_key=doc_s3_key
            )
            doc_upload_ok = s3_service.upload_file(
                file_content=document_pdf_bytes,
                object_name=doc_s3_key,
                content_type="application/pdf",
            )
            if not doc_upload_ok:
                logger.error(
                    "s3_upload_failed",
                    agreement_id=agreement.id,
                    s3_key=doc_s3_key,
                )
                raise HTTPException(
                    status_code=500, detail="Failed to store signed document"
                )

            doc_artifact = EsignArtifact(
                agreement_id=agreement.id,
                type=EsignArtifactType.final_pdf,
                s3_key=doc_s3_key,
                filename=f"{agreement_title.replace(' ', '_')}_signed.pdf",
                size_bytes=len(document_pdf_bytes),
            )
            db.add(doc_artifact)
            await db.flush()
            signed_pdf_bytes = document_pdf_bytes
        elif template and template.s3_key:
            # PDF-type template: merge original PDF + signatures page
            document_pdf_bytes = await _generate_pdf_type_signed_document(
                template=template,
                signers=all_signers,
            )

            doc_s3_key = f"esign/agreements/{agreement.uuid}/document.pdf"
            _warn_if_pdf_large(
                document_pdf_bytes, agreement_id=agreement.id, s3_key=doc_s3_key
            )
            doc_upload_ok = s3_service.upload_file(
                file_content=document_pdf_bytes,
                object_name=doc_s3_key,
                content_type="application/pdf",
            )
            if not doc_upload_ok:
                logger.error(
                    "s3_upload_failed",
                    agreement_id=agreement.id,
                    s3_key=doc_s3_key,
                )
                raise HTTPException(
                    status_code=500, detail="Failed to store signed document"
                )

            doc_artifact = EsignArtifact(
                agreement_id=agreement.id,
                type=EsignArtifactType.final_pdf,
                s3_key=doc_s3_key,
                filename=f"{agreement_title.replace(' ', '_')}_signed.pdf",
                size_bytes=len(document_pdf_bytes),
            )
            db.add(doc_artifact)
            await db.flush()
            signed_pdf_bytes = document_pdf_bytes
        else:
            # True legacy flow (no template content at all): generate certificate as final_pdf
            pdf_bytes = pdf_service.generate_esign_pdf(
                agreement_title=agreement_title,
                client_name=client_name,
                signers=all_signers,
            )

            s3_key = f"esign/agreements/{agreement.uuid}/signed.pdf"
            _warn_if_pdf_large(pdf_bytes, agreement_id=agreement.id, s3_key=s3_key)
            legacy_upload_ok = s3_service.upload_file(
                file_content=pdf_bytes,
                object_name=s3_key,
                content_type="application/pdf",
            )
            if not legacy_upload_ok:
                logger.error(
                    "s3_upload_failed",
                    agreement_id=agreement.id,
                    s3_key=s3_key,
                )
                raise HTTPException(
                    status_code=500, detail="Failed to store signed document"
                )

            artifact = EsignArtifact(
                agreement_id=agreement.id,
                type=EsignArtifactType.final_pdf,
                s3_key=s3_key,
                filename=f"{agreement_title.replace(' ', '_')}_signed.pdf",
                size_bytes=len(pdf_bytes),
            )
            db.add(artifact)
            await db.flush()
            signed_pdf_bytes = pdf_bytes

        # Fetch all events for audit trail
        events_result = await db.exec(
            select(EsignEvent)
            .where(EsignEvent.agreement_id == agreement.id)
            .order_by(EsignEvent.created_at, EsignEvent.id)
        )
        all_events = events_result.all()

        # Always generate audit certificate (for both flows)
        audit_pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title=agreement_title,
            client_name=client_name,
            signers=all_signers,
            events=all_events,
            agreement_uuid=str(agreement.uuid),
        )
        audit_s3_key = f"esign/agreements/{agreement.uuid}/audit_certificate.pdf"
        audit_upload_ok = s3_service.upload_file(
            file_content=audit_pdf_bytes,
            object_name=audit_s3_key,
            content_type="application/pdf",
        )
        if not audit_upload_ok:
            logger.error(
                "s3_upload_failed",
                agreement_id=agreement.id,
                s3_key=audit_s3_key,
            )
            raise HTTPException(
                status_code=500, detail="Failed to store audit certificate"
            )
        audit_artifact = EsignArtifact(
            agreement_id=agreement.id,
            type=EsignArtifactType.audit_log,
            s3_key=audit_s3_key,
            filename=f"{agreement_title.replace(' ', '_')}_audit.pdf",
            size_bytes=len(audit_pdf_bytes),
        )
        db.add(audit_artifact)
        await db.flush()

        # Append audit trail to the final document PDF (non-legacy flows only)
        if (
            signed_pdf_bytes
            and audit_pdf_bytes
            and template
            and (
                template.content_html
                or template.s3_key
                or template.renderer_type == RendererType.pdf_overlay
            )
        ):
            from io import BytesIO

            from pypdf import PdfReader, PdfWriter
            from reportlab.pdfgen import canvas as rl_canvas

            combined_writer = PdfWriter()
            document_id = str(agreement.uuid)

            # Add all pages from the signed document
            doc_reader = PdfReader(BytesIO(signed_pdf_bytes))
            for page in doc_reader.pages:
                combined_writer.add_page(page)

            # Append audit trail pages
            audit_reader = PdfReader(BytesIO(audit_pdf_bytes))
            for page in audit_reader.pages:
                combined_writer.add_page(page)

            # Stamp Document ID on every page (center bottom)
            for page in combined_writer.pages:
                pw = float(page.mediabox.width)
                ph = float(page.mediabox.height)
                stamp_buf = BytesIO()
                stamp_canvas = rl_canvas.Canvas(stamp_buf, pagesize=(pw, ph))
                stamp_canvas.setFont("Helvetica", 7)
                stamp_canvas.setFillColorRGB(0.42, 0.45, 0.50)
                stamp_canvas.drawCentredString(pw / 2, 12, f"ID: {document_id}")
                stamp_canvas.save()
                stamp_buf.seek(0)
                stamp_page = PdfReader(stamp_buf).pages[0]
                page.merge_page(stamp_page)

            combined_output = BytesIO()
            combined_writer.write(combined_output)
            combined_pdf_bytes = combined_output.getvalue()

            # Re-upload the combined PDF to the same S3 key
            final_s3_key = f"esign/agreements/{agreement.uuid}/document.pdf"
            _warn_if_pdf_large(
                combined_pdf_bytes, agreement_id=agreement.id, s3_key=final_s3_key
            )
            combined_upload_ok = s3_service.upload_file(
                file_content=combined_pdf_bytes,
                object_name=final_s3_key,
                content_type="application/pdf",
            )
            if not combined_upload_ok:
                logger.error(
                    "s3_audit_merge_upload_failed",
                    agreement_id=agreement.id,
                    s3_key=final_s3_key,
                )
                # Non-fatal: the original document PDF (without audit trail)
                # is still available, so we skip the merge gracefully.
                combined_pdf_bytes = None

            # Update final_pdf artifact size and use combined PDF downstream
            if combined_pdf_bytes:
                final_artifact_result = await db.exec(
                    select(EsignArtifact).where(
                        EsignArtifact.agreement_id == agreement.id,
                        EsignArtifact.type == EsignArtifactType.final_pdf,
                    )
                )
                final_artifact = final_artifact_result.one_or_none()
                if final_artifact:
                    final_artifact.size_bytes = len(combined_pdf_bytes)
                    db.add(final_artifact)
                    await db.flush()

                # Use combined PDF for downstream (PEV auto-upload, email copies)
                signed_pdf_bytes = combined_pdf_bytes

        # Auto-upload PEV document to driver's documents tab.
        # Use a savepoint so that an upload failure rolls back only its own
        # changes without invalidating the outer transaction.
        try:
            from fleetmule_core.models.document import EntityType as DocEntityType
            from fleetmule_core.models.pev import PevRequest
            from fleetmule_core.services.docs.documents import upload_system_document

            pev_result = await db.exec(
                select(PevRequest).where(PevRequest.esign_agreement_id == agreement.id)
            )
            pev_req = pev_result.first()
            if pev_req and signed_pdf_bytes:
                employer_name = pev_req.employer_name or "employer"
                async with db.begin_nested():
                    await upload_system_document(
                        db,
                        client_id=agreement.client_id,
                        entity_type=DocEntityType.driver,
                        entity_id=pev_req.driver_id,
                        document_type="Pre-employment verification",
                        pdf_bytes=signed_pdf_bytes,
                        filename=f"PEV_{employer_name.replace(' ', '_')}.pdf",
                        notes=f"Auto-generated PEV from {employer_name}",
                        commit=False,
                    )
        except Exception:
            logger.exception("pev_doc_auto_upload_failed", agreement_id=agreement.id)

        # Update parent package status if this agreement belongs to one
        if agreement.package_id:
            from fleetmule_core.models.esign import EsignPackage, EsignPackageStatus

            pkg_result = await db.exec(
                select(EsignPackage).where(EsignPackage.id == agreement.package_id)
            )
            pkg = pkg_result.one_or_none()
            if pkg:
                pkg_agreements_result = await db.exec(
                    select(EsignAgreement).where(EsignAgreement.package_id == pkg.id)
                )
                all_pkg_agreements = pkg_agreements_result.all()
                if all(
                    a.status == EsignAgreementStatus.completed
                    for a in all_pkg_agreements
                ):
                    pkg.status = EsignPackageStatus.completed
                    pkg.completed_at = datetime.now(UTC)
                    db.add(pkg)
                    await db.flush()
                elif pkg.status == EsignPackageStatus.pending:
                    pkg.status = EsignPackageStatus.in_progress
                    db.add(pkg)
                    await db.flush()

        # --- Notification: Agreement Signed ---
        try:
            from fleetmule_core.services.notification_service import (
                notify_agreement_signed,
            )

            _candidate_id = None
            _candidate_name = None
            from fleetmule_core.models.esign import EsignAgreementEntityType

            if agreement.entity_type == EsignAgreementEntityType.driver:
                _candidate_id = agreement.entity_id
                _drv = await Driver.find(db, agreement.entity_id)
                if _drv:
                    _candidate_name = (
                        f"{_drv.first_name} {_drv.last_name or ''}".strip()
                    )

            await notify_agreement_signed(
                client_id=agreement.client_id,
                agreement_id=agreement.id,
                agreement_name=agreement_title,
                signer_name=signer.name or "a signer",
                candidate_id=_candidate_id,
                candidate_name=_candidate_name,
                db=db,
            )
        except Exception:
            logger.exception(
                "agreement_signed_notification_failed", agreement_id=agreement.id
            )

        # --- Notification: PEV Completed ---
        try:
            from fleetmule_core.models.pev import PevRequest, PevRequestStatus
            from fleetmule_core.services.notification_service import (
                notify_pev_completed,
            )

            _pev_result2 = await db.exec(
                select(PevRequest).where(PevRequest.esign_agreement_id == agreement.id)
            )
            _pev_req = _pev_result2.first()
            if _pev_req and _pev_req.status == PevRequestStatus.completed:
                _pev_driver = await Driver.find(db, _pev_req.driver_id)
                if _pev_driver:
                    await notify_pev_completed(
                        client_id=agreement.client_id,
                        candidate_id=_pev_req.driver_id,
                        candidate_name=f"{_pev_driver.first_name} {_pev_driver.last_name or ''}".strip(),
                        employer_name=_pev_req.employer_name or "previous employer",
                        db=db,
                    )
        except Exception:
            logger.exception(
                "pev_completed_notification_failed", agreement_id=agreement.id
            )

        # Auto-advance stage after contract signed (agreement fully completed)
        try:
            from fleetmule_core.models.esign import EsignAgreementEntityType

            if (
                agreement.entity_type == EsignAgreementEntityType.driver
                and agreement.entity_id
            ):
                _contract_driver = await Driver.find(db, agreement.entity_id)
                if (
                    _contract_driver
                    and _contract_driver.client_id == agreement.client_id
                ):
                    from fleetmule_core.services import hiring_service as _hs

                    await _hs.maybe_auto_advance(
                        db,
                        candidate=_contract_driver,
                        trigger_step="contracts",
                    )
        except Exception:
            logger.exception(
                "auto_advance_failed_after_contract_signed",
                agreement_id=agreement.id,
            )

        # === ATOMIC COMMIT ===
        await db.commit()

        # Send signed document copy to signers who requested it
        if signed_pdf_bytes:
            for sc in signer_email_copies:
                if sc["send_copy_email"]:
                    try:
                        await asyncio.get_running_loop().run_in_executor(
                            None,
                            partial(
                                email_service.send_signed_document_copy,
                                signer_name=sc["name"],
                                to_email=sc["send_copy_email"],
                                agreement_title=agreement_title,
                                client_name=client_name,
                                pdf_bytes=signed_pdf_bytes,
                                idempotency_key=(
                                    f"esign:agr:{agreement.id}:sgn:{sc['id']}:copy"
                                ),
                            ),
                        )
                    except Exception:
                        logger.exception(
                            "send_signed_copy_failed",
                            agreement_id=agreement.id,
                            signer_id=sc["id"],
                        )

    else:
        # More signers left -> mark partially signed.
        # Sequential: email the next signer to notify them it's their turn.
        # Parallel: skip re-notification — all signers already received their
        #           individual signing links when the agreement was created.
        agreement.status = EsignAgreementStatus.partially_signed
        db.add(agreement)
        await db.flush()

        is_parallel_agreement = agreement.signer_order_mode == "parallel"
        # A sequential package hands over one recipient at a time, with one
        # email carrying their package link — not one email per document.
        is_package_agreement = agreement.package_id is not None
        package_turn_emails: list[dict[str, Any]] = []

        if not is_parallel_agreement and is_package_agreement:
            package_turn_emails = await _queue_package_turn_emails(
                db,
                agreement=agreement,
                signed_by=signer,
                ip_address=request.client.host if request.client else None,
            )
        elif not is_parallel_agreement:
            next_signer = remaining_signers[0]
            template = await EsignTemplate.find(db, agreement.template_id)
            agreement_title = template.name if template else "Document"

            # Extract values before commit (safety against attribute expiration)
            next_signer_name = next_signer.name
            next_signer_email = next_signer.email
            signing_url = f"{settings.FRONTEND_BASE_URL}/sign/{agreement.uuid}/{next_signer.token}"
            next_signer_carrier = await Carrier.find(db, agreement.client_id)
            next_signer_carrier_name = (
                next_signer_carrier.name if next_signer_carrier else None
            )

            next_signer_email_event = EsignEvent(
                agreement_id=agreement.id,
                type=EsignEventType.email_sent,
                description=f"Sent for signature to {next_signer.name} ({next_signer.email})",
                ip_address=request.client.host if request.client else None,
            )
            db.add(next_signer_email_event)
            await db.flush()

        # === ATOMIC COMMIT ===
        await db.commit()

        for email_kwargs in package_turn_emails:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    None,
                    partial(email_service.send_esign_package_request, **email_kwargs),
                )
            except Exception:
                logger.exception(
                    "send_package_turn_email_failed",
                    agreement_id=agreement.id,
                    package_id=agreement.package_id,
                )

        if not is_parallel_agreement and not is_package_agreement:
            # Send next-signer email (non-blocking). Wrap in try/except so that
            # an email failure after commit does not return a 500 to the signer.
            try:
                await asyncio.get_running_loop().run_in_executor(
                    None,
                    partial(
                        email_service.send_esign_request,
                        signer_name=next_signer_name,
                        signer_email=next_signer_email,
                        agreement_title=agreement_title,
                        signing_url=signing_url,
                        client_name=next_signer_carrier_name,
                        idempotency_key=(
                            f"esign:agr:{agreement.id}:sgn:{next_signer.id}:req"
                        ),
                    ),
                )
            except Exception:
                logger.exception(
                    "send_next_signer_email_failed",
                    agreement_id=agreement.id,
                )

    return {"status": "success"}


@router.post("/process-media")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def process_media_endpoint(
    request: Request,
    file: UploadFile = File(...),
) -> Any:
    """Unified endpoint for processing documents and audio transcription."""
    from fleetmule_core.services.docs.documents import (
        process_document,
        transcribe_audio,
    )

    try:
        file_bytes = await file.read()
        if len(file_bytes) > MAX_MEDIA_SIZE:
            raise HTTPException(status_code=413, detail="File too large (max 25 MB)")

        # Sniff magic bytes for audio
        header = file_bytes[:12]
        is_audio_magic = False
        sniffed_mime = None

        if header.startswith(b"OggS"):
            is_audio_magic = True
            sniffed_mime = "audio/ogg"
        elif (
            header.startswith(b"ID3")
            or header.startswith(b"\xff\xfb")
            or header.startswith(b"\xff\xf3")
            or header.startswith(b"\xff\xf2")
        ):
            is_audio_magic = True
            sniffed_mime = "audio/mpeg"
        elif b"ftyp" in header[4:12]:
            is_audio_magic = True
            sniffed_mime = "audio/mp4"
        elif header.startswith(b"RIFF") and header[8:12] == b"WAVE":
            is_audio_magic = True
            sniffed_mime = "audio/wav"

        content_type = file.content_type or ""
        is_audio_mime = any(
            t in content_type.lower()
            for t in [
                "audio/ogg",
                "audio/mpeg",
                "audio/mp4",
                "audio/wav",
                "audio/x-wav",
            ]
        )

        is_audio = is_audio_mime or is_audio_magic

        if is_audio:
            # Use sniffed mime if available, else content_type, fallback to ogg
            audio_mime = sniffed_mime or (
                content_type if is_audio_mime else "audio/ogg"
            )
            transcript = await transcribe_audio(file_bytes, media_type=audio_mime)
            if transcript:
                return {
                    "extracted_text": f"[Voice Transcription]: {transcript}",
                    "media_type": "audio",
                    "document_type": "audio",
                }
            return {
                "extracted_text": "",
                "media_type": "audio",
                "document_type": "audio",
            }

        # Handle as document
        result = await process_document(file_bytes)

        if isinstance(result, dict) and "error" in result:
            return {
                "extracted_text": "",
                "media_type": "document",
                "document_type": "unknown",
                "error": result.get("error", "Unknown error"),
            }

        extracted_data = {}
        document_type = "unknown"

        if hasattr(result, "model_dump"):
            extracted_data = result.model_dump(exclude_none=True)
            raw_doc_type = result.__class__.__name__.replace("Extracted", "").replace(
                "Data", ""
            )
            # Map to contracted values: CDL | Passport | unknown
            if raw_doc_type in ["CDL", "Passport"]:
                document_type = raw_doc_type
            else:
                document_type = "unknown"
        elif isinstance(result, dict):
            extracted_data = result

        extracted_text = ", ".join(
            [
                f"{k}: {v}"
                for k, v in extracted_data.items()
                if v is not None
                and k != "confidence_score"
                and str(k).find("confidence") == -1
            ]
        )

        return {
            "extracted_text": f"I have uploaded a document. Extracted data: {extracted_text}",
            "media_type": "document",
            "document_type": document_type,
        }

    except Exception:
        logger.exception("process_media_failed")
        return {
            "extracted_text": "",
            "media_type": "unknown",
            "document_type": "unknown",
            "error": "Processing failed",
        }


# --- Chat Agent & Telegram ---


class TelegramLinkRequest(BaseModel):
    telegram_chat_id: int
    telegram_username: str | None = None


@router.post("/apply/{token}/chat")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def chat_with_agent(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    message: str = Form(...),
    channel: str = Form(default="web"),
    files: list[UploadFile] = File(default=[]),
) -> Any:
    """Chat with the Application Agent."""
    result = await db.exec(select(Driver).where(Driver.application_token == token))
    driver = result.one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    if driver.application_status in {
        ApplicationStatus.submitted,
        ApplicationStatus.approved,
    }:
        raise HTTPException(status_code=400, detail="Application already submitted")

    # Lazy-import agent and doc processor AFTER validation so that
    # early-exit paths (404/410/400) don't trigger agent configuration
    # (which requires API keys that may not be set in CI).
    from fleetmule_core.services.agents.application_agent import application_agent
    from fleetmule_core.services.docs.documents import process_document

    if driver.application_status in {None, ApplicationStatus.not_started}:
        driver.application_status = ApplicationStatus.in_progress
        await driver.save(db)

    final_message = message
    display_message = message
    if files:
        for f in files:
            filename = sanitize_filename(f.filename or "", fallback="document")
            file_bytes = await f.read()
            if len(file_bytes) > MAX_CHAT_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{filename}' too large (max 10 MB)",
                )
            res = await process_document(file_bytes)

            extracted_data = {}
            if hasattr(res, "model_dump"):
                extracted_data = res.model_dump(exclude_none=True)
            elif isinstance(res, dict) and "error" not in res:
                extracted_data = res

            extracted_text = ", ".join(
                [
                    f"{k}: {v}"
                    for k, v in extracted_data.items()
                    if v is not None
                    and k != "confidence_score"
                    and str(k).find("confidence") == -1
                ]
            )
            final_message = (
                f"[Attached file: {filename}. Extracted data: {extracted_text}]\n"
                f"{final_message}"
            )
            if display_message.strip():
                display_message = f"{display_message}\n[Attached file: {filename}]"
            else:
                display_message = f"[Attached file: {filename}]"

    response_text, app = await application_agent.process_message(
        driver.id, final_message, db, display_message=display_message
    )

    # Convert to DriverApplicationRead equivalent
    return {
        "response": response_text,
        "application": _build_app_response(driver, app),
    }


# ``DriverApplication.telegram_chat_id`` — not the ``users`` column of the same
# name — is written here and read back by nothing.  The route that traded a
# chat id for the application token was removed: this one is authorised by the
# token, which the caller has to hold already, while the read side was
# authorised by the chat id, which is a small integer that appears in bot logs
# and webhook payloads and is known to everyone in the chat.  Anything that
# needs to resolve a chat has to carry a credential of its own — do not add a
# lookup keyed on the chat id alone.
@router.post("/apply/{token}/telegram/link")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def link_telegram_account(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    body: TelegramLinkRequest,
) -> Any:
    """Link a Telegram chat to a driver application."""

    result = await db.exec(select(Driver).where(Driver.application_token == token))
    driver = result.one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    app = await driver.get_application(db)

    app.telegram_chat_id = body.telegram_chat_id
    try:
        await app.save(db)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=409,
            detail="This Telegram account is already linked to another application",
        ) from None

    return {
        "driver_name": f"{driver.first_name} {driver.last_name}",
    }


@router.get("/apply/{token}/consents/export-pdf")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def export_public_consent_pdf(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    consent_type: ConsentType = Query(..., description="Consent form type to export"),
) -> StreamingResponse:
    """Download a signed consent PDF via application token.

    Only available after the specific consent has been signed.
    """
    from io import BytesIO

    from fleetmule_core.services.docs.pdf import pdf_service

    result = await db.exec(
        select(Driver)
        .where(Driver.application_token == token)
        .options(selectinload(Driver.client))
    )
    driver = result.one_or_none()

    if not driver:
        raise HTTPException(status_code=404, detail="Application not found")

    if driver.status in {DriverStatus.terminated, DriverStatus.inactive}:
        raise HTTPException(status_code=410, detail="Application link expired")

    # Check token expiry
    if _token_is_expired(driver.application_token_expires_at):
        raise HTTPException(status_code=410, detail="Application link has expired")

    app = await driver.get_application(db)

    consent_field_map = {
        ConsentType.fcra: "fcra_consent",
        ConsentType.psp: "psp_consent",
        ConsentType.clearinghouse: "clearinghouse_consent",
        ConsentType.drug_alcohol: "drug_alcohol_consent",
        ConsentType.mvr_release: "mvr_release_consent",
        ConsentType.license_compliance: "license_compliance_consent",
        ConsentType.other_compensated_work: "other_compensated_work_consent",
        ConsentType.investigation_release: "investigation_release_consent",
        ConsentType.drug_alcohol_policy_receipt: "drug_alcohol_policy_receipt",
        ConsentType.sms_consent: "sms_consent",
    }

    if consent_type != ConsentType.all:
        field = consent_field_map[consent_type]
        if not getattr(app, field):
            raise HTTPException(
                status_code=400,
                detail=f"Consent '{consent_type.value}' has not been signed yet.",
            )
    else:
        any_signed = any(getattr(app, f) for f in consent_field_map.values())
        if not any_signed:
            raise HTTPException(
                status_code=400,
                detail="No consents have been signed yet.",
            )

    driver_name = f"{driver.first_name} {driver.last_name}"
    signature_name = app.signature_name or driver_name
    signature_data = app.signature_data
    signed_date = (
        app.submitted_at.strftime("%Y-%m-%d")
        if app.submitted_at
        else datetime.now(UTC).strftime("%Y-%m-%d")
    )
    ssn = app.ssn_decrypted
    license_number = driver.license_number
    license_state = driver.license_state
    company_name = driver.client.name if driver.client else None
    license_expiration = (
        app.license_expiration.strftime("%Y-%m-%d") if app.license_expiration else None
    )

    if consent_type == ConsentType.fcra:
        pdf_bytes = pdf_service.generate_fcra_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
        )
        label = "fcra_consent"
    elif consent_type == ConsentType.psp:
        pdf_bytes = pdf_service.generate_psp_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            company_name=company_name,
        )
        label = "psp_consent"
    elif consent_type == ConsentType.clearinghouse:
        pdf_bytes = pdf_service.generate_clearinghouse_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            license_number=license_number,
            license_state=license_state,
        )
        label = "clearinghouse_consent"
    elif consent_type == ConsentType.drug_alcohol:
        pdf_bytes = pdf_service.generate_drug_alcohol_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
        )
        label = "drug_alcohol_consent"
    elif consent_type == ConsentType.mvr_release:
        pdf_bytes = pdf_service.generate_mvr_release_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            company_name=company_name,
            license_number=license_number,
            license_state=license_state,
        )
        label = "mvr_release_consent"
    elif consent_type == ConsentType.license_compliance:
        pdf_bytes = pdf_service.generate_license_compliance_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            license_number=license_number,
            license_state=license_state,
            license_expiration=license_expiration,
        )
        label = "license_compliance_consent"
    elif consent_type == ConsentType.other_compensated_work:
        pdf_bytes = pdf_service.generate_other_compensated_work_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "other_compensated_work_consent"
    elif consent_type == ConsentType.investigation_release:
        pdf_bytes = pdf_service.generate_investigation_release_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "investigation_release_consent"
    elif consent_type == ConsentType.drug_alcohol_policy_receipt:
        pdf_bytes = pdf_service.generate_drug_alcohol_policy_receipt_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "drug_alcohol_policy_receipt"
    elif consent_type == ConsentType.sms_consent:
        pdf_bytes = pdf_service.generate_sms_consent_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
        )
        label = "sms_consent"
    else:  # all
        pdf_bytes = pdf_service.generate_all_consents_pdf(
            driver_name=driver_name,
            signature_name=signature_name,
            signature_data=signature_data,
            signed_date=signed_date,
            ssn=ssn,
            license_number=license_number,
            license_state=license_state,
            company_name=company_name,
            license_expiration=license_expiration,
        )
        label = "all_consents"

    from src.utils.filename import sanitize_filename

    safe_name = driver_name.replace(" ", "_")
    filename = sanitize_filename(f"{safe_name}_{label}.pdf")

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/apply/{token}/application/export-pdf")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def export_public_application_pdf(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> StreamingResponse:
    """Download the submitted driver application as a PDF via application token.

    Only available after the application has been submitted.
    """
    from io import BytesIO

    from fleetmule_core.services.docs.pdf import pdf_service

    driver = await _get_driver_by_token(db, token)

    app = await driver.get_application(db)
    await db.refresh(app, ["driving_experience"])

    if app.submitted_at is None:
        raise HTTPException(
            status_code=400,
            detail="Application has not been submitted yet.",
        )

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["client_name"] = driver.client.name if driver.client else ""
    if driver.client:
        res["client_address"] = build_client_full_address(driver.client)
        res["client_phone"] = driver.client.phone
        res["client_email"] = None
    res["ssn_decrypted"] = app.ssn_decrypted
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]

    driver_name = f"{driver.first_name} {driver.last_name}"
    pdf_bytes = pdf_service.generate_application_pdf(
        app_data=res, driver_name=driver_name
    )

    from src.utils.filename import sanitize_filename

    safe_name = driver_name.replace(" ", "_")
    filename = sanitize_filename(f"{safe_name}_application.pdf")

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/apply/{token}/document-request")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def get_document_request(
    request: Request,
    token: str,
    db: AsyncSessionDep,
) -> dict:
    """What the carrier asked this driver to upload, for the upload page.

    The union of the types across the driver's usable requests (completed ones
    included, so a finished request reads as all in rather than as a dead
    link), first spelling kept, each marked ``uploaded`` once a document of
    that type was filed for the driver after the request that asked for it.
    Carries no document ids, names or contents: for a hired driver those are
    the compliance file.
    """
    driver = await _get_driver_by_token(db, token)
    _refuse_closed_record(driver)
    requests = await _usable_document_requests(db, driver)
    if not requests:
        raise HTTPException(status_code=404, detail="No open document request")

    uploads = await _uploads_since(
        db, driver.client_id, driver.id, min(r.created_at for r in requests)
    )
    seen: dict[str, dict] = {}
    for req in requests:
        done = _uploaded_keys(req.created_at, uploads)
        for doc_type in canonical_request_types(req.document_types):
            key = request_type_key(doc_type)
            entry = seen.get(key)
            if entry is None:
                seen[key] = {"document_type": doc_type, "uploaded": key in done}
            else:
                # Asked twice: outstanding until the later ask is answered too.
                entry["uploaded"] = entry["uploaded"] and key in done

    carrier = await db.get(Carrier, driver.client_id)
    expires = [r.expires_at for r in requests if r.expires_at is not None]
    return {
        "carrier_name": carrier.name if carrier else None,
        "driver_first_name": driver.first_name,
        "document_types": list(seen.values()),
        "expires_at": max(expires).isoformat() if expires else None,
    }


@router.get("/apply/{token}/documents")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_AUTOSAVE)
async def list_application_documents(
    request: Request,
    token: str,
    db: AsyncSessionDep,
) -> list[dict]:
    """List documents attached to an application."""
    driver = await _get_driver_by_token(db, token)
    if not _application_documents_open(driver):
        return []
    result = await db.execute(
        select(EntityDocument)
        .where(
            EntityDocument.client_id == driver.client_id,
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == driver.id,
        )
        .options(selectinload(EntityDocument.files))
        .order_by(EntityDocument.created_at.desc())
    )
    docs = result.scalars().all()
    return [
        {
            "id": d.id,
            "document_type": d.document_type,
            "notes": d.notes,
            "status": d.status,
            "created_at": d.created_at.isoformat(),
            "filename": d.files[0].filename if d.files else None,
        }
        for d in docs
    ]


async def _store_application_document(
    db: AsyncSession,
    driver: Driver,
    file_content: bytes,
    filename: str,
    content_type: str,
    document_type: str,
    extracted_data: dict | None = None,
) -> EntityDocument:
    """Persist an applicant-uploaded file to S3 and record it as a candidate
    document. Returns the created EntityDocument (with its file)."""
    # Translate the application form's short codes (mvr/psp/clearinghouse_query)
    # and a document request's single-slot ids (medical_card, w9, …) into the
    # canonical required-document type names so the file lands in its proper
    # tab on the driver profile instead of "Other". Unknown values (e.g.
    # "other") pass through unchanged.
    document_type = filed_type(document_type)

    safe_filename = sanitize_filename(filename or "upload")
    safe_doc_type = re.sub(r"[^\w-]", "_", document_type.strip().lower())
    # Unique path segment so re-uploads (same doc_type + filename) don't
    # overwrite a prior applicant document's S3 object — each call inserts a
    # new EntityDocument row, so a shared key would corrupt the earlier row.
    s3_key = (
        f"clients/{driver.client_id}/driver/{driver.id}"
        f"/{safe_doc_type}/{uuid4().hex}/{safe_filename}"
    )

    # Markup is stored as inert text carrying an attachment disposition, so an
    # applicant cannot get a URL that renders their own HTML in a reviewer's
    # browser (see ``storage_headers``).
    from src.utils.filenames import storage_headers

    storage_type, storage_disposition = storage_headers(content_type)

    s3 = get_s3_service()
    if not s3.upload_file(
        file_content=file_content,
        object_name=s3_key,
        content_type=storage_type,
        content_disposition=storage_disposition,
    ):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="File upload failed",
        )

    doc = EntityDocument(
        client_id=driver.client_id,
        entity_type=EntityType.driver,
        entity_id=driver.id,
        document_type=document_type,
        status=DocumentStatus.pending_review,
        extracted_data=extracted_data,
    )
    await doc.save(db)

    doc_file = EntityDocumentFile(
        document_id=doc.id,
        s3_key=s3_key,
        filename=safe_filename,
        mime_type=content_type,
        size_bytes=len(file_content),
        is_primary=True,
        uploaded_by_id=None,  # unauthenticated applicant
    )
    await doc_file.save(db)
    return doc


@router.post("/apply/{token}/documents", status_code=201)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def upload_application_document(
    request: Request,
    token: str,
    db: AsyncSessionDep,
    file: UploadFile = File(...),
    document_type: str = Form("other"),
) -> dict:
    """Upload a document for an application, or one a document request asked for.

    Open while the record is a candidate (any type), or while it has a usable
    document request (only the types requested, else 422); otherwise 410. An
    archived or merged record's link is closed either way. An upload of a
    requested type tells whoever asked, and completes each request whose
    every type is now in.
    """
    driver = await _get_driver_by_token(db, token)
    open_requests = await _document_upload_gate(db, driver, [document_type])

    MAX_BYTES = 25 * 1024 * 1024  # 25 MB
    file_content = await file.read()
    if len(file_content) > MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File too large (max 25 MB)",
        )

    from src.utils.filenames import resolve_content_type

    content_type = resolve_content_type(
        file_content, file.content_type or "application/octet-stream", file.filename
    )

    doc = await _store_application_document(
        db,
        driver,
        file_content,
        file.filename or "upload",
        content_type,
        document_type,
    )
    result = {
        "id": doc.id,
        "document_type": doc.document_type,
        "filename": sanitize_filename(file.filename or "upload"),
        "size_bytes": len(file_content),
    }
    await _settle_document_requests(db, driver, open_requests, [doc])
    return result


# Endorsement letter codes (as printed on a CDL) → the human-readable labels the
# application form's endorsement checkboxes use. Codes not listed here are dropped.
_CDL_ENDORSEMENT_LABELS: dict[str, list[str]] = {
    "H": ["HazMat"],
    "N": ["Tanker"],
    "T": ["Doubles/Triples"],
    "P": ["Passenger"],
    "S": ["School Bus"],
    "X": ["HazMat", "Tanker"],  # combined tank vehicle + hazmat
}


# This is the driver portal's own copy of fleetmule-core's
# ``docs.field_mapping.map_cdl_to_fields``, and the two now differ: ENG-845 gave
# ``ExtractedCDLData`` the holder's address (AAMVA field 8) and mapped it there,
# not here. Deliberate rather than missed — reading ``cdl.address_street`` at a
# fleetmule-core pin that predates those fields is an AttributeError inside this
# live handler, so carrying it would mean a compatibility shim on the portal's
# upload path for a prefill that only starts working once the pin moves. The
# portal keeps asking for the address on the form until its own ticket.
def _map_cdl_to_fields(cdl: "ExtractedCDLData") -> dict[str, Any]:
    """Map extracted CDL data to DriverApplication field names (review payload)."""
    fields: dict[str, Any] = {}
    if cdl.first_name:
        fields["first_name"] = cdl.first_name
    if cdl.middle_name:
        fields["middle_name"] = cdl.middle_name
    if cdl.last_name:
        fields["last_name"] = cdl.last_name
    if cdl.date_of_birth:
        fields["date_of_birth"] = cdl.date_of_birth.isoformat()
    if cdl.license_number:
        fields["license_number"] = cdl.license_number
    if cdl.state:
        fields["license_state"] = cdl.state
    if cdl.cdl_class:
        fields["license_class"] = cdl.cdl_class
    if cdl.expiration_date:
        fields["license_expiration"] = cdl.expiration_date.isoformat()

    labels: list[str] = []
    for code in cdl.endorsements or []:
        for label in _CDL_ENDORSEMENT_LABELS.get(code.strip().upper(), []):
            if label not in labels:
                labels.append(label)
    if labels:
        fields["endorsements"] = ",".join(labels)

    # The presence of a CDL implies a commercial license.
    fields["is_commercial_license"] = True
    return fields


def _map_medical_card_to_fields(med: "ExtractedMedicalCardData") -> dict[str, Any]:
    """Map extracted Medical Card data to DriverApplication field names."""
    fields: dict[str, Any] = {}
    if med.expiration_date:
        fields["dot_medical_expiration"] = med.expiration_date.isoformat()
    if med.examiner_name:
        fields["medical_examiner_name"] = med.examiner_name
    if med.date_of_birth:
        fields["date_of_birth"] = med.date_of_birth.isoformat()
    return fields


@router.post("/apply/{token}/scan/{doc_kind}", status_code=201)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def scan_application_document(
    request: Request,
    token: str,
    doc_kind: str,
    db: AsyncSessionDep,
    file: UploadFile = File(..., description="CDL/Medical Card image or PDF"),
    back: UploadFile | None = File(None, description="Back of CDL (optional)"),
) -> ApplicationScanResult:
    """Upload a CDL or Medical Card, store it as a candidate document, and
    extract its data so the applicant can review and apply it to the form.

    The extracted ``fields`` are NOT saved to the application — the frontend
    pre-fills them for the applicant to confirm.
    """
    driver = await _get_driver_by_token(db, token)

    if doc_kind not in ("cdl", "medical_card"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="doc_kind must be 'cdl' or 'medical_card'",
        )

    # The upload route's gate, before any storage write or paid extraction:
    # these are the types this scan files.
    if doc_kind == "cdl":
        scan_types = [CDL_FRONT_DOC_TYPE]
        if back is not None and back.size != 0:
            scan_types.append(CDL_BACK_DOC_TYPE)
    else:
        scan_types = [MEDICAL_CARD_DOC_TYPE]
    open_requests = await _document_upload_gate(db, driver, scan_types)

    from fleetmule_core.services.docs.documents import (
        coerce_html_to_pdf,
        detect_document_type,
        extract_cdl_data,
        extract_medical_card_data,
        preprocess_image,
    )

    from src.utils.filenames import resolve_content_type

    MAX_SCAN_BYTES = 10 * 1024 * 1024  # 10 MB
    front_bytes = await file.read()
    if not front_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(front_bytes) > MAX_SCAN_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File too large (max 10 MB)",
        )
    content_type = resolve_content_type(
        front_bytes, file.content_type or "application/octet-stream", file.filename
    )

    # Vision extraction reads PDFs and images only, so an HTML upload (a state
    # portal print-out saved as ``.html``) is sanitized and rendered to PDF
    # first — otherwise ``preprocess_image`` raises and the request 500s.
    processed_front = preprocess_image(
        await coerce_html_to_pdf(front_bytes, content_type)
    )
    doc_validation = await detect_document_type(processed_front)
    quality_issues = list(doc_validation.quality_issues)

    # Document type strings must match the canonical required-document names
    # (fleetmule_core.constants.required_documents) so the documents tab files
    # them under the right slot instead of "Other".
    back_bytes: bytes | None = None
    back_content_type: str | None = None

    if doc_kind == "cdl":
        front_doc_type = CDL_FRONT_DOC_TYPE
        extracted = await extract_cdl_data(processed_front)
        if back is not None:
            raw_back = await back.read()
            if len(raw_back) > MAX_SCAN_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="File too large (max 10 MB)",
                )
            if raw_back:
                back_bytes = raw_back
                back_content_type = resolve_content_type(
                    raw_back,
                    back.content_type or "application/octet-stream",
                    back.filename,
                )
                processed_back = preprocess_image(
                    await coerce_html_to_pdf(raw_back, back_content_type)
                )
                back_validation = await detect_document_type(processed_back)
                quality_issues.extend(back_validation.quality_issues)
                try:
                    back_data = await extract_cdl_data(processed_back)
                    if back_data.endorsements:
                        merged = set(extracted.endorsements) | set(
                            back_data.endorsements
                        )
                        extracted.endorsements = sorted(merged)
                    for attr in (
                        "first_name",
                        "middle_name",
                        "last_name",
                        "date_of_birth",
                        "license_number",
                        "state",
                        "expiration_date",
                        "cdl_class",
                    ):
                        if not getattr(extracted, attr) and getattr(back_data, attr):
                            setattr(extracted, attr, getattr(back_data, attr))
                except Exception:
                    logger.warning("cdl_back_extraction_failed", exc_info=True)
        mapped = _map_cdl_to_fields(extracted)
    else:
        front_doc_type = MEDICAL_CARD_DOC_TYPE
        extracted = await extract_medical_card_data(processed_front)
        mapped = _map_medical_card_to_fields(extracted)

    doc = await _store_application_document(
        db,
        driver,
        front_bytes,
        file.filename or f"{doc_kind}_front.jpg",
        content_type,
        front_doc_type,
        extracted_data=extracted.model_dump(mode="json", exclude_none=True),
    )

    stored = [doc]
    if back_bytes is not None:
        stored.append(
            await _store_application_document(
                db,
                driver,
                back_bytes,
                (back.filename if back else None) or "cdl_back.jpg",
                back_content_type or "application/octet-stream",
                CDL_BACK_DOC_TYPE,
            )
        )

    result = ApplicationScanResult(
        document_id=doc.id,
        document_type=front_doc_type,
        confidence_score=extracted.confidence_score,
        quality_issues=quality_issues,
        fields=mapped,
    )
    await _settle_document_requests(db, driver, open_requests, stored)
    return result


@router.delete("/apply/{token}/documents/{document_id}")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def delete_application_document(
    request: Request,
    token: str,
    document_id: int,
    db: AsyncSessionDep,
) -> dict:
    """Delete a document from an application.

    Only one the applicant uploaded and nobody has reviewed: the record's
    other documents are the carrier's (screening reports, signed forms, a
    returning driver's file), and an application link is not a login.
    """
    driver = await _get_driver_by_token(db, token)
    doc = (
        await db.execute(
            select(EntityDocument)
            .where(EntityDocument.id == document_id)
            .options(selectinload(EntityDocument.files))
        )
    ).scalar_one_or_none()
    if (
        not doc
        or not _application_documents_open(driver)
        or doc.entity_type != EntityType.driver
        or doc.entity_id != driver.id
        or doc.client_id != driver.client_id
        or doc.status != DocumentStatus.pending_review
        or any(f.uploaded_by_id is not None for f in doc.files)
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    await doc.delete(db)
    return {"status": "ok"}
