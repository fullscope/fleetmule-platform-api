import asyncio
import secrets
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import func
from sqlalchemy import update as sa_update
from sqlmodel import or_, select
from starlette.responses import JSONResponse, StreamingResponse

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    require_permission,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.db.models.candidate import CandidateActivity
from src.db.models.client import Activity
from src.db.models.document import EntityDocument, EntityType
from src.db.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    ClearinghouseQueryType,
    ClearinghouseResult,
    ClearinghouseStatus,
    ClearinghouseSubmissionStatus,
    Driver,
    LifecycleStage,
)
from src.db.models.driver_application import (
    Accident,
    AddressHistory,
    DrivingExperience,
    EmploymentHistory,
    UnemploymentPeriod,
    Violation,
)
from src.db.models.rbac import PERMISSIONS
from src.schemas.candidate import (
    CandidateDetailRead,
    CdlReviewUpdate,
    ClearinghouseQueryRequest,
    ClearinghouseTaskStatusResponse,
    DrugTestResultRequest,
    DrugTestScheduleRequest,
    HiringFlagCreate,
    HiringFlagRead,
    MarkStepCompleteRequest,
    OrientationResultRequest,
    OrientationScheduleRequest,
    RoadTestResultRequest,
    RoadTestScheduleRequest,
    SendApplicationRequest,
    SendApplicationResponse,
    SendConsentsRequest,
    SendConsentsResponse,
    SendSmsRequest,
    StageUpdate,
    VerificationResult,
)
from src.schemas.driver import (
    CDLScanResult,
    DriverCreate,
    DriverRead,
    DriverUpdate,
)
from src.schemas.driver_application import (
    AccidentCreate,
    AddressHistoryCreate,
    DriverApplicationRead,
    DriverApplicationUpdate,
    DrivingExperienceCreate,
    EmploymentHistoryCreate,
    UnemploymentPeriodCreate,
    ViolationCreate,
)
from src.services.email_service import get_email_service
from src.services.sms_service import (
    SmsAuthenticationError,
    SmsDeliveryError,
    SmsInvalidNumberError,
    SmsNotConfiguredError,
    get_sms_service,
)
from src.settings.settings import get_settings
from src.utils.address import build_client_full_address

settings = get_settings()
email_service = get_email_service()

router = APIRouter()
internal_router = APIRouter()
logger = structlog.get_logger(__name__)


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
    all = "all"


class CollectionName(StrEnum):
    employment = "employment"
    address_history = "address-history"
    violations = "violations"
    accidents = "accidents"
    unemployment = "unemployment"
    driving_experience = "driving-experience"


COLLECTION_MAP = {
    CollectionName.employment: (
        EmploymentHistory,
        EmploymentHistoryCreate,
        "employment_history",
    ),
    CollectionName.address_history: (
        AddressHistory,
        AddressHistoryCreate,
        "address_history",
    ),
    CollectionName.violations: (Violation, ViolationCreate, "violations"),
    CollectionName.accidents: (Accident, AccidentCreate, "accidents"),
    CollectionName.unemployment: (
        UnemploymentPeriod,
        UnemploymentPeriodCreate,
        "unemployment_periods",
    ),
    CollectionName.driving_experience: (
        DrivingExperience,
        DrivingExperienceCreate,
        "driving_experience",
    ),
}


def format_remaining_time(seconds: int) -> str:
    """Format remaining seconds into readable format showing only the highest unit."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours > 0:
        return f"{hours} hour{'s' if hours > 1 else ''}"
    elif minutes > 0:
        return f"{minutes} minute{'s' if minutes > 1 else ''}"
    else:
        return f"{secs} second{'s' if secs > 1 else ''}"


@router.get("/", response_model=FleetPage[DriverRead])
async def list_candidates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    stage: str | None = None,
    status_filter: str | None = None,
    search: str | None = None,
    archived_only: bool = False,
) -> Any:
    """List candidates for a client with pagination and sorting.

    By default only non-archived candidates in hiring lifecycle stages are returned.
    Pass ``archived_only=true`` to return only archived candidates (all stages).
    """
    stmt = select(Driver).where(Driver.client_id == client.id)

    if archived_only:
        stmt = stmt.where(Driver.archived_at.is_not(None))
    else:
        stmt = stmt.where(Driver.archived_at.is_(None)).where(
            Driver.lifecycle_stage.in_(
                [
                    LifecycleStage.lead,
                    LifecycleStage.screening,
                    LifecycleStage.background_check,
                    LifecycleStage.offer,
                    LifecycleStage.onboarding,
                ]
            )
        )

    if stage and not archived_only:
        stmt = stmt.where(Driver.lifecycle_stage == stage)
    if status_filter:
        stmt = stmt.where(Driver.status == status_filter.lower())
    if search:
        pattern = f"%{search}%"
        full_name = func.concat(Driver.first_name, " ", Driver.last_name)
        stmt = stmt.where(
            or_(
                Driver.first_name.ilike(pattern),
                Driver.last_name.ilike(pattern),
                full_name.ilike(pattern),
                Driver.email.ilike(pattern),
            )
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Driver.created_at,
            "first_name": Driver.first_name,
            "last_name": Driver.last_name,
            "lifecycle_stage": Driver.lifecycle_stage,
        },
        default_column=Driver.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=DriverRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def create_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate_in: DriverCreate,
    client: ClientDep,
) -> Any:
    """Create a new candidate."""
    candidate = Driver(client_id=client.id, **candidate_in.model_dump())
    await candidate.save(db)

    # Log activity
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="created",  # TODO: later: make enum in CandidateActivity model column later, so far this is ok
        description=f"Candidate created by {current_user.first_name}",
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.get("/{candidate_id}", response_model=CandidateDetailRead)
async def get_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Get candidate detail."""
    stmt = (
        select(CandidateActivity)
        .where(CandidateActivity.driver_id == candidate.id)
        .order_by(CandidateActivity.created_at.desc())
    )
    result = await db.execute(stmt)
    activities = result.scalars().all()

    # Create response object
    detail = CandidateDetailRead.model_validate(candidate)
    detail.activities = activities
    return detail


@router.patch(
    "/{candidate_id}",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def update_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate_in: DriverUpdate,
    candidate: DriverDep,
) -> Any:
    """Update a candidate."""
    update_data = candidate_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(candidate, field, value)

    await candidate.save(db)
    return candidate


@router.delete(
    "/{candidate_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def archive_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> None:
    """
    Soft-delete: sets ``archived_at = utcnow()``.
    """
    candidate.archived_at = datetime.now(UTC)
    await candidate.save(db)


@router.post(
    "/{candidate_id}/restore",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def restore_candidate(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate_id: int,
) -> Any:
    """Restore an archived candidate by clearing ``archived_at`` and ``archived_reason``."""
    candidate = await Driver.find(db, candidate_id)
    if candidate is None or candidate.client_id != client.id:
        raise HTTPException(status_code=404, detail="Candidate not found")

    if candidate.archived_at is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Candidate is not archived",
        )

    candidate.archived_at = None
    candidate.archived_reason = None
    await candidate.save(db)
    return candidate


@router.post(
    "/{candidate_id}/advance",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def advance_stage(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    stage_in: StageUpdate,
    candidate: DriverDep,
) -> Any:
    """Advance candidate to next stage (with gating checks)."""
    # TODO: Implement gating logic (check required documents/checklists)
    # For now, just advance

    old_stage = candidate.lifecycle_stage
    candidate.lifecycle_stage = stage_in.stage
    await candidate.save(db)

    # Log activity
    candidate_activity = CandidateActivity(
        driver_id=candidate.id,
        type="stage_change",
        description=f"Stage changed from <b>{old_stage.value.title()}</b> to <b>{stage_in.stage.value.title()}</b>",
        metadata_={"notes": stage_in.notes},
        actor_id=str(current_user.id),
    )
    await candidate_activity.save(db)

    if stage_in.stage in {LifecycleStage.active, LifecycleStage.inactive}:
        activity = Activity(
            client_id=candidate.client_id,
            type="driver_stage_change",
            text=f"Stage changed from <b>{old_stage.value.title()}</b> to <b>{stage_in.stage.value.title()}</b>",
            metadata_={"notes": stage_in.notes},
            actor_id=str(current_user.id),
        )
        await activity.save(db)

    # Migrate documents from candidate entity_type to driver entity_type
    if stage_in.stage == LifecycleStage.active:
        await db.execute(
            sa_update(EntityDocument)
            .where(EntityDocument.entity_type == EntityType.candidate)
            .where(EntityDocument.entity_id == candidate.id)
            .where(EntityDocument.client_id == candidate.client_id)
            .values(entity_type=EntityType.driver)
        )
        await db.commit()

    return candidate


@router.post(
    "/{candidate_id}/send-application",
    response_model=SendApplicationResponse,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def send_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    background_tasks: BackgroundTasks,
    body: SendApplicationRequest | None = None,
) -> Any:
    """Send application link to candidate via email and/or SMS."""
    send_email = body.send_email if body else True
    send_sms = body.send_sms if body else False

    if send_email and not candidate.email:
        raise HTTPException(status_code=400, detail="Candidate email is missing")

    if send_sms and not candidate.phone:
        raise HTTPException(status_code=400, detail="Candidate phone number is missing")

    if not send_email and not send_sms:
        raise HTTPException(
            status_code=400,
            detail="At least one delivery channel (email or SMS) must be enabled",
        )

    if not candidate.application_token:
        candidate.application_token = secrets.token_urlsafe(32)
        await candidate.save(db)

    # Check if application link was sent recently (within last 2 minutes)
    if candidate.application_link_last_sent_at:
        time_since_last_send = datetime.now(
            UTC
        ) - candidate.application_link_last_sent_at.replace(tzinfo=UTC)
        if time_since_last_send.total_seconds() < 120:  # 2 minutes
            remaining_seconds = int(120 - time_since_last_send.total_seconds())
            formatted_time = format_remaining_time(remaining_seconds)
            raise HTTPException(
                status_code=429,
                detail={
                    "error_message": f"Please wait {formatted_time} before sending another application link.",
                },
            )

    channels: list[str] = []
    warnings: list[str] = []

    # Send email if requested
    if send_email:
        try:
            email_service.send_application_link(candidate, client.name)
            channels.append("email")
        except Exception:
            warnings.append("Failed to send email")

    # Send SMS if requested
    if send_sms:
        application_link = (
            f"{settings.FRONTEND_BASE_URL}/apply/{candidate.application_token}"
        )
        sms_service = get_sms_service()
        if sms_service.is_configured():
            background_tasks.add_task(
                sms_service.send_hiring_sms,
                candidate,
                "application_link",
                {
                    "candidateName": f"{candidate.first_name} {candidate.last_name}",
                    "clientName": client.name,
                    "applicationLink": application_link,
                },
            )
            channels.append("sms")
        else:
            warnings.append("SMS service is not configured")

    # If nothing succeeded, raise
    if not channels:
        raise HTTPException(
            status_code=502,
            detail="Failed to send application link. Please try again.",
        )

    if candidate.application_status is None:
        candidate.application_status = ApplicationStatus.not_started

    candidate.application_link_last_sent_at = datetime.now(UTC)
    candidate.application_link_sent_count = (
        candidate.application_link_sent_count or 0
    ) + 1

    # Log activity with channel info
    channel_label = " & ".join(channels)
    candidate.application_link_last_sent_via = channel_label
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_link_sent",
        description=f"Application link sent via {channel_label} by {current_user.first_name} {current_user.last_name}",
        metadata_={"channels": channels},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    await candidate.save(db)

    return SendApplicationResponse(candidate=candidate, warnings=warnings)


@router.post(
    "/{candidate_id}/send-consents",
    response_model=SendConsentsResponse,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def send_consents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    background_tasks: BackgroundTasks,
    body: SendConsentsRequest | None = None,
) -> Any:
    """Send consent request to candidate via email and/or SMS."""
    send_email = body.send_email if body else True
    send_sms = body.send_sms if body else False

    if send_email and not candidate.email:
        raise HTTPException(status_code=400, detail="Candidate email is missing")

    if send_sms and not candidate.phone:
        raise HTTPException(status_code=400, detail="Candidate phone number is missing")

    if not send_email and not send_sms:
        raise HTTPException(
            status_code=400,
            detail="At least one delivery channel (email or SMS) must be enabled",
        )

    # Generate token on demand - same as send_application
    if not candidate.application_token:
        candidate.application_token = secrets.token_urlsafe(32)
        await candidate.save(db)

    # Check if consent link was sent recently (within last 2 minutes)
    if candidate.application_consent_last_sent_at:
        time_since_last_send = datetime.now(
            UTC
        ) - candidate.application_consent_last_sent_at.replace(tzinfo=UTC)
        if time_since_last_send.total_seconds() < 120:  # 2 minutes
            remaining_seconds = int(120 - time_since_last_send.total_seconds())
            formatted_time = format_remaining_time(remaining_seconds)
            raise HTTPException(
                status_code=429,
                detail={
                    "error_message": f"Please wait {formatted_time} before sending another consent request."
                },
            )

    consent_url = (
        f"{settings.FRONTEND_BASE_URL}/apply/{candidate.application_token}/consents"
    )

    channels: list[str] = []
    warnings: list[str] = []

    # Send email if requested
    if send_email:
        try:
            email_service.send_consent_request(candidate, consent_url)
            channels.append("email")
        except Exception:
            warnings.append("Failed to send email")

    # Send SMS if requested
    if send_sms:
        sms_service = get_sms_service()
        if sms_service.is_configured():
            background_tasks.add_task(
                sms_service.send_hiring_sms,
                candidate,
                "consent_link",
                {
                    "candidateName": f"{candidate.first_name} {candidate.last_name}",
                    "clientName": client.name,
                    "applicationLink": consent_url,
                },
            )
            channels.append("sms")
        else:
            warnings.append("SMS service is not configured")

    # If nothing succeeded, raise
    if not channels:
        raise HTTPException(
            status_code=502,
            detail="Failed to send consent request. Please try again.",
        )

    candidate.application_consent_status = ApplicationConsentStatus.link_sent
    candidate.application_consent_last_sent_at = datetime.now(UTC)
    candidate.application_consent_sent_count = (
        candidate.application_consent_sent_count or 0
    ) + 1

    # Log activity with channel info
    channel_label = " & ".join(channels)
    candidate.application_consent_last_sent_via = channel_label
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="consent_link_sent",
        description=f"Consent request sent via {channel_label} by {current_user.first_name} {current_user.last_name}",
        metadata_={"channels": channels},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    await candidate.save(db)

    return SendConsentsResponse(candidate=candidate, warnings=warnings)


@router.get(
    "/{candidate_id}/application",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def get_candidate_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Get full driver application data for a candidate."""

    app = await candidate.get_application(db)

    await db.refresh(app, ["driving_experience"])
    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["ssn_last_four"] = _ssn_last_four(app.ssn_decrypted)
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]

    return res


def _ssn_last_four(raw: str | None) -> str | None:
    """Return only the last 4 digits of an SSN string, or None."""
    if not raw:
        return None
    digits = "".join(c for c in raw if c.isdigit())
    return digits[-4:] if len(digits) >= 4 else None


def _build_application_response(app) -> dict:
    """Build the standard application response dict."""
    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["ssn_last_four"] = _ssn_last_four(app.ssn_decrypted)
    for _, _, rel_attr in COLLECTION_MAP.values():
        res[rel_attr] = [x.model_dump() for x in getattr(app, rel_attr)]
    return res


@router.patch(
    "/{candidate_id}/application",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def update_candidate_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: DriverApplicationUpdate,
) -> Any:
    """Update driver application fields (manager edit)."""
    app = await candidate.get_application(db)

    PROTECTED_FIELDS = {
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
        "signature_name",
        "signature_data",
        "submitted_at",
        "submission_ip",
    }

    data = body.model_dump(exclude_unset=True)
    data = {k: v for k, v in data.items() if k not in PROTECTED_FIELDS}

    if not data:
        await db.refresh(app, ["driving_experience"])
        return _build_application_response(app)

    # Build change diff for audit
    changes = {}
    for field, value in data.items():
        if field == "ssn":
            old_value = app.ssn_decrypted
            changes["ssn"] = {
                "old": "[provided]" if old_value else None,
                "new": "[provided]" if value else None,
            }
            continue  # skip the normal comparison below
        old_value = getattr(app, field, None)
        if old_value != value:
            changes[field] = {
                "old": str(old_value) if old_value is not None else None,
                "new": str(value) if value is not None else None,
            }

    # Apply changes
    for field, value in data.items():
        if field == "ssn":
            app.ssn_decrypted = value
        else:
            setattr(app, field, value)

    # Set manager modified flag
    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    # Recalculate and persist progress
    progress, _, _ = app.get_progress()
    candidate.application_progress = progress
    await candidate.save(db)

    # Log activity
    if changes:
        activity = CandidateActivity(
            driver_id=candidate.id,
            type="application_edited",
            description=f"Application edited by {current_user.first_name} {current_user.last_name} ({len(changes)} field(s) changed)",
            metadata_={"changes": changes},
            actor_id=str(current_user.id),
        )
        await activity.save(db)

    await db.refresh(app, ["driving_experience"])
    return _build_application_response(app)


@internal_router.post(
    "/{candidate_id}/application/{collection}",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def add_application_entry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    collection: CollectionName,
    body: dict = Body(...),
) -> Any:
    """Add a collection entry to the application."""
    model_cls, schema_cls, rel_attr = COLLECTION_MAP[collection]

    try:
        validated = schema_cls.model_validate(body)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e

    app = await candidate.get_application(db)
    entry = model_cls(
        driver_application_id=app.id, **validated.model_dump(exclude_none=True)
    )
    await entry.save(db)
    await db.refresh(app, [rel_attr])

    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    progress, _, _ = app.get_progress()
    candidate.application_progress = progress
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_added",
        description=f"{collection.value} entry added by {current_user.first_name} {current_user.last_name}",
        metadata_={"collection": collection.value, "entry_id": entry.id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # Auto-create PEV request for new employment entries
    if collection == CollectionName.employment:
        from src.services.pev_service import pev_service

        try:
            await pev_service.create_pev_request_for_entry(
                db=db,
                entry=entry,
                driver_id=candidate.id,
                client_id=candidate.client_id,
            )
        except Exception:
            logger.exception(
                "pev_auto_create_failed",
                entry_id=entry.id,
                driver_id=candidate.id,
            )

    await db.refresh(app, ["driving_experience"])
    return _build_application_response(app)


@internal_router.put(
    "/{candidate_id}/application/{collection}/{entry_id}",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def update_application_entry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    collection: CollectionName,
    entry_id: int,
    body: dict = Body(...),
) -> Any:
    """Update a collection entry in the application."""
    model_cls, schema_cls, rel_attr = COLLECTION_MAP[collection]

    app = await candidate.get_application(db)

    result = await db.execute(
        select(model_cls).where(
            model_cls.id == entry_id,
            model_cls.driver_application_id == app.id,
        )
    )
    entry = result.scalars().one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    try:
        validated = schema_cls.model_validate(body)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e
    entry_data = validated.model_dump(exclude_unset=True)
    for field, value in entry_data.items():
        setattr(entry, field, value)
    await entry.save(db)
    await db.refresh(app, [rel_attr])

    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    progress, _, _ = app.get_progress()
    candidate.application_progress = progress
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_updated",
        description=f"{collection.value} entry updated by {current_user.first_name} {current_user.last_name}",
        metadata_={"collection": collection.value, "entry_id": entry_id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # Sync PEV request when employer fields on an employment entry change
    if collection == CollectionName.employment:
        from src.services.pev_service import pev_service

        try:
            await pev_service.sync_pev_request_for_entry(
                db=db,
                entry=entry,
                driver_id=candidate.id,
                client_id=candidate.client_id,
            )
        except Exception:
            logger.exception(
                "pev_auto_sync_failed",
                entry_id=entry_id,
                driver_id=candidate.id,
            )

    await db.refresh(app, ["driving_experience"])
    return _build_application_response(app)


@internal_router.delete(
    "/{candidate_id}/application/{collection}/{entry_id}",
    response_model=DriverApplicationRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def delete_application_entry(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    collection: CollectionName,
    entry_id: int,
) -> Any:
    """Delete a collection entry from the application."""
    model_cls, _, rel_attr = COLLECTION_MAP[collection]

    app = await candidate.get_application(db)

    result = await db.execute(
        select(model_cls).where(
            model_cls.id == entry_id,
            model_cls.driver_application_id == app.id,
        )
    )
    entry = result.scalars().one_or_none()
    if not entry:
        raise HTTPException(status_code=404, detail="Entry not found")

    # Delete the linked pending PevRequest before removing the employment entry
    if collection == CollectionName.employment:
        from src.services.pev_service import pev_service

        try:
            await pev_service.handle_employment_entry_deletion(
                db=db,
                employment_history_id=entry.id,
            )
        except Exception:
            logger.exception(
                "pev_delete_on_entry_removal_failed",
                entry_id=entry.id,
                driver_id=candidate.id,
            )

    await db.delete(entry)
    await db.flush()
    await db.refresh(app, [rel_attr])

    app.manager_modified = True
    app.manager_modified_at = datetime.now(UTC)
    app.manager_modified_by_id = current_user.id
    await app.save(db)

    progress, _, _ = app.get_progress()
    candidate.application_progress = progress
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_entry_deleted",
        description=f"{collection.value} entry deleted by {current_user.first_name} {current_user.last_name}",
        metadata_={"collection": collection.value, "entry_id": entry_id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    await db.refresh(app, ["driving_experience"])
    return _build_application_response(app)


@internal_router.get(
    "/{candidate_id}/export-pdf",
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def export_candidate_application_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Response:
    """Generate and return a PDF of the candidate's application."""
    from src.services.pdf_service import pdf_service

    app = await candidate.get_application(db)
    await db.refresh(app, ["driving_experience"])

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["client_name"] = app.driver.client.name
    if app.driver.client:
        res["client_address"] = build_client_full_address(app.driver.client)
        res["client_phone"] = None
        res["client_email"] = None
    res["ssn_decrypted"] = app.ssn_decrypted
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]
    res["driving_experience"] = [x.model_dump() for x in app.driving_experience]

    driver_name = f"{candidate.first_name} {candidate.last_name}"
    pdf_bytes = pdf_service.generate_application_pdf(
        app_data=res, driver_name=driver_name
    )

    filename = f"Application_{candidate.first_name}_{candidate.last_name}__at_{candidate.client.name}.pdf".replace(
        " ", "_"
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@internal_router.get(
    "/{candidate_id}/consents/export-pdf",
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def export_candidate_consent_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    client: ClientDep,
    consent_type: ConsentType = Query(..., description="Consent form type to export"),
) -> StreamingResponse:
    """Generate and return a PDF of the candidate's signed consent form(s)."""
    from io import BytesIO

    from src.services.pdf_service import pdf_service

    app = await candidate.get_application(db)

    # Map consent_type to the boolean field that must be True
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
    }

    if consent_type != ConsentType.all:
        field = consent_field_map[consent_type]
        if not getattr(app, field):
            raise HTTPException(
                status_code=400,
                detail=f"Consent '{consent_type.value}' has not been signed yet.",
            )
    else:
        # For "all", require at least one consent to be signed
        any_signed = any(getattr(app, f) for f in consent_field_map.values())
        if not any_signed:
            raise HTTPException(
                status_code=400,
                detail="No consents have been signed yet.",
            )

    driver_name = f"{candidate.first_name} {candidate.last_name}"
    signature_name = app.signature_name or driver_name
    signature_data = app.signature_data
    signed_date = (
        app.submitted_at.strftime("%Y-%m-%d")
        if app.submitted_at
        else datetime.now(UTC).strftime("%Y-%m-%d")
    )
    ssn = app.ssn_decrypted
    license_number = candidate.license_number
    license_state = candidate.license_state
    license_expiration = str(app.license_expiration) if app.license_expiration else None
    company_name = client.name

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

    safe_name = driver_name.replace(" ", "_")
    filename = f"{safe_name}_{label}.pdf"

    return StreamingResponse(
        BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ──────────────────────────────────────────────
# Screening & compliance endpoints
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/run-mvr",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def run_mvr(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Initiate an MVR (Motor Vehicle Report) check."""
    if not candidate.license_number or not candidate.license_state:
        raise HTTPException(
            status_code=400,
            detail="Driver license number and state are required for MVR check",
        )

    # MVR requires FCRA + PSP consents (not full application submission)
    app = await candidate.get_application(db)
    if not app or not app.fcra_consent or not app.psp_consent:
        raise HTTPException(
            status_code=400,
            detail="FCRA and PSP consents are required before running MVR",
        )

    from src.services.mvr_service import get_mvr_service
    from src.settings.settings import get_settings as _get_settings

    mvr_service = get_mvr_service()
    if not mvr_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="MVR screening is not configured on this server",
        )

    try:
        order = await mvr_service.order_mvr(candidate, ssn=app.ssn_decrypted)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    mvr_provider = _get_settings().mvr_default_provider

    candidate.mvr_provider = mvr_provider
    candidate.mvr_applicant_id = order.applicant_id
    candidate.mvr_order_id = order.order_id
    candidate.mvr_status = "pending"
    candidate.mvr_ordered_at = datetime.now(UTC)
    candidate.mvr_completed_at = None
    candidate.mvr_report_url = None
    candidate.mvr_result = None
    await candidate.save(db)

    # Audit trail
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="mvr_check_initiated",
        description=f"MVR check initiated by {current_user.first_name} {current_user.last_name}",
        metadata_={"order_id": order.order_id, "status": "pending"},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # SMS temporarily disabled — uncomment when ready to enable
    # sms_service = get_sms_service()
    # if sms_service.is_configured() and candidate.phone:
    #     background_tasks.add_task(
    #         sms_service.send_hiring_sms,
    #         candidate,
    #         "screening_started",
    #         {
    #             "candidateName": f"{candidate.first_name} {candidate.last_name}",
    #             "clientName": client.name,
    #             "screeningType": "MVR",
    #         },
    #     )

    return candidate


@router.post(
    "/{candidate_id}/run-background-check",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def run_background_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    background_tasks: BackgroundTasks,
) -> Any:
    """Initiate a background check."""
    from src.services.checkr_service import get_checkr_service

    if not candidate.license_number or not candidate.license_state:
        raise HTTPException(
            status_code=400,
            detail="Driver license number and state are required for background check",
        )

    if candidate.application_status != ApplicationStatus.submitted:
        raise HTTPException(
            status_code=400,
            detail="Application must be submitted before running background check",
        )

    checkr_service = get_checkr_service()
    result = await checkr_service.initiate_background_check(candidate)

    candidate.checkr_candidate_id = result["candidate_id"]
    candidate.checkr_report_id = result["report_id"]
    candidate.checkr_background_status = "pending"
    candidate.checkr_ordered_at = datetime.now(UTC)
    await candidate.save(db)

    # Audit trail
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="background_check_initiated",
        description=f"Background check initiated by {current_user.first_name} {current_user.last_name}",
        metadata_={"report_id": result.get("report_id"), "status": "pending"},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # SMS temporarily disabled — uncomment when ready to enable
    # sms_service = get_sms_service()
    # if sms_service.is_configured() and candidate.phone:
    #     background_tasks.add_task(
    #         sms_service.send_hiring_sms,
    #         candidate,
    #         "screening_started",
    #         {
    #             "candidateName": f"{candidate.first_name} {candidate.last_name}",
    #             "clientName": client.name,
    #             "screeningType": "Background Check",
    #         },
    #     )

    return candidate


@router.post(
    "/{candidate_id}/run-clearinghouse-check",
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def query_clearinghouse_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: ClearinghouseQueryRequest | None = None,
) -> Any:
    """Run an FMCSA Clearinghouse check through the browser automation flow.

    Dispatches a Celery task to the dedicated clearinghouse worker queue.
    Returns 202 Accepted with a task ID that can be polled for status.
    """
    from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

    missing_fields: list[str] = []
    if not candidate.license_number or not candidate.license_state:
        missing_fields.append("license number and state")
    if not candidate.date_of_birth:
        missing_fields.append("date of birth")

    if missing_fields:
        raise HTTPException(
            status_code=400,
            detail=(
                "Driver "
                + " and ".join(missing_fields)
                + " are required for a Clearinghouse check"
            ),
        )

    # Check settings directly — the API container dispatches tasks to the
    # clearinghouse worker (which has playwright/pyotp). We only need to
    # verify that the credentials are configured, not that the browser
    # packages are installed locally.
    from src.settings.settings import get_settings

    ch_cfg = get_settings().fmcsa_clearinghouse
    if not (ch_cfg.email and ch_cfg.password and ch_cfg.totp_secret):
        raise HTTPException(
            status_code=503,
            detail="Clearinghouse check is not configured on this server",
        )

    query_type = body.query_type if body else ClearinghouseQueryType.limited

    task = run_clearinghouse_check.delay(
        driver_id=candidate.id,
        query_type=str(query_type),
        user_id=str(current_user.id),
    )

    # Mark as in-progress immediately so the UI updates
    if query_type == ClearinghouseQueryType.full:
        candidate.clearinghouse_submission_status = (
            ClearinghouseSubmissionStatus.dispatched
        )
        candidate.clearinghouse_status = ClearinghouseStatus.dispatched
    else:
        candidate.clearinghouse_limited_submission_status = (
            ClearinghouseSubmissionStatus.dispatched
        )
        candidate.clearinghouse_limited_status = ClearinghouseStatus.dispatched
    candidate.clearinghouse_queried_at = datetime.now(UTC)
    await candidate.save(db)

    return JSONResponse(
        status_code=202,
        content={
            "task_id": task.id,
            "status": ClearinghouseSubmissionStatus.dispatched.value,
            "message": f"Clearinghouse {query_type.value} check dispatched",
        },
    )


@router.get(
    "/{candidate_id}/run-clearinghouse-check/{task_id}/status",
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
    response_model=ClearinghouseTaskStatusResponse,
)
async def get_clearinghouse_check_status(
    current_user: CurrentUser,
    candidate: DriverDep,
    task_id: str,
) -> Any:
    """Poll the status of a dispatched Clearinghouse browser check task.

    Returns only the task state — fetch the candidate record for actual results.
    Task IDs are unguessable UUIDs generated by Celery.
    """
    from celery.result import AsyncResult

    result = AsyncResult(task_id)
    if result.state == "PENDING":
        return {"task_id": task_id, "status": "pending"}
    elif result.state == "STARTED":
        return {"task_id": task_id, "status": "running"}
    elif result.state == "SUCCESS":
        return {"task_id": task_id, "status": "completed"}
    elif result.state == "FAILURE":
        return {"task_id": task_id, "status": "failed", "error": str(result.result)}
    elif result.state == "RETRY":
        return {"task_id": task_id, "status": "retrying"}
    else:
        return {"task_id": task_id, "status": result.state.lower()}


@router.post(
    "/{candidate_id}/clearinghouse-retry",
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def retry_clearinghouse_check(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: ClearinghouseQueryRequest | None = None,
) -> Any:
    """Retry a failed or stale Clearinghouse check.

    Accepts retries when the driver is in a retryable state:
    - clearinghouse_submission_status or clearinghouse_limited_submission_status is ``error``
    - status is stale (``dispatched`` or ``consent_requested`` with
      clearinghouse_queried_at older than 7 days)

    Returns 202 Accepted with a new task_id.
    """
    from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

    now = datetime.now(UTC)
    stale_threshold = now - timedelta(days=7)

    full_status = candidate.clearinghouse_submission_status
    limited_status = candidate.clearinghouse_limited_submission_status
    queried_at = candidate.clearinghouse_queried_at

    # Compare tz-naively to handle both tz-aware (PostgreSQL) and
    # tz-naive (SQLite in tests) datetime values.
    stale_cutoff = stale_threshold.replace(tzinfo=None)
    queried_at_naive = (
        queried_at.replace(tzinfo=None) if queried_at is not None else None
    )

    stale = (
        (
            full_status
            in (
                ClearinghouseSubmissionStatus.dispatched,
                ClearinghouseSubmissionStatus.consent_requested,
            )
            or limited_status == ClearinghouseSubmissionStatus.dispatched
        )
        and queried_at_naive is not None
        and queried_at_naive < stale_cutoff
    )

    retryable = (
        full_status == ClearinghouseSubmissionStatus.error
        or limited_status == ClearinghouseSubmissionStatus.error
        or stale
    )

    if not retryable:
        raise HTTPException(
            status_code=409,
            detail=(
                "Clearinghouse check cannot be retried in its current state. "
                f"Full query status: {full_status}, "
                f"Limited query status: {limited_status}. "
                "Retry is only available when status is 'error' or the check "
                "has been stale for more than 7 days."
            ),
        )

    # Verify required driver fields
    missing_fields: list[str] = []
    if not candidate.license_number or not candidate.license_state:
        missing_fields.append("license number and state")
    if not candidate.date_of_birth:
        missing_fields.append("date of birth")

    if missing_fields:
        raise HTTPException(
            status_code=400,
            detail=(
                "Driver "
                + " and ".join(missing_fields)
                + " are required for a Clearinghouse check"
            ),
        )

    # Verify credentials are configured
    from src.settings.settings import get_settings

    ch_cfg = get_settings().fmcsa_clearinghouse
    if not (ch_cfg.email and ch_cfg.password and ch_cfg.totp_secret):
        raise HTTPException(
            status_code=503,
            detail="Clearinghouse check is not configured on this server",
        )

    # Determine query type — use body if provided, else fall back to last used type
    if body and body.query_type:
        query_type = body.query_type
    elif candidate.clearinghouse_query_type:
        query_type = candidate.clearinghouse_query_type
    else:
        query_type = ClearinghouseQueryType.limited

    # Reset clearinghouse fields for the appropriate query type
    if query_type == ClearinghouseQueryType.full:
        candidate.clearinghouse_submission_status = (
            ClearinghouseSubmissionStatus.dispatched
        )
        candidate.clearinghouse_status = ClearinghouseStatus.dispatched
        candidate.clearinghouse_result = None
        candidate.clearinghouse_completed_at = None
        candidate.clearinghouse_screenshot_s3_key = None
    else:
        candidate.clearinghouse_limited_submission_status = (
            ClearinghouseSubmissionStatus.dispatched
        )
        candidate.clearinghouse_limited_status = ClearinghouseStatus.dispatched
        candidate.clearinghouse_limited_result = None
        candidate.clearinghouse_limited_completed_at = None
        candidate.clearinghouse_limited_screenshot_s3_key = None

    candidate.clearinghouse_queried_at = now
    await candidate.save(db)

    task = run_clearinghouse_check.delay(
        driver_id=candidate.id,
        query_type=str(query_type),
        user_id=str(current_user.id),
    )

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="clearinghouse_retried",
        description=(
            f"Clearinghouse {query_type.value} check retried by "
            f"{current_user.first_name} {current_user.last_name}"
        ),
        metadata_={"query_type": str(query_type), "task_id": task.id},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    logger.info(
        "clearinghouse_check_retried",
        driver_id=candidate.id,
        query_type=str(query_type),
        task_id=task.id,
        user_id=current_user.id,
    )

    return JSONResponse(
        status_code=202,
        content={
            "task_id": task.id,
            "status": ClearinghouseSubmissionStatus.dispatched.value,
            "message": f"Clearinghouse {query_type.value} check retry dispatched",
        },
    )


# ──────────────────────────────────────────────
# Verification status GET endpoints
# ──────────────────────────────────────────────


@router.get(
    "/{candidate_id}/mvr",
    response_model=VerificationResult,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def get_mvr_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Get current MVR verification status."""
    return VerificationResult(
        verification_type="mvr",
        status=candidate.mvr_status,
        result=candidate.mvr_result,
        requested_at=candidate.mvr_ordered_at,
        completed_at=candidate.mvr_completed_at,
        report_url=candidate.mvr_report_url,
    )


@router.post(
    "/{candidate_id}/refresh-mvr",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def refresh_mvr_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Poll the MVR provider for the latest order status and update the DB."""
    if not candidate.mvr_order_id:
        raise HTTPException(status_code=400, detail="No MVR order to refresh")

    if (
        candidate.mvr_status not in (None, "pending")
        and candidate.mvr_report_document_id
    ):
        # Already terminal AND PDF already attached — nothing to do.
        # If the status is terminal but mvr_report_document_id is still None
        # (e.g., the PDF attach failed on the webhook postback), we fall through
        # so the user-initiated poll can retry attaching the PDF.
        return candidate

    from src.services.mvr_service import get_mvr_service

    mvr_service = get_mvr_service()
    try:
        status_data = await mvr_service.get_order_status(candidate.mvr_order_id)
    except (ValueError, NotImplementedError):
        raise HTTPException(
            status_code=502, detail="Unable to fetch status from MVR provider"
        ) from None

    # The status polling endpoint returns nested: {"orderDetail": {"status": ..., "reportUrl": ...}}
    # while the webhook postback sends flat: {"orderStatus": ..., "reportUrl": ...}
    order_detail = status_data.get("orderDetail") or {}
    raw_status: str = (
        (order_detail.get("status") or status_data.get("orderStatus") or "")
        .strip()
        .lower()
    )

    STATUS_MAP: dict[str, str] = {
        "new": "pending",
        "pending": "pending",
        "app-pending": "pending",
        "app-ready": "pending",
        "dispatched qc": "pending",
        "draft": "pending",
        "end-user": "pending",
        "pre-pull": "pending",
        "pending review": "pending",
        "qa review": "pending",
        "client message": "pending",
        "archived": "pending",
        "complete": "clear",
        "internal-error": "error",
        "canceled": "cancelled",
    }
    normalized = STATUS_MAP.get(raw_status, "pending")
    is_complete = raw_status == "complete"
    report_url: str | None = (
        order_detail.get("reportUrl") or status_data.get("reportUrl") or None
    )

    candidate.mvr_status = normalized
    if normalized == "clear":
        candidate.mvr_result = "pass"
    elif normalized in ("error", "cancelled"):
        candidate.mvr_result = None
    elif normalized != "pending":
        candidate.mvr_result = "review"
    if report_url:
        candidate.mvr_report_url = report_url
    if is_complete:
        candidate.mvr_completed_at = datetime.now(UTC)
    await candidate.save(db)

    # Attempt to fetch + attach the MVR PDF report. Non-fatal on failure.
    # Guard against re-delivery: skip if a document is already attached.
    if is_complete and not candidate.mvr_report_document_id:
        try:
            from src.services.screening_report_service import attach_screening_report

            pdf_bytes = await mvr_service.get_order_report_pdf(candidate.mvr_order_id)
            if pdf_bytes:
                filename = f"MVR_{candidate.last_name}_{candidate.mvr_order_id}.pdf"
                _, doc_id = await attach_screening_report(
                    db,
                    candidate,
                    pdf_bytes,
                    document_type="MVR Report",
                    filename=filename,
                    uploaded_by_id=str(current_user.id),  # user-initiated poll
                )
                candidate.mvr_report_document_id = doc_id
                await candidate.save(db)
        except Exception as exc:
            logger.error(
                "mvr_pdf_attach_failed",
                driver_id=candidate.id,
                order_guid=candidate.mvr_order_id,
                error=str(exc),
            )

    return candidate


@router.get(
    "/{candidate_id}/background-check",
    response_model=VerificationResult,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def get_background_check_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Get current background check verification status."""
    report_url = None
    if candidate.checkr_report_id:
        report_url = (
            f"https://dashboard.checkr.com/reports/{candidate.checkr_report_id}"
        )

    return VerificationResult(
        verification_type="background_check",
        status=candidate.checkr_background_status,
        result=candidate.checkr_background_result,
        requested_at=candidate.checkr_ordered_at,
        report_url=report_url,
    )


@router.get(
    "/{candidate_id}/clearinghouse",
    response_model=VerificationResult,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def get_clearinghouse_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Get current FMCSA Clearinghouse query status."""
    return VerificationResult(
        verification_type="clearinghouse",
        status=candidate.clearinghouse_submission_status
        or candidate.clearinghouse_status,
        result=candidate.clearinghouse_result or candidate.clearinghouse_status,
        requested_at=candidate.clearinghouse_requested_at
        or candidate.clearinghouse_queried_at,
        completed_at=candidate.clearinghouse_completed_at,
    )


@router.post(
    "/{candidate_id}/cdl-review",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def cdl_review(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: CdlReviewUpdate,
) -> Any:
    """Record CDL review result."""
    candidate.cdl_review_status = body.status
    candidate.cdl_review_notes = body.notes
    await candidate.save(db)
    return candidate


# ──────────────────────────────────────────────
# Drug Test Scheduling & Results
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/drug-test/schedule",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def schedule_drug_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    body: DrugTestScheduleRequest,
    background_tasks: BackgroundTasks,
) -> Any:
    """Send scheduling link and update drug test status to scheduled."""
    # Store scheduling details in drug_test_notes JSON
    candidate.drug_test_notes = {
        "scheduling_url": body.scheduling_url,
        "clinic_name": body.clinic_name,
        "scheduled_date": body.scheduled_date,
        "scheduled_by": f"{current_user.first_name} {current_user.last_name}",
        "scheduled_at": datetime.now(UTC).isoformat(),
    }
    candidate.drug_test_status = "scheduled"
    await candidate.save(db)

    # Log activity
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="drug_test_scheduled",
        description=f"Drug test scheduled by {current_user.first_name} {current_user.last_name}"
        + (f" at {body.clinic_name}" if body.clinic_name else ""),
        metadata_={
            "scheduling_url": body.scheduling_url,
            "clinic_name": body.clinic_name,
            "scheduled_date": body.scheduled_date,
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # Send email with scheduling link (best-effort)
    if candidate.email:
        try:
            html = (
                f"<p>Hi {candidate.first_name},</p>"
                f"<p>Please schedule your pre-employment drug test using the link below:</p>"
                f"<p><a href='{body.scheduling_url}'>{body.scheduling_url}</a></p>"
                + (
                    f"<p><strong>Clinic:</strong> {body.clinic_name}</p>"
                    if body.clinic_name
                    else ""
                )
                + (
                    f"<p><strong>Scheduled Date:</strong> {body.scheduled_date}</p>"
                    if body.scheduled_date
                    else ""
                )
                + f"<p>Thank you,<br/>{client.name}</p>"
            )
            email_service._send_email_raw(
                to=candidate.email,
                subject=f"Drug Test Scheduling — {client.name}",
                html=html,
                from_email=email_service.get_inbox("default"),
            )
        except Exception:
            pass  # Email is best-effort; SMS send disabled (see below)

    # SMS temporarily disabled — uncomment when ready to enable
    # sms_service = get_sms_service()
    # if sms_service.is_configured() and candidate.phone:
    #     background_tasks.add_task(
    #         sms_service.send_hiring_sms,
    #         candidate,
    #         "screening_started",
    #         {
    #             "candidateName": f"{candidate.first_name} {candidate.last_name}",
    #             "clientName": client.name,
    #             "screeningType": "Drug Test",
    #             "customMessage": body.scheduling_url,
    #         },
    #     )

    return candidate


@router.put(
    "/{candidate_id}/drug-test/result",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def record_drug_test_result(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: DrugTestResultRequest,
) -> Any:
    """Record drug test result (passed/failed/cancelled)."""
    # Update status
    if body.result == "cancelled":
        candidate.drug_test_status = "pending"
    else:
        candidate.drug_test_status = body.result

    # Preserve existing notes and add result info (copy dict to ensure SQLAlchemy detects change)
    updated_notes = dict(candidate.drug_test_notes or {})
    updated_notes["result"] = body.result
    updated_notes["result_notes"] = body.notes
    updated_notes["result_recorded_by"] = (
        f"{current_user.first_name} {current_user.last_name}"
    )
    updated_notes["result_recorded_at"] = datetime.now(UTC).isoformat()
    candidate.drug_test_notes = updated_notes
    await candidate.save(db)

    # Log activity
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="drug_test_result",
        description=f"Drug test result: <b>{body.result}</b> — recorded by {current_user.first_name} {current_user.last_name}",
        metadata_={"result": body.result, "notes": body.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/run-psp",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def run_psp(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
) -> Any:
    """Initiate a PSP (Pre-Employment Screening Program) check.

    PSP queries are synchronous — the result is returned immediately in this
    request (no webhook or polling required).
    """
    from src.services.notification_service import notify_screening_complete
    from src.services.psp_service import get_psp_service
    from src.settings.settings import get_settings as _get_settings

    if not candidate.license_number or not candidate.license_state:
        raise HTTPException(
            status_code=400,
            detail="Driver license number and state (in XX format) are required for PSP check",
        )

    if not candidate.date_of_birth:
        raise HTTPException(
            status_code=400,
            detail="Driver date of birth is required for PSP check",
        )

    # PSP requires FCRA + PSP consents
    # @TODO: rapid: temporary, uncomment following lines later
    # app = await candidate.get_application(db)
    # if not app or not app.fcra_consent or not app.psp_consent:
    #     raise HTTPException(
    #         status_code=400,
    #         detail="FCRA and PSP consents are required before running PSP check",
    #     )

    psp_service = get_psp_service()
    if not psp_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="PSP screening is not configured on this server",
        )

    try:
        order = await psp_service.order_psp(candidate, dot_number=client.usdot_number)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    psp_provider = _get_settings().psp_default_provider
    now = datetime.now(UTC)

    candidate.psp_provider = psp_provider
    candidate.psp_order_id = order.order_id
    candidate.psp_status = order.status
    candidate.psp_result = (
        "pass"
        if order.status == "clear"
        else ("review" if order.status == "review" else None)
    )
    candidate.psp_ordered_at = now
    # PSP is synchronous — completed immediately
    candidate.psp_completed_at = (
        now if order.status not in ("pending", "error") else None
    )
    if order.report_url and order.auth_code:
        candidate.psp_report_url = f"{order.report_url}?authCode={order.auth_code}"
    else:
        candidate.psp_report_url = order.report_url
    candidate.psp_inspection_count = order.inspection_count
    candidate.psp_violation_count = order.violation_count
    candidate.psp_crash_count = order.crash_count
    candidate.psp_oos_rate = order.oos_rate
    candidate.psp_raw_response = order.raw

    try:
        from src.services.psp_service.pdf import build_psp_pdf
        from src.services.screening_report_service import attach_screening_report

        if order.status in ("clear", "review"):
            # Offload synchronous PDF rendering (WeasyPrint / xhtml2pdf) to a
            # thread pool so it does not block the event loop.
            pdf_bytes = await asyncio.to_thread(
                build_psp_pdf, candidate, order.raw or {}, order
            )
            filename = f"PSP_{candidate.last_name or 'driver'}_{order.order_id}.pdf"
            _, doc_id = await attach_screening_report(
                db,
                candidate,
                pdf_bytes,
                document_type="PSP Report",
                filename=filename,
                uploaded_by_id=str(current_user.id),
            )
            candidate.psp_report_document_id = doc_id
    except Exception as exc:
        logger.error(
            "psp_pdf_attach_failed",
            candidate_id=candidate.id,
            order_id=order.order_id,
            error=str(exc),
        )

    await candidate.save(db)

    # Audit trail
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="psp_check_initiated",
        description=f"PSP check initiated by {current_user.first_name} {current_user.last_name}",
        metadata_={
            "order_id": order.order_id,
            "status": order.status,
            "provider": psp_provider,
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # In-app notification for terminal statuses
    if order.status in ("clear", "review", "not-found", "error"):
        passed = order.status == "clear"
        await notify_screening_complete(
            client_id=candidate.client_id,
            candidate_id=candidate.id,
            candidate_name=f"{candidate.first_name} {candidate.last_name}",
            screening_type="PSP",
            passed=passed,
            db=db,
        )

    return candidate


@router.post(
    "/{candidate_id}/regenerate-psp-pdf",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def regenerate_psp_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
) -> Any:
    """Rebuild the PSP PDF from the stored FMCSA response (zero cost — no FMCSA call)."""
    from src.services.psp_service import get_psp_service  # noqa: F401
    from src.services.psp_service.base import PspOrderResult
    from src.services.psp_service.pdf import build_psp_pdf
    from src.services.screening_report_service import attach_screening_report

    if candidate.psp_raw_response is None:
        raise HTTPException(
            status_code=400,
            detail="No stored PSP response — re-run PSP to generate a fresh report.",
        )

    order = PspOrderResult(
        status=candidate.psp_status or "",
        order_id=candidate.psp_order_id or "",
        report_url=candidate.psp_report_url,
        inspection_count=candidate.psp_inspection_count,
        violation_count=candidate.psp_violation_count,
        crash_count=candidate.psp_crash_count,
        oos_rate=candidate.psp_oos_rate,
        raw=candidate.psp_raw_response,
        auth_code=None,
    )

    try:
        pdf_bytes = await asyncio.to_thread(
            build_psp_pdf, candidate, candidate.psp_raw_response, order
        )
        filename = f"PSP_{candidate.last_name or 'driver'}_{candidate.psp_order_id or 'unknown'}.pdf"
        _, doc_id = await attach_screening_report(
            db,
            candidate,
            pdf_bytes,
            document_type="PSP Report",
            filename=filename,
            uploaded_by_id=str(current_user.id),
        )
    except Exception as exc:
        logger.error(
            "psp_pdf_regenerate_failed",
            candidate_id=candidate.id,
            order_id=candidate.psp_order_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail=f"PDF regeneration failed: {exc}",
        ) from exc

    candidate.psp_report_document_id = doc_id
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="psp_pdf_regenerated",
        description=(
            f"PSP PDF regenerated by {current_user.first_name} {current_user.last_name}"
        ),
        metadata_={
            "order_id": candidate.psp_order_id,
            "document_id": doc_id,
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/backfill-mvr-pdf",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def backfill_mvr_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
) -> Any:
    """Backfill the MVR PDF for a previously-completed TazWorks order."""
    from src.services.mvr_service import get_mvr_service
    from src.services.screening_report_service import attach_screening_report

    if candidate.mvr_order_id is None:
        raise HTTPException(status_code=400, detail="No MVR order on file.")

    if candidate.mvr_report_document_id is not None:
        # Already attached — return current state (idempotent)
        return candidate

    mvr_service = get_mvr_service()
    pdf_bytes = await mvr_service.get_order_report_pdf(candidate.mvr_order_id)

    if pdf_bytes is None:
        raise HTTPException(
            status_code=502,
            detail="TazWorks report not available yet — try again shortly.",
        )

    filename = f"MVR_{candidate.last_name or 'driver'}_{candidate.mvr_order_id}.pdf"
    _, doc_id = await attach_screening_report(
        db,
        candidate,
        pdf_bytes,
        document_type="MVR Report",
        filename=filename,
        uploaded_by_id=str(current_user.id),
    )

    candidate.mvr_report_document_id = doc_id
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="mvr_pdf_backfilled",
        description=(
            f"MVR PDF backfilled by {current_user.first_name} {current_user.last_name}"
        ),
        metadata_={
            "order_guid": candidate.mvr_order_id,
            "document_id": doc_id,
        },
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.get(
    "/{candidate_id}/psp",
    response_model=VerificationResult,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_VIEW))],
)
async def get_psp_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
) -> Any:
    """Get current PSP verification status and aggregate stats."""
    return VerificationResult(
        verification_type="psp",
        status=candidate.psp_status,
        result=candidate.psp_result,
        requested_at=candidate.psp_ordered_at,
        completed_at=candidate.psp_completed_at,
        report_url=candidate.psp_report_url,
        inspection_count=candidate.psp_inspection_count,
        violation_count=candidate.psp_violation_count,
        crash_count=candidate.psp_crash_count,
        oos_rate=candidate.psp_oos_rate,
    )


@router.post(
    "/{candidate_id}/refresh-psp",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def refresh_psp(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
) -> Any:
    """Re-query the PSP provider for updated data.

    Because PSP is synchronous, this performs a fresh query rather than
    polling for an async result.
    """
    from src.services.psp_service import get_psp_service

    if not candidate.psp_order_id:
        raise HTTPException(status_code=400, detail="No PSP order to refresh")

    if not candidate.license_number or not candidate.license_state:
        raise HTTPException(
            status_code=400,
            detail="Driver license number and state are required for PSP check",
        )

    if not candidate.date_of_birth:
        raise HTTPException(
            status_code=400,
            detail="Driver date of birth is required for PSP check",
        )

    psp_service = get_psp_service()
    if not psp_service.is_configured():
        raise HTTPException(
            status_code=503,
            detail="PSP screening is not configured on this server",
        )

    try:
        order = await psp_service.order_psp(candidate, dot_number=client.usdot_number)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    now = datetime.now(UTC)

    candidate.psp_order_id = order.order_id
    candidate.psp_status = order.status
    candidate.psp_result = (
        "pass"
        if order.status == "clear"
        else ("review" if order.status == "review" else None)
    )
    candidate.psp_completed_at = (
        now if order.status not in ("pending", "error") else None
    )
    # Compose the FMCSA portal URL with authCode so it actually loads
    # when the recruiter clicks through (plain authCodeURL is not
    # driver-specific and shows an empty portal view).
    if order.report_url and order.auth_code:
        candidate.psp_report_url = f"{order.report_url}?authCode={order.auth_code}"
    else:
        candidate.psp_report_url = order.report_url
    candidate.psp_inspection_count = order.inspection_count
    candidate.psp_violation_count = order.violation_count
    candidate.psp_crash_count = order.crash_count
    candidate.psp_oos_rate = order.oos_rate
    # Persist the raw FMCSA response so the PDF can be regenerated
    # later for free (see POST /regenerate-psp-pdf).
    candidate.psp_raw_response = order.raw

    # Build and attach the PSP PDF for terminal statuses.  Any failure here
    # is non-fatal — the screening-status flow must not break because of a
    # PDF glitch.  Mirrors the same block in run_psp above.
    try:
        from src.services.psp_service.pdf import build_psp_pdf
        from src.services.screening_report_service import attach_screening_report

        if order.status in ("clear", "review"):
            pdf_bytes = await asyncio.to_thread(
                build_psp_pdf, candidate, order.raw or {}, order
            )
            filename = f"PSP_{candidate.last_name or 'driver'}_{order.order_id}.pdf"
            _, doc_id = await attach_screening_report(
                db,
                candidate,
                pdf_bytes,
                document_type="PSP Report",
                filename=filename,
                uploaded_by_id=str(current_user.id),
            )
            candidate.psp_report_document_id = doc_id
    except Exception as exc:
        logger.error(
            "psp_pdf_attach_failed_on_refresh",
            candidate_id=candidate.id,
            order_id=order.order_id,
            error=str(exc),
        )

    await candidate.save(db)

    # Audit trail
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="psp_check_refreshed",
        description=f"PSP check refreshed by {current_user.first_name} {current_user.last_name}",
        metadata_={"order_id": order.order_id, "status": order.status},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/complete-step",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def complete_step_manually(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: MarkStepCompleteRequest,
) -> Any:
    """Manually mark any hiring pipeline step as complete."""
    step_map = {
        "cdl_review": {"cdl_review_status": "verified"},
        "clearinghouse": {
            "clearinghouse_status": ClearinghouseStatus.not_prohibited,
            "clearinghouse_submission_status": ClearinghouseSubmissionStatus.completed,
            "clearinghouse_result": ClearinghouseResult.not_prohibited,
            "clearinghouse_query_type": ClearinghouseQueryType.limited,
            "clearinghouse_requested_at": datetime.now(UTC),
            "clearinghouse_completed_at": datetime.now(UTC),
            "clearinghouse_queried_at": datetime.now(UTC),
        },
        "psp": {
            "psp_status": "clear",
            "psp_result": "pass",
            "psp_completed_at": datetime.now(UTC),
        },
        "mvr": {
            "mvr_status": "clear",
            "mvr_result": "pass",
            "mvr_completed_at": datetime.now(UTC),
        },
        "background": {
            "checkr_background_status": "clear",
            "checkr_background_result": "clear",
        },
        "drug_test": {"drug_test_status": "passed"},
        "contracts": {"contract_status": "signed"},
        "orientation": {"orientation_status": "completed"},
        "road_test": {"road_test_status": "passed"},
    }

    fields = step_map[body.step]
    for field, value in fields.items():
        setattr(candidate, field, value)

    # Store notes in relevant notes field where applicable
    if body.notes:
        notes_field_map = {
            "cdl_review": "cdl_review_notes",
        }
        notes_field = notes_field_map.get(body.step)
        if notes_field:
            setattr(candidate, notes_field, body.notes)

    await candidate.save(db)

    # Audit log
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="step_manually_completed",
        description=f"Step <b>{body.step}</b> manually marked as complete by {current_user.first_name} {current_user.last_name}",
        metadata_={"step": body.step, "notes": body.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/orientation/schedule",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def schedule_orientation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: OrientationScheduleRequest,
) -> Any:
    """Schedule orientation for a candidate."""
    candidate.orientation_status = "scheduled"
    candidate.orientation_date = body.scheduled_date
    candidate.orientation_notes = {
        "scheduled_by": f"{current_user.first_name} {current_user.last_name}",
        "scheduled_at": datetime.now(UTC).isoformat(),
        "notes": body.notes,
    }
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="orientation_scheduled",
        description=f"Orientation scheduled for {body.scheduled_date} by {current_user.first_name} {current_user.last_name}",
        metadata_={"scheduled_date": body.scheduled_date, "notes": body.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.put(
    "/{candidate_id}/orientation/result",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def record_orientation_result(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: OrientationResultRequest,
) -> Any:
    """Record orientation result (completed or no_show)."""
    candidate.orientation_status = body.result

    updated_notes = dict(candidate.orientation_notes or {})
    updated_notes["result"] = body.result
    updated_notes["result_notes"] = body.notes
    updated_notes["result_recorded_by"] = (
        f"{current_user.first_name} {current_user.last_name}"
    )
    updated_notes["result_recorded_at"] = datetime.now(UTC).isoformat()
    candidate.orientation_notes = updated_notes
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="orientation_result",
        description=f"Orientation result: <b>{body.result}</b> — recorded by {current_user.first_name} {current_user.last_name}",
        metadata_={"result": body.result, "notes": body.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/road-test/schedule",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def schedule_road_test(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: RoadTestScheduleRequest,
) -> Any:
    """Schedule road test for a candidate."""
    candidate.road_test_status = "scheduled"
    candidate.road_test_date = body.scheduled_date
    candidate.road_test_notes = {
        "scheduled_by": f"{current_user.first_name} {current_user.last_name}",
        "scheduled_at": datetime.now(UTC).isoformat(),
        "notes": body.notes,
    }
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="road_test_scheduled",
        description=f"Road test scheduled for {body.scheduled_date} by {current_user.first_name} {current_user.last_name}",
        metadata_={"scheduled_date": body.scheduled_date, "notes": body.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.put(
    "/{candidate_id}/road-test/result",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def record_road_test_result(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    candidate: DriverDep,
    body: RoadTestResultRequest,
) -> Any:
    """Record road test result (passed or failed)."""
    candidate.road_test_status = body.result

    updated_notes = dict(candidate.road_test_notes or {})
    updated_notes["result"] = body.result
    updated_notes["result_notes"] = body.notes
    updated_notes["result_recorded_by"] = (
        f"{current_user.first_name} {current_user.last_name}"
    )
    updated_notes["result_recorded_at"] = datetime.now(UTC).isoformat()
    candidate.road_test_notes = updated_notes
    await candidate.save(db)

    activity = CandidateActivity(
        driver_id=candidate.id,
        type="road_test_result",
        description=f"Road test result: <b>{body.result}</b> — recorded by {current_user.first_name} {current_user.last_name}",
        metadata_={"result": body.result, "notes": body.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/send-sms",
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def send_sms(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    body: SendSmsRequest,
) -> Any:
    """Send an SMS to the candidate using a hiring template."""
    sms_service = get_sms_service()
    try:
        await sms_service.send_hiring_sms(
            candidate,
            body.sms_type,
            {
                "candidateName": f"{candidate.first_name} {candidate.last_name}",
                "clientName": client.name,
                "customMessage": body.custom_message,
            },
        )
    except SmsNotConfiguredError as exc:
        raise HTTPException(
            status_code=503,
            detail="SMS service is not configured on this server",
        ) from exc
    except SmsInvalidNumberError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid or missing phone number: {exc}",
        ) from exc
    except SmsAuthenticationError as exc:
        raise HTTPException(
            status_code=502,
            detail="SMS service authentication failed. Contact your administrator.",
        ) from exc
    except SmsDeliveryError as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to deliver SMS. Please check the recipient's phone number and try again.",
        ) from exc
    return {"success": True}


# ──────────────────────────────────────────────
# Hiring Flags
# ──────────────────────────────────────────────


@router.post(
    "/{candidate_id}/flags",
    response_model=HiringFlagRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def create_flag(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
    flag_in: HiringFlagCreate,
) -> Any:
    """Flag a candidate with a reason."""
    from src.db.models.candidate import HiringFlag
    from src.services.notification_service import notify_candidate_flagged

    flag = HiringFlag(driver_id=candidate.id, **flag_in.model_dump())
    await flag.save(db)

    # Log activity
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="flagged",
        description=f"Candidate flagged ({flag_in.type.value}): {flag_in.message}",
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    # Notify client users
    await notify_candidate_flagged(
        client_id=candidate.client_id,
        candidate_id=candidate.id,
        candidate_name=f"{candidate.first_name} {candidate.last_name}",
        reason=flag_in.message,
        db=db,
    )

    return flag


# ──────────────────────────────────────────────
# CDL Scan
# ──────────────────────────────────────────────


@router.post(
    "/scan-cdl",
    response_model=CDLScanResult,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def scan_cdl(
    current_user: CurrentUser,
    client: ClientDep,
    front: UploadFile = File(..., description="Front of CDL image"),
    back: UploadFile | None = File(None, description="Back of CDL image (optional)"),
) -> Any:
    """Scan CDL front (and optional back) to extract candidate data. No DB writes."""
    from src.services.document_processor import (
        detect_document_type,
        extract_cdl_data,
        preprocess_image,
    )

    front_bytes = await front.read()
    if not front_bytes:
        raise HTTPException(status_code=400, detail="Front image file is empty")

    processed_front = preprocess_image(front_bytes)

    # Detect document type and collect quality issues
    doc_validation = await detect_document_type(processed_front)
    quality_issues = list(doc_validation.quality_issues)

    # Extract CDL data from front
    cdl_data = await extract_cdl_data(processed_front)

    # If back is provided, extract and merge supplemental data
    if back:
        back_bytes = await back.read()
        if back_bytes:
            processed_back = preprocess_image(back_bytes)
            back_validation = await detect_document_type(processed_back)
            quality_issues.extend(back_validation.quality_issues)

            try:
                back_data = await extract_cdl_data(processed_back)
                # Merge: back supplements front (endorsements etc.)
                if back_data.endorsements:
                    all_e = set(cdl_data.endorsements) | set(back_data.endorsements)
                    cdl_data.endorsements = sorted(all_e)
                # Fill in any missing fields from back
                supplement_fields = (
                    "first_name",
                    "middle_name",
                    "last_name",
                    "date_of_birth",
                    "license_number",
                    "state",
                    "expiration_date",
                    "cdl_class",
                )
                for field in supplement_fields:
                    if not getattr(cdl_data, field) and getattr(back_data, field):
                        setattr(cdl_data, field, getattr(back_data, field))
            except Exception:
                import structlog

                structlog.get_logger().warning(
                    "cdl_back_extraction_failed", exc_info=True
                )

    exp = cdl_data.expiration_date
    return CDLScanResult(
        first_name=cdl_data.first_name,
        middle_name=cdl_data.middle_name,
        last_name=cdl_data.last_name,
        date_of_birth=(str(cdl_data.date_of_birth) if cdl_data.date_of_birth else None),
        license_number=cdl_data.license_number,
        license_state=cdl_data.state,
        license_class=cdl_data.cdl_class,
        license_expiry=str(exp) if exp else None,
        endorsements=cdl_data.endorsements,
        confidence_score=cdl_data.confidence_score,
        document_type=doc_validation.document_type,
        quality_issues=quality_issues,
        is_limited_term=cdl_data.is_limited_term,
    )
