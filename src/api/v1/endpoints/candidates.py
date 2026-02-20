import secrets
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    require_permission,
)
from src.db.models.candidate import CandidateActivity
from src.db.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    Driver,
    LifecycleStage,
)
from src.db.models.rbac import PERMISSIONS
from src.schemas.candidate import CandidateDetailRead, StageUpdate
from src.schemas.driver import (
    DriverCreate,
    DriverRead,
    DriverUpdate,
)
from src.services.email_service import get_email_service
from src.settings.settings import get_settings

settings = get_settings()
email_service = get_email_service()

router = APIRouter()


@router.get("/", response_model=list[DriverRead])
async def list_candidates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    stage: Optional[str] = None,
    status_filter: Optional[str] = None,
    search: Optional[str] = None,
) -> Any:
    """List candidates for a client."""
    stmt = (
        select(Driver)
        .where(Driver.client_id == client.id)
        .where(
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
    )

    if stage:
        stmt = stmt.where(Driver.lifecycle_stage == stage)
    if status_filter:
        stmt = stmt.where(Driver.status == status_filter.lower())
    if search:
        pattern = f"%{search}%"
        stmt = stmt.where(
            or_(
                Driver.first_name.ilike(pattern),
                Driver.last_name.ilike(pattern),
                Driver.email.ilike(pattern),
            )
        )

    result = await db.execute(stmt)
    return result.scalars().all()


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
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="stage_change",
        description=f"Stage changed from <b>{old_stage.value.title()}</b> to <b>{stage_in.stage.value.title()}</b>",
        metadata_={"notes": stage_in.notes},
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    return candidate


@router.post(
    "/{candidate_id}/send-application",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def send_application(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
) -> Any:
    """Send application link to candidate."""
    if not candidate.email:
        raise HTTPException(status_code=400, detail="Candidate email is missing")

    if not candidate.application_token:
        candidate.application_token = secrets.token_urlsafe(32)

    await candidate.save(db)

    try:
        email_service.send_application_link(candidate, client.name)
        candidate.application_status = ApplicationStatus.not_started
        await candidate.save(db)
    except Exception:
        # Roll back status
        raise HTTPException(status_code=502, detail="Failed to send email. Try again.")

    return candidate


@router.post(
    "/{candidate_id}/send-consents",
    response_model=DriverRead,
    dependencies=[Depends(require_permission(PERMISSIONS.HIRING_MANAGE))],
)
async def send_consents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    candidate: DriverDep,
) -> Any:
    """Send consent request to candidate."""
    if not candidate.email:
        raise HTTPException(status_code=400, detail="Candidate email is missing")

    # Generate token on demand - same as send_application
    if not candidate.application_token:
        candidate.application_token = secrets.token_urlsafe(32)
        await candidate.save(db)

    consent_url = (
        f"{settings.FRONTEND_BASE_URL}/apply/{candidate.application_token}/consents"
    )

    try:
        email_service.send_consent_request(candidate, consent_url)
        candidate.application_consent_status = ApplicationConsentStatus.link_sent
        await candidate.save(db)
    except Exception:
        # Since consents don't have a specific 'consent_sent' status in this model yet,
        # we just track if the overall link token exists.
        raise HTTPException(
            status_code=502, detail="Failed to send consent email. Try again."
        )

    return candidate
