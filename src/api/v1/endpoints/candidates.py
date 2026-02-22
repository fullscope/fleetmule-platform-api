import secrets
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlmodel import or_, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DriverDep,
    require_permission,
)
from src.db.models.candidate import CandidateActivity
from src.db.models.client import Activity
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
from src.schemas.driver_application import DriverApplicationRead
from src.services.email_service import get_email_service
from src.settings.settings import get_settings

settings = get_settings()
email_service = get_email_service()

router = APIRouter()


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


@router.get("/", response_model=list[DriverRead])
async def list_candidates(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    stage: str | None = None,
    status_filter: str | None = None,
    search: str | None = None,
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

    try:
        email_service.send_application_link(candidate, client.name)
    except Exception:
        raise HTTPException(status_code=502, detail="Failed to send email. Try again.")

    if candidate.application_status is None:
        candidate.application_status = ApplicationStatus.not_started

    candidate.application_link_last_sent_at = datetime.now(UTC)
    candidate.application_link_sent_count = (
        candidate.application_link_sent_count or 0
    ) + 1

    # Log activity
    activity = CandidateActivity(
        driver_id=candidate.id,
        type="application_link_sent",
        description=f"Application link sent by {current_user.first_name} {current_user.last_name}",
        actor_id=str(current_user.id),
    )
    await activity.save(db)

    await candidate.save(db)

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

    try:
        email_service.send_consent_request(candidate, consent_url)
        candidate.application_consent_status = ApplicationConsentStatus.link_sent
        candidate.application_consent_last_sent_at = datetime.now(UTC)
        candidate.application_consent_sent_count = (
            candidate.application_consent_sent_count or 0
        ) + 1

        # Log activity
        activity = CandidateActivity(
            driver_id=candidate.id,
            type="consent_link_sent",
            description=f"Consent request sent by {current_user.first_name} {current_user.last_name}",
            actor_id=str(current_user.id),
        )
        await activity.save(db)

        await candidate.save(db)
    except Exception:
        # Since consents don't have a specific 'consent_sent' status in this model yet,
        # we just track if the overall link token exists.
        raise HTTPException(
            status_code=502, detail="Failed to send consent email. Try again."
        )

    return candidate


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

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["ssn"] = app.ssn_decrypted
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]

    return res


@router.get(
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

    res = app.model_dump(exclude={"ssn_encrypted", "messages_history"})
    res["client_name"] = app.driver.client.name
    res["ssn_decrypted"] = app.ssn_decrypted
    res["employment_history"] = [x.model_dump() for x in app.employment_history]
    res["address_history"] = [x.model_dump() for x in app.address_history]
    res["violations"] = [x.model_dump() for x in app.violations]
    res["accidents"] = [x.model_dump() for x in app.accidents]
    res["unemployment_periods"] = [x.model_dump() for x in app.unemployment_periods]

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
