"""PEV (Previous Employment Verification) endpoints.

Nested under /carriers/{client_id}/candidates/{driver_id}/pev.
"""

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.esign import EsignAgreement, EsignArtifactType
from fleetmule_core.models.pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
    PevScheduledSend,
    PevScheduledSendStatus,
)
from fleetmule_core.services.pev_service import pev_service
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.deps.rbac import require_carrier_permission
from src.schemas.common import DownloadUrlResponse
from src.schemas.pev import (
    PevAttemptRead,
    PevBulkSendResponse,
    PevCallLogCreateRequest,
    PevRequestDetailRead,
    PevRequestRead,
    PevScheduleCreateRequest,
    PevScheduledSendRead,
    PevSendRequest,
    PevTimelineEventRead,
    PevUpdateRequest,
)

logger = structlog.get_logger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _as_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


async def _enrich_pev_request(
    db: AsyncSession,
    pev_req: PevRequest,
    emp_histories: dict[int, EmploymentHistory] | None = None,
    *,
    preloaded_attempts: list[PevAttempt] | None = None,
    preloaded_scheduled_sends: list[PevScheduledSend] | None = None,
) -> PevRequestRead:
    """Add esign_agreement_status, esign_signing_url, employer_phone, and retry_interval_days.

    ``emp_histories`` is an optional pre-loaded map of ``{employment_history_id:
    EmploymentHistory}`` that callers can supply to avoid a per-record DB query.
    When omitted (e.g. single-record detail endpoint), the function falls back to
    a direct DB lookup so individual endpoints remain unaffected.

    ``preloaded_attempts`` and ``preloaded_scheduled_sends`` are optional
    pre-filtered lists for the current PEV request.  When supplied (list
    endpoint bulk-fetch), the function skips the per-record DB queries.  When
    omitted (detail / mutation endpoints), it falls back to per-record queries.
    """
    data = PevRequestRead.model_validate(pev_req, from_attributes=True)
    if pev_req.esign_agreement_id:
        agreement = await EsignAgreement.find(db, pev_req.esign_agreement_id)
        if agreement:
            data.esign_agreement_status = agreement.status.value
            if agreement.signers:
                signer = agreement.signers[0]
                data.esign_signer_status = signer.status.value
                data.esign_signing_url = pev_service.get_signing_url(
                    str(agreement.uuid), str(signer.token)
                )
    # Resolve employer_phone from linked EmploymentHistory.
    # Use the pre-loaded map when available to avoid N+1 queries in the list endpoint.
    if pev_req.employment_history_id:
        if emp_histories is not None:
            employment = emp_histories.get(pev_req.employment_history_id)
        else:
            result = await db.exec(
                select(EmploymentHistory).where(
                    EmploymentHistory.id == pev_req.employment_history_id
                )
            )
            employment = result.first()
        if employment:
            data.employer_phone = employment.employer_phone
    # Load PEV-local timeline rows directly so same-session updates are reflected
    # even when SQLAlchemy has an older PevRequest instance in the identity map.
    # Use pre-loaded data when available (list endpoint bulk-fetch); fall back to
    # per-record queries for detail / mutation endpoints.
    if preloaded_attempts is not None:
        attempts = preloaded_attempts
    else:
        attempts_result = await db.exec(
            select(PevAttempt)
            .where(PevAttempt.pev_request_id == pev_req.id)
            .order_by(PevAttempt.sent_at.desc())
        )
        attempts = list(attempts_result.all())

    if preloaded_scheduled_sends is not None:
        scheduled_sends = preloaded_scheduled_sends
    else:
        schedules_result = await db.exec(
            select(PevScheduledSend)
            .where(PevScheduledSend.pev_request_id == pev_req.id)
            .order_by(PevScheduledSend.scheduled_at.desc())
        )
        scheduled_sends = list(schedules_result.all())

    data.attempts = [
        PevAttemptRead.model_validate(a, from_attributes=True) for a in attempts
    ]
    data.scheduled_sends = [
        PevScheduledSendRead.model_validate(s, from_attributes=True)
        for s in scheduled_sends
    ]
    data.timeline_events = _build_pev_timeline_events(
        attempts=attempts,
        scheduled_sends=scheduled_sends,
    )
    return data


def _build_pev_timeline_events(
    *,
    attempts: list[PevAttempt],
    scheduled_sends: list[PevScheduledSend],
) -> list[PevTimelineEventRead]:
    events: list[PevTimelineEventRead] = []

    for attempt in attempts:
        method = getattr(attempt.method, "value", str(attempt.method))
        if method == PevAttemptMethod.phone_call.value:
            events.append(
                PevTimelineEventRead(
                    id=f"attempt-{attempt.id}",
                    type="call_log",
                    occurred_at=attempt.sent_at,
                    status=None,
                    title="Phone call logged",
                    description=attempt.note,
                )
            )
            continue

        status_label = "sent" if attempt.success else "failed"
        events.append(
            PevTimelineEventRead(
                id=f"attempt-{attempt.id}",
                type="email_attempt",
                occurred_at=attempt.sent_at,
                status=status_label,
                title="Email sent" if attempt.success else "Email failed",
                description=f"{method} email to {attempt.email_sent_to or '-'}",
            )
        )
        if attempt.error_message:
            events[-1].description = attempt.error_message

    for schedule in scheduled_sends:
        status_label = getattr(schedule.status, "value", str(schedule.status))
        title = {
            "pending": "Email scheduled",
            "sent": "Scheduled email sent",
            "cancelled": "Scheduled email cancelled",
            "failed": "Scheduled email failed",
        }.get(status_label, "Scheduled email")
        events.append(
            PevTimelineEventRead(
                id=f"schedule-{schedule.id}",
                type="scheduled_send",
                occurred_at=schedule.scheduled_at,
                status=status_label,
                title=title,
                description=schedule.error_message,
            )
        )

    return sorted(events, key=lambda e: _as_aware_utc(e.occurred_at), reverse=True)


async def _get_pev_request_or_404(
    db: AsyncSession, pev_id: int, driver_id: int, client_id: int
) -> PevRequest:
    """Load a PevRequest, raising 404 if not found or not scoped to this driver/client."""
    pev_req = await PevRequest.find(db, pev_id)
    if (
        pev_req is None
        or pev_req.driver_id != driver_id
        or pev_req.client_id != client_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PEV request not found",
        )
    return pev_req


async def _sync_pev_with_employment(
    db: AsyncSession, driver_id: int, client_id: int
) -> None:
    """Ensure every EmploymentHistory entry has a corresponding PevRequest.

    Lazily creates missing PevRequests so the list endpoint always reflects
    the current state of the driver's employment history.  Errors are caught
    and logged so they never break the list endpoint.
    """
    try:
        result = await db.exec(
            select(DriverApplication)
            .join(Driver, Driver.id == DriverApplication.driver_id)
            .where(
                DriverApplication.driver_id == driver_id,
                Driver.client_id == client_id,
            )
            .options(selectinload(DriverApplication.employment_history))
        )
        application = result.first()
        if not application:
            return

        existing_result = await db.exec(
            select(PevRequest).where(
                PevRequest.driver_id == driver_id,
                PevRequest.client_id == client_id,
            )
        )
        existing_pev_requests = existing_result.all()
        pev_by_entry_id = {
            r.employment_history_id: r
            for r in existing_pev_requests
            if r.employment_history_id is not None
        }

        for entry in application.employment_history:
            existing = pev_by_entry_id.get(entry.id)
            if existing is None:
                # No PevRequest yet — create one
                pev_request = PevRequest(
                    employment_history_id=entry.id,
                    driver_id=driver_id,
                    client_id=client_id,
                    employer_name=entry.employer_name,
                    employer_email=entry.employer_email,
                    status=PevRequestStatus.pending,
                )
                try:
                    async with db.begin_nested():
                        db.add(pev_request)
                        await db.flush()
                    await db.refresh(pev_request)
                except IntegrityError:
                    logger.debug(
                        "pev_sync_race_duplicate",
                        employment_history_id=entry.id,
                        driver_id=driver_id,
                    )
                    continue
                logger.info(
                    "pev_sync_created",
                    pev_request_id=pev_request.id,
                    employment_history_id=entry.id,
                    driver_id=driver_id,
                    client_id=client_id,
                )
            elif existing.status == PevRequestStatus.pending:
                # Row exists but may have drifted — repair employer fields
                changed = False
                if existing.employer_name != entry.employer_name:
                    existing.employer_name = entry.employer_name
                    changed = True
                if existing.employer_email != entry.employer_email:
                    existing.employer_email = entry.employer_email
                    changed = True
                if changed:
                    try:
                        async with db.begin_nested():
                            db.add(existing)
                            await db.flush()
                    except Exception:
                        logger.exception(
                            "pev_sync_repair_failed",
                            pev_request_id=existing.id,
                            employment_history_id=entry.id,
                            driver_id=driver_id,
                        )
                        continue
                    logger.info(
                        "pev_sync_repaired",
                        pev_request_id=existing.id,
                        employment_history_id=entry.id,
                        driver_id=driver_id,
                        client_id=client_id,
                    )

        # Prune orphaned pending PevRequests (employment_history_id is NULL and
        # status is pending).  These arise when an employment entry was deleted
        # before this code ran (pre-existing bad data / race windows).
        # Sent/completed/voided orphans are intentionally left alone.
        for pev_req in existing_pev_requests:
            if (
                pev_req.employment_history_id is None
                and pev_req.status == PevRequestStatus.pending
            ):
                try:
                    orphan_id = pev_req.id
                    async with db.begin_nested():
                        await db.delete(pev_req)
                        await db.flush()
                    logger.info(
                        "pev_sync_pruned_orphan",
                        pev_request_id=orphan_id,
                        driver_id=driver_id,
                        client_id=client_id,
                    )
                except Exception:
                    logger.exception(
                        "pev_sync_prune_failed",
                        pev_request_id=pev_req.id,
                        driver_id=driver_id,
                    )
    except Exception:
        await db.rollback()
        logger.exception(
            "pev_sync_failed",
            driver_id=driver_id,
            client_id=client_id,
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/",
    response_model=list[PevRequestRead],
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
)
async def list_pev_requests(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
) -> Any:
    """List all PEV requests for a candidate."""
    # Capture as plain int so a potential session rollback inside
    # _sync_pev_with_employment cannot expire the ORM object and trigger
    # a MissingGreenlet lazy-load in the queries below.
    client_id_val: int = client.id  # type: ignore[assignment]

    # Verify driver belongs to this client
    driver = await Driver.find(db, driver_id)
    if not driver or driver.client_id != client_id_val:
        raise HTTPException(status_code=404, detail="Driver not found")

    # Lazy-sync: ensure every employment entry has a PEV request
    await _sync_pev_with_employment(db, driver_id, client_id_val)

    result = await db.exec(
        select(PevRequest).where(
            PevRequest.driver_id == driver_id,
            PevRequest.client_id == client_id_val,
        )
    )
    pev_requests = result.all()

    pev_ids = [p.id for p in pev_requests]

    # Bulk-fetch all linked EmploymentHistory records in a single query to
    # avoid an N+1 pattern in _enrich_pev_request (one query per record).
    emp_hist_ids = [
        p.employment_history_id
        for p in pev_requests
        if p.employment_history_id is not None
    ]
    emp_histories: dict[int, EmploymentHistory] = {}
    if emp_hist_ids:
        eh_result = await db.exec(
            select(EmploymentHistory).where(EmploymentHistory.id.in_(emp_hist_ids))
        )
        emp_histories = {e.id: e for e in eh_result.all()}

    # Bulk-fetch all PevAttempt rows for these PEV requests.
    attempts_by_pev: dict[int, list[PevAttempt]] = defaultdict(list)
    if pev_ids:
        all_attempts_result = await db.exec(
            select(PevAttempt)
            .where(PevAttempt.pev_request_id.in_(pev_ids))
            .order_by(PevAttempt.sent_at.desc())
        )
        for a in all_attempts_result.all():
            attempts_by_pev[a.pev_request_id].append(a)

    # Bulk-fetch all PevScheduledSend rows for these PEV requests.
    schedules_by_pev: dict[int, list[PevScheduledSend]] = defaultdict(list)
    if pev_ids:
        all_schedules_result = await db.exec(
            select(PevScheduledSend)
            .where(PevScheduledSend.pev_request_id.in_(pev_ids))
            .order_by(PevScheduledSend.scheduled_at.desc())
        )
        for s in all_schedules_result.all():
            schedules_by_pev[s.pev_request_id].append(s)

    enriched = []
    for pev_req in pev_requests:
        enriched.append(
            await _enrich_pev_request(
                db,
                pev_req,
                emp_histories,
                preloaded_attempts=attempts_by_pev.get(pev_req.id, []),
                preloaded_scheduled_sends=schedules_by_pev.get(pev_req.id, []),
            )
        )
    return enriched


@router.get(
    "/{pev_id}",
    response_model=PevRequestDetailRead,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
)
async def get_pev_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
) -> Any:
    """Get a single PEV request with full employment context."""
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    # Base enrichment
    base = await _enrich_pev_request(db, pev_req)
    detail_data = base.model_dump()

    # Load linked EmploymentHistory for employment context
    employment = None
    if pev_req.employment_history_id:
        result = await db.exec(
            select(EmploymentHistory).where(
                EmploymentHistory.id == pev_req.employment_history_id
            )
        )
        employment = result.first()
    if employment:
        detail_data["employer_phone"] = employment.employer_phone
        detail_data["employer_address"] = employment.employer_address
        detail_data["employer_city"] = employment.employer_city
        detail_data["employer_state"] = employment.employer_state
        detail_data["position_held"] = employment.position_held
        detail_data["start_date"] = employment.start_date
        detail_data["end_date"] = employment.end_date

    # Load employer responses from signer's filled_fields
    if pev_req.status == PevRequestStatus.completed and pev_req.esign_agreement_id:
        agreement = await EsignAgreement.find(db, pev_req.esign_agreement_id)
        if agreement and agreement.signers:
            signer = agreement.signers[0]
            if signer.filled_fields:
                detail_data["employer_responses"] = signer.filled_fields

    return PevRequestDetailRead.model_validate(detail_data)


@router.post(
    "/{pev_id}/send",
    response_model=PevRequestRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def send_pev_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    body: PevSendRequest | None = None,
) -> Any:
    """Manually send or resend a PEV request to the employer.

    An optional body can supply a new ``employer_email`` to override what
    is currently stored on the request before sending.
    """
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    # Update email if provided in request body (also sync to EmploymentHistory)
    if body and body.employer_email:
        pev_req.employer_email = body.employer_email
        await pev_req.save(db)
        if pev_req.employment_history_id:
            result = await db.exec(
                select(EmploymentHistory).where(
                    EmploymentHistory.id == pev_req.employment_history_id
                )
            )
            employment = result.first()
            if employment:
                employment.employer_email = body.employer_email
                await employment.save(db)

    # If already linked to a completed/voided agreement use void_and_resend
    if pev_req.esign_agreement_id:
        agreement = await EsignAgreement.find(db, pev_req.esign_agreement_id)
        if agreement and agreement.status.value in ("completed", "voided"):
            await pev_service.void_and_resend(
                db=db,
                pev_request=pev_req,
                triggered_by_user_id=current_user.id,
            )
            await db.refresh(pev_req)
            return await _enrich_pev_request(db, pev_req)

    await pev_service.send_pev_email(
        db=db,
        pev_request=pev_req,
        method=PevAttemptMethod.manual,
        triggered_by_user_id=current_user.id,
    )
    await db.refresh(pev_req)
    return await _enrich_pev_request(db, pev_req)


@router.patch(
    "/{pev_id}",
    response_model=PevRequestRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def update_pev_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    body: PevUpdateRequest,
) -> Any:
    """Update employer email and/or retry interval on a PEV request.

    Also syncs the email back to the linked EmploymentHistory record so
    the application data stays consistent.
    """
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    updated_fields = body.model_dump(exclude_unset=True)
    needs_save = False

    if "employer_email" in updated_fields:
        pev_req.employer_email = updated_fields["employer_email"]
        needs_save = True

    if "retry_interval_days" in updated_fields:
        raw = updated_fields["retry_interval_days"]
        pev_req.retry_interval_days = raw if raw is not None and raw > 0 else None
        needs_save = True

    if needs_save:
        await pev_req.save(db)

    # Sync email to EmploymentHistory if it was updated
    if "employer_email" in updated_fields and pev_req.employment_history_id:
        result = await db.exec(
            select(EmploymentHistory).where(
                EmploymentHistory.id == pev_req.employment_history_id
            )
        )
        employment = result.first()
        if employment:
            employment.employer_email = updated_fields["employer_email"]
            await employment.save(db)

    logger.info(
        "pev_request_updated",
        pev_request_id=pev_req.id,
        driver_id=driver_id,
        updated_by=current_user.id,
        updated_fields=list(updated_fields.keys()),
    )

    return await _enrich_pev_request(db, pev_req)


@router.post(
    "/{pev_id}/schedules",
    response_model=PevScheduledSendRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def create_pev_schedule(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    body: PevScheduleCreateRequest,
) -> Any:
    """Add a one-off future PEV email send schedule."""
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)
    if pev_req.status == PevRequestStatus.completed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot schedule a completed PEV request",
        )
    if not pev_req.employer_email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Employer email is required before scheduling",
        )

    scheduled_at = _as_aware_utc(body.scheduled_at)
    if scheduled_at <= datetime.now(UTC):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Scheduled time must be in the future",
        )

    scheduled_send = PevScheduledSend(
        pev_request_id=pev_req.id,
        scheduled_at=scheduled_at,
        status=PevScheduledSendStatus.pending,
        created_by_user_id=current_user.id,
    )
    await scheduled_send.save(db)

    logger.info(
        "pev_schedule_created",
        pev_request_id=pev_req.id,
        schedule_id=scheduled_send.id,
        scheduled_at=scheduled_at.isoformat(),
        created_by=current_user.id,
    )

    return PevScheduledSendRead.model_validate(scheduled_send, from_attributes=True)


@router.delete(
    "/{pev_id}/schedules/{schedule_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def cancel_pev_schedule(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    schedule_id: int,
) -> None:
    """Cancel a pending one-off PEV email schedule."""
    await _get_pev_request_or_404(db, pev_id, driver_id, client.id)
    scheduled_send = await PevScheduledSend.find(db, schedule_id)
    if scheduled_send is None or scheduled_send.pev_request_id != pev_id:
        raise HTTPException(status_code=404, detail="PEV schedule not found")
    if scheduled_send.status != PevScheduledSendStatus.pending:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only pending schedules can be cancelled",
        )

    scheduled_send.status = PevScheduledSendStatus.cancelled
    await scheduled_send.save(db)

    logger.info(
        "pev_schedule_cancelled",
        pev_request_id=pev_id,
        schedule_id=schedule_id,
        cancelled_by=current_user.id,
    )


@router.post(
    "/{pev_id}/call-logs",
    response_model=PevAttemptRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def create_pev_call_log(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    body: PevCallLogCreateRequest,
) -> Any:
    """Add a manual one-line PEV phone call log to pev_attempts."""
    await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    note = body.note.strip()
    if not note:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Call log note is required",
        )

    attempt = PevAttempt(
        pev_request_id=pev_id,
        sent_at=_as_aware_utc(body.occurred_at or datetime.now(UTC)),
        method=PevAttemptMethod.phone_call,
        triggered_by_user_id=current_user.id,
        success=True,
        email_sent_to=None,
        phone_number=(body.phone_number or "").strip() or None,
        note=note,
    )
    await attempt.save(db)

    logger.info(
        "pev_call_log_created",
        pev_request_id=pev_id,
        attempt_id=attempt.id,
        created_by=current_user.id,
    )

    return PevAttemptRead.model_validate(attempt, from_attributes=True)


@router.post(
    "/send-all",
    response_model=PevBulkSendResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def send_all_pev_requests(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
) -> Any:
    """Bulk send all pending/unsent PEV requests for a candidate.

    Iterates PEV requests in ``pending`` or ``sent`` status that have an
    employer email set and dispatches a manual send for each.

    Returns a summary: ``{"sent": int, "skipped": int, "errors": list[str]}``.
    """
    # Verify driver belongs to this client
    driver = await Driver.find(db, driver_id)
    if not driver or driver.client_id != client.id:
        raise HTTPException(status_code=404, detail="Driver not found")

    result = await db.exec(
        select(PevRequest).where(
            PevRequest.driver_id == driver_id,
            PevRequest.client_id == client.id,
            PevRequest.status.in_([PevRequestStatus.pending, PevRequestStatus.sent]),
            PevRequest.employer_email.is_not(None),
        )
    )
    pev_requests = result.all()

    sent = 0
    skipped = 0
    errors: list[str] = []

    for pev_req in pev_requests:
        if not pev_req.employer_email:
            skipped += 1
            continue
        try:
            await pev_service.send_pev_email(
                db=db,
                pev_request=pev_req,
                method=PevAttemptMethod.manual,
                triggered_by_user_id=current_user.id,
            )
            sent += 1
        except Exception as exc:
            error_msg = f"Failed for pev_request_id={pev_req.id}"
            errors.append(error_msg)
            logger.error(
                "pev_send_all_error",
                pev_request_id=pev_req.id,
                driver_id=driver_id,
                error=str(exc),
            )

    logger.info(
        "pev_send_all_complete",
        driver_id=driver_id,
        sent=sent,
        skipped=skipped,
        errors_count=len(errors),
    )

    return {"sent": sent, "skipped": skipped, "errors": errors}


@router.delete(
    "/{pev_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def delete_pev_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
) -> None:
    """Manually delete a PEV request regardless of its current status.

    Cascades to linked PevAttempt rows (handled by the DB cascade).
    Returns 204 No Content on success.
    """
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    await db.delete(pev_req)
    await db.flush()

    logger.info(
        "pev_request_manually_deleted",
        pev_request_id=pev_id,
        driver_id=driver_id,
        client_id=client.id,
        deleted_by=current_user.id,
        previous_status=pev_req.status.value,
    )


@router.get(
    "/{pev_id}/download",
    response_model=DownloadUrlResponse,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
)
async def download_pev_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
) -> Any:
    """Download the completed PEV PDF for the given PEV request.

    Returns a presigned S3 URL for the final signed PDF artifact.
    Only available once the PEV request is in ``completed`` status.
    """
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    if pev_req.status != PevRequestStatus.completed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PEV request is not completed yet",
        )

    if not pev_req.esign_agreement_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No eSign agreement linked to this PEV request",
        )

    agreement = await EsignAgreement.find(db, pev_req.esign_agreement_id)
    if not agreement:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="eSign agreement not found",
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
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PDF artifact not found",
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
        filename=artifact.filename or f"pev-{pev_req.id}.pdf",
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for document",
        )

    return {"url": url}
