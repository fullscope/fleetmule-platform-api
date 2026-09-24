"""PEV (Previous Employment Verification) endpoints.

Nested under /carriers/{client_id}/candidates/{driver_id}/pev.
"""

import asyncio
import re
import uuid as _uuid_mod
from collections import defaultdict
from datetime import UTC, datetime, timedelta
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
    PevConversationLink,
    PevRequest,
    PevRequestStatus,
    PevResponse,
    PevResponseChannel,
    PevScheduledSend,
    PevScheduledSendStatus,
)
from fleetmule_core.models.task import Task
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.services.pev_service import pev_service
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlmodel import select

from src.api.agent_action import agent_action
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
    PevCallHistoryRead,
    PevCallLogCreateRequest,
    PevContactSummaryRead,
    PevConversationLinkRead,
    PevCreateRequest,
    PevLinkConversationRequest,
    PevRequestDetailRead,
    PevRequestRead,
    PevResponseRead,
    PevScheduleCreateRequest,
    PevScheduledSendRead,
    PevSendRequest,
    PevSmsMessageRead,
    PevSmsThreadRead,
    PevTimelineEventRead,
    PevUpdateRequest,
)
from src.services.pev_contact_history import (
    PevCallRecord,
    PevCallScope,
    PevContactHistory,
    PevSmsThreadRecord,
    effective_employer_phone,
    load_pev_contact_history,
    refresh_pev_summary,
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
    preloaded_responses: list[PevResponse] | None = None,
    tasks_by_id: dict[int, Task] | None = None,
    preloaded_history: PevContactHistory | None = None,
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

    ``preloaded_history`` follows the same convention for the Inbox contact
    history — calls and text exchanges — which is matched on the employer phone
    rather than stored against the PEV request. See
    :mod:`src.services.pev_contact_history`.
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
    # Resolve the employer's number: the PEV's own copy wins, the linked
    # application's is the fallback. One definition, shared with the matcher —
    # the number shown and dialled has to be the number a reply is matched
    # against. Use the pre-loaded map when available to avoid N+1 queries in
    # the list endpoint.
    employment: EmploymentHistory | None = None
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
    data.employer_phone = effective_employer_phone(pev_req, employment)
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

    if preloaded_responses is not None:
        responses = preloaded_responses
    else:
        responses_result = await db.exec(
            select(PevResponse)
            .where(PevResponse.pev_request_id == pev_req.id)
            .order_by(PevResponse.received_at.desc())
        )
        responses = list(responses_result.all())

    # Resolve linked follow-up task status for reply events. Use the pre-loaded
    # map (list endpoint bulk-fetch) when available; otherwise load per-record.
    if tasks_by_id is None:
        tasks_by_id = {}
        for r in responses:
            if r.task_id and r.task_id not in tasks_by_id:
                task = await Task.find(db, r.task_id)
                if task is not None:
                    tasks_by_id[r.task_id] = task

    data.attempts = [
        PevAttemptRead.model_validate(a, from_attributes=True) for a in attempts
    ]
    data.scheduled_sends = [
        PevScheduledSendRead.model_validate(s, from_attributes=True)
        for s in scheduled_sends
    ]
    data.responses = [
        PevResponseRead.model_validate(r, from_attributes=True) for r in responses
    ]

    # Calls are matched live off the Inbox, not stored here, so a single-record
    # caller resolves them the same way the list endpoint does — just for one
    # scope. Skipped entirely when no employer phone is known and nothing has
    # been verified by phone, since the phone is the whole of the live match.
    calls_by_message = _call_responses_by_message(responses)
    sms_by_conversation = _sms_responses_by_conversation(responses)
    if preloaded_history is None:
        history = await load_pev_contact_history(
            db,
            carrier_id=pev_req.client_id,
            scopes=[_pev_call_scope(pev_req, data.employer_phone)],
            pinned_messages={pev_req.id: set(calls_by_message)},
            pinned_conversations={pev_req.id: set(sms_by_conversation)},
            linked_conversations={
                pev_req.id: await pev_service.linked_conversation_ids(db, pev_req.id)
            },
        )
        contact_history = history.get(pev_req.id) or PevContactHistory()
    else:
        contact_history = preloaded_history

    # The PEV's one summary and one task. The task's status is resolved here so
    # the Summary tab can offer "Complete task" without a second request.
    summary_task = None
    if pev_req.contact_task_id:
        summary_task = tasks_by_id.get(pev_req.contact_task_id) or await Task.find(
            db, pev_req.contact_task_id
        )
    data.verification_summary = PevContactSummaryRead(
        summary=pev_req.contact_summary,
        verdict=pev_req.contact_verdict,
        recommend_complete=pev_req.contact_recommend_complete,
        suggested_actions=[
            a for a in (pev_req.contact_suggested_actions or []) if isinstance(a, str)
        ],
        generated_at=pev_req.contact_summary_at,
        task_id=pev_req.contact_task_id,
        task_status=(
            getattr(summary_task.status, "value", None) if summary_task else None
        ),
        contact_count=(
            len(attempts)
            + len(contact_history.calls)
            + sum(t.message_count for t in contact_history.sms_threads)
            + len([r for r in responses if r.channel == PevResponseChannel.email])
        ),
    )

    data.calls = [_to_call_read(c, calls_by_message) for c in contact_history.calls]
    data.sms_threads = [
        _to_sms_read(t, sms_by_conversation) for t in contact_history.sms_threads
    ]
    data.timeline_events = _build_pev_timeline_events(
        attempts=attempts,
        scheduled_sends=scheduled_sends,
        responses=responses,
        tasks_by_id=tasks_by_id,
        calls=contact_history.calls,
        sms_threads=contact_history.sms_threads,
    )
    return data


async def _links_by_pev(db: AsyncSession, pev_ids: list[int]) -> dict[int, set[int]]:
    """Conversations explicitly opened for each of these PEV requests.

    Bulk form of ``pev_service.linked_conversation_ids`` — one query for the
    whole candidate rather than one per request.
    """
    if not pev_ids:
        return {}
    result = await db.exec(
        select(
            PevConversationLink.pev_request_id,
            PevConversationLink.uc_conversation_id,
        ).where(PevConversationLink.pev_request_id.in_(pev_ids))
    )
    links: dict[int, set[int]] = {pev_id: set() for pev_id in pev_ids}
    for pev_request_id, conversation_id in result.all():
        links.setdefault(pev_request_id, set()).add(conversation_id)
    return links


def _sms_responses_by_conversation(
    responses: list[PevResponse],
) -> dict[int, PevResponse]:
    """Text-channel responses keyed by the conversation each was recorded from.

    One per exchange, which is what makes a three-text answer one task rather
    than three.
    """
    return {
        r.uc_conversation_id: r
        for r in responses
        if r.channel == PevResponseChannel.sms and r.uc_conversation_id is not None
    }


def _to_sms_read(
    record: PevSmsThreadRecord,
    sms_by_conversation: dict[int, PevResponse] | None = None,
) -> PevSmsThreadRead:
    response = (sms_by_conversation or {}).get(record.conversation_id)
    return PevSmsThreadRead(
        response_id=response.id if response else None,
        conversation_id=record.conversation_id,
        inbox_id=record.inbox_id,
        contact_name=record.contact_name,
        phone_number=record.phone_number,
        started_at=record.started_at,
        occurred_at=record.occurred_at,
        message_count=record.message_count,
        inbound_count=record.inbound_count,
        last_direction=record.last_direction,
        last_preview=record.last_preview,
        messages=[
            PevSmsMessageRead(
                message_id=m.message_id,
                occurred_at=m.occurred_at,
                direction=m.direction,
                body=m.body,
            )
            for m in record.messages
        ],
    )


def _sms_title(record: PevSmsThreadRecord) -> str:
    if record.inbound_count == 0:
        return "Texted employer"
    return "Employer replied by text"


def _sms_description(record: PevSmsThreadRecord) -> str | None:
    """The preview line, attributed so it is clear who said it."""
    if not record.last_preview:
        return None
    who = "Employer" if record.last_direction == "inbound" else "You"
    return f"{who}: {record.last_preview}"


def _call_responses_by_message(
    responses: list[PevResponse],
) -> dict[int, PevResponse]:
    """Phone-channel responses keyed by the call message each was recorded from.

    Only these rows have a ``uc_message_id``, and it is how a stored verdict
    and its follow-up task find their way onto the right entry in the call log.
    """
    return {
        r.uc_message_id: r
        for r in responses
        if r.channel == PevResponseChannel.call and r.uc_message_id is not None
    }


def _pev_call_scope(pev_req: PevRequest, employer_phone: str | None) -> PevCallScope:
    """The window of time a PEV request may claim calls to its employer in.

    Opens when the request was created and closes when it was verified: one
    employer phone can serve two drivers' requests, and an unbounded match
    would show every call ever placed to that employer on both pages.
    """
    return PevCallScope(
        pev_request_id=pev_req.id,
        phone=employer_phone,
        since=pev_req.created_at,
        until=pev_req.completed_at,
    )


def _to_call_read(
    record: PevCallRecord,
    calls_by_message: dict[int, PevResponse] | None = None,
) -> PevCallHistoryRead:
    response = (calls_by_message or {}).get(record.message_id)
    return PevCallHistoryRead(
        response_id=response.id if response else None,
        message_id=record.message_id,
        conversation_id=record.conversation_id,
        inbox_id=record.inbox_id,
        call_sid=record.call_sid,
        occurred_at=record.occurred_at,
        direction=record.direction,
        status=record.status,
        duration_seconds=record.duration_seconds,
        is_voicemail=record.is_voicemail,
        contact_name=record.contact_name,
        phone_number=record.phone_number,
        has_recording=record.has_recording,
        transcript_status=record.transcript_status,
        summary_status=record.summary_status,
        summary=record.summary,
        key_points=record.key_points,
    )


def _format_call_duration(seconds: int | None) -> str | None:
    if not seconds:
        return None
    return f"{seconds // 60}:{seconds % 60:02d}"


def _call_title(record: PevCallRecord) -> str:
    if record.is_voicemail:
        return "Voicemail from employer"
    if record.status in ("no-answer", "busy"):
        return "Call not answered"
    if record.status in ("failed", "canceled"):
        return "Call failed"
    return "Called employer" if record.direction == "outbound" else "Employer called"


def _call_status_note(record: PevCallRecord) -> str | None:
    """Why this entry has no summary yet, when it has none."""
    if record.summary_status == "processing":
        return "Summary in progress"
    if record.transcript_status == "processing":
        return "Transcribing the recording"
    if record.summary_status == "failed":
        return "Summary unavailable"
    if not record.has_recording:
        return "No recording was kept for this call"
    return None


def _call_description(record: PevCallRecord) -> str | None:
    """The line that stands in for the note a recruiter used to have to type.

    The AI summary when there is one, and otherwise why there is not one yet,
    so the entry is never blank while the transcript and summary catch up. It
    carries neither the duration nor the number: both are fields of their own
    on the event, and every reader already shows them beside this line.
    """
    return record.summary or _call_status_note(record)


_VERDICT_LABELS = {
    "confirmed": "Employment confirmed",
    "not_confirmed": "Employer did not confirm",
    "unclear": "Inconclusive",
}


def _call_report_note(record: PevCallRecord, response: PevResponse | None) -> str:
    """The PDF log's Notes cell for a matched call.

    Unlike the timeline event, the report has no field of its own for how long
    the call ran, so the duration is folded in here. Molly's verdict is folded
    in too where the call was recorded as a verification: whether the employer
    confirmed is the fact an auditor reads this row for.
    """
    duration = _format_call_duration(record.duration_seconds)
    head = f"{_call_title(record)} ({duration})" if duration else _call_title(record)
    detail = _call_description(record)
    note = f"{head} — {detail}" if detail else head
    label = _VERDICT_LABELS.get(response.ai_verdict) if response else None
    return f"{note} [{label}]" if label else note


def _sms_report_note(thread: PevSmsThreadRecord, response: PevResponse | None) -> str:
    """The PDF log's Notes cell for a text exchange."""
    counted = (
        f"{thread.message_count} message{'' if thread.message_count == 1 else 's'}"
    )
    head = f"Text exchange ({counted})"
    detail = _sms_description(thread)
    note = f"{head} — {detail}" if detail else head
    label = _VERDICT_LABELS.get(response.ai_verdict) if response else None
    return f"{note} [{label}]" if label else note


def _build_pev_timeline_events(
    *,
    attempts: list[PevAttempt],
    scheduled_sends: list[PevScheduledSend],
    responses: list[PevResponse] | None = None,
    tasks_by_id: dict[int, Task] | None = None,
    calls: list[PevCallRecord] | None = None,
    sms_threads: list[PevSmsThreadRecord] | None = None,
) -> list[PevTimelineEventRead]:
    events: list[PevTimelineEventRead] = []
    tasks_by_id = tasks_by_id or {}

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

    calls_by_message = _call_responses_by_message(list(responses or []))

    for response in responses or []:
        # A phone or text answer is a PevResponse too, but each belongs on its
        # own entry — rendering it here as well would show the verification
        # twice.
        if response.channel != PevResponseChannel.email:
            continue
        task = tasks_by_id.get(response.task_id) if response.task_id else None
        task_status = getattr(task.status, "value", None) if task else None
        preview = (response.body_text or "").strip()
        if len(preview) > 280:
            preview = preview[:280].rstrip() + "…"
        sender = response.from_name or response.from_email
        events.append(
            PevTimelineEventRead(
                id=f"response-{response.id}",
                type="email_reply",
                occurred_at=response.received_at,
                status="received",
                title=f"Employer replied{f' — {sender}' if sender else ''}",
                description=preview or response.subject or None,
                task_id=response.task_id,
                task_status=task_status,
                ai_verdict=response.ai_verdict,
                ai_recommend_complete=response.ai_recommend_complete,
                ai_summary=response.ai_summary,
            )
        )

    for record in calls or []:
        events.append(
            PevTimelineEventRead(
                id=f"call-{record.message_id}",
                type="call_history",
                occurred_at=record.occurred_at,
                status=record.status,
                title=_call_title(record),
                description=_call_description(record),
                call=_to_call_read(record, calls_by_message),
            )
        )

    sms_by_conversation = _sms_responses_by_conversation(list(responses or []))

    for thread in sms_threads or []:
        events.append(
            PevTimelineEventRead(
                id=f"sms-{thread.conversation_id}",
                type="sms_thread",
                occurred_at=thread.occurred_at,
                status="received" if thread.inbound_count else "sent",
                title=_sms_title(thread),
                description=_sms_description(thread),
                sms=_to_sms_read(thread, sms_by_conversation),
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

    IMPORTANT: newly-created rows are committed immediately so that subsequent
    requests (e.g. POST /{pev_id}/send) can look them up in a fresh session.
    Without the commit the rows are only flushed — visible inside the current
    session but rolled back when the session closes at the end of the GET
    request, causing every mutation endpoint to return 404.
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

        created_any = False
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
                    created_any = True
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

        # Commit so the new rows survive beyond this request's session.
        # flush() alone makes rows visible within the current session but
        # they are rolled back when the session closes without a commit.
        if created_any:
            await db.commit()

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


@router.post(
    "/",
    response_model=PevRequestRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="create_pev_request",
    openapi_extra=agent_action("update_driver"),
)
async def create_pev_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    body: PevCreateRequest,
) -> Any:
    """Create a standalone PEV request not linked to an employment history entry.

    Allows users to initiate a previous-employment verification for any
    employer, even when no corresponding application entry exists.

    Note: creating a PEV request does NOT auto-send an email to the employer.
    Use ``POST /{pev_id}/send`` to dispatch the verification email after creation.
    """
    client_id_val: int = client.id  # type: ignore[assignment]

    # Verify driver belongs to this client
    driver = await Driver.find(db, driver_id)
    if not driver or driver.client_id != client_id_val:
        raise HTTPException(status_code=404, detail="Driver not found")

    pev_request = PevRequest(
        employment_history_id=None,
        driver_id=driver_id,
        client_id=client_id_val,
        employer_name=body.employer_name,
        employer_email=str(body.employer_email) if body.employer_email else None,
        status=PevRequestStatus.pending,
    )
    await pev_request.save(db)

    logger.info(
        "pev_request_created_standalone",
        pev_request_id=pev_request.id,
        driver_id=driver_id,
        client_id=client_id_val,
        employer_name=body.employer_name,
        created_by=current_user.id,
    )

    return await _enrich_pev_request(db, pev_request)


@router.get(
    "/",
    response_model=list[PevRequestRead],
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="list_pev_requests",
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

    # Bulk-fetch all inbound PevResponse rows + their linked follow-up tasks.
    responses_by_pev: dict[int, list[PevResponse]] = defaultdict(list)
    response_task_ids: list[int] = []
    if pev_ids:
        all_responses_result = await db.exec(
            select(PevResponse)
            .where(PevResponse.pev_request_id.in_(pev_ids))
            .order_by(PevResponse.received_at.desc())
        )
        for r in all_responses_result.all():
            responses_by_pev[r.pev_request_id].append(r)
            if r.task_id:
                response_task_ids.append(r.task_id)

    tasks_by_id: dict[int, Task] = {}
    if response_task_ids:
        tasks_result = await db.exec(select(Task).where(Task.id.in_(response_task_ids)))
        tasks_by_id = {t.id: t for t in tasks_result.all()}

    links_by_pev = await _links_by_pev(db, pev_ids)

    # Bulk-match the Inbox call history for every request in one pass, using
    # the employer phones already loaded above, and pin the calls that have
    # already been recorded as verifications so an edited phone number cannot
    # drop one off the log.
    history_by_pev = await load_pev_contact_history(
        db,
        carrier_id=client_id_val,
        scopes=[
            _pev_call_scope(
                p,
                effective_employer_phone(p, emp_histories.get(p.employment_history_id)),
            )
            for p in pev_requests
        ],
        pinned_messages={
            p.id: set(_call_responses_by_message(responses_by_pev.get(p.id, [])))
            for p in pev_requests
        },
        pinned_conversations={
            p.id: set(_sms_responses_by_conversation(responses_by_pev.get(p.id, [])))
            for p in pev_requests
        },
        linked_conversations=links_by_pev,
    )

    enriched = []
    for pev_req in pev_requests:
        enriched.append(
            await _enrich_pev_request(
                db,
                pev_req,
                emp_histories,
                preloaded_attempts=attempts_by_pev.get(pev_req.id, []),
                preloaded_scheduled_sends=schedules_by_pev.get(pev_req.id, []),
                preloaded_responses=responses_by_pev.get(pev_req.id, []),
                tasks_by_id=tasks_by_id,
                preloaded_history=history_by_pev.get(pev_req.id),
            )
        )
    return enriched


@router.get(
    "/{pev_id}",
    response_model=PevRequestDetailRead,
    dependencies=[Depends(require_carrier_permission("hiring.view"))],
    operation_id="get_pev_request",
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
    operation_id="send_pev_request",
    openapi_extra=agent_action("send_external_message"),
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

    # Update email if provided in request body
    if body and body.employer_email:
        pev_req.employer_email = body.employer_email
        await pev_req.save(db)

    # If already linked to a completed/voided agreement use void_and_resend
    if pev_req.esign_agreement_id:
        agreement = await EsignAgreement.find(db, pev_req.esign_agreement_id)
        if agreement and agreement.status.value in ("completed", "voided"):
            await pev_service.void_and_resend(
                db=db,
                pev_request=pev_req,
                triggered_by_user_id=current_user.id,
            )
            await refresh_pev_summary(db, pev_req.id)
            await db.refresh(pev_req)
            return await _enrich_pev_request(db, pev_req)

    await pev_service.send_pev_email(
        db=db,
        pev_request=pev_req,
        method=PevAttemptMethod.manual,
        triggered_by_user_id=current_user.id,
    )
    # A send changes where the verification stands ("sent twice, no reply"), so
    # the summary is re-read before the response is built.
    await refresh_pev_summary(db, pev_req.id)
    await db.refresh(pev_req)
    return await _enrich_pev_request(db, pev_req)


@router.patch(
    "/{pev_id}",
    response_model=PevRequestRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="update_pev_request",
    openapi_extra=agent_action("update_driver"),
)
async def update_pev_request(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    body: PevUpdateRequest,
) -> Any:
    """Update employer contact details and/or retry interval on a PEV request.

    PEV records are independent of the Driver Application — changes here
    do NOT sync back to the linked EmploymentHistory record.  When the
    retry interval is updated and the PEV has been sent, ``next_retry_at``
    is recalculated relative to the last successful attempt.

    ``employer_phone`` is the number the page's call and text actions dial and
    the number a reply is matched against, so correcting it here immediately
    changes what the contact log matches. Sending an empty string clears the
    override and restores the fallback to the application's number.
    """
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    updated_fields = body.model_dump(exclude_unset=True)
    needs_save = False

    if "employer_email" in updated_fields:
        pev_req.employer_email = updated_fields["employer_email"]
        needs_save = True

    if "employer_phone" in updated_fields:
        raw = updated_fields["employer_phone"]
        # Blank means "no override" rather than "no phone": the application's
        # number comes back, which is what a recruiter clearing the field is
        # asking for.
        pev_req.employer_phone = (raw or "").strip() or None
        needs_save = True

    if "retry_interval_days" in updated_fields:
        raw = updated_fields["retry_interval_days"]
        pev_req.retry_interval_days = raw if raw is not None and raw > 0 else None
        needs_save = True

    if needs_save:
        await pev_req.save(db)

    # Recalculate next_retry_at when retry_interval_days is changed and the
    # request is in "sent" status with an active retry schedule.
    if (
        "retry_interval_days" in updated_fields
        and pev_req.status == PevRequestStatus.sent
        and pev_req.next_retry_at is not None
    ):
        last_attempt_result = await db.exec(
            select(PevAttempt)
            .where(
                PevAttempt.pev_request_id == pev_req.id,
                PevAttempt.success == True,  # noqa: E712
            )
            .order_by(PevAttempt.sent_at.desc())
            .limit(1)
        )
        last_attempt = last_attempt_result.first()
        if last_attempt:
            if pev_req.retry_interval_days and pev_req.retry_interval_days > 0:
                pev_req.next_retry_at = last_attempt.sent_at + timedelta(
                    days=pev_req.retry_interval_days
                )
            else:
                # Reverted to default — use pev_service singleton's RETRY_SCHEDULE_DAYS
                delay = pev_service.RETRY_SCHEDULE_DAYS.get(pev_req.auto_attempts_sent)
                pev_req.next_retry_at = (
                    last_attempt.sent_at + timedelta(days=delay) if delay else None
                )
            await pev_req.save(db)
            logger.info(
                "pev_next_retry_recalculated",
                pev_request_id=pev_req.id,
                next_retry_at=pev_req.next_retry_at,
                retry_interval_days=pev_req.retry_interval_days,
            )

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
    operation_id="create_pev_schedule",
    openapi_extra=agent_action("update_driver"),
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
    operation_id="cancel_pev_schedule",
    openapi_extra=agent_action("update_driver"),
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
    "/{pev_id}/conversations",
    response_model=PevConversationLinkRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="link_pev_conversation",
    openapi_extra=agent_action("NO_SIDE_EFFECT"),
)
async def link_pev_conversation(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    pev_id: int,
    body: PevLinkConversationRequest,
) -> Any:
    """Record that a UnifiedChat conversation was opened for this PEV.

    Called by the PEV screen the moment it starts a call or a text. Every other
    tie between a PEV and a thread is inferred from the employer's phone number
    and the carrier stamped on the message — and a conversation opened on the
    shared platform inbox carries no carrier at all, so without this the call
    would reach the Inbox and nothing else. Stating the link also survives the
    employer's number later being corrected.

    Idempotent: linking the same thread twice returns the existing row.
    """
    pev_req = await _get_pev_request_or_404(db, pev_id, driver_id, client.id)

    conversation = await UcConversation.find(db, body.conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    # A conversation on the shared platform inbox has no carrier of its own, and
    # that is the case this route exists for — so only a conversation claimed by
    # *another* carrier is refused.
    if conversation.carrier_id is not None and conversation.carrier_id != client.id:
        raise HTTPException(status_code=404, detail="Conversation not found")

    link = await pev_service.link_conversation(
        db,
        pev_req.id,
        conversation.id,
        created_by_user_id=current_user.id,
    )
    if link is None:
        raise HTTPException(status_code=404, detail="PEV request not found")

    # The thread is now part of this PEV's history, so the summary that reads
    # that history is stale.
    await refresh_pev_summary(db, pev_req.id)

    logger.info(
        "pev_conversation_link_created",
        pev_request_id=pev_req.id,
        conversation_id=conversation.id,
        user_id=current_user.id,
    )
    return link


@router.post(
    "/{pev_id}/call-logs",
    response_model=PevAttemptRead,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="create_pev_call_log",
    openapi_extra=agent_action("add_note"),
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

    # A logged note is contact too: it moves the count the summary quotes.
    await refresh_pev_summary(db, pev_id)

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
    operation_id="send_all_pev_requests",
    openapi_extra=agent_action("send_external_message"),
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
            await refresh_pev_summary(db, pev_req.id)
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
    operation_id="delete_pev_request",
    openapi_extra=agent_action("delete_record"),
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
    await db.commit()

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
    operation_id="download_pev_pdf",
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


@router.post(
    "/report",
    response_model=DownloadUrlResponse,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
    operation_id="generate_pev_report",
    openapi_extra=agent_action("file_document"),
)
async def generate_pev_report(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
) -> Any:
    """Generate a PDF log report of all PEV attempts for a candidate.

    Fetches all PEV requests and their attempts (excluding ``scheduled``
    method attempts), generates a PDF, uploads it to S3, creates an
    EntityDocument record, and returns a presigned download URL.
    """
    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.document import (
        DocumentStatus,
        EntityDocument,
        EntityDocumentFile,
        EntityType,
    )
    from fleetmule_core.services.docs.pdf import pdf_service

    client_id_val: int = client.id  # type: ignore[assignment]

    # Verify driver belongs to this client
    driver = await Driver.find(db, driver_id)
    if not driver or driver.client_id != client_id_val:
        raise HTTPException(status_code=404, detail="Driver not found")

    # Fetch all PEV requests for this driver
    pev_result = await db.exec(
        select(PevRequest)
        .where(
            PevRequest.driver_id == driver_id,
            PevRequest.client_id == client_id_val,
        )
        .order_by(PevRequest.created_at.asc())
    )
    pev_requests = list(pev_result.all())

    if not pev_requests:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No PEV requests found for this driver",
        )

    pev_ids = [p.id for p in pev_requests]

    # Bulk-fetch all attempts, filtering out "scheduled" method entries
    all_attempts_result = await db.exec(
        select(PevAttempt)
        .where(
            PevAttempt.pev_request_id.in_(pev_ids),
            PevAttempt.method != PevAttemptMethod.scheduled,
        )
        .order_by(PevAttempt.sent_at.asc())
    )
    all_attempts = list(all_attempts_result.all())

    # Group attempts by PEV request id
    attempts_by_pev: dict[int, list[PevAttempt]] = defaultdict(list)
    for attempt in all_attempts:
        attempts_by_pev[attempt.pev_request_id].append(attempt)

    # Calls placed from the platform belong in the log the DOT auditor reads,
    # the same as the ones a recruiter typed a note for. They are matched off
    # the Inbox at report time for the same reason the page matches them live.
    emp_hist_ids = [
        p.employment_history_id
        for p in pev_requests
        if p.employment_history_id is not None
    ]
    employments: dict[int, EmploymentHistory] = {}
    if emp_hist_ids:
        eh_result = await db.exec(
            select(EmploymentHistory).where(EmploymentHistory.id.in_(emp_hist_ids))
        )
        employments = {e.id: e for e in eh_result.all()}

    verified_by_pev: dict[int, list[PevResponse]] = defaultdict(list)
    if pev_ids:
        phone_responses_result = await db.exec(
            select(PevResponse).where(
                PevResponse.pev_request_id.in_(pev_ids),
                PevResponse.channel != PevResponseChannel.email,
            )
        )
        for response in phone_responses_result.all():
            verified_by_pev[response.pev_request_id].append(response)

    history_by_pev = await load_pev_contact_history(
        db,
        carrier_id=client_id_val,
        scopes=[
            _pev_call_scope(
                p, effective_employer_phone(p, employments.get(p.employment_history_id))
            )
            for p in pev_requests
        ],
        pinned_messages={
            p.id: set(_call_responses_by_message(verified_by_pev.get(p.id, [])))
            for p in pev_requests
        },
        pinned_conversations={
            p.id: set(_sms_responses_by_conversation(verified_by_pev.get(p.id, [])))
            for p in pev_requests
        },
        linked_conversations=await _links_by_pev(db, pev_ids),
    )

    # Load carrier name for the report header
    carrier = await Client.find(db, client_id_val)
    carrier_name = carrier.name if carrier else f"Carrier #{client_id_val}"
    driver_name = f"{driver.first_name} {driver.last_name}".strip()
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    # Build the data structure expected by generate_pev_log_report_pdf
    pev_request_dicts = []
    for pev_req in pev_requests:
        attempt_dicts = [
            {
                "sent_at": a.sent_at,
                "method": getattr(a.method, "value", str(a.method)),
                "success": a.success,
                "email_sent_to": a.email_sent_to,
                "phone_number": a.phone_number,
                "note": a.note,
                "error_message": a.error_message,
            }
            for a in attempts_by_pev.get(pev_req.id, [])
        ]
        verified = verified_by_pev.get(pev_req.id, [])
        call_responses_by_message = _call_responses_by_message(verified)
        sms_responses_by_conversation = _sms_responses_by_conversation(verified)
        history = history_by_pev.get(pev_req.id) or PevContactHistory()
        attempt_dicts.extend(
            {
                "sent_at": record.occurred_at,
                "method": PevAttemptMethod.phone_call.value,
                "success": record.status == "completed",
                "email_sent_to": None,
                "phone_number": record.phone_number,
                "note": _call_report_note(
                    record, call_responses_by_message.get(record.message_id)
                ),
                "error_message": None,
            }
            for record in history.calls
        )
        # A text exchange is one row in the log, the way it is one entry on the
        # page. ``phone_call`` is reused as the method because the report's
        # legend has no SMS label and the note says which it was — adding a
        # value to that native enum is a migration this feature does not need.
        attempt_dicts.extend(
            {
                "sent_at": thread.occurred_at,
                "method": PevAttemptMethod.phone_call.value,
                "success": thread.inbound_count > 0,
                "email_sent_to": None,
                "phone_number": thread.phone_number,
                "note": _sms_report_note(
                    thread,
                    sms_responses_by_conversation.get(thread.conversation_id),
                ),
                "error_message": None,
            }
            for thread in history.sms_threads
        )
        attempt_dicts.sort(key=lambda a: _as_aware_utc(a["sent_at"]))
        pev_request_dicts.append(
            {
                "employer_name": pev_req.employer_name or "Unknown Employer",
                "employer_email": pev_req.employer_email,
                "status": getattr(pev_req.status, "value", str(pev_req.status)),
                "created_at": pev_req.created_at,
                "completed_at": pev_req.completed_at,
                "attempts": attempt_dicts,
            }
        )

    # Generate PDF in a thread to avoid blocking the event loop
    pdf_bytes = await asyncio.to_thread(
        pdf_service.generate_pev_log_report_pdf,
        driver_name=driver_name,
        carrier_name=carrier_name,
        pev_requests=pev_request_dicts,
        generated_at=generated_at,
    )

    # Upload to S3
    report_uuid = str(_uuid_mod.uuid4())
    s3_key = (
        f"clients/{client_id_val}/candidate/{driver_id}/PEV Report/{report_uuid}.pdf"
    )
    safe_driver_name = re.sub(r"[^\w\-.]", "_", driver_name)
    filename = f"PEV_Report_{safe_driver_name}_{generated_at[:10]}.pdf"

    s3_service = get_s3_service()
    success = s3_service.upload_file(
        file_content=pdf_bytes,
        object_name=s3_key,
        content_type="application/pdf",
    )
    if not success:
        logger.error(
            "pev_report_s3_upload_failed",
            driver_id=driver_id,
            client_id=client_id_val,
            s3_key=s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload PEV report to storage",
        )

    # Create EntityDocument + EntityDocumentFile records
    entity_doc = EntityDocument(
        client_id=client_id_val,
        entity_type=EntityType.candidate,
        entity_id=driver_id,
        document_type="PEV Report",
        status=DocumentStatus.valid,
        notes=f"Generated: {generated_at}",
    )
    await entity_doc.save(db)

    doc_file = EntityDocumentFile(
        document_id=entity_doc.id,
        s3_key=s3_key,
        filename=filename,
        mime_type="application/pdf",
        size_bytes=len(pdf_bytes),
        is_primary=True,
        uploaded_by_id=str(current_user.id),
    )
    await doc_file.save(db)

    logger.info(
        "pev_report_generated",
        driver_id=driver_id,
        client_id=client_id_val,
        document_id=entity_doc.id,
        s3_key=s3_key,
        generated_by=current_user.id,
    )

    # Generate presigned download URL
    url = s3_service.get_presigned_download_url(
        object_name=s3_key,
        expiration=3600,
        filename=filename,
    )

    if not url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate download URL for PEV report",
        )

    return {"url": url}
