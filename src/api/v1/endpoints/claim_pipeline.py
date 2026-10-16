"""Claim pipeline endpoints — events, stakeholders, estimates, and pipeline state.

Mounted under /api/v1/carriers/{client_id}/compliance, so the full base for these
routes is /api/v1/carriers/{client_id}/compliance/incidents/{incident_id}/claims/{claim_id}/...
"""

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.incident import (
    ClaimEstimate,
    ClaimEvent,
    ClaimEventAttachment,
    ClaimEventType,
    ClaimStage,
    ClaimStakeholder,
    EstimateKind,
    EstimateStatus,
    Incident,
    IncidentClaim,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.services import claim_matter_service
from sqlmodel import select

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.incident import (
    ClaimAnalysisRead,
    ClaimEstimateCreate,
    ClaimEstimateRead,
    ClaimEstimateUpdate,
    ClaimEventAttachmentRead,
    ClaimEventCreate,
    ClaimEventRead,
    ClaimEventUpdate,
    ClaimPipelineRead,
    ClaimPipelineUpdate,
    ClaimStakeholderCreate,
    ClaimStakeholderRead,
    ClaimStakeholderUpdate,
    IncidentClaimRead,
    MatterTemplateRead,
)
from src.services import incident_activity
from src.services.claim_analysis import analyze_claim_timeline
from src.utils.filenames import is_inline_unsafe
from src.utils.s3_keys import is_carrier_s3_key

logger = structlog.get_logger()

router = APIRouter()


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────


async def _get_claim(
    db: AsyncSessionDep, client_id: int, incident_id: int, claim_id: int
) -> IncidentClaim:
    """Fetch a claim, verifying it belongs to the carrier's incident."""
    stmt = (
        select(IncidentClaim)
        .join(Incident, Incident.id == IncidentClaim.incident_id)
        .where(
            IncidentClaim.id == claim_id,
            IncidentClaim.incident_id == incident_id,
            Incident.client_id == client_id,
        )
    )
    claim = (await db.exec(stmt)).one_or_none()
    if claim is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found"
        )
    return claim


def _actor_name(user: User) -> str:
    return incident_activity.actor_display_name(user)


async def _touch_incident(
    db: AsyncSessionDep,
    *,
    incident_id: int,
    actor: User,
    action: str | None = None,
    claim_id: int | None = None,
    changes: dict | None = None,
    label: str | None = None,
) -> None:
    """Roll a case-matter write up to its parent incident.

    Always refreshes the incident's ``updated_by_*`` — work on a matter is
    work on the incident, and the list column has to say so. ``action`` is
    passed only when the write leaves no ``ClaimEvent`` of its own; stage moves
    and logged events already appear on the merged feed through that timeline,
    and logging them again here would show every one of them twice.
    """
    incident = await Incident.find(db, incident_id)
    if incident is None:
        return
    if action is None:
        incident_activity.stamp_updated(incident, actor)
        db.add(incident)
        await db.commit()
        return
    await incident_activity.touch(
        db,
        incident=incident,
        actor=actor,
        action=action,
        claim_id=claim_id,
        changes=changes,
        label=label,
    )


def _user_is_admin(user: User) -> bool:
    return user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)


def _require_carrier_keys(attachments, client_id: int) -> None:
    """Refuse an attachment whose key is not under this carrier's prefix."""
    for att in attachments or []:
        if att.s3_key and not is_carrier_s3_key(att.s3_key, client_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid file reference.",
            )


async def _serialize_event(
    db: AsyncSessionDep, event: ClaimEvent, client_id: int
) -> ClaimEventRead:
    attachments_stmt = (
        select(ClaimEventAttachment)
        .where(ClaimEventAttachment.event_id == event.id)
        .order_by(ClaimEventAttachment.id.asc())
    )
    attachments = (await db.exec(attachments_stmt)).all()
    s3 = get_s3_service()
    attachment_reads: list[ClaimEventAttachmentRead] = []
    for a in attachments:
        a_data = a.model_dump()
        a_data["download_url"] = None
        # A key outside this carrier's prefix is never signed: the row's key
        # came from the client, and signing it would read another carrier's
        # file. The attachment is still listed, without a link.
        if is_carrier_s3_key(a.s3_key, client_id):
            try:
                a_data["download_url"] = s3.get_presigned_download_url(
                    a.s3_key,
                    filename=a.filename,
                    content_type=a.mime_type,
                    # Markup is never previewed inline — that is stored XSS.
                    disposition=(
                        "attachment" if is_inline_unsafe(a.mime_type) else "inline"
                    ),
                )
            except Exception:
                a_data["download_url"] = None
        attachment_reads.append(ClaimEventAttachmentRead.model_validate(a_data))
    return ClaimEventRead(
        id=event.id,
        claim_id=event.claim_id,
        event_type=event.event_type,
        occurred_at=event.occurred_at,
        actor_id=event.actor_id,
        actor_name=event.actor_name,
        body=event.body,
        payload=event.payload or {},
        attachments=attachment_reads,
        created_at=event.created_at,
        updated_at=event.updated_at,
    )


def _payload_amount(payload: dict | None) -> Decimal:
    if not payload:
        return Decimal("0")
    raw = payload.get("amount")
    if raw is None or raw == "":
        return Decimal("0")
    try:
        return Decimal(str(raw))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal("0")


async def _recompute_claim_coverage(db: AsyncSessionDep, claim: IncidentClaim) -> None:
    """Recalculate and persist coverage_limit = Σ payments_received − Σ payments_made
    from the claim's event timeline. Called after any payment_made / payment_received
    event mutation so the field stays in sync."""
    events = (
        await db.exec(
            select(ClaimEvent).where(
                ClaimEvent.claim_id == claim.id,
                ClaimEvent.event_type.in_(  # type: ignore[attr-defined]
                    [ClaimEventType.payment_made, ClaimEventType.payment_received]
                ),
            )
        )
    ).all()
    paid_in = Decimal("0")
    paid_out = Decimal("0")
    for ev in events:
        amt = _payload_amount(ev.payload)
        if ev.event_type == ClaimEventType.payment_received:
            paid_in += amt
        elif ev.event_type == ClaimEventType.payment_made:
            paid_out += amt
    claim.coverage_limit = paid_in - paid_out
    db.add(claim)


# ──────────────────────────────────────────────────────────────────
# Case matter types
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/claims/matter-types",
    response_model=list[MatterTemplateRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_matter_types",
    openapi_extra=agent_brief(
        "Lists the predefined case-matter types and the workflow steps each one seeds. Use it to pick matter_type when opening a claim with create_incident_claim.",
    ),
)
async def list_claim_matter_types(client: ClientDep) -> Any:
    """The predefined case matter types and the workflow each one suggests.

    The client renders these when opening a matter and previews the steps it
    will get; the same templates seed `stage_plan` server-side on create, so
    there is one source of truth for the suggested workflows.
    """
    return [
        MatterTemplateRead(
            value=matter_type,
            label=template["label"],
            description=template["description"],
            handling=template["handling"],
            steps=[
                {"stage": step["stage"], "label": step["label"]}
                for step in template["steps"]
            ],
        )
        for matter_type, template in claim_matter_service.MATTER_TEMPLATES.items()
    ]


# ──────────────────────────────────────────────────────────────────
# Pipeline (aggregated read + claim-level patch)
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/pipeline",
    response_model=ClaimPipelineRead,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="get_claim_pipeline",
    openapi_extra=agent_brief(
        "A claim's whole file in one read: stage, workflow plan, timeline, contacts and estimates. For AI advice on it use analyze_claim_pipeline.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
        },
    ),
)
async def get_claim_pipeline(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    claim = await _get_claim(db, client.id, incident_id, claim_id)

    events = (
        await db.exec(
            select(ClaimEvent)
            .where(ClaimEvent.claim_id == claim_id)
            .order_by(ClaimEvent.occurred_at.desc())
        )
    ).all()
    event_reads: list[ClaimEventRead] = []
    for ev in events:
        event_reads.append(await _serialize_event(db, ev, client.id))

    stakeholders = (
        await db.exec(
            select(ClaimStakeholder)
            .where(ClaimStakeholder.claim_id == claim_id)
            .order_by(ClaimStakeholder.created_at.asc())
        )
    ).all()
    estimates = (
        await db.exec(
            select(ClaimEstimate)
            .where(ClaimEstimate.claim_id == claim_id)
            .order_by(ClaimEstimate.created_at.asc())
        )
    ).all()

    return ClaimPipelineRead(
        claim=IncidentClaimRead.model_validate(
            claim_matter_service.read_payload(claim)
        ),
        events=event_reads,
        stakeholders=[
            ClaimStakeholderRead.model_validate(s.model_dump()) for s in stakeholders
        ],
        estimates=[ClaimEstimateRead.model_validate(e.model_dump()) for e in estimates],
    )


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}",
    response_model=IncidentClaimRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_pipeline",
    openapi_extra=agent_action(
        "other",
        brief="Edits a claim: title, liability, handling, deductible, settlement, workflow plan or current step (a step move logs an event). Messages no one.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "claim_type": "The matter's title, free text (max 200). Renaming does not change matter_type.",
            "matter_type": "Re-label the kind of matter: auto_liability, cargo_damage, physical_damage, criminal_charges, driver_injury or insurance_claim.",
            "stage": "Legacy: jumps to the first workflow step of this stage kind (intake, investigation, assessment, adjuster_engagement, legal_counsel, estimating, medical, repair, court_proceedings, negotiation, resolution, closed). Prefer current_step_id.",
            "current_step_id": "Id of the workflow step the claim is at now (an id from stage_plan in get_claim_pipeline). Moving it logs a stage_advanced or stage_reverted event.",
            "stage_plan": "The whole workflow as a list of steps {id, stage, label, state: pending|done|skipped|not_applicable, custom}. Sent whole: it REPLACES the plan, so copy the current plan and change only what you mean to.",
            "liability": "Who is at fault: our_fault, other_fault, disputed or unknown.",
            "handling": "Who is handling it: in_house, insurance or legal.",
            "deductible_amount": "Deductible in US dollars, e.g. 1000.00.",
            "settlement_amount": "Agreed settlement in US dollars, e.g. 8500.00.",
        },
    ),
)
async def update_claim_pipeline(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimPipelineUpdate,
) -> Any:
    """Update a case matter's pipeline state.

    Accepts the whole `stage_plan` — renamed, skipped, not-applicable and
    custom steps all arrive as one array — plus `current_step_id` for where the
    user is working. Moving the pointer logs a stage_advanced / stage_reverted
    event, so stepping backward when new information turns up is recorded.

    Plain fields — `claim_type` (the matter's title), liability, handling,
    amounts — are applied as sent and land on the incident's activity feed as
    a single `incident.claim_updated` entry with the before/after values.
    """
    claim = await _get_claim(db, client.id, incident_id, claim_id)

    update_payload = data.model_dump(exclude_unset=True)
    prior_plan = list(claim.stage_plan or [])
    prior_step_id = claim.current_step_id
    prior_stage = claim.stage
    prior_label = _step_label(prior_plan, prior_step_id) or _stage_label(prior_stage)

    # `stage` is derived, never assigned: it mirrors whichever plan entry
    # `current_step_id` points at. A caller that sends only `stage` (the
    # pre-case-matters contract) is honoured by moving the pointer to the first
    # step of that kind.
    requested_stage = update_payload.pop("stage", None)
    raw_plan = update_payload.pop("stage_plan", None)

    # A renamed matter keeps whatever the user typed, minus the padding; a
    # title cleared to blank falls back to None so the row reads as untitled
    # rather than as an empty string.
    if "claim_type" in update_payload:
        update_payload["claim_type"] = (
            str(update_payload["claim_type"] or "").strip() or None
        )

    # Only the fields the user set directly. The stage move is deliberately
    # excluded — it gets its own ClaimEvent below, which the activity feed
    # already carries.
    field_changes = incident_activity.diff(claim, update_payload)

    for k, v in update_payload.items():
        setattr(claim, k, v)

    if raw_plan is not None:
        claim.stage_plan = claim_matter_service.normalize_stage_plan(
            raw_plan, claim.matter_type
        )
    elif not claim.stage_plan:
        # Legacy claim being edited for the first time — give it the workflow
        # its matter type suggests before applying the requested move.
        claim.stage_plan = claim_matter_service.build_stage_plan(claim.matter_type)
        claim.current_step_id = claim_matter_service.first_step_id_for_stage(
            claim.stage_plan, prior_stage
        )

    if "current_step_id" not in update_payload and requested_stage is not None:
        claim.current_step_id = claim_matter_service.first_step_id_for_stage(
            claim.stage_plan, requested_stage
        )

    claim_matter_service.sync_claim_to_plan(claim)

    # Two steps can share a stage kind, so the pointer — not `stage` — is what
    # says the user moved. A claim that had no plan is exempt: giving it one
    # sets the pointer for the first time, which is bookkeeping, not a move.
    moved = claim.stage != prior_stage or (
        bool(prior_plan) and claim.current_step_id != prior_step_id
    )
    if moved:
        claim.stage_changed_at = datetime.now(UTC)
        direction = _move_direction(
            prior_plan or claim.stage_plan,
            claim.stage_plan,
            prior_step_id,
            claim.current_step_id,
            prior_stage,
            claim.stage,
        )
        event_type = (
            ClaimEventType.stage_advanced
            if direction == "advance"
            else ClaimEventType.stage_reverted
        )
        verb = "advanced" if direction == "advance" else "reverted"
        new_label = _step_label(
            claim.stage_plan, claim.current_step_id
        ) or _stage_label(claim.stage)
        db.add(
            ClaimEvent(
                claim_id=claim_id,
                event_type=event_type,
                occurred_at=datetime.now(UTC),
                actor_id=current_user.id,
                actor_name=_actor_name(current_user),
                body=f"Stage {verb} to {new_label}",
                payload={
                    "from": prior_stage.value,
                    "to": claim.stage.value,
                    "from_label": prior_label,
                    "to_label": new_label,
                    "direction": direction,
                },
            )
        )

    db.add(claim)
    await db.commit()
    await db.refresh(claim)
    await _touch_incident(
        db,
        incident_id=incident_id,
        actor=current_user,
        action="incident.claim_updated" if field_changes else None,
        claim_id=claim_id,
        changes=field_changes or None,
        label=claim.claim_number or claim.claim_type,
    )
    return IncidentClaimRead.model_validate(claim_matter_service.read_payload(claim))


def _stage_label(stage: ClaimStage) -> str:
    return stage.value.replace("_", " ").title()


def _step_label(plan: list[dict], step_id: str | None) -> str | None:
    if not step_id:
        return None
    for step in plan:
        if step.get("id") == step_id:
            label = str(step.get("label") or "").strip()
            return label or None
    return None


def _index_of(plan: list[dict], step_id: str | None) -> int | None:
    if not step_id:
        return None
    for i, step in enumerate(plan):
        if step.get("id") == step_id:
            return i
    return None


def _move_direction(
    prior_plan: list[dict],
    plan: list[dict],
    prior_step_id: str | None,
    step_id: str | None,
    prior_stage: ClaimStage,
    stage: ClaimStage,
) -> str:
    """Whether the move went forward or back through the matter's workflow.

    Positions come from the plan when both steps are still in it; a step
    deleted in the same request falls back to its position in the prior plan,
    then to the canonical stage order.
    """
    from_idx = _index_of(plan, prior_step_id)
    if from_idx is None:
        from_idx = _index_of(prior_plan, prior_step_id)
    to_idx = _index_of(plan, step_id)
    if from_idx is not None and to_idx is not None:
        return "advance" if to_idx > from_idx else "back"
    try:
        return (
            "advance"
            if _STAGE_ORDER.index(stage.value) > _STAGE_ORDER.index(prior_stage.value)
            else "back"
        )
    except ValueError:
        return "advance"


#: Canonical ordering of every stage kind, used only when plan positions can't
#: settle the direction of a move.
_STAGE_ORDER = [s.value for s in ClaimStage]


# ──────────────────────────────────────────────────────────────────
# Events
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/events",
    response_model=list[ClaimEventRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_events",
    openapi_extra=agent_brief(
        "A claim's timeline, newest first: calls, emails, documents, payments, estimates, stage moves, notes, with files. Incident-wide: list_incident_activity.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
        },
    ),
)
async def list_claim_events(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    rows = (
        await db.exec(
            select(ClaimEvent)
            .where(ClaimEvent.claim_id == claim_id)
            .order_by(ClaimEvent.occurred_at.desc())
        )
    ).all()
    out: list[ClaimEventRead] = []
    for r in rows:
        out.append(await _serialize_event(db, r, client.id))
    return out


@router.post(
    "/incidents/{incident_id}/claims/{claim_id}/events",
    response_model=ClaimEventRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="create_claim_event",
    openapi_extra=agent_action(
        "add_note",
        brief="Logs a claim timeline entry (call, email, payment, note). Pays and sends nothing. Payment events reset coverage_limit; estimate_recorded adds an estimate too.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "event_type": "Kind of entry: call_logged, email_sent, email_received, document_received, document_sent, estimate_recorded, payment_made, payment_received, liability_set, internal_note, followup_created, followup_completed, incident_summary or driver_contact. Cannot be changed later.",
            "occurred_at": "When it happened, ISO 8601 date-time. Defaults to now.",
            "body": "The entry text, e.g. what was said on the call.",
            "payload": 'Structured details by type, e.g. {"amount": 1500.00} for payment_made/payment_received (US dollars). estimate_recorded with amount and kind (our_repair, their_repair, cargo, medical, other; optional status, party) also creates an estimate.',
            "attachments": "Files to link to the entry: list of {filename, mime_type, size_bytes, s3_key}. Use only s3_keys returned by an upload, never invent one.",
        },
    ),
)
async def create_claim_event(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimEventCreate,
) -> Any:
    claim = await _get_claim(db, client.id, incident_id, claim_id)
    _require_carrier_keys(data.attachments, client.id)

    event = ClaimEvent(
        claim_id=claim_id,
        event_type=data.event_type,
        occurred_at=data.occurred_at or datetime.now(UTC),
        actor_id=current_user.id,
        actor_name=_actor_name(current_user),
        body=(data.body or None),
        payload=data.payload or {},
    )
    db.add(event)
    await db.flush()  # need event.id for attachments / estimate

    for att in data.attachments or []:
        db.add(
            ClaimEventAttachment(
                event_id=event.id,
                filename=att.filename,
                mime_type=att.mime_type,
                size_bytes=att.size_bytes,
                s3_key=att.s3_key,
            )
        )

    # Auto-create a ClaimEstimate when an estimate_recorded event carries the right payload
    if event.event_type == ClaimEventType.estimate_recorded:
        payload = data.payload or {}
        amount = payload.get("amount")
        kind_raw = payload.get("kind")
        if amount is not None and kind_raw is not None:
            try:
                kind = EstimateKind(kind_raw)
                status_raw = payload.get("status") or "received"
                est_status = EstimateStatus(status_raw)
                db.add(
                    ClaimEstimate(
                        claim_id=claim_id,
                        event_id=event.id,
                        kind=kind,
                        amount=amount,
                        status=est_status,
                        party=payload.get("party"),
                    )
                )
            except (ValueError, KeyError):
                # Bad payload — log but don't fail the event creation
                logger.warning(
                    "estimate_payload_invalid",
                    claim_id=claim_id,
                    payload=payload,
                )

    if event.event_type in (
        ClaimEventType.payment_made,
        ClaimEventType.payment_received,
    ):
        await db.flush()
        await _recompute_claim_coverage(db, claim)

    await db.commit()
    await db.refresh(event)
    # No action: the event *is* the activity entry, via the claim timeline.
    await _touch_incident(db, incident_id=incident_id, actor=current_user)
    return await _serialize_event(db, event, client.id)


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}/events/{event_id}",
    response_model=ClaimEventRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_event",
    openapi_extra=agent_action(
        "add_note",
        brief="Edits a timeline entry's text, details or files (files REPLACED whole). Author or admin only; type and time are fixed. Payment edits reset coverage_limit.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "event_id": "Id of the event; find it with list_claim_events.",
            "body": "New entry text.",
            "payload": 'New structured details (replaces the old payload), e.g. {"amount": 1500.00} for a payment.',
            "attachments": "New list of {filename, mime_type, size_bytes, s3_key}; REPLACES all files on the entry. Send [] to remove them all.",
        },
    ),
)
async def update_claim_event(
    incident_id: int,
    claim_id: int,
    event_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimEventUpdate,
) -> Any:
    claim = await _get_claim(db, client.id, incident_id, claim_id)
    event = (
        await db.exec(
            select(ClaimEvent).where(
                ClaimEvent.id == event_id, ClaimEvent.claim_id == claim_id
            )
        )
    ).one_or_none()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")

    # Only the actor can edit (system admins bypass)
    if event.actor_id != current_user.id and not _user_is_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the author can edit this event",
        )

    update_payload = data.model_dump(exclude_unset=True)
    if "body" in update_payload:
        event.body = update_payload["body"] or None
    if "payload" in update_payload:
        event.payload = update_payload["payload"] or {}

    if "attachments" in update_payload:
        _require_carrier_keys(data.attachments, client.id)
        # Replace-all semantics: drop existing rows, add new ones.
        existing = (
            await db.exec(
                select(ClaimEventAttachment).where(
                    ClaimEventAttachment.event_id == event.id
                )
            )
        ).all()
        for row in existing:
            await db.delete(row)
        for att in data.attachments or []:
            db.add(
                ClaimEventAttachment(
                    event_id=event.id,
                    filename=att.filename,
                    mime_type=att.mime_type,
                    size_bytes=att.size_bytes,
                    s3_key=att.s3_key,
                )
            )

    db.add(event)

    if event.event_type in (
        ClaimEventType.payment_made,
        ClaimEventType.payment_received,
    ):
        await db.flush()
        await _recompute_claim_coverage(db, claim)

    await db.commit()
    await db.refresh(event)
    await _touch_incident(db, incident_id=incident_id, actor=current_user)
    return await _serialize_event(db, event, client.id)


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}/events/{event_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_claim_event",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes one timeline event from a claim. No undo. Confirm with the user first.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter) on the incident.",
            "event_id": "Id of the event; list_claim_events.",
        },
    ),
)
async def delete_claim_event(
    incident_id: int,
    claim_id: int,
    event_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    claim = await _get_claim(db, client.id, incident_id, claim_id)
    event = (
        await db.exec(
            select(ClaimEvent).where(
                ClaimEvent.id == event_id, ClaimEvent.claim_id == claim_id
            )
        )
    ).one_or_none()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    if event.actor_id != current_user.id and not _user_is_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the author can delete this event",
        )
    was_payment = event.event_type in (
        ClaimEventType.payment_made,
        ClaimEventType.payment_received,
    )
    event_label = event.event_type.value.replace("_", " ")
    await db.delete(event)

    if was_payment:
        await db.flush()
        await _recompute_claim_coverage(db, claim)

    await db.commit()
    # Logged rather than stamp-only: deleting an event removes it from the
    # timeline, so without this the removal leaves no trace anywhere.
    await _touch_incident(
        db,
        incident_id=incident_id,
        actor=current_user,
        action="incident.claim_event_deleted",
        claim_id=claim_id,
        label=event_label,
    )


# ──────────────────────────────────────────────────────────────────
# Stakeholders
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders",
    response_model=list[ClaimStakeholderRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_stakeholders",
    openapi_extra=agent_brief(
        "Lists the contacts on a claim: adjusters, attorneys, witnesses, tow, shop, police, insurer. Not incident adjusters (list_incident_adjusters).",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
        },
    ),
)
async def list_claim_stakeholders(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    rows = (
        await db.exec(
            select(ClaimStakeholder)
            .where(ClaimStakeholder.claim_id == claim_id)
            .order_by(ClaimStakeholder.created_at.asc())
        )
    ).all()
    return [ClaimStakeholderRead.model_validate(r.model_dump()) for r in rows]


@router.post(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders",
    response_model=ClaimStakeholderRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="create_claim_stakeholder",
    openapi_extra=agent_action(
        "other",
        brief="Adds a contact (adjuster, attorney, witness, tow, shop, police, insurer...) to a claim. Record only: nobody is notified. Undo: delete_claim_stakeholder.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "role": "Their part in the claim: adjuster, attorney, other_party_driver, witness, tow, repair_shop, police, insurer or custom. Required.",
            "custom_role": "Role title in words when role is custom, e.g. 'surveyor'.",
            "name": "Contact's full name. Required.",
            "company": "Their company or agency.",
            "phone": "Phone number.",
            "email": "Email address. Recorded only; nothing is sent to it.",
            "driver_id": "Link to one of your drivers; find the id with list_drivers.",
            "vehicle_id": "Link to one of your vehicles; find the id with list_vehicles.",
            "vehicle_unit_number": "Unit number of their vehicle if it is not in your fleet, free text.",
        },
    ),
)
async def create_claim_stakeholder(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimStakeholderCreate,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = ClaimStakeholder(claim_id=claim_id, **data.model_dump())
    db.add(row)
    await db.commit()
    await db.refresh(row)
    await _touch_incident(
        db,
        incident_id=incident_id,
        actor=current_user,
        action="incident.stakeholder_added",
        claim_id=claim_id,
        label=row.name,
    )
    return ClaimStakeholderRead.model_validate(row.model_dump())


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders/{stakeholder_id}",
    response_model=ClaimStakeholderRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_stakeholder",
    openapi_extra=agent_action(
        "other",
        brief="Edits a contact on a claim (only the fields sent change). Record only: nobody is notified. Incident-level adjusters: update_incident_adjuster.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "stakeholder_id": "Id of the stakeholder; find it with list_claim_stakeholders.",
            "role": "New role: adjuster, attorney, other_party_driver, witness, tow, repair_shop, police, insurer or custom.",
            "custom_role": "Role title in words when role is custom.",
            "name": "New full name.",
            "company": "New company or agency.",
            "phone": "New phone number.",
            "email": "New email address. Recorded only; nothing is sent to it.",
            "driver_id": "Link to one of your drivers; find the id with list_drivers.",
            "vehicle_id": "Link to one of your vehicles; find the id with list_vehicles.",
            "vehicle_unit_number": "Unit number of their vehicle if it is not in your fleet.",
        },
    ),
)
async def update_claim_stakeholder(
    incident_id: int,
    claim_id: int,
    stakeholder_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimStakeholderUpdate,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = (
        await db.exec(
            select(ClaimStakeholder).where(
                ClaimStakeholder.id == stakeholder_id,
                ClaimStakeholder.claim_id == claim_id,
            )
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Stakeholder not found")
    payload = data.model_dump(exclude_unset=True)
    changes = incident_activity.diff(row, payload)
    for k, v in payload.items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    if changes:
        await _touch_incident(
            db,
            incident_id=incident_id,
            actor=current_user,
            action="incident.stakeholder_updated",
            claim_id=claim_id,
            changes=changes,
            label=row.name,
        )
    return ClaimStakeholderRead.model_validate(row.model_dump())


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders/{stakeholder_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_claim_stakeholder",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY removes a person or company from a claim's contacts. No undo. Confirm with the user first.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter) on the incident.",
            "stakeholder_id": "Id of the stakeholder; list_claim_stakeholders.",
        },
    ),
)
async def delete_claim_stakeholder(
    incident_id: int,
    claim_id: int,
    stakeholder_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = (
        await db.exec(
            select(ClaimStakeholder).where(
                ClaimStakeholder.id == stakeholder_id,
                ClaimStakeholder.claim_id == claim_id,
            )
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Stakeholder not found")
    name = row.name
    await db.delete(row)
    await db.commit()
    await _touch_incident(
        db,
        incident_id=incident_id,
        actor=current_user,
        action="incident.stakeholder_deleted",
        claim_id=claim_id,
        label=name,
    )


# ──────────────────────────────────────────────────────────────────
# Estimates
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/estimates",
    response_model=list[ClaimEstimateRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_estimates",
    openapi_extra=agent_brief(
        "Lists a claim's repair, cargo and medical cost estimates, oldest first, with amount in dollars, status and party. Totals are not summed.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
        },
    ),
)
async def list_claim_estimates(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    rows = (
        await db.exec(
            select(ClaimEstimate)
            .where(ClaimEstimate.claim_id == claim_id)
            .order_by(ClaimEstimate.created_at.asc())
        )
    ).all()
    return [ClaimEstimateRead.model_validate(r.model_dump()) for r in rows]


@router.post(
    "/incidents/{incident_id}/claims/{claim_id}/estimates",
    response_model=ClaimEstimateRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="create_claim_estimate",
    openapi_extra=agent_action(
        "other",
        brief="Records a cost estimate in US dollars on a claim. Pays nothing. Don't also log an estimate_recorded event: it creates one too. Edit: update_claim_estimate.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "kind": "What it covers: our_repair, their_repair, cargo, medical or other. Required.",
            "amount": "Estimate in US dollars, e.g. 4200.00. Required.",
            "status": "Where it stands: requested, received (default), approved, disputed or paid. A label only; paying happens outside Fleetmule.",
            "party": "Who gave the estimate, e.g. the repair shop's name.",
            "document_filename": "File name of the estimate document, text only (the name is stored, not the file); attach the file with upload_incident_attachment.",
            "event_id": "Timeline event this estimate came from, if any; find it with list_claim_events.",
        },
    ),
)
async def create_claim_estimate(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimEstimateCreate,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = ClaimEstimate(claim_id=claim_id, **data.model_dump())
    db.add(row)
    await db.commit()
    await db.refresh(row)
    await _touch_incident(
        db,
        incident_id=incident_id,
        actor=current_user,
        action="incident.estimate_added",
        claim_id=claim_id,
        label=f"{row.kind.value.replace('_', ' ')} · {row.amount}",
    )
    return ClaimEstimateRead.model_validate(row.model_dump())


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}/estimates/{estimate_id}",
    response_model=ClaimEstimateRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_estimate",
    openapi_extra=agent_action(
        "other",
        brief="Edits a claim estimate (amount, kind, status, party). Record only: no payment is made or reversed. delete_claim_estimate removes it.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
            "estimate_id": "Id of the estimate; find it with list_claim_estimates.",
            "kind": "New kind: our_repair, their_repair, cargo, medical or other.",
            "amount": "New estimate in US dollars, e.g. 4200.00.",
            "status": "New status: requested, received, approved, disputed or paid. A label only.",
            "party": "New source of the estimate.",
            "document_filename": "New estimate document file name.",
        },
    ),
)
async def update_claim_estimate(
    incident_id: int,
    claim_id: int,
    estimate_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimEstimateUpdate,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = (
        await db.exec(
            select(ClaimEstimate).where(
                ClaimEstimate.id == estimate_id,
                ClaimEstimate.claim_id == claim_id,
            )
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Estimate not found")
    payload = data.model_dump(exclude_unset=True)
    changes = incident_activity.diff(row, payload)
    for k, v in payload.items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    if changes:
        await _touch_incident(
            db,
            incident_id=incident_id,
            actor=current_user,
            action="incident.estimate_updated",
            claim_id=claim_id,
            changes=changes,
            label=row.kind.value.replace("_", " "),
        )
    return ClaimEstimateRead.model_validate(row.model_dump())


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}/estimates/{estimate_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_claim_estimate",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes one cost estimate from a claim. No undo. Confirm with the user first.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter) on the incident.",
            "estimate_id": "Id of the estimate; list_claim_estimates.",
        },
    ),
)
async def delete_claim_estimate(
    incident_id: int,
    claim_id: int,
    estimate_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = (
        await db.exec(
            select(ClaimEstimate).where(
                ClaimEstimate.id == estimate_id,
                ClaimEstimate.claim_id == claim_id,
            )
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Estimate not found")
    label = row.kind.value.replace("_", " ")
    await db.delete(row)
    await db.commit()
    await _touch_incident(
        db,
        incident_id=incident_id,
        actor=current_user,
        action="incident.estimate_deleted",
        claim_id=claim_id,
        label=label,
    )


# ──────────────────────────────────────────────────────────────────
# Molly analysis (LLM summary + suggested next steps)
# ──────────────────────────────────────────────────────────────────


async def _record_claim_analysis_usage(
    db: AsyncSessionDep, carrier_id: int, claim_id: int, usage: dict
) -> None:
    """Book the analysis's tokens against the carrier, stamped with the model
    that answered.  Best effort: the analysis already succeeded, and a usage
    write failing must not turn that into a 5xx."""
    if not usage:
        return
    try:
        from fleetmule_core.services.usage.llm_usage import (  # noqa: PLC0415
            CATEGORY_CLAIM_ANALYSIS,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            record_usage,
        )

        if not (usage.get("input_tokens") or usage.get("output_tokens")):
            return
        await record_usage(
            db=db,
            carrier_id=carrier_id,
            user_id=None,
            category=CATEGORY_CLAIM_ANALYSIS,
            source="claim_pipeline",
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            model_spec=usage.get("model_spec"),
            cost_usd=usage.get("cost_usd"),
            metadata={"claim_id": claim_id},
        )
    except Exception:
        await db.rollback()
        logger.warning(
            "claim_analysis_usage_record_failed", claim_id=claim_id, exc_info=True
        )


@router.post(
    "/incidents/{incident_id}/claims/{claim_id}/analyze",
    response_model=ClaimAnalysisRead,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="analyze_claim_pipeline",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Molly AI reads a claim's timeline, contacts and estimates and returns a summary and next-step advice. Changes nothing; fresh each call, takes seconds.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter); it is listed in get_incident under claims.",
        },
    ),
)
async def analyze_claim_pipeline(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> Any:
    """Run Molly over the claim's full activity timeline and return a
    summary plus suggested next steps.

    Stateless — the result is not persisted. Callers should treat the
    response as fresh advice each time they ask for it.
    """
    claim = await _get_claim(db, client.id, incident_id, claim_id)

    events = (
        await db.exec(
            select(ClaimEvent)
            .where(ClaimEvent.claim_id == claim_id)
            .order_by(ClaimEvent.occurred_at.asc())
        )
    ).all()
    stakeholders = (
        await db.exec(
            select(ClaimStakeholder)
            .where(ClaimStakeholder.claim_id == claim_id)
            .order_by(ClaimStakeholder.created_at.asc())
        )
    ).all()
    estimates = (
        await db.exec(
            select(ClaimEstimate)
            .where(ClaimEstimate.claim_id == claim_id)
            .order_by(ClaimEstimate.created_at.asc())
        )
    ).all()

    event_dicts = [
        {
            "event_type": e.event_type.value
            if hasattr(e.event_type, "value")
            else e.event_type,
            "occurred_at": e.occurred_at.isoformat() if e.occurred_at else None,
            "actor_name": e.actor_name,
            "body": e.body,
            "payload": e.payload or {},
        }
        for e in events
    ]
    stakeholder_dicts = [
        {
            "role": s.role.value if hasattr(s.role, "value") else s.role,
            "custom_role": s.custom_role,
            "name": s.name,
            "company": s.company,
        }
        for s in stakeholders
    ]
    estimate_dicts = [
        {
            "kind": e.kind.value if hasattr(e.kind, "value") else e.kind,
            "amount": str(e.amount),
            "status": e.status.value if hasattr(e.status, "value") else e.status,
            "party": e.party,
        }
        for e in estimates
    ]
    claim_dict = {
        "stage": claim.stage.value if hasattr(claim.stage, "value") else claim.stage,
        "claim_number": getattr(claim, "claim_number", None),
        "claim_type": getattr(claim, "claim_type", None),
        "liability": (
            claim.liability.value
            if getattr(claim, "liability", None) and hasattr(claim.liability, "value")
            else getattr(claim, "liability", None)
        ),
        "deductible_amount": (
            str(claim.deductible_amount)
            if getattr(claim, "deductible_amount", None) is not None
            else None
        ),
        "settlement_amount": (
            str(claim.settlement_amount)
            if getattr(claim, "settlement_amount", None) is not None
            else None
        ),
    }

    usage: dict = {}
    try:
        result = await analyze_claim_timeline(
            claim=claim_dict,
            events=event_dicts,
            stakeholders=stakeholder_dicts,
            estimates=estimate_dicts,
            usage_out=usage,
        )
    except RuntimeError as exc:
        # Misconfigured environment (e.g. no GOOGLE_API_KEY)
        logger.warning(
            "claim_analysis_unavailable",
            claim_id=claim_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Molly analysis is not configured on this environment.",
        ) from exc
    except Exception as exc:
        logger.exception("claim_analysis_failed", claim_id=claim_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to analyse the activity timeline.",
        ) from exc

    await _record_claim_analysis_usage(db, client.id, claim_id, usage)

    return ClaimAnalysisRead.model_validate(result)
