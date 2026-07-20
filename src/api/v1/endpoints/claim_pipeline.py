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
    ClaimStakeholder,
    EstimateKind,
    EstimateStatus,
    Incident,
    IncidentClaim,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from sqlmodel import select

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
)
from src.services.claim_analysis import analyze_claim_timeline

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
    parts = [user.first_name, user.last_name]
    name = " ".join(p for p in parts if p)
    return name or (user.email or "User")


def _user_is_admin(user: User) -> bool:
    return user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)


async def _serialize_event(db: AsyncSessionDep, event: ClaimEvent) -> ClaimEventRead:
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
        if a.s3_key:
            try:
                a_data["download_url"] = s3.get_presigned_download_url(
                    a.s3_key,
                    # TODO: check and authorize the key so it belongs to the right tenant
                    filename=a.filename,
                    content_type=a.mime_type,
                    disposition="inline",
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
# Pipeline (aggregated read + claim-level patch)
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/pipeline",
    response_model=ClaimPipelineRead,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="get_claim_pipeline",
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
        event_reads.append(await _serialize_event(db, ev))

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
        claim=IncidentClaimRead.model_validate(claim.model_dump()),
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
)
async def update_claim_pipeline(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ClaimPipelineUpdate,
) -> Any:
    """Update claim pipeline state. A stage change also logs a stage_advanced /
    stage_reverted event automatically."""
    claim = await _get_claim(db, client.id, incident_id, claim_id)

    update_payload = data.model_dump(exclude_unset=True)
    prior_stage = claim.stage
    new_stage = update_payload.get("stage")

    for k, v in update_payload.items():
        setattr(claim, k, v)

    if new_stage is not None and new_stage != prior_stage:
        claim.stage_changed_at = datetime.now(UTC)
        # Emit stage event
        from_idx = _STAGE_ORDER.index(prior_stage)
        to_idx = _STAGE_ORDER.index(new_stage)
        direction = "advance" if to_idx > from_idx else "back"
        event_type = (
            ClaimEventType.stage_advanced
            if direction == "advance"
            else ClaimEventType.stage_reverted
        )
        verb = "advanced" if direction == "advance" else "reverted"
        db.add(
            ClaimEvent(
                claim_id=claim_id,
                event_type=event_type,
                occurred_at=datetime.now(UTC),
                actor_id=current_user.id,
                actor_name=_actor_name(current_user),
                body=f"Stage {verb} to {new_stage.value}",
                payload={
                    "from": prior_stage.value,
                    "to": new_stage.value,
                    "direction": direction,
                },
            )
        )

    db.add(claim)
    await db.commit()
    await db.refresh(claim)
    return IncidentClaimRead.model_validate(claim.model_dump())


_STAGE_ORDER = [
    "intake",
    "investigation",
    "adjuster_engagement",
    "estimating",
    "negotiation",
    "resolution",
    "closed",
]


# ──────────────────────────────────────────────────────────────────
# Events
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/events",
    response_model=list[ClaimEventRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_events",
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
        out.append(await _serialize_event(db, r))
    return out


@router.post(
    "/incidents/{incident_id}/claims/{claim_id}/events",
    response_model=ClaimEventRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="create_claim_event",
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
    return await _serialize_event(db, event)


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}/events/{event_id}",
    response_model=ClaimEventRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_event",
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
    return await _serialize_event(db, event)


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}/events/{event_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_claim_event",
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
    await db.delete(event)

    if was_payment:
        await db.flush()
        await _recompute_claim_coverage(db, claim)

    await db.commit()


# ──────────────────────────────────────────────────────────────────
# Stakeholders
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders",
    response_model=list[ClaimStakeholderRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_stakeholders",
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
)
async def create_claim_stakeholder(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    data: ClaimStakeholderCreate,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = ClaimStakeholder(claim_id=claim_id, **data.model_dump())
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return ClaimStakeholderRead.model_validate(row.model_dump())


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders/{stakeholder_id}",
    response_model=ClaimStakeholderRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_stakeholder",
)
async def update_claim_stakeholder(
    incident_id: int,
    claim_id: int,
    stakeholder_id: int,
    client: ClientDep,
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
    for k, v in data.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return ClaimStakeholderRead.model_validate(row.model_dump())


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}/stakeholders/{stakeholder_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_claim_stakeholder",
)
async def delete_claim_stakeholder(
    incident_id: int,
    claim_id: int,
    stakeholder_id: int,
    client: ClientDep,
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
    await db.delete(row)
    await db.commit()


# ──────────────────────────────────────────────────────────────────
# Estimates
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/claims/{claim_id}/estimates",
    response_model=list[ClaimEstimateRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_claim_estimates",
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
)
async def create_claim_estimate(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    data: ClaimEstimateCreate,
) -> Any:
    await _get_claim(db, client.id, incident_id, claim_id)
    row = ClaimEstimate(claim_id=claim_id, **data.model_dump())
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return ClaimEstimateRead.model_validate(row.model_dump())


@router.patch(
    "/incidents/{incident_id}/claims/{claim_id}/estimates/{estimate_id}",
    response_model=ClaimEstimateRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_claim_estimate",
)
async def update_claim_estimate(
    incident_id: int,
    claim_id: int,
    estimate_id: int,
    client: ClientDep,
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
    for k, v in data.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return ClaimEstimateRead.model_validate(row.model_dump())


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}/estimates/{estimate_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_claim_estimate",
)
async def delete_claim_estimate(
    incident_id: int,
    claim_id: int,
    estimate_id: int,
    client: ClientDep,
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
    await db.delete(row)
    await db.commit()


# ──────────────────────────────────────────────────────────────────
# Molly analysis (LLM summary + suggested next steps)
# ──────────────────────────────────────────────────────────────────


@router.post(
    "/incidents/{incident_id}/claims/{claim_id}/analyze",
    response_model=ClaimAnalysisRead,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="analyze_claim_pipeline",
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

    try:
        result = await analyze_claim_timeline(
            claim=claim_dict,
            events=event_dicts,
            stakeholders=stakeholder_dicts,
            estimates=estimate_dicts,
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

    return ClaimAnalysisRead.model_validate(result)
