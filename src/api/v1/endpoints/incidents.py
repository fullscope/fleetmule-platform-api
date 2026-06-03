"""Incidents & Claims endpoints — CRUD scoped to a carrier.

Routes are nested under /api/v1/carriers/{client_id}/compliance/incidents.

The parent endpoint accepts the nested ``claims``, ``vehicles``, and
``other_participants`` collections; they are saved atomically with the parent
using replace-all semantics. Attachments (S3-backed) are uploaded via the
dedicated ``/attachments`` route after the parent exists.
"""

from datetime import UTC, datetime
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
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.incident import (
    Incident,
    IncidentAdjuster,
    IncidentAttachment,
    IncidentAttachmentScope,
    IncidentClaim,
    IncidentNote,
    IncidentOtherParticipant,
    IncidentStatus,
    IncidentVehicle,
    IncidentVehicleRole,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from sqlmodel import func, select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.incident import (
    IncidentAdjusterCreate,
    IncidentAdjusterRead,
    IncidentAdjusterUpdate,
    IncidentAttachmentRead,
    IncidentAttachmentUpdate,
    IncidentClaimCreate,
    IncidentClaimRead,
    IncidentCreate,
    IncidentDetailRead,
    IncidentNoteCreate,
    IncidentNoteRead,
    IncidentNoteUpdate,
    IncidentOtherParticipantCreate,
    IncidentOtherParticipantRead,
    IncidentRead,
    IncidentSummary,
    IncidentUpdate,
    IncidentVehicleCreate,
    IncidentVehicleRead,
    PresignedMediaUploadRequest,
    PresignedMediaUploadResponse,
)
from src.utils.filenames import (
    resolve_content_type,
    sanitize_filename,
)

logger = structlog.get_logger()

router = APIRouter()

MAX_ATTACHMENT_FILE_SIZE = 100 * 1024 * 1024  # 100 MB


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────


async def _generate_incident_number(db: AsyncSessionDep, client_id: int) -> str:
    """Generate a default human-friendly incident number for the carrier."""
    year = datetime.now(UTC).year
    prefix = f"INC-{year}-"
    stmt = (
        select(func.count())
        .select_from(Incident)
        .where(Incident.client_id == client_id)
    )
    result = await db.exec(stmt)
    count = result.one() if hasattr(result, "one") else result.scalar() or 0
    if isinstance(count, tuple):
        count = count[0]
    return f"{prefix}{int(count) + 1:05d}"


def _driver_display_name(driver: Driver | None) -> str | None:
    if driver is None:
        return None
    parts = [
        p
        for p in (
            getattr(driver, "first_name", None),
            getattr(driver, "last_name", None),
        )
        if p
    ]
    return " ".join(parts) if parts else None


async def _serialize_incident(db: AsyncSessionDep, incident: Incident) -> IncidentRead:
    driver_name = None
    co_driver_name = None
    driver_ids = [
        i for i in (incident.driver_id, incident.co_driver_id) if i is not None
    ]
    if driver_ids:
        rows = (
            await db.exec(
                select(Driver.id, Driver.first_name, Driver.last_name).where(
                    Driver.id.in_(driver_ids)
                )
            )
        ).all()
        name_map = {r[0]: " ".join(p for p in (r[1], r[2]) if p) or None for r in rows}
        if incident.driver_id:
            driver_name = name_map.get(incident.driver_id)
        if incident.co_driver_id:
            co_driver_name = name_map.get(incident.co_driver_id)

    veh_rows = (
        await db.exec(
            select(
                IncidentVehicle.role,
                IncidentVehicle.vehicle_id,
                IncidentVehicle.condition,
                Vehicle.unit_number,
            )
            .join(Vehicle, Vehicle.id == IncidentVehicle.vehicle_id, isouter=True)
            .where(IncidentVehicle.incident_id == incident.id)
        )
    ).all()
    tractor = next(
        (r for r in veh_rows if r[0] == IncidentVehicleRole.tractor),
        None,
    )
    trailer = next(
        (r for r in veh_rows if r[0] == IncidentVehicleRole.trailer),
        None,
    )

    claims = [
        IncidentClaimRead.model_validate(c.model_dump())
        for c in (
            await db.exec(
                select(IncidentClaim).where(IncidentClaim.incident_id == incident.id)
            )
        ).all()
    ]

    data = incident.model_dump()
    data["driver_name"] = driver_name
    data["co_driver_name"] = co_driver_name
    data["tractor_vehicle_id"] = tractor[1] if tractor else None
    data["tractor_condition"] = tractor[2] if tractor else None
    data["tractor_unit_number"] = tractor[3] if tractor else None
    data["trailer_vehicle_id"] = trailer[1] if trailer else None
    data["trailer_condition"] = trailer[2] if trailer else None
    data["trailer_unit_number"] = trailer[3] if trailer else None
    data["claims"] = claims
    return IncidentRead.model_validate(data)


def _attachment_to_read(s3, a: IncidentAttachment) -> IncidentAttachmentRead:
    a_data = a.model_dump()
    try:
        a_data["download_url"] = s3.get_presigned_download_url(
            a.s3_key,
            filename=a.filename,
            content_type=a.mime_type,
            disposition="inline",
        )
    except Exception:
        a_data["download_url"] = None
    return IncidentAttachmentRead.model_validate(a_data)


async def _load_note_attachments(
    db: AsyncSessionDep, note_ids: list[int]
) -> dict[int, list[IncidentAttachmentRead]]:
    if not note_ids:
        return {}
    rows = (
        await db.exec(
            select(IncidentAttachment)
            .where(IncidentAttachment.note_id.in_(note_ids))
            .order_by(IncidentAttachment.uploaded_at.asc())
        )
    ).all()
    s3 = get_s3_service()
    grouped: dict[int, list[IncidentAttachmentRead]] = {}
    for a in rows:
        if a.note_id is None:
            continue
        grouped.setdefault(a.note_id, []).append(_attachment_to_read(s3, a))
    return grouped


async def _load_incident_detail(
    db: AsyncSessionDep, incident: Incident
) -> IncidentDetailRead:
    base = await _serialize_incident(db, incident)

    veh_rows = (
        await db.exec(
            select(IncidentVehicle).where(IncidentVehicle.incident_id == incident.id)
        )
    ).all()
    veh_ids = [v.vehicle_id for v in veh_rows if v.vehicle_id is not None]
    unit_map: dict[int, str | None] = {}
    if veh_ids:
        unit_rows = (
            await db.exec(
                select(Vehicle.id, Vehicle.unit_number).where(Vehicle.id.in_(veh_ids))
            )
        ).all()
        unit_map = {row[0]: row[1] for row in unit_rows}
    vehicles: list[IncidentVehicleRead] = []
    for v in veh_rows:
        v_data = v.model_dump()
        v_data["vehicle_unit_number"] = (
            unit_map.get(v.vehicle_id) if v.vehicle_id is not None else None
        )
        vehicles.append(IncidentVehicleRead.model_validate(v_data))

    other_participants = [
        IncidentOtherParticipantRead.model_validate(p.model_dump())
        for p in (
            await db.exec(
                select(IncidentOtherParticipant).where(
                    IncidentOtherParticipant.incident_id == incident.id
                )
            )
        ).all()
    ]

    att_rows = (
        await db.exec(
            select(IncidentAttachment).where(
                IncidentAttachment.incident_id == incident.id
            )
        )
    ).all()
    s3 = get_s3_service()
    attachments: list[IncidentAttachmentRead] = []
    note_attachments: dict[int, list[IncidentAttachmentRead]] = {}
    for a in att_rows:
        read = _attachment_to_read(s3, a)
        if a.note_id is None:
            attachments.append(read)
        else:
            note_attachments.setdefault(a.note_id, []).append(read)

    adj_rows = (
        await db.exec(
            select(IncidentAdjuster)
            .where(IncidentAdjuster.incident_id == incident.id)
            .order_by(IncidentAdjuster.created_at.asc())
        )
    ).all()
    adjusters = [IncidentAdjusterRead.model_validate(a.model_dump()) for a in adj_rows]

    note_rows = (
        await db.exec(
            select(IncidentNote)
            .where(IncidentNote.incident_id == incident.id)
            .order_by(IncidentNote.created_at.desc())
        )
    ).all()
    author_ids = {n.created_by_id for n in note_rows if n.created_by_id is not None}
    author_name_map: dict[int, str | None] = {}
    if author_ids:
        rows = (
            await db.exec(
                select(User.id, User.first_name, User.last_name).where(
                    User.id.in_(author_ids)
                )
            )
        ).all()
        author_name_map = {
            r[0]: " ".join(p for p in (r[1], r[2]) if p) or None for r in rows
        }
    notes: list[IncidentNoteRead] = []
    for n in note_rows:
        n_data = n.model_dump()
        n_data["created_by_name"] = (
            author_name_map.get(n.created_by_id) if n.created_by_id else None
        )
        n_data["attachments"] = note_attachments.get(n.id, [])
        notes.append(IncidentNoteRead.model_validate(n_data))

    detail = base.model_dump()
    detail["vehicles"] = vehicles
    detail["other_participants"] = other_participants
    detail["attachments"] = attachments
    detail["adjusters"] = adjusters
    detail["notes"] = notes
    return IncidentDetailRead.model_validate(detail)


async def _get_incident(
    db: AsyncSessionDep, client_id: int, incident_id: int
) -> Incident:
    stmt = select(Incident).where(
        Incident.id == incident_id, Incident.client_id == client_id
    )
    result = await db.exec(stmt)
    incident = result.one_or_none()
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found"
        )
    return incident


async def _validate_vehicle_belongs_to_carrier(
    db: AsyncSessionDep, client_id: int, vehicle_id: int
) -> None:
    stmt = select(Vehicle.id).where(
        Vehicle.id == vehicle_id, Vehicle.client_id == client_id
    )
    if (await db.exec(stmt)).one_or_none() is None:
        raise HTTPException(status_code=400, detail="Vehicle not found for carrier")


async def _validate_driver_belongs_to_carrier(
    db: AsyncSessionDep, client_id: int, driver_id: int
) -> None:
    stmt = select(Driver.id).where(
        Driver.id == driver_id, Driver.client_id == client_id
    )
    if (await db.exec(stmt)).one_or_none() is None:
        raise HTTPException(status_code=400, detail="Driver not found for carrier")


async def _replace_claims(
    db: AsyncSessionDep, incident_id: int, items: list[IncidentClaimCreate]
) -> None:
    existing = (
        await db.exec(
            select(IncidentClaim).where(IncidentClaim.incident_id == incident_id)
        )
    ).all()
    for row in existing:
        await db.delete(row)
    for item in items:
        row = IncidentClaim(
            incident_id=incident_id, **item.model_dump(exclude_unset=True)
        )
        db.add(row)


async def _replace_vehicles(
    db: AsyncSessionDep,
    client_id: int,
    incident_id: int,
    items: list[IncidentVehicleCreate],
) -> None:
    for item in items:
        if item.vehicle_id is not None:
            await _validate_vehicle_belongs_to_carrier(db, client_id, item.vehicle_id)
    existing = (
        await db.exec(
            select(IncidentVehicle).where(IncidentVehicle.incident_id == incident_id)
        )
    ).all()
    for row in existing:
        await db.delete(row)
    for item in items:
        row = IncidentVehicle(
            incident_id=incident_id, **item.model_dump(exclude_unset=True)
        )
        db.add(row)


async def _replace_other_participants(
    db: AsyncSessionDep,
    incident_id: int,
    items: list[IncidentOtherParticipantCreate],
) -> None:
    existing = (
        await db.exec(
            select(IncidentOtherParticipant).where(
                IncidentOtherParticipant.incident_id == incident_id
            )
        )
    ).all()
    for row in existing:
        await db.delete(row)
    for item in items:
        row = IncidentOtherParticipant(
            incident_id=incident_id, **item.model_dump(exclude_unset=True)
        )
        db.add(row)


# ──────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/summary",
    response_model=IncidentSummary,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
)
async def incidents_summary(client: ClientDep, db: AsyncSessionDep) -> IncidentSummary:
    total_stmt = (
        select(func.count())
        .select_from(Incident)
        .where(Incident.client_id == client.id)
    )
    open_stmt = total_stmt.where(Incident.status == IncidentStatus.open)
    resolved_stmt = total_stmt.where(Incident.status == IncidentStatus.resolved)
    claims_stmt = (
        select(func.count())
        .select_from(IncidentClaim)
        .join(Incident, Incident.id == IncidentClaim.incident_id)
        .where(Incident.client_id == client.id)
    )

    def _scalar(v: Any) -> int:
        return int(v[0]) if isinstance(v, tuple) else int(v)

    total = _scalar((await db.exec(total_stmt)).one())
    open_count = _scalar((await db.exec(open_stmt)).one())
    resolved_count = _scalar((await db.exec(resolved_stmt)).one())
    claims_count = _scalar((await db.exec(claims_stmt)).one())

    return IncidentSummary(
        total_incidents=total,
        open_incidents=open_count,
        resolved_incidents=resolved_count,
        total_claims=claims_count,
    )


# ──────────────────────────────────────────────────────────────────
# Parent CRUD
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents",
    response_model=FleetPage[IncidentRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
)
async def list_incidents(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    status_filter: IncidentStatus | None = Query(default=None, alias="status"),
    is_resolved: bool | None = Query(default=None),
    driver_id: int | None = None,
    search: str | None = Query(None, max_length=200),
):
    stmt = select(Incident).where(Incident.client_id == client.id)
    if status_filter is not None:
        stmt = stmt.where(Incident.status == status_filter)
    if is_resolved is True:
        stmt = stmt.where(Incident.status == IncidentStatus.resolved)
    elif is_resolved is False:
        stmt = stmt.where(Incident.status != IncidentStatus.resolved)
    if driver_id is not None:
        stmt = stmt.where(
            (Incident.driver_id == driver_id) | (Incident.co_driver_id == driver_id)
        )
    if search:
        escaped = escape_ilike(search)
        stmt = stmt.where(
            Incident.incident_number.ilike(f"%{escaped}%")
            | Incident.location.ilike(f"%{escaped}%")
            | Incident.description.ilike(f"%{escaped}%")
        )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "incident_datetime": Incident.incident_datetime,
            "created_at": Incident.created_at,
            "status": Incident.status,
            "severity": Incident.severity,
            "incident_number": Incident.incident_number,
            "cargo_type": Incident.cargo_type,
        },
        default_column=Incident.incident_datetime,
    )

    async def transform(items: list[Incident]) -> list[IncidentRead]:
        driver_ids: set[int] = set()
        for inc in items:
            if inc.driver_id:
                driver_ids.add(inc.driver_id)
            if inc.co_driver_id:
                driver_ids.add(inc.co_driver_id)
        name_map: dict[int, str | None] = {}
        if driver_ids:
            rows = (
                await db.exec(
                    select(Driver.id, Driver.first_name, Driver.last_name).where(
                        Driver.id.in_(driver_ids)
                    )
                )
            ).all()
            for row in rows:
                parts = [p for p in (row[1], row[2]) if p]
                name_map[row[0]] = " ".join(parts) if parts else None

        incident_ids = [inc.id for inc in items if inc.id is not None]
        tractor_map: dict[int, dict[str, Any]] = {}
        trailer_map: dict[int, dict[str, Any]] = {}
        claims_map: dict[int, list[IncidentClaimRead]] = {}
        if incident_ids:
            veh_rows = (
                await db.exec(
                    select(
                        IncidentVehicle.incident_id,
                        IncidentVehicle.role,
                        IncidentVehicle.vehicle_id,
                        IncidentVehicle.condition,
                        Vehicle.unit_number,
                    )
                    .join(
                        Vehicle,
                        Vehicle.id == IncidentVehicle.vehicle_id,
                        isouter=True,
                    )
                    .where(IncidentVehicle.incident_id.in_(incident_ids))
                )
            ).all()
            for (
                incident_id,
                role,
                vehicle_id,
                condition,
                unit_number,
            ) in veh_rows:
                payload = {
                    "vehicle_id": vehicle_id,
                    "condition": condition,
                    "unit_number": unit_number,
                }
                if role == IncidentVehicleRole.tractor:
                    tractor_map.setdefault(incident_id, payload)
                elif role == IncidentVehicleRole.trailer:
                    trailer_map.setdefault(incident_id, payload)

            claim_rows = (
                await db.exec(
                    select(IncidentClaim).where(
                        IncidentClaim.incident_id.in_(incident_ids)
                    )
                )
            ).all()
            for c in claim_rows:
                claims_map.setdefault(c.incident_id, []).append(
                    IncidentClaimRead.model_validate(c.model_dump())
                )

        out: list[IncidentRead] = []
        for inc in items:
            data = inc.model_dump()
            data["driver_name"] = name_map.get(inc.driver_id) if inc.driver_id else None
            data["co_driver_name"] = (
                name_map.get(inc.co_driver_id) if inc.co_driver_id else None
            )
            tractor = tractor_map.get(inc.id) or {}
            trailer = trailer_map.get(inc.id) or {}
            data["tractor_vehicle_id"] = tractor.get("vehicle_id")
            data["tractor_condition"] = tractor.get("condition")
            data["tractor_unit_number"] = tractor.get("unit_number")
            data["trailer_vehicle_id"] = trailer.get("vehicle_id")
            data["trailer_condition"] = trailer.get("condition")
            data["trailer_unit_number"] = trailer.get("unit_number")
            data["claims"] = claims_map.get(inc.id, [])
            out.append(IncidentRead.model_validate(data))
        return out

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/incidents",
    response_model=IncidentDetailRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def create_incident(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentCreate,
) -> Any:
    payload = data.model_dump(exclude_unset=True)
    claims = payload.pop("claims", None)
    vehicles = payload.pop("vehicles", None)
    other_participants = payload.pop("other_participants", None)

    if payload.get("status") is None:
        payload["status"] = IncidentStatus.open

    supplied_number = payload.pop("incident_number", None)
    if isinstance(supplied_number, str):
        supplied_number = supplied_number.strip() or None
    incident_number = supplied_number or await _generate_incident_number(db, client.id)

    if payload.get("driver_id") is not None:
        await _validate_driver_belongs_to_carrier(db, client.id, payload["driver_id"])
    if payload.get("co_driver_id") is not None:
        await _validate_driver_belongs_to_carrier(
            db, client.id, payload["co_driver_id"]
        )

    incident = Incident(
        client_id=client.id,
        incident_number=incident_number,
        created_by_id=current_user.id,
        **payload,
    )
    await incident.save(db)
    await db.flush()

    if claims is not None:
        await _replace_claims(
            db, incident.id, [IncidentClaimCreate(**c) for c in claims]
        )
    if vehicles is not None:
        await _replace_vehicles(
            db,
            client.id,
            incident.id,
            [IncidentVehicleCreate(**v) for v in vehicles],
        )
    if other_participants is not None:
        await _replace_other_participants(
            db,
            incident.id,
            [IncidentOtherParticipantCreate(**p) for p in other_participants],
        )

    await db.commit()
    await db.refresh(incident)
    return await _load_incident_detail(db, incident)


@router.get(
    "/incidents/{incident_id}",
    response_model=IncidentDetailRead,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
)
async def get_incident(incident_id: int, client: ClientDep, db: AsyncSessionDep) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    return await _load_incident_detail(db, incident)


@router.patch(
    "/incidents/{incident_id}",
    response_model=IncidentDetailRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def update_incident(
    incident_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    data: IncidentUpdate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    update_payload = data.model_dump(exclude_unset=True)

    # Claims are managed through dedicated claim endpoints, not this one.
    # _replace_claims would delete and recreate every row, wiping pipeline
    # state (stage, settlement, deductible, liability, handling).
    update_payload.pop("claims", None)
    vehicles = update_payload.pop("vehicles", None)
    other_participants = update_payload.pop("other_participants", None)

    if (
        update_payload.get("driver_id") is not None
        and update_payload["driver_id"] != incident.driver_id
    ):
        await _validate_driver_belongs_to_carrier(
            db, client.id, update_payload["driver_id"]
        )
    if (
        update_payload.get("co_driver_id") is not None
        and update_payload["co_driver_id"] != incident.co_driver_id
    ):
        await _validate_driver_belongs_to_carrier(
            db, client.id, update_payload["co_driver_id"]
        )

    new_status = update_payload.get("status")
    if new_status == IncidentStatus.resolved and incident.resolved_at is None:
        incident.resolved_at = datetime.now(UTC)
    elif (
        new_status is not None
        and new_status != IncidentStatus.resolved
        and incident.resolved_at is not None
    ):
        incident.resolved_at = None

    for key, value in update_payload.items():
        setattr(incident, key, value)
    db.add(incident)
    await db.flush()

    if vehicles is not None:
        await _replace_vehicles(
            db,
            client.id,
            incident.id,
            [IncidentVehicleCreate(**v) for v in vehicles],
        )
    if other_participants is not None:
        await _replace_other_participants(
            db,
            incident.id,
            [IncidentOtherParticipantCreate(**p) for p in other_participants],
        )

    await db.commit()
    await db.refresh(incident)
    return await _load_incident_detail(db, incident)


@router.delete(
    "/incidents/{incident_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def delete_incident(
    incident_id: int, client: ClientDep, db: AsyncSessionDep
) -> None:
    incident = await _get_incident(db, client.id, incident_id)
    await db.delete(incident)
    await db.commit()


# ──────────────────────────────────────────────────────────────────
# Claims (per-incident)
# ──────────────────────────────────────────────────────────────────


@router.post(
    "/incidents/{incident_id}/claims",
    response_model=IncidentClaimRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def create_incident_claim(
    incident_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    data: IncidentClaimCreate,
) -> Any:
    """Create a single claim under an existing incident.

    Use this instead of PATCH /incidents/{id} with a claims array — the parent
    PATCH ignores claims to avoid wiping per-claim pipeline state.
    """
    incident = await _get_incident(db, client.id, incident_id)
    claim = IncidentClaim(
        incident_id=incident.id, **data.model_dump(exclude_unset=True)
    )
    db.add(claim)
    await db.commit()
    await db.refresh(claim)
    return IncidentClaimRead.model_validate(claim.model_dump())


# ──────────────────────────────────────────────────────────────────
# Attachments (S3-backed)
# ──────────────────────────────────────────────────────────────────


def _build_attachment_s3_key(
    client_id: int,
    incident_id: int,
    filename: str,
    scope: IncidentAttachmentScope = IncidentAttachmentScope.incident,
) -> str:
    safe_name = sanitize_filename(filename)
    return (
        f"clients/{client_id}/incidents/{incident_id}"
        f"/attachments/{scope.value}/{safe_name}"
    )


@router.post(
    "/incidents/{incident_id}/attachments/presign",
    response_model=PresignedMediaUploadResponse,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def presign_incident_attachment_upload(
    incident_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    request: PresignedMediaUploadRequest,
    scope: IncidentAttachmentScope = Query(IncidentAttachmentScope.incident),
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    s3 = get_s3_service()
    s3_key = _build_attachment_s3_key(client.id, incident.id, request.filename, scope)
    response = s3.generate_presigned_url(
        object_name=s3_key,
        content_type=request.content_type,
    )
    if not response:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate presigned URL",
        )
    return PresignedMediaUploadResponse(
        upload_url=response["url"], fields=response["fields"], s3_key=s3_key
    )


@router.post(
    "/incidents/{incident_id}/attachments",
    response_model=IncidentAttachmentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def upload_incident_attachment(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    file: UploadFile = File(...),
    description: str | None = Form(None),
    scope: IncidentAttachmentScope = Form(IncidentAttachmentScope.incident),
    note_id: int | None = Form(None),
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)

    if note_id is not None:
        note_stmt = select(IncidentNote).where(
            IncidentNote.id == note_id,
            IncidentNote.incident_id == incident.id,
        )
        if (await db.exec(note_stmt)).one_or_none() is None:
            raise HTTPException(status_code=404, detail="Note not found")

    file_content = await file.read()
    file_size = len(file_content)
    if file_size > MAX_ATTACHMENT_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds {MAX_ATTACHMENT_FILE_SIZE // (1024 * 1024)}MB",
        )

    filename = sanitize_filename(file.filename or "")
    content_type = resolve_content_type(
        file_content, file.content_type or "application/octet-stream"
    )
    s3_key = _build_attachment_s3_key(client.id, incident.id, filename, scope)

    s3 = get_s3_service()
    success = s3.upload_file(
        file_content=file_content, object_name=s3_key, content_type=content_type
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage",
        )

    attachment = IncidentAttachment(
        incident_id=incident.id,
        note_id=note_id,
        scope=scope,
        s3_key=s3_key,
        filename=filename,
        mime_type=content_type,
        size_bytes=file_size,
        description=description,
        uploaded_by_id=current_user.id,
    )
    await attachment.save(db)
    await db.commit()
    await db.refresh(attachment)

    out = attachment.model_dump()
    try:
        out["download_url"] = s3.get_presigned_download_url(
            attachment.s3_key,
            filename=attachment.filename,
            content_type=attachment.mime_type,
            disposition="inline",
        )
    except Exception:
        out["download_url"] = None
    return IncidentAttachmentRead.model_validate(out)


@router.patch(
    "/incidents/{incident_id}/attachments/{attachment_id}",
    response_model=IncidentAttachmentRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def update_incident_attachment(
    incident_id: int,
    attachment_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    data: IncidentAttachmentUpdate,
) -> Any:
    await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAttachment).where(
        IncidentAttachment.id == attachment_id,
        IncidentAttachment.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    for k, v in data.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    out = row.model_dump()
    s3 = get_s3_service()
    try:
        out["download_url"] = s3.get_presigned_download_url(
            row.s3_key,
            filename=row.filename,
            content_type=row.mime_type,
            disposition="inline",
        )
    except Exception:
        out["download_url"] = None
    return IncidentAttachmentRead.model_validate(out)


@router.delete(
    "/incidents/{incident_id}/attachments/{attachment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def delete_incident_attachment(
    incident_id: int,
    attachment_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> None:
    await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAttachment).where(
        IncidentAttachment.id == attachment_id,
        IncidentAttachment.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    # The S3 object is left in place; lifecycle policy is expected to reap it.
    await db.delete(row)
    await db.commit()


# ──────────────────────────────────────────────────────────────────
# Adjusters
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/adjusters",
    response_model=list[IncidentAdjusterRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
)
async def list_incident_adjusters(
    incident_id: int, client: ClientDep, db: AsyncSessionDep
) -> Any:
    await _get_incident(db, client.id, incident_id)
    rows = (
        await db.exec(
            select(IncidentAdjuster)
            .where(IncidentAdjuster.incident_id == incident_id)
            .order_by(IncidentAdjuster.created_at.asc())
        )
    ).all()
    return [IncidentAdjusterRead.model_validate(r.model_dump()) for r in rows]


@router.post(
    "/incidents/{incident_id}/adjusters",
    response_model=IncidentAdjusterRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def create_incident_adjuster(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentAdjusterCreate,
) -> Any:
    await _get_incident(db, client.id, incident_id)
    row = IncidentAdjuster(
        incident_id=incident_id,
        created_by_id=current_user.id,
        **data.model_dump(exclude_unset=True),
    )
    await row.save(db)
    await db.commit()
    await db.refresh(row)
    return IncidentAdjusterRead.model_validate(row.model_dump())


@router.patch(
    "/incidents/{incident_id}/adjusters/{adjuster_id}",
    response_model=IncidentAdjusterRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def update_incident_adjuster(
    incident_id: int,
    adjuster_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    data: IncidentAdjusterUpdate,
) -> Any:
    await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAdjuster).where(
        IncidentAdjuster.id == adjuster_id,
        IncidentAdjuster.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Adjuster not found")
    for k, v in data.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return IncidentAdjusterRead.model_validate(row.model_dump())


@router.delete(
    "/incidents/{incident_id}/adjusters/{adjuster_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def delete_incident_adjuster(
    incident_id: int,
    adjuster_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
) -> None:
    await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAdjuster).where(
        IncidentAdjuster.id == adjuster_id,
        IncidentAdjuster.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Adjuster not found")
    await db.delete(row)
    await db.commit()


# ──────────────────────────────────────────────────────────────────
# Notes (categorized; only the author or a system admin can edit/delete)
# ──────────────────────────────────────────────────────────────────


def _user_is_system_admin(user: User) -> bool:
    return user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)


async def _serialize_note(db: AsyncSessionDep, note: IncidentNote) -> IncidentNoteRead:
    data = note.model_dump()
    data["created_by_name"] = None
    if note.created_by_id is not None:
        row = (
            await db.exec(
                select(User.first_name, User.last_name).where(
                    User.id == note.created_by_id
                )
            )
        ).one_or_none()
        if row is not None:
            data["created_by_name"] = " ".join(p for p in (row[0], row[1]) if p) or None
    grouped = await _load_note_attachments(db, [note.id])
    data["attachments"] = grouped.get(note.id, [])
    return IncidentNoteRead.model_validate(data)


@router.get(
    "/incidents/{incident_id}/notes",
    response_model=list[IncidentNoteRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
)
async def list_incident_notes(
    incident_id: int, client: ClientDep, db: AsyncSessionDep
) -> Any:
    await _get_incident(db, client.id, incident_id)
    rows = (
        await db.exec(
            select(IncidentNote)
            .where(IncidentNote.incident_id == incident_id)
            .order_by(IncidentNote.created_at.desc())
        )
    ).all()
    author_ids = {r.created_by_id for r in rows if r.created_by_id is not None}
    name_map: dict[int, str | None] = {}
    if author_ids:
        users = (
            await db.exec(
                select(User.id, User.first_name, User.last_name).where(
                    User.id.in_(author_ids)
                )
            )
        ).all()
        name_map = {u[0]: " ".join(p for p in (u[1], u[2]) if p) or None for u in users}
    grouped = await _load_note_attachments(db, [r.id for r in rows])
    out: list[IncidentNoteRead] = []
    for r in rows:
        data = r.model_dump()
        data["created_by_name"] = (
            name_map.get(r.created_by_id) if r.created_by_id else None
        )
        data["attachments"] = grouped.get(r.id, [])
        out.append(IncidentNoteRead.model_validate(data))
    return out


@router.post(
    "/incidents/{incident_id}/notes",
    response_model=IncidentNoteRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def create_incident_note(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentNoteCreate,
) -> Any:
    await _get_incident(db, client.id, incident_id)
    payload = data.model_dump(exclude_unset=True)
    body = (payload.get("body") or "").strip()
    if not body:
        raise HTTPException(status_code=400, detail="Note body cannot be empty")
    payload["body"] = body
    row = IncidentNote(
        incident_id=incident_id,
        created_by_id=current_user.id,
        **payload,
    )
    await row.save(db)
    await db.commit()
    await db.refresh(row)
    return await _serialize_note(db, row)


@router.patch(
    "/incidents/{incident_id}/notes/{note_id}",
    response_model=IncidentNoteRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def update_incident_note(
    incident_id: int,
    note_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentNoteUpdate,
) -> Any:
    await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentNote).where(
        IncidentNote.id == note_id, IncidentNote.incident_id == incident_id
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Note not found")
    if row.created_by_id != current_user.id and not _user_is_system_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the author can edit this note",
        )
    update_payload = data.model_dump(exclude_unset=True)
    if "body" in update_payload:
        body = (update_payload["body"] or "").strip()
        if not body:
            raise HTTPException(status_code=400, detail="Note body cannot be empty")
        update_payload["body"] = body
    for k, v in update_payload.items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return await _serialize_note(db, row)


@router.delete(
    "/incidents/{incident_id}/notes/{note_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
)
async def delete_incident_note(
    incident_id: int,
    note_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentNote).where(
        IncidentNote.id == note_id, IncidentNote.incident_id == incident_id
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Note not found")
    if row.created_by_id != current_user.id and not _user_is_system_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the author can delete this note",
        )
    await db.delete(row)
    await db.commit()
