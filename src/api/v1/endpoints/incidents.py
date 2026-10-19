"""Incidents & Claims endpoints — CRUD scoped to a carrier.

Routes are nested under /api/v1/carriers/{client_id}/compliance/incidents.

The parent endpoint accepts the nested ``claims``, ``vehicles``, and
``other_participants`` collections; they are saved atomically with the parent
using replace-all semantics. Attachments (S3-backed) are uploaded via the
dedicated ``/attachments`` route after the parent exists.
"""

import csv
import io
import uuid
from datetime import UTC, date, datetime, time
from decimal import Decimal
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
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
from fleetmule_core.services import claim_matter_service, incident_service
from fleetmule_core.services.docs.pdf import pdf_service
from sqlmodel import func, select

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.incident import (
    IncidentActivityPage,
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
    IncidentScanResult,
    IncidentSummary,
    IncidentUpdate,
    IncidentVehicleCreate,
    IncidentVehicleRead,
    PresignedMediaUploadRequest,
    PresignedMediaUploadResponse,
)
from src.services import incident_activity
from src.utils.filenames import (
    is_inline_unsafe,
    resolve_content_type,
    sanitize_filename,
    storable_mime_type,
    storage_headers,
)
from src.utils.spreadsheet import neutralize_formula
from src.utils.uploads import read_upload

logger = structlog.get_logger()

router = APIRouter()

#: ``POST /incidents/{id}/attachments/presign``: a browser-direct S3 upload
#: form for the web app, mounted with no ``agent:*`` tag. A model cannot POST
#: to S3; it attaches a file with ``upload_incident_attachment`` (multipart
#: through the api). A tag is per router, hence a router of its own (the
#: same reason as ``drivers.untagged_router``).
untagged_router = APIRouter()

MAX_ATTACHMENT_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
MAX_SCAN_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────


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


def _apply_incident_filters(
    stmt,
    *,
    status_filter: IncidentStatus | None = None,
    is_resolved: bool | None = None,
    driver_id: int | None = None,
    search: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
):
    """Apply the shared incident list/export filters to a select statement.

    Single-sourced so the list endpoint and the export endpoint stay in sync.
    ``date_from``/``date_to`` bound ``incident_datetime`` inclusively (whole
    days, UTC).
    """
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
    if date_from is not None:
        stmt = stmt.where(
            Incident.incident_datetime >= datetime.combine(date_from, time.min, UTC)
        )
    if date_to is not None:
        stmt = stmt.where(
            Incident.incident_datetime <= datetime.combine(date_to, time.max, UTC)
        )
    return stmt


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
        IncidentClaimRead.model_validate(claim_matter_service.read_payload(c))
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


def _attachment_disposition(mime_type: str | None) -> str:
    """Preview attachments inline, except markup — that is stored XSS."""
    return "attachment" if is_inline_unsafe(mime_type) else "inline"


def _attachment_to_read(s3, a: IncidentAttachment) -> IncidentAttachmentRead:
    a_data = a.model_dump()
    try:
        a_data["download_url"] = s3.get_presigned_download_url(
            a.s3_key,
            filename=a.filename,
            content_type=a.mime_type,
            disposition=_attachment_disposition(a.mime_type),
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
        claim_matter_service.seed_workflow(row)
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


# Fields that decide whether a replace-all collection actually changed. Owner
# contact detail is included: correcting the other driver's insurer is exactly
# the kind of edit an audit trail exists to capture.
_VEHICLE_COMPARE_FIELDS = (
    "role",
    "vehicle_id",
    "condition",
    "describe_owner",
    "owner_name",
    "owner_email",
    "owner_phone",
    "owner_address",
    "owner_city",
    "owner_state",
)
_PARTICIPANT_COMPARE_FIELDS = ("asset_description",) + _VEHICLE_COMPARE_FIELDS[2:]


def _collection_fingerprint(rows: list[Any], fields: tuple[str, ...]) -> list[tuple]:
    """Order-insensitive comparable form of a replace-all child collection."""
    out = []
    for row in rows:
        get = row.get if isinstance(row, dict) else lambda k, r=row: getattr(r, k, None)
        out.append(tuple(_enum_value(get(f)) for f in fields))
    return sorted(out, key=repr)


def _describe_vehicles(rows: list[Any]) -> str:
    parts = []
    for row in rows:
        get = row.get if isinstance(row, dict) else lambda k, r=row: getattr(r, k, None)
        role = _enum_value(get("role")) or "vehicle"
        who = get("vehicle_id") or get("owner_name")
        parts.append(f"{role} {who}" if who else str(role))
    return ", ".join(parts) if parts else "none"


def _describe_participants(rows: list[Any]) -> str:
    if not rows:
        return "none"
    parts = []
    for row in rows:
        get = row.get if isinstance(row, dict) else lambda k, r=row: getattr(r, k, None)
        desc = (get("asset_description") or get("owner_name") or "unnamed").strip()
        parts.append(desc[:40])
    return ", ".join(parts)


async def _child_collection_changes(
    db: AsyncSessionDep,
    incident_id: int,
    *,
    vehicles: list[dict] | None,
    other_participants: list[dict] | None,
) -> dict[str, dict[str, Any]]:
    """Diff the replace-all child collections against what is already stored.

    Called before the replace runs. The incident drawer posts both collections
    on every save whether or not they were touched, so comparing content —
    rather than treating "the key was present" as a change — is what keeps the
    activity feed from claiming an edit on every no-op save.
    """
    changes: dict[str, dict[str, Any]] = {}

    if vehicles is not None:
        existing = list(
            (
                await db.exec(
                    select(IncidentVehicle).where(
                        IncidentVehicle.incident_id == incident_id
                    )
                )
            ).all()
        )
        # Round-tripped through the create schema so unset fields carry their
        # defaults — the same defaults the stored rows already hold. Comparing
        # the raw `exclude_unset` dicts would read every omitted optional as a
        # change from its default to None.
        incoming = [IncidentVehicleCreate(**v).model_dump() for v in vehicles]
        if _collection_fingerprint(
            existing, _VEHICLE_COMPARE_FIELDS
        ) != _collection_fingerprint(incoming, _VEHICLE_COMPARE_FIELDS):
            changes["vehicles"] = {
                "from": _describe_vehicles(existing),
                "to": _describe_vehicles(incoming),
            }

    if other_participants is not None:
        existing_p = list(
            (
                await db.exec(
                    select(IncidentOtherParticipant).where(
                        IncidentOtherParticipant.incident_id == incident_id
                    )
                )
            ).all()
        )
        incoming_p = [
            IncidentOtherParticipantCreate(**p).model_dump() for p in other_participants
        ]
        if _collection_fingerprint(
            existing_p, _PARTICIPANT_COMPARE_FIELDS
        ) != _collection_fingerprint(incoming_p, _PARTICIPANT_COMPARE_FIELDS):
            changes["other_participants"] = {
                "from": _describe_participants(existing_p),
                "to": _describe_participants(incoming_p),
            }

    return changes


# ──────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/summary",
    response_model=IncidentSummary,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="incidents_summary",
    openapi_extra=agent_brief(
        "Carrier-wide incident counts: total, open, resolved, claims, open coverage exposure in dollars, average days to close. Counts only; rows: list_incidents.",
    ),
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
    # Sum of coverage_limit across claims linked to open incidents.
    exposure_stmt = (
        select(func.sum(IncidentClaim.coverage_limit))
        .join(Incident, Incident.id == IncidentClaim.incident_id)
        .where(
            Incident.client_id == client.id,
            Incident.status == IncidentStatus.open,
            IncidentClaim.coverage_limit.is_not(None),
        )
    )
    # Resolved incidents with both timestamps, for computing average days-to-close.
    # Computed in Python rather than SQL because the date-diff function differs by
    # dialect (SQLite `julianday` vs PostgreSQL `EXTRACT(EPOCH ...)`); fetching the
    # two columns and averaging in Python is portable across both.
    resolved_pairs_stmt = select(
        Incident.incident_datetime,
        Incident.resolved_at,
    ).where(
        Incident.client_id == client.id,
        Incident.status == IncidentStatus.resolved,
        Incident.resolved_at.is_not(None),
        Incident.incident_datetime.is_not(None),
    )

    def _scalar(v: Any) -> int:
        return int(v[0]) if isinstance(v, tuple) else int(v)

    total = _scalar((await db.exec(total_stmt)).one())
    open_count = _scalar((await db.exec(open_stmt)).one())
    resolved_count = _scalar((await db.exec(resolved_stmt)).one())
    claims_count = _scalar((await db.exec(claims_stmt)).one())

    exposure_row = (await db.exec(exposure_stmt)).one_or_none()
    raw_exposure = exposure_row[0] if isinstance(exposure_row, tuple) else exposure_row
    total_exposure = float(raw_exposure) if raw_exposure is not None else None

    resolved_pairs = (await db.exec(resolved_pairs_stmt)).all()
    durations_days: list[float] = []
    for row in resolved_pairs:
        incident_dt, resolved_dt = (
            (row[0], row[1])
            if isinstance(row, tuple)
            else (
                row.incident_datetime,
                row.resolved_at,
            )
        )
        if incident_dt is None or resolved_dt is None:
            continue
        durations_days.append((resolved_dt - incident_dt).total_seconds() / 86400.0)
    avg_days_to_close = (
        sum(durations_days) / len(durations_days) if durations_days else None
    )

    return IncidentSummary(
        total_incidents=total,
        open_incidents=open_count,
        resolved_incidents=resolved_count,
        total_claims=claims_count,
        total_exposure=total_exposure,
        avg_days_to_close=avg_days_to_close,
    )


# ──────────────────────────────────────────────────────────────────
# Parent CRUD
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents",
    response_model=FleetPage[IncidentRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_incidents",
    openapi_extra=agent_brief(
        "Lists incidents newest first with driver, tractor/trailer, severity, status and claims. Filter by status, driver, dates or text. One in full: get_incident.",
        params={
            "status": "Only incidents in this status: open or resolved.",
            "is_resolved": "true = only resolved incidents, false = only unresolved. Alternative to status.",
            "driver_id": "Only incidents where this Fleetmule driver was the driver or co-driver; find the id with list_drivers.",
            "search": "Text matched (case-insensitive, partial) against incident number, location and description. Max 200 chars.",
            "date_from": "Earliest incident date, YYYY-MM-DD (UTC, inclusive).",
            "date_to": "Latest incident date, YYYY-MM-DD (UTC, inclusive).",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_incidents(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    status_filter: IncidentStatus | None = Query(default=None, alias="status"),
    is_resolved: bool | None = Query(default=None),
    driver_id: int | None = None,
    search: str | None = Query(None, max_length=200),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
):
    stmt = _apply_incident_filters(
        select(Incident).where(Incident.client_id == client.id),
        status_filter=status_filter,
        is_resolved=is_resolved,
        driver_id=driver_id,
        search=search,
        date_from=date_from,
        date_to=date_to,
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
                    IncidentClaimRead.model_validate(
                        claim_matter_service.read_payload(c)
                    )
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


# ──────────────────────────────────────────────────────────────────
# Export (CSV / PDF)
# ──────────────────────────────────────────────────────────────────

# Incidents are streamed/loaded in chunks so large carriers don't blow memory.
_EXPORT_CHUNK_SIZE = 500
# A formatted PDF report builds the whole document in memory, so it's capped;
# CSV (streamed) has no cap.
_PDF_MAX_ROWS = 5000

# Full field set for the CSV export: (header, row-dict key). Claims are
# flattened into per-incident summary columns.
_CSV_COLUMNS: list[tuple[str, str]] = [
    ("Incident Number", "incident_number"),
    ("Incident Date/Time", "incident_datetime"),
    ("Timezone", "timezone"),
    ("Status", "status"),
    ("Driver", "driver_name"),
    ("Driver Condition", "driver_condition"),
    ("Co-Driver", "co_driver_name"),
    ("Co-Driver Condition", "co_driver_condition"),
    ("Location", "location"),
    ("City", "city"),
    ("State", "state"),
    ("Zipcode", "zipcode"),
    ("Tractor Unit #", "tractor_unit_number"),
    ("Tractor Condition", "tractor_condition"),
    ("Trailer Unit #", "trailer_unit_number"),
    ("Trailer Condition", "trailer_condition"),
    ("Cargo Type", "cargo_type"),
    ("Cargo Condition", "cargo_condition"),
    ("Description", "description"),
    ("Case Matter Count", "claim_count"),
    ("Case Matter Types", "claim_types"),
    ("Case Matter Stages", "claim_stages"),
    ("Total Coverage Limit", "total_coverage_limit"),
    ("Total Deductible", "total_deductible"),
    ("Total Settlement", "total_settlement"),
    ("Resolved At", "resolved_at"),
    ("Created At", "created_at"),
]


def _enum_value(v: Any) -> Any:
    """Return ``.value`` for enums, otherwise the value unchanged."""
    return getattr(v, "value", v)


def _sum_claim_amounts(claims: list[IncidentClaim], attr: str) -> Decimal | None:
    """Sum a Decimal attribute across claims, or None when none are set."""
    vals = [getattr(c, attr) for c in claims if getattr(c, attr) is not None]
    return sum(vals, Decimal(0)) if vals else None


def _format_export_value_csv(value: Any) -> str:
    """Render a value for a CSV cell (machine-readable: ISO dates, raw decimals)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return f"{value:.2f}"
    # Text from here on: descriptions, locations and names are free text, and a
    # spreadsheet runs one starting with ``=`` as a formula.
    if isinstance(value, (list, tuple)):
        return neutralize_formula("; ".join(str(_enum_value(v)) for v in value))
    return neutralize_formula(str(_enum_value(value)))


def _format_export_value_pdf(value: Any) -> str:
    """Render a value for a PDF table cell (human-readable, em-dash for blanks)."""
    if value is None:
        return "—"
    if isinstance(value, datetime):
        return value.strftime("%b %d, %Y %H:%M")
    if isinstance(value, Decimal):
        return f"${value:,.2f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(_enum_value(v)) for v in value) or "—"
    return str(_enum_value(value))


# The granular claim ``stage`` collapses to three report statuses. Listed
# exhaustively so a newly added stage kind is a visible omission rather than a
# silent fall-through to "in-progress".
_CLAIM_STAGE_TO_STATUS: dict[str, str] = {
    "intake": "open",
    "investigation": "in-progress",
    "assessment": "in-progress",
    "adjuster_engagement": "in-progress",
    "legal_counsel": "in-progress",
    "estimating": "in-progress",
    "medical": "in-progress",
    "repair": "in-progress",
    "court_proceedings": "in-progress",
    "negotiation": "in-progress",
    "resolution": "in-progress",
    "closed": "closed",
}


def _claim_status(stage: Any) -> str:
    """Map a claim's granular stage to open / in-progress / closed."""
    return _CLAIM_STAGE_TO_STATUS.get(str(_enum_value(stage)), "in-progress")


def _format_claim_cost(value: Decimal | None) -> str:
    """Net claim cost: ``+`` for money in, ``-`` for money out, em-dash if unset.

    The claim's ``coverage_limit`` field holds the running net of payments
    (Σ received − Σ made), so a positive value is money received and a negative
    value is money paid out.
    """
    if value is None:
        return "—"
    if value > 0:
        return f"+${value:,.2f}"
    if value < 0:
        return f"-${abs(value):,.2f}"
    return f"${value:,.2f}"


async def _load_incident_relations(
    db: AsyncSessionDep, incidents: list[Incident]
) -> tuple[
    dict[int, str | None],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[int, list[IncidentClaim]],
]:
    """Batch-load the relations both export formats need.

    Returns ``(name_map, tractor_map, trailer_map, claims_map)`` for the given
    incidents in a fixed number of queries (no per-incident N+1).
    """
    name_map: dict[int, str | None] = {}
    tractor_map: dict[int, dict[str, Any]] = {}
    trailer_map: dict[int, dict[str, Any]] = {}
    claims_map: dict[int, list[IncidentClaim]] = {}
    if not incidents:
        return name_map, tractor_map, trailer_map, claims_map

    driver_ids: set[int] = set()
    for inc in incidents:
        if inc.driver_id:
            driver_ids.add(inc.driver_id)
        if inc.co_driver_id:
            driver_ids.add(inc.co_driver_id)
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

    incident_ids = [inc.id for inc in incidents if inc.id is not None]
    if incident_ids:
        veh_rows = (
            await db.exec(
                select(
                    IncidentVehicle.incident_id,
                    IncidentVehicle.role,
                    IncidentVehicle.condition,
                    Vehicle.unit_number,
                )
                .join(Vehicle, Vehicle.id == IncidentVehicle.vehicle_id, isouter=True)
                .where(IncidentVehicle.incident_id.in_(incident_ids))
            )
        ).all()
        for incident_id, role, condition, unit_number in veh_rows:
            payload = {"condition": condition, "unit_number": unit_number}
            if role == IncidentVehicleRole.tractor:
                tractor_map.setdefault(incident_id, payload)
            elif role == IncidentVehicleRole.trailer:
                trailer_map.setdefault(incident_id, payload)

        claim_rows = (
            await db.exec(
                select(IncidentClaim).where(IncidentClaim.incident_id.in_(incident_ids))
            )
        ).all()
        for c in claim_rows:
            claims_map.setdefault(c.incident_id, []).append(c)

    return name_map, tractor_map, trailer_map, claims_map


async def _build_incident_export_rows(
    db: AsyncSessionDep, incidents: list[Incident]
) -> list[dict[str, Any]]:
    """Enrich a chunk of incidents into flat export rows for the CSV.

    Claims are aggregated into per-incident summary columns.
    """
    if not incidents:
        return []

    name_map, tractor_map, trailer_map, claims_map = await _load_incident_relations(
        db, incidents
    )

    out: list[dict[str, Any]] = []
    for inc in incidents:
        claims = claims_map.get(inc.id, [])
        claim_types = sorted({c.claim_type for c in claims if c.claim_type})
        claim_stages = sorted({str(_enum_value(c.stage)) for c in claims if c.stage})
        tractor = tractor_map.get(inc.id) or {}
        trailer = trailer_map.get(inc.id) or {}
        out.append(
            {
                "incident_number": inc.incident_number,
                "incident_datetime": inc.incident_datetime,
                "timezone": inc.timezone,
                "status": inc.status,
                "severity": inc.severity,
                "driver_name": name_map.get(inc.driver_id) if inc.driver_id else None,
                "driver_condition": inc.driver_condition,
                "co_driver_name": (
                    name_map.get(inc.co_driver_id) if inc.co_driver_id else None
                ),
                "co_driver_condition": inc.co_driver_condition,
                "location": inc.location,
                "city": inc.city,
                "state": inc.state,
                "zipcode": inc.zipcode,
                "tractor_unit_number": tractor.get("unit_number"),
                "tractor_condition": tractor.get("condition"),
                "trailer_unit_number": trailer.get("unit_number"),
                "trailer_condition": trailer.get("condition"),
                "cargo_type": inc.cargo_type,
                "cargo_condition": inc.cargo_condition,
                "description": inc.description,
                "claim_count": len(claims),
                "claim_types": claim_types,
                "claim_stages": claim_stages,
                "total_coverage_limit": _sum_claim_amounts(claims, "coverage_limit"),
                "total_deductible": _sum_claim_amounts(claims, "deductible_amount"),
                "total_settlement": _sum_claim_amounts(claims, "settlement_amount"),
                "resolved_at": inc.resolved_at,
                "created_at": inc.created_at,
            }
        )
    return out


def _join_nonempty(parts: list[Any], sep: str = ", ") -> str:
    """Join the non-empty string parts, em-dash if all are blank."""
    vals = [str(_enum_value(p)).strip() for p in parts if p not in (None, "")]
    return sep.join(vals) if vals else "—"


def _vehicle_line(veh: dict[str, Any]) -> str:
    """Render a tractor/trailer as ``unit (condition)``."""
    unit = veh.get("unit_number")
    condition = veh.get("condition")
    if not unit and not condition:
        return "—"
    if condition:
        return f"{unit or '—'} ({_enum_value(condition)})"
    return str(unit)


async def _build_incident_report_data(
    db: AsyncSessionDep, incidents: list[Incident]
) -> list[dict[str, Any]]:
    """Build a structured, per-incident representation for the PDF report.

    Each incident carries a full label/value field list plus one detail block
    per claim — so the report stands on its own without the source UI.
    """
    if not incidents:
        return []

    name_map, tractor_map, trailer_map, claims_map = await _load_incident_relations(
        db, incidents
    )

    fmt = _format_export_value_pdf
    out: list[dict[str, Any]] = []
    for inc in incidents:
        claims = claims_map.get(inc.id, [])
        tractor = tractor_map.get(inc.id) or {}
        trailer = trailer_map.get(inc.id) or {}
        driver_name = name_map.get(inc.driver_id) if inc.driver_id else None
        co_driver_name = name_map.get(inc.co_driver_id) if inc.co_driver_id else None

        fields: list[tuple[str, str]] = [
            ("Date / Time", fmt(inc.incident_datetime)),
            ("Timezone", fmt(inc.timezone)),
            ("Status", fmt(inc.status)),
            ("Severity", fmt(inc.severity)),
            ("Driver", driver_name or "—"),
            ("Driver Condition", fmt(inc.driver_condition)),
            ("Co-Driver", co_driver_name or "—"),
            ("Co-Driver Condition", fmt(inc.co_driver_condition)),
            ("Location", fmt(inc.location)),
            ("City / State / Zip", _join_nonempty([inc.city, inc.state, inc.zipcode])),
            ("Tractor", _vehicle_line(tractor)),
            ("Trailer", _vehicle_line(trailer)),
            ("Cargo Type", fmt(inc.cargo_type)),
            ("Cargo Condition", fmt(inc.cargo_condition)),
            ("Created", fmt(inc.created_at)),
            ("Resolved", fmt(inc.resolved_at)),
        ]

        claim_blocks: list[dict[str, Any]] = []
        for idx, c in enumerate(claims, start=1):
            label = f"Claim {idx}"
            if c.claim_type:
                label += f" — {c.claim_type}"
            claim_blocks.append(
                {
                    "title": label,
                    "fields": [
                        ("Type", fmt(c.claim_type)),
                        ("Status", _claim_status(c.stage)),
                        ("Liability", fmt(c.liability)),
                        ("Handling", fmt(c.handling)),
                        ("Claim Cost", _format_claim_cost(c.coverage_limit)),
                    ],
                }
            )

        out.append(
            {
                "title": _join_nonempty(
                    [inc.incident_number, _enum_value(inc.status)], sep="  ·  "
                ),
                "description": inc.description or None,
                "fields": fields,
                "claims": claim_blocks,
            }
        )
    return out


def _incident_export_filter_summary(
    *,
    status_filter: IncidentStatus | None,
    is_resolved: bool | None,
    driver_id: int | None,
    search: str | None,
    date_from: date | None,
    date_to: date | None,
) -> list[tuple[str, str]]:
    """Human-readable list of the filters applied, for the PDF summary block."""
    summary: list[tuple[str, str]] = []
    if status_filter is not None:
        summary.append(("Status filter", str(_enum_value(status_filter))))
    if is_resolved is not None:
        summary.append(("Resolved filter", "Yes" if is_resolved else "No"))
    if driver_id is not None:
        summary.append(("Driver ID filter", str(driver_id)))
    if search:
        summary.append(("Search", search))
    if date_from is not None:
        summary.append(("From date", date_from.isoformat()))
    if date_to is not None:
        summary.append(("To date", date_to.isoformat()))
    if not summary:
        summary.append(("Filters", "None (all incidents)"))
    return summary


@router.get(
    "/incidents/export",
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="export_incidents",
)
async def export_incidents(
    client: ClientDep,
    db: AsyncSessionDep,
    export_format: str = Query(default="csv", alias="format", pattern="^(csv|pdf)$"),
    status_filter: IncidentStatus | None = Query(default=None, alias="status"),
    is_resolved: bool | None = Query(default=None),
    driver_id: int | None = None,
    search: str | None = Query(None, max_length=200),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
):
    """Download incidents & claims as CSV or PDF.

    Honors the same filters as the list endpoint. CSV is a flat, streamed table
    (claims summarized per incident). PDF is a formatted per-incident report
    with a full detail block for each incident and claim (capped at
    ``_PDF_MAX_ROWS``).
    """
    base_stmt = _apply_incident_filters(
        select(Incident).where(Incident.client_id == client.id),
        status_filter=status_filter,
        is_resolved=is_resolved,
        driver_id=driver_id,
        search=search,
        date_from=date_from,
        date_to=date_to,
    ).order_by(Incident.incident_datetime.desc())

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    if export_format == "pdf":
        incidents = (await db.exec(base_stmt.limit(_PDF_MAX_ROWS + 1))).all()
        truncated = len(incidents) > _PDF_MAX_ROWS
        if truncated:
            incidents = incidents[:_PDF_MAX_ROWS]
            logger.warning(
                "incident_pdf_export_truncated",
                client_id=client.id,
                cap=_PDF_MAX_ROWS,
            )
        report_incidents = await _build_incident_report_data(db, incidents)
        summary = [
            ("Carrier", getattr(client, "name", None) or f"Carrier {client.id}"),
            ("Generated", datetime.now(UTC).strftime("%b %d, %Y %H:%M UTC")),
            ("Total Incidents", str(len(report_incidents))),
        ]
        summary.extend(
            _incident_export_filter_summary(
                status_filter=status_filter,
                is_resolved=is_resolved,
                driver_id=driver_id,
                search=search,
                date_from=date_from,
                date_to=date_to,
            )
        )
        if truncated:
            summary.append(("Note", f"Truncated to first {_PDF_MAX_ROWS} incidents"))
        pdf_bytes = pdf_service.generate_incidents_report_pdf(
            title="Incidents & Claims Report",
            summary=summary,
            incidents=report_incidents,
        )
        filename = sanitize_filename(f"incidents_export_{timestamp}.pdf")
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    async def _iter_csv():
        buffer = io.StringIO()
        writer = csv.writer(buffer)

        def _flush() -> str:
            data = buffer.getvalue()
            buffer.seek(0)
            buffer.truncate(0)
            return data

        writer.writerow([header for header, _ in _CSV_COLUMNS])
        yield _flush()

        offset = 0
        while True:
            chunk = (
                await db.exec(base_stmt.offset(offset).limit(_EXPORT_CHUNK_SIZE))
            ).all()
            if not chunk:
                break
            for row in await _build_incident_export_rows(db, chunk):
                writer.writerow(
                    [_format_export_value_csv(row.get(key)) for _, key in _CSV_COLUMNS]
                )
            yield _flush()
            if len(chunk) < _EXPORT_CHUNK_SIZE:
                break
            offset += _EXPORT_CHUNK_SIZE

    filename = sanitize_filename(f"incidents_export_{timestamp}.csv")
    return StreamingResponse(
        _iter_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post(
    "/incidents/scan",
    response_model=IncidentScanResult,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="scan_incident_document",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Reads an uploaded crash report or photo (image/PDF, 10 MB max) with AI and suggests incident fields. Saves nothing; confirm with the user, then create_incident.",
    ),
)
async def scan_incident_document(
    client: ClientDep,
    current_user: CurrentUser,
    file: UploadFile = File(
        ..., description="Image or PDF of the incident document to extract"
    ),
) -> Any:
    """Extract incident fields from an uploaded document for auto-fill.

    No DB writes — returns the parsed fields for the drawer to pre-populate.
    """
    from fleetmule_core.services.docs.documents import (
        detect_document_type,
        preprocess_image,
    )

    from src.services.incident_scan import extract_incident_data

    file_bytes = await read_upload(
        file,
        max_bytes=MAX_SCAN_FILE_SIZE,
        too_large_detail="File too large (max 10 MB)",
    )

    processed = preprocess_image(file_bytes)

    quality_issues: list[str] = []
    try:
        validation = await detect_document_type(processed)
        quality_issues = list(validation.quality_issues)
    except Exception:
        logger.warning("incident_scan_doc_validation_failed", exc_info=True)

    try:
        data = await extract_incident_data(processed)
    except Exception as exc:
        logger.warning("incident_scan_extraction_failed", exc_info=True)
        raise HTTPException(
            status_code=502, detail="Document scan failed — please try again"
        ) from exc

    return IncidentScanResult(
        incident_date=str(data.incident_date) if data.incident_date else None,
        incident_time=data.incident_time,
        timezone=data.timezone,
        location=data.location,
        city=data.city,
        state=data.state,
        zipcode=data.zipcode,
        description=data.description,
        cargo_type=data.cargo_type,
        cargo_condition=data.cargo_condition,
        tractor_condition=data.tractor_condition,
        trailer_condition=data.trailer_condition,
        driver_condition=data.driver_condition,
        confidence_score=data.confidence_score,
        quality_issues=quality_issues,
    )


@router.post(
    "/incidents",
    response_model=IncidentDetailRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="create_incident",
    openapi_extra=agent_action(
        "other",
        brief="Opens an incident record (crash, cargo loss) with optional claims and parties. Messages no one. Edit: update_incident. Undo: delete_incident (permanent).",
        params={
            "timezone": "US time zone of the incident: EST, CST, MST, PST, AKST or HST. A label stored beside incident_datetime; it does not convert the time.",
            "location": "Street address or place where it happened, free text, e.g. 'I-80 mile marker 212'.",
            "city": "City where the incident happened.",
            "state": "Two-letter US state code where the incident happened, e.g. 'TX'.",
            "zipcode": "ZIP code where the incident happened.",
            "cargo_type": "What was being hauled, free text, e.g. 'frozen poultry'.",
            "cargo_condition": "Cargo outcome: no_damage, repairable or total_loss.",
            "describe_cargo_owner": "True when the cargo owner's contact fields below are filled in.",
            "cargo_owner_name": "Cargo owner (shipper/consignee) name.",
            "cargo_owner_email": "Cargo owner's email address. Recorded only; nothing is sent to it.",
            "cargo_owner_phone": "Cargo owner's phone number.",
            "cargo_owner_address": "Cargo owner's street address.",
            "cargo_owner_city": "Cargo owner's city.",
            "cargo_owner_state": "Cargo owner's two-letter US state code.",
            "cargo_note": "Free-text note about the cargo and its damage.",
            "description": "What happened, in plain words.",
            "sticky_note": "Short pinned note shown at the top of the incident, e.g. 'police report pending'.",
            "status": "open (default) or resolved. Setting resolved stamps the resolved time; setting open again clears it.",
            "severity": "minor (default), moderate, major or critical.",
            "driver_id": "Fleetmule driver involved; find the id with list_drivers. Must belong to this carrier.",
            "driver_condition": "Driver outcome: good_no_injuries, minor_injuries, major_injuries or fatality.",
            "co_driver_id": "Co-driver involved, if any; find the id with list_drivers.",
            "co_driver_condition": "Co-driver outcome: good_no_injuries, minor_injuries, major_injuries or fatality.",
            "vehicles": "Company tractor/trailer involved: list of {role: tractor|trailer, vehicle_id (from list_vehicles), condition, and optional owner_* fields}. REPLACES the whole list; omit to leave it unchanged.",
            "other_participants": "Non-company vehicles/people involved: list of {asset_description, condition, optional owner_name/email/phone/address}. REPLACES the whole list; omit to leave it unchanged.",
            "incident_datetime": "When it happened, ISO 8601 date-time, e.g. '2026-10-08T14:30:00-05:00'. Stored as given; pair it with timezone. Required.",
            "incident_number": "Your own reference number, unique per carrier (409 if taken). Omit and one is generated.",
            "claims": "Case matters to open with the incident: list of {claim_type (title), coverage_limit, matter_type}. Prefer create_incident_claim afterwards.",
        },
    ),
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
    if supplied_number is not None:
        # Numbers are unique per carrier at the database level. Checking here
        # turns a hand-typed collision into an answer the form can show, rather
        # than the IntegrityError the index would otherwise raise on insert.
        taken = await db.exec(
            select(Incident.id).where(
                Incident.client_id == client.id,
                Incident.incident_number == supplied_number,
            )
        )
        if taken.first() is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Incident number {supplied_number} is already in use.",
            )
    incident_number = (
        supplied_number
        or await incident_service.generate_incident_number(db, client.id)
    )

    if payload.get("driver_id") is not None:
        await _validate_driver_belongs_to_carrier(db, client.id, payload["driver_id"])
    if payload.get("co_driver_id") is not None:
        await _validate_driver_belongs_to_carrier(
            db, client.id, payload["co_driver_id"]
        )

    incident = Incident(
        client_id=client.id,
        incident_number=incident_number,
        **payload,
    )
    incident_activity.stamp_created(incident, current_user)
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
    await incident_activity.record(
        db,
        incident=incident,
        actor=current_user,
        action="incident.created",
        label=incident.incident_number,
    )
    return await _load_incident_detail(db, incident)


@router.get(
    "/incidents/{incident_id}",
    response_model=IncidentDetailRead,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="get_incident",
    openapi_extra=agent_brief(
        "One incident in full: fields, vehicles, participants, claims, attachments, adjusters and notes. list_incidents is the lighter row list.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
        },
    ),
)
async def get_incident(incident_id: int, client: ClientDep, db: AsyncSessionDep) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    return await _load_incident_detail(db, incident)


@router.patch(
    "/incidents/{incident_id}",
    response_model=IncidentDetailRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_incident",
    openapi_extra=agent_action(
        "other",
        brief="Edits incident fields; status resolved/open closes or reopens it. vehicles and other_participants REPLACE their lists; claims ignored. Messages no one.",
        params={
            "timezone": "US time zone of the incident: EST, CST, MST, PST, AKST or HST. A label stored beside incident_datetime; it does not convert the time.",
            "location": "Street address or place where it happened, free text, e.g. 'I-80 mile marker 212'.",
            "city": "City where the incident happened.",
            "state": "Two-letter US state code where the incident happened, e.g. 'TX'.",
            "zipcode": "ZIP code where the incident happened.",
            "cargo_type": "What was being hauled, free text, e.g. 'frozen poultry'.",
            "cargo_condition": "Cargo outcome: no_damage, repairable or total_loss.",
            "describe_cargo_owner": "True when the cargo owner's contact fields below are filled in.",
            "cargo_owner_name": "Cargo owner (shipper/consignee) name.",
            "cargo_owner_email": "Cargo owner's email address. Recorded only; nothing is sent to it.",
            "cargo_owner_phone": "Cargo owner's phone number.",
            "cargo_owner_address": "Cargo owner's street address.",
            "cargo_owner_city": "Cargo owner's city.",
            "cargo_owner_state": "Cargo owner's two-letter US state code.",
            "cargo_note": "Free-text note about the cargo and its damage.",
            "description": "What happened, in plain words.",
            "sticky_note": "Short pinned note shown at the top of the incident, e.g. 'police report pending'.",
            "status": "open or resolved. Setting resolved stamps the resolved time; setting open again clears it.",
            "severity": "minor, moderate, major or critical.",
            "driver_id": "Fleetmule driver involved; find the id with list_drivers. Must belong to this carrier.",
            "driver_condition": "Driver outcome: good_no_injuries, minor_injuries, major_injuries or fatality.",
            "co_driver_id": "Co-driver involved, if any; find the id with list_drivers.",
            "co_driver_condition": "Co-driver outcome: good_no_injuries, minor_injuries, major_injuries or fatality.",
            "vehicles": "Company tractor/trailer involved: list of {role: tractor|trailer, vehicle_id (from list_vehicles), condition, and optional owner_* fields}. REPLACES the whole list; omit to leave it unchanged.",
            "other_participants": "Non-company vehicles/people involved: list of {asset_description, condition, optional owner_name/email/phone/address}. REPLACES the whole list; omit to leave it unchanged.",
            "incident_id": "Id of the incident; find it with list_incidents.",
            "incident_datetime": "New time of the incident, ISO 8601 date-time, e.g. '2026-10-08T14:30:00-05:00'. Stored as given; pair it with timezone. Omit to keep it.",
            "incident_number": "New reference number, unique per carrier. Omit to keep it.",
            "claims": "IGNORED on update. Add a claim with create_incident_claim and change one with update_claim_pipeline.",
        },
    ),
)
async def update_incident(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentUpdate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    update_payload = data.model_dump(exclude_unset=True)
    if "incident_number" in update_payload:
        # The same check create makes, for the same reason: the column is
        # NOT NULL and unique per carrier, and the index would answer a
        # collision or a cleared number with an unhandled IntegrityError.
        number = update_payload["incident_number"]
        number = number.strip() if isinstance(number, str) else number
        if not number:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="incident_number cannot be empty.",
            )
        update_payload["incident_number"] = number
        if number != incident.incident_number:
            taken = await db.exec(
                select(Incident.id).where(
                    Incident.client_id == client.id,
                    Incident.incident_number == number,
                )
            )
            if taken.first() is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Incident number {number} is already in use.",
                )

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
    previous_status = incident.status
    if new_status == IncidentStatus.resolved and incident.resolved_at is None:
        incident.resolved_at = datetime.now(UTC)
    elif (
        new_status is not None
        and new_status != IncidentStatus.resolved
        and incident.resolved_at is not None
    ):
        incident.resolved_at = None

    # Captured before the payload lands, while the incident still holds the
    # old values — the activity tab shows the field-level before/after.
    changes = incident_activity.diff(incident, update_payload)
    changes.update(
        await _child_collection_changes(
            db,
            incident.id,
            vehicles=vehicles,
            other_participants=other_participants,
        )
    )

    for key, value in update_payload.items():
        setattr(incident, key, value)
    incident_activity.stamp_updated(incident, current_user)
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

    if changes:
        # A status flip is the one change worth its own verb: "resolved" and
        # "reopened" are what a claims manager scans the feed for.
        if new_status is not None and new_status != previous_status:
            action = (
                "incident.resolved"
                if new_status == IncidentStatus.resolved
                else "incident.reopened"
            )
        else:
            action = "incident.updated"
        await incident_activity.record(
            db,
            incident=incident,
            actor=current_user,
            action=action,
            changes=changes,
        )
    return await _load_incident_detail(db, incident)


@router.delete(
    "/incidents/{incident_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_incident",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes an incident and everything on it (claims, notes, attachments). No undo. Confirm with the user first.",
        params={"incident_id": "Id of the incident; find it with list_incidents."},
    ),
)
async def delete_incident(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    incident = await _get_incident(db, client.id, incident_id)
    # Logged before the delete: the audit trail outlives its target (no FK on
    # audit_logs), but the incident number has to be read off the row first.
    await incident_activity.record(
        db,
        incident=incident,
        actor=current_user,
        action="incident.deleted",
        label=incident.incident_number,
    )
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
    operation_id="create_incident_claim",
    openapi_extra=agent_action(
        "create_claim",
        brief="Opens a claim (case matter) on an incident, seeded with its matter_type workflow. Messages no one. Work it: update_claim_pipeline. Undo: delete_incident_claim.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_type": "The matter's title, free text, e.g. 'Cargo damage - Acme Foods'.",
            "coverage_limit": "Coverage amount in US dollars, e.g. 25000.00. Logging a payment event on the claim later overwrites it with payments received minus payments made.",
            "matter_type": "Kind of matter that seeds its workflow and handling: auto_liability, cargo_damage, physical_damage, criminal_charges, driver_injury or insurance_claim (default). See list_claim_matter_types.",
        },
    ),
)
async def create_incident_claim(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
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
    claim_matter_service.seed_workflow(claim)
    db.add(claim)
    await db.commit()
    await db.refresh(claim)
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.claim_added",
        claim_id=claim.id,
        label=claim.claim_type or claim.claim_number,
    )
    return IncidentClaimRead.model_validate(claim_matter_service.read_payload(claim))


@router.delete(
    "/incidents/{incident_id}/claims/{claim_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_incident_claim",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a claim (case matter) with its timeline, stakeholders and estimates. The incident stays. No undo.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "claim_id": "Id of the claim (case matter) on the incident.",
        },
    ),
)
async def delete_incident_claim(
    incident_id: int,
    claim_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    """Delete a case matter and everything hanging off it.

    Its timeline, stakeholders and estimates go with it through the FK
    cascade. The incident itself is untouched — deleting the last matter
    leaves the incident open with none.
    """
    incident = await _get_incident(db, client.id, incident_id)
    claim = (
        await db.exec(
            select(IncidentClaim).where(
                IncidentClaim.id == claim_id,
                IncidentClaim.incident_id == incident.id,
            )
        )
    ).one_or_none()
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    # Logged before the delete, and with the label spelled out: the activity
    # entry outlives the row it names, so the feed can no longer look the
    # title up once the matter is gone.
    label = claim.claim_type or claim.claim_number
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.claim_deleted",
        claim_id=claim.id,
        label=label,
    )
    await db.delete(claim)
    await db.commit()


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
    # The per-upload segment keeps two files with the same name (phone photos
    # all arrive as ``photo.jpg``) from sharing a key: ``s3_key`` is unique, and
    # the second PUT would otherwise overwrite the first object in storage.
    return (
        f"clients/{client_id}/incidents/{incident_id}"
        f"/attachments/{scope.value}/{uuid.uuid4().hex[:12]}/{safe_name}"
    )


@untagged_router.post(
    "/incidents/{incident_id}/attachments/presign",
    response_model=PresignedMediaUploadResponse,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="presign_incident_attachment_upload",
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
    # The type is the client's word, so markup is signed as inert text with an
    # ``attachment`` disposition pinned in the policy, as the direct upload
    # stores it. Media types pass unchanged: dashcam video belongs here.
    storage_type, storage_disposition = storage_headers(
        storable_mime_type(request.content_type or "application/octet-stream")
    )
    response = s3.generate_presigned_url(
        object_name=s3_key,
        content_type=storage_type,
        content_disposition=storage_disposition,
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
    operation_id="upload_incident_attachment",
    openapi_extra=agent_action(
        "file_document",
        brief="Attaches a file (max 100 MB) to an incident or one of its notes. Messages no one. Undo: delete_incident_attachment (permanent).",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "file": "The file to attach (photo, police report, estimate...).",
            "description": "Short caption for the file.",
            "scope": "Section of the incident the file is evidence for: incident (default, Attachments tab), cargo, our_assets or other_participants.",
            "note_id": "Id of an incident note to attach it to; find it with list_incident_notes. Leave out to attach to the incident itself.",
        },
    ),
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

    file_content = await read_upload(
        file,
        max_bytes=MAX_ATTACHMENT_FILE_SIZE,
        too_large_detail=(
            f"File size exceeds {MAX_ATTACHMENT_FILE_SIZE // (1024 * 1024)}MB"
        ),
    )
    file_size = len(file_content)

    filename = sanitize_filename(file.filename or "")
    content_type = storable_mime_type(
        resolve_content_type(
            file_content, file.content_type or "application/octet-stream"
        )
    )
    s3_key = _build_attachment_s3_key(client.id, incident.id, filename, scope)

    # Markup is stored inert (see ``storage_headers``) so the object itself
    # can't be rendered, whichever code path hands out a URL for it.
    storage_type, storage_disposition = storage_headers(content_type)

    s3 = get_s3_service()
    success = s3.upload_file(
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
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.attachment_uploaded",
        label=attachment.filename,
        metadata={"attachment_id": attachment.id, "scope": scope},
    )

    out = attachment.model_dump()
    try:
        out["download_url"] = s3.get_presigned_download_url(
            attachment.s3_key,
            filename=attachment.filename,
            content_type=attachment.mime_type,
            disposition=_attachment_disposition(attachment.mime_type),
        )
    except Exception:
        out["download_url"] = None
    return IncidentAttachmentRead.model_validate(out)


@router.patch(
    "/incidents/{incident_id}/attachments/{attachment_id}",
    response_model=IncidentAttachmentRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_incident_attachment",
    openapi_extra=agent_action(
        "file_document",
        brief="Renames an attachment or edits its description. The stored file is unchanged; to replace it, upload again and delete the old one. Messages no one.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "attachment_id": "Id of the attachment; find it with get_incident (attachments).",
            "filename": "New display file name, including extension.",
            "description": "New caption.",
        },
    ),
)
async def update_incident_attachment(
    incident_id: int,
    attachment_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentAttachmentUpdate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAttachment).where(
        IncidentAttachment.id == attachment_id,
        IncidentAttachment.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    payload = data.model_dump(exclude_unset=True)
    changes = incident_activity.diff(row, payload)
    for k, v in payload.items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    if changes:
        await incident_activity.touch(
            db,
            incident=incident,
            actor=current_user,
            action="incident.attachment_updated",
            changes=changes,
            label=row.filename,
            metadata={"attachment_id": row.id},
        )
    out = row.model_dump()
    s3 = get_s3_service()
    try:
        out["download_url"] = s3.get_presigned_download_url(
            row.s3_key,
            filename=row.filename,
            content_type=row.mime_type,
            disposition=_attachment_disposition(row.mime_type),
        )
    except Exception:
        out["download_url"] = None
    return IncidentAttachmentRead.model_validate(out)


@router.delete(
    "/incidents/{incident_id}/attachments/{attachment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_incident_attachment",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY removes an attachment from an incident. No undo. Confirm with the user first.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "attachment_id": "Id of the attachment on the incident.",
        },
    ),
)
async def delete_incident_attachment(
    incident_id: int,
    attachment_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    incident = await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAttachment).where(
        IncidentAttachment.id == attachment_id,
        IncidentAttachment.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    filename = row.filename
    # The S3 object is left in place; lifecycle policy is expected to reap it.
    await db.delete(row)
    await db.commit()
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.attachment_deleted",
        label=filename,
        metadata={"attachment_id": attachment_id},
    )


# ──────────────────────────────────────────────────────────────────
# Adjusters
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/adjusters",
    response_model=list[IncidentAdjusterRead],
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_incident_adjusters",
    openapi_extra=agent_brief(
        "Lists the insurance adjusters recorded on one incident. Claim contacts: list_claim_stakeholders. The carrier's own insurance agents: list_insurance_contacts.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
        },
    ),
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
    operation_id="create_incident_adjuster",
    openapi_extra=agent_action(
        "other",
        brief="Adds an insurance adjuster to an incident. Record only: nobody is emailed. Not the carrier's agent (create_insurance_contact). Undo: delete_incident_adjuster.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "name": "Adjuster's full name. Required.",
            "company": "Adjuster's insurance company.",
            "email": "Adjuster's email address. Recorded only; nothing is sent to it.",
            "phone": "Adjuster's phone number.",
            "claim_number": "The insurer's claim number for this incident.",
            "notes": "Free-text notes about the adjuster.",
        },
    ),
)
async def create_incident_adjuster(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentAdjusterCreate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    row = IncidentAdjuster(
        incident_id=incident_id,
        created_by_id=current_user.id,
        **data.model_dump(exclude_unset=True),
    )
    await row.save(db)
    await db.commit()
    await db.refresh(row)
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.adjuster_added",
        label=row.name,
        metadata={"adjuster_id": row.id, "company": row.company},
    )
    return IncidentAdjusterRead.model_validate(row.model_dump())


@router.patch(
    "/incidents/{incident_id}/adjusters/{adjuster_id}",
    response_model=IncidentAdjusterRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_incident_adjuster",
    openapi_extra=agent_action(
        "other",
        brief="Edits an incident adjuster (only fields sent change). Record only: nobody is emailed. Claim contacts use update_claim_stakeholder.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "adjuster_id": "Id of the adjuster; find it with list_incident_adjusters.",
            "name": "New full name.",
            "company": "New insurance company.",
            "email": "New email address. Recorded only; nothing is sent to it.",
            "phone": "New phone number.",
            "claim_number": "New insurer claim number.",
            "notes": "New free-text notes (replaces the old notes).",
        },
    ),
)
async def update_incident_adjuster(
    incident_id: int,
    adjuster_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentAdjusterUpdate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAdjuster).where(
        IncidentAdjuster.id == adjuster_id,
        IncidentAdjuster.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Adjuster not found")
    payload = data.model_dump(exclude_unset=True)
    changes = incident_activity.diff(row, payload)
    for k, v in payload.items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    if changes:
        await incident_activity.touch(
            db,
            incident=incident,
            actor=current_user,
            action="incident.adjuster_updated",
            changes=changes,
            label=row.name,
            metadata={"adjuster_id": row.id},
        )
    return IncidentAdjusterRead.model_validate(row.model_dump())


@router.delete(
    "/incidents/{incident_id}/adjusters/{adjuster_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_incident_adjuster",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY removes an adjuster from an incident. No undo. Confirm with the user first.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "adjuster_id": "Id of the adjuster; list_incident_adjusters.",
        },
    ),
)
async def delete_incident_adjuster(
    incident_id: int,
    adjuster_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    incident = await _get_incident(db, client.id, incident_id)
    stmt = select(IncidentAdjuster).where(
        IncidentAdjuster.id == adjuster_id,
        IncidentAdjuster.incident_id == incident_id,
    )
    row = (await db.exec(stmt)).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Adjuster not found")
    name = row.name
    await db.delete(row)
    await db.commit()
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.adjuster_deleted",
        label=name,
        metadata={"adjuster_id": adjuster_id},
    )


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
    operation_id="list_incident_notes",
    openapi_extra=agent_brief(
        "Lists an incident's notes newest first, with author and attachments. Claim timeline: list_claim_events. Every change: list_incident_activity.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
        },
    ),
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
    operation_id="create_incident_note",
    openapi_extra=agent_action(
        "add_note",
        brief="Adds a note to an incident under the user's name. Nobody is notified; category is only a label. Undo: delete_incident_note. Claim timeline: create_claim_event.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "body": "The note text. Required, cannot be blank.",
            "title": "Optional short heading for the note.",
            "category": "Label: investigation, communication, internal or customer_facing. Only a label; nothing is sent to customers.",
        },
    ),
)
async def create_incident_note(
    incident_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentNoteCreate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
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
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.note_added",
        label=row.title,
        metadata={"note_id": row.id, "category": row.category},
    )
    return await _serialize_note(db, row)


@router.patch(
    "/incidents/{incident_id}/notes/{note_id}",
    response_model=IncidentNoteRead,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="update_incident_note",
    openapi_extra=agent_action(
        "add_note",
        brief="Edits a note's title, body or category. Only its author or an admin can (403 otherwise); body cannot be blank. Claim timeline entries: update_claim_event.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "note_id": "Id of the note; find it with list_incident_notes.",
            "body": "New note text (cannot be blank).",
            "title": "New heading.",
            "category": "New label: investigation, communication, internal or customer_facing.",
        },
    ),
)
async def update_incident_note(
    incident_id: int,
    note_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: IncidentNoteUpdate,
) -> Any:
    incident = await _get_incident(db, client.id, incident_id)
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
    changes = incident_activity.diff(row, update_payload)
    for k, v in update_payload.items():
        setattr(row, k, v)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    if changes:
        await incident_activity.touch(
            db,
            incident=incident,
            actor=current_user,
            action="incident.note_updated",
            changes=changes,
            label=row.title,
            metadata={"note_id": row.id},
        )
    return await _serialize_note(db, row)


@router.delete(
    "/incidents/{incident_id}/notes/{note_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("incidents.manage"))],
    operation_id="delete_incident_note",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a note on an incident. No undo. Confirm with the user first.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "note_id": "Id of the note; list_incident_notes.",
        },
    ),
)
async def delete_incident_note(
    incident_id: int,
    note_id: int,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> None:
    incident = await _get_incident(db, client.id, incident_id)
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
    title = row.title
    await db.delete(row)
    await db.commit()
    await incident_activity.touch(
        db,
        incident=incident,
        actor=current_user,
        action="incident.note_deleted",
        label=title,
        metadata={"note_id": note_id},
    )


# ──────────────────────────────────────────────────────────────────
# Activity log
# ──────────────────────────────────────────────────────────────────


@router.get(
    "/incidents/{incident_id}/activity",
    response_model=IncidentActivityPage,
    dependencies=[Depends(require_carrier_permission("incidents.view"))],
    operation_id="list_incident_activity",
    openapi_extra=agent_brief(
        "Audit feed of one incident and its claims, newest first: who changed what and when, with before/after values. Not the notes themselves: list_incident_notes.",
        params={
            "incident_id": "Id of the incident; find it with list_incidents.",
            "page": "Page number, starting at 1.",
            "size": "Entries per page, 1-200 (default 50).",
        },
    ),
)
async def list_incident_activity(
    incident_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
) -> Any:
    """Who did what, and when — across the incident and its case matters.

    Gated on ``incidents.view`` rather than a separate ``activity_log.view``:
    the feed exposes nothing the incident's own tabs don't already show, and a
    second gate would leave viewers able to read a note but not to see that it
    was added.
    """
    await _get_incident(db, client.id, incident_id)
    items, total = await incident_activity.list_activity(
        db,
        client_id=client.id,
        incident_id=incident_id,
        limit=size,
        offset=(page - 1) * size,
    )
    return IncidentActivityPage(
        items=items,
        total=total,
        page=page,
        size=size,
        pages=(total + size - 1) // size if total > 0 else 0,
    )
