from datetime import UTC, date, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import VehicleStatus, VehicleType
from fleetmule_core.services import fleet_service
from pydantic import BaseModel, Field

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    VehicleDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.vehicle import (
    VehicleAssignmentCreate,
    VehicleAssignmentRead,
    VehicleCreate,
    VehicleListItem,
    VehicleRead,
    VehicleUpdate,
)
from src.services.permit_document_types import permit_doc_types_for

router = APIRouter()


class ArchiveReason(BaseModel):
    reason: str | None = None


class OdometerUpdate(BaseModel):
    miles: int


class UnassignDriver(BaseModel):
    driver_id: int
    notes: str | None = None


class ChainsTagRequest(BaseModel):
    """Bulk chain tag/untag — the fleet list's multi-select action."""

    vehicle_ids: list[int] = Field(min_length=1, max_length=500)
    has_chains: bool
    note: str | None = Field(default=None, max_length=255)


class ChainsTagResult(BaseModel):
    updated: int


class ChainsSummaryRead(BaseModel):
    """Drives the chains chip counts and the seasonal banner.

    ``enabled=False`` is the whole payload for a carrier that has not opted in
    — the UI renders no chain surfaces at all in that case.
    """

    enabled: bool
    in_season: bool = False
    pre_season: bool = False
    season_label: str | None = None
    starts_on: date | None = None
    ends_on: date | None = None
    states_open: list[str] = []
    states: list[str] = []
    applies_to: list[str] = []
    tagged: int = 0
    untagged: int = 0
    total: int = 0


def _require_chains_enabled(client) -> None:
    """400 unless the carrier switched winter chains on in Settings.

    Keeps a disabled carrier's data untouched: with the feature off there is no
    UI to tag from, so a tag arriving anyway is a client bug or a stale tab.
    """
    from fleetmule_core.services.chains_season import is_chains_enabled

    if not is_chains_enabled(client.settings):
        raise HTTPException(
            status_code=400,
            detail=(
                "Winter chains is disabled for this carrier. "
                "Enable it in Settings → General → Winter Chains."
            ),
        )


# Accepted permit document_type names by permit_type — see
# src/services/permit_document_types.py (single source of truth, also used
# by the permit automation / document-attach services). A vehicle "has" a
# portal's permit when it carries an EntityDocument whose type matches the
# canonical name, the legacy "{permit_type} Permit" form, or the legacy
# "{portal display name} Permit" form. A "{portal} permit attempt" proof
# intentionally does NOT match.


async def _active_permit_types(db: AsyncSessionDep, client_id: int) -> list[str]:
    """The carrier's active permit portal types (the permits-count denominator).

    Only portals that can actually produce a per-vehicle permit document
    (``GET_DOCUMENT`` capability) are counted. A config for a portal that can
    never yield a document — ``lease_agreement`` / ``irp``, which have registry
    entries but no capabilities — would otherwise sit in the denominator
    forever and make the column unreachable ("4 / 5" on a fully-permitted
    vehicle).
    """
    from fleetmule_core.integrations.permits.registry import (
        PortalCapability,
        has_capability,
    )
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.models.permit import PermitType
    from sqlmodel import select

    rows = await db.execute(
        select(CarrierPermitConfig.permit_type).where(
            CarrierPermitConfig.client_id == client_id,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
    )

    active: list[str] = []
    for raw in rows.scalars().all():
        # The column may come back as a PermitType or as a plain string
        # depending on the dialect's result processor — coerce before the
        # registry lookup so a string never silently misses every capability.
        try:
            permit_type = PermitType(raw)
        except ValueError:
            continue
        if has_capability(permit_type, PortalCapability.GET_DOCUMENT):
            active.append(str(permit_type))
    return active


def _permit_doctype_map(active_types: list[str]) -> dict[str, str]:
    """Map each acceptable lowercased permit document_type back to its portal."""
    mapping: dict[str, str] = {}
    for permit_type in active_types:
        for form in permit_doc_types_for(permit_type):
            mapping[form] = permit_type
    return mapping


def _permit_count_expr(client_id: int, doctype_to_permit: dict[str, str]):
    """Correlated scalar subquery = distinct active portals with a real permit
    document per vehicle (matches the displayed ``permits_ready``). Used as the
    ORDER BY expression so the Permits column is server-sortable.
    """
    from fleetmule_core.models.document import EntityDocument, EntityType
    from fleetmule_core.models.driver import Vehicle
    from sqlalchemy import case, distinct, func
    from sqlmodel import select

    permit_case = case(
        *[
            (func.lower(EntityDocument.document_type) == form, permit_type)
            for form, permit_type in doctype_to_permit.items()
        ],
        else_=None,
    )
    return (
        select(func.count(distinct(permit_case)))
        .where(
            EntityDocument.entity_type == EntityType.vehicle,
            EntityDocument.entity_id == Vehicle.id,
            EntityDocument.client_id == client_id,
            func.lower(EntityDocument.document_type).in_(list(doctype_to_permit)),
        )
        .correlate(Vehicle)
        .scalar_subquery()
    )


async def _attach_permit_counts(
    db: AsyncSessionDep,
    client_id: int,
    items: list[VehicleListItem],
    doctype_to_permit: dict[str, str],
    total: int,
) -> None:
    """Populate ``permits_ready`` / ``permits_total`` on a page of list items.

    ``permits_ready`` = number of configured permit portals for which the
    vehicle already has a real permit document on file (0 if none);
    ``permits_total`` = active permit portals configured for the carrier. This
    counts the same ``EntityDocument`` rows the vehicle's Permits tab treats as
    "has a permit" (canonical or ``{permit_type} Permit`` document_type,
    excluding ``permit attempt`` proofs) — not ``VehiclePermit.document_id``,
    which only newer fetch/acquire flows populate.

    As long as the carrier has at least one active permit portal, EVERY vehicle
    gets a count (a vehicle with no permit shows "0 / N"). Both stay ``None``
    only when the carrier has no permit portals configured, so the UI renders
    nothing.
    """
    from fleetmule_core.models.document import EntityDocument, EntityType
    from sqlalchemy import func
    from sqlmodel import select

    ids = [it.id for it in items]
    if not ids or not total:
        return

    matched_by_vehicle: dict[int, set[str]] = {}
    if doctype_to_permit:
        doc_rows = await db.execute(
            select(EntityDocument.entity_id, EntityDocument.document_type).where(
                EntityDocument.client_id == client_id,
                EntityDocument.entity_type == EntityType.vehicle,
                EntityDocument.entity_id.in_(ids),
                func.lower(EntityDocument.document_type).in_(list(doctype_to_permit)),
            )
        )
        for vehicle_id, doc_type in doc_rows.all():
            permit_type = doctype_to_permit.get((doc_type or "").lower())
            if permit_type is None or vehicle_id is None:
                continue
            matched_by_vehicle.setdefault(vehicle_id, set()).add(permit_type)

    for it in items:
        it.permits_ready = len(matched_by_vehicle.get(it.id, set()))
        it.permits_total = total


@router.get(
    "/",
    response_model=FleetPage[VehicleListItem],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicles",
)
async def list_vehicles(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    type: VehicleType | None = None,
    status: VehicleStatus | None = None,
    search: str | None = Query(None, max_length=200),
    archived_only: bool = False,
    has_chains: bool | None = Query(
        None, description="Filter by winter-chain tag (true = tagged)."
    ),
):
    """List all vehicles for a carrier."""
    from fleetmule_core.models.driver import Vehicle

    stmt = await fleet_service.list_vehicles_stmt(
        client_id=client.id,
        type=type,
        status=status,
        search=search,
        archived_only=archived_only,
        has_chains=has_chains,
    )

    # Permit-count plumbing (denominator + document_type map), computed once and
    # reused for both the sortable ORDER BY expression and the per-row counts.
    active_permit_types = await _active_permit_types(db, client.id)
    permit_doctype_map = _permit_doctype_map(active_permit_types)
    permit_total = len(active_permit_types)

    allowed_columns = {
        "created_at": Vehicle.created_at,
        "unit_number": Vehicle.unit_number,
        "type": Vehicle.type,
        "status": Vehicle.status,
        "vin": Vehicle.vin,
        "odometer_miles": Vehicle.odometer_miles,
        "archived_at": Vehicle.archived_at,
        "has_chains": Vehicle.has_chains,
    }
    if permit_doctype_map:
        allowed_columns["permits"] = _permit_count_expr(client.id, permit_doctype_map)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns=allowed_columns,
        default_column=Vehicle.created_at,
    )

    async def transform(items: list) -> list:
        enriched = await fleet_service.enrich_vehicles_with_current_driver_brief(
            db, items
        )
        result = [VehicleListItem.model_validate(item) for item in enriched]
        await _attach_permit_counts(
            db, client.id, result, permit_doctype_map, permit_total
        )
        return result

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="create_vehicle",
)
async def create_vehicle(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    vehicle_in: VehicleCreate,
):
    """Create a new vehicle."""
    if vehicle_in.has_chains:
        _require_chains_enabled(client)
    try:
        return await fleet_service.create_vehicle(
            db,
            actor=current_user,
            client_id=client.id,
            data=vehicle_in.model_dump(),
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/chains-summary",
    response_model=ChainsSummaryRead,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="get_vehicle_chains_summary",
)
async def get_chains_summary(
    client: ClientDep,
    db: AsyncSessionDep,
):
    """Chain-tag coverage plus where today sits in the carrier's chain season.

    Declared ahead of ``/{vehicle_id}``: FastAPI matches in declaration order,
    and a literal path registered after the int param would never be reached.
    """
    from fleetmule_core.services.chains_season import (
        resolve_chains_settings,
        season_window,
    )

    cfg = resolve_chains_settings(client.settings)
    if not cfg.enabled:
        return ChainsSummaryRead(enabled=False)

    window = season_window(cfg)
    summary = await fleet_service.chains_summary(
        db, client_id=client.id, vehicle_types=cfg.applies_to
    )
    return ChainsSummaryRead(
        enabled=True,
        in_season=window.is_open,
        pre_season=window.is_pre_season,
        season_label=window.label or None,
        starts_on=window.starts_on,
        ends_on=window.ends_on,
        states_open=window.states_open,
        states=window.states,
        applies_to=list(cfg.applies_to),
        tagged=summary.tagged,
        untagged=summary.untagged,
        total=summary.total,
    )


@router.post(
    "/chains",
    response_model=ChainsTagResult,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="set_vehicle_chains_tag",
)
async def set_chains_tag(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ChainsTagRequest,
):
    """Tag (or untag) a batch of units as carrying winter chains.

    Ids are re-selected under this carrier's ``client_id``, so an id belonging
    to another carrier simply does not come back and is never touched.
    """
    from fleetmule_core.models.driver import Vehicle
    from sqlmodel import select

    _require_chains_enabled(client)

    rows = await db.execute(
        select(Vehicle).where(
            Vehicle.client_id == client.id,
            Vehicle.id.in_(data.vehicle_ids),
            Vehicle.archived_at.is_(None),
        )
    )
    vehicles = list(rows.scalars().all())
    if not vehicles:
        raise HTTPException(
            status_code=404, detail="No matching vehicles for this carrier"
        )

    updated = await fleet_service.set_chains_tag(
        db,
        actor=current_user,
        vehicles=vehicles,
        tagged=data.has_chains,
        note=data.note,
    )
    return ChainsTagResult(updated=len(updated))


@router.get(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="get_vehicle",
)
async def get_vehicle_detail(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    """Get detailed information for a specific vehicle."""
    response_data = await fleet_service.get_vehicle_with_current_driver(db, vehicle)
    return VehicleRead.model_validate(response_data)


@router.patch(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="update_vehicle",
)
async def update_vehicle(
    client: ClientDep,
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    vehicle_in: VehicleUpdate,
):
    """Update vehicle details."""
    try:
        data = vehicle_in.model_dump(exclude_unset=True)

        if "is_reviewed" in data:
            if data["is_reviewed"]:
                data["reviewed_at"] = datetime.now(UTC)
                data["reviewed_by"] = current_user.email
            else:
                data["reviewed_at"] = None
                data["reviewed_by"] = None

        # Only a real *change* counts as using the feature: the edit form
        # round-trips every field, so an unchanged has_chains/chains_note must
        # neither trip the disabled gate nor re-stamp the tag date.
        chains_changed = (
            "has_chains" in data and data["has_chains"] != vehicle.has_chains
        )
        note_changed = (
            "chains_note" in data
            and (data["chains_note"] or None) != vehicle.chains_note
        )
        if chains_changed or note_changed:
            _require_chains_enabled(client)
        if not chains_changed:
            data.pop("has_chains", None)
        elif data["has_chains"]:
            data["chains_tagged_at"] = datetime.now(UTC)
            data["chains_tagged_by"] = current_user.email
        else:
            data["chains_tagged_at"] = None
            data["chains_tagged_by"] = None
            data["chains_note"] = None

        return await fleet_service.update_vehicle(
            db,
            actor=current_user,
            vehicle=vehicle,
            data=data,
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{vehicle_id}/archive",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="archive_vehicle",
)
async def archive_vehicle(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    # Defaulted because ``reason`` is optional and archiving without one is a
    # real request. Bare, this parameter made a body-less POST a 422 — which is
    # exactly what the agent surface sends, since the generated tool schema
    # lists no required body field. See the note in CLAUDE.md.
    data: ArchiveReason = ArchiveReason(),
):
    """Archive a vehicle (soft delete). The reason is optional."""
    return await fleet_service.archive_vehicle(
        db,
        actor=current_user,
        vehicle=vehicle,
        reason=data.reason,
    )


@router.post(
    "/{vehicle_id}/restore",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="restore_vehicle",
)
async def restore_vehicle(
    client: ClientDep,
    vehicle_id: int,
    current_user: CurrentUser,
    db: AsyncSessionDep,
):
    """Restore an archived vehicle."""
    try:
        vehicle = await fleet_service.find_vehicle_for_client(db, vehicle_id, client.id)
        return await fleet_service.restore_vehicle(
            db, actor=current_user, vehicle=vehicle
        )
    except DomainNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch(
    "/{vehicle_id}/odometer",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="update_vehicle_odometer",
)
async def update_odometer(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: OdometerUpdate,
):
    """Update the current odometer reading for a vehicle."""
    try:
        return await fleet_service.update_odometer(
            db,
            actor=current_user,
            vehicle=vehicle,
            miles=data.miles,
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Driver Assignments


@router.get(
    "/{vehicle_id}/assignments",
    response_model=list[VehicleAssignmentRead],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicle_assignments",
)
async def list_assignments(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    """List driver assignments for a vehicle."""
    rows = await fleet_service.list_assignments(db, vehicle)
    return [VehicleAssignmentRead.model_validate(r) for r in rows]


@router.post(
    "/{vehicle_id}/assign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_carrier_permission("fleet.assign"))],
    operation_id="assign_driver_to_vehicle",
)
async def assign_driver(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: VehicleAssignmentCreate,
):
    """Assign a driver to a vehicle."""
    try:
        row = await fleet_service.assign_driver(
            db,
            actor=current_user,
            vehicle=vehicle,
            driver_id=data.driver_id,
            role=data.role,
        )
        return VehicleAssignmentRead.model_validate(row)
    except DomainNotFound as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{vehicle_id}/unassign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_carrier_permission("fleet.assign"))],
    operation_id="unassign_driver_from_vehicle",
)
async def unassign_driver(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: UnassignDriver,
):
    """End a driver's assignment to a vehicle."""
    try:
        row = await fleet_service.unassign_driver(
            db,
            actor=current_user,
            vehicle=vehicle,
            driver_id=data.driver_id,
            notes=data.notes,
        )
        return VehicleAssignmentRead.model_validate(row)
    except DomainNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
