import asyncio
import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fleetmule_core.db import utils as core_db_utils
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import (
    VEHICLE_UNIT_NUMBER_MAX_LENGTH,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.services import fleet_service, vehicle_equipment_service
from pydantic import BaseModel, ConfigDict, Field

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    CarrierVehicleDep,
    ClientDep,
    CurrentUser,
    VehicleDep,
)
from src.api.v1.pagination import FleetPage, apply_sorting, paginate, sort_params_for
from src.api.v1.resource_tag_params import TagFilterParams, attach_tags
from src.deps.rbac import require_carrier_permission
from src.schemas.vehicle import (
    VehicleAssignmentCreate,
    VehicleAssignmentRead,
    VehicleCreate,
    VehicleListItem,
    VehicleMoveRead,
    VehicleRead,
    VehicleUpdate,
)
from src.services.driver_move import move_driver_to_vehicle
from src.services.permit_document_types import permit_doc_types_for
from src.utils.filenames import detect_content_type

logger = structlog.get_logger()

router = APIRouter()

# Mounted without an ``agent:*`` tag: a sub-agent cannot be sent an attachment,
# so a multipart upload advertised there would be a tool nothing could call.
scan_router = APIRouter()


#: fleetmule-core's account of what the vehicle list's ``search`` matches, or
#: ``None`` on a pin that predates the unit-notes search (ENG-809) — where the
#: search matches unit number and VIN as before and describes itself as it did.
#: Keyed on the constant rather than a module, because the release adds no new
#: one for ``find_spec`` to see — the same shape as
#: ``person_date_params.LICENSE_ISSUE_DATE_COLUMN``, which waits on a different
#: release and is not retired by this one.
#:
#: The pin bump that carries the notes search retires all of it: import the
#: description from ``fleetmule_core.db.utils`` directly, drop
#: ``VEHICLE_NOTES_IN_CORE`` and ``_NoVehicleNotesParams``, take
#: ``_VehicleNotesParams``' ``has_notes`` back into the handler signature, and
#: remove ``requires_eng809_core`` from ``tests/conftest.py``.
VEHICLE_SEARCH_DESCRIPTION: str | None = getattr(
    core_db_utils, "VEHICLE_SEARCH_DESCRIPTION", None
)
VEHICLE_NOTES_IN_CORE = VEHICLE_SEARCH_DESCRIPTION is not None


@dataclass
class _VehicleNotesParams:
    """The list's notes filter, as its own dependency so it can disappear.

    At a core without the filter the list takes no ``has_notes`` at all,
    rather than taking one and refusing or ignoring it. That matters beyond
    tidiness: the parameter is what ``fleetmule-agents`` keys its prompt on
    (``platform/fleet.py::unit_notes_in_manifest``), so a schema that offers
    it while the service cannot honour it turns the routing on and makes every
    call fail. Absent, the two sides agree by construction.
    """

    has_notes: bool | None = Query(
        None,
        description=(
            "Filter by whether the unit carries a note (true = has one). "
            "A note is where a carrier records why a unit came or went, so "
            "this is how to list the units something has been written about. "
            "A note that is blank or only whitespace counts as none."
        ),
    )

    def service_kwargs(self) -> dict[str, Any]:
        return {} if self.has_notes is None else {"has_notes": self.has_notes}


@dataclass
class _NoVehicleNotesParams:
    """What the list takes at a core without the filter: nothing."""

    def service_kwargs(self) -> dict[str, Any]:
        return {}


VehicleNotesParams: type = (
    _VehicleNotesParams if VEHICLE_NOTES_IN_CORE else _NoVehicleNotesParams
)


#: Whether the pinned fleetmule-core can exclude a status from the vehicle
#: listing (ENG-615). Keyed on the service's own signature: that release ships
#: neither a new module nor a new constant, only a keyword, so there is nothing
#: for ``find_spec`` or a ``getattr`` to see.
#:
#: The pin bump that carries it retires all of it: take ``exclude_status`` back
#: into the handler signature and pass it straight through, drop
#: ``VEHICLE_EXCLUDE_STATUS_IN_CORE`` and ``_NoVehicleStatusExclusionParams``,
#: and remove ``requires_eng615_core`` from ``tests/conftest.py``.
VEHICLE_EXCLUDE_STATUS_IN_CORE = (
    "exclude_status" in inspect.signature(fleet_service.list_vehicles_stmt).parameters
)


@dataclass
class _VehicleStatusExclusionParams:
    """The list's status *exclusion*, as its own dependency so it can disappear.

    Absent rather than refused at a core that cannot honour it, for the same
    reason as ``has_notes`` above: a parameter the service ignores is worse
    than one the caller never sees, since a fleet list asking to leave inactive
    units out and being handed them anyway is a wrong answer rather than an
    error.
    """

    exclude_status: VehicleStatus | None = Query(
        None,
        description=(
            "Leave out units in this status. The complement of ``status``, "
            "for the lists that are not one status: the fleet's in-service "
            "units are everything that is not ``inactive``, since a unit on "
            "``maintenance`` or ``out_of_service`` is still the carrier's."
        ),
    )

    def service_kwargs(self) -> dict[str, Any]:
        if self.exclude_status is None:
            return {}
        return {"exclude_status": self.exclude_status}


@dataclass
class _NoVehicleStatusExclusionParams:
    """What the list takes at a core without the exclusion: nothing."""

    def service_kwargs(self) -> dict[str, Any]:
        return {}


VehicleStatusExclusionParams: type = (
    _VehicleStatusExclusionParams
    if VEHICLE_EXCLUDE_STATUS_IN_CORE
    else _NoVehicleStatusExclusionParams
)


# What ``sort_by`` accepts on the list, and — through ``VehicleSortParams`` —
# what its description tells a caller it accepts. The bare ``SortParams``
# described itself as "Column to sort by" and named nothing, so a model
# guessed: production has it asking for ``updated_at``, getting ``created_at``
# without being told, and reporting creation order as recency (ENG-809).
#
# ``permits`` is sortable too but only for a carrier with permit portals
# configured, so it is added per-request below rather than here; it is named
# in the description because a caller that cannot see it will never try it.
_PERMITS_SORT_KEY = "permits"

_VEHICLE_SORT_COLUMNS: dict[str, Any] = {
    "created_at": Vehicle.created_at,
    "updated_at": Vehicle.updated_at,
    "unit_number": Vehicle.unit_number,
    "type": Vehicle.type,
    "status": Vehicle.status,
    "vin": Vehicle.vin,
    "odometer_miles": Vehicle.odometer_miles,
    "archived_at": Vehicle.archived_at,
    "has_chains": Vehicle.has_chains,
    # The last time the unit was switched back to active — "which units came
    # back recently", the structured half of the history a note records.
    "moved_to_active_at": Vehicle.moved_to_active_at,
}

# Every nullable column above, and the test holds it to exactly that — no
# carve-outs, so a nullable column added later fails until somebody decides.
# PostgreSQL leads a descending sort with the rows that have no value while
# SQLite leads an ascending one, so the suite orders the opposite way from
# production and no *behavioural* test here could show the bug — it would
# assert production's version of it. "Highest odometer" opens with every truck
# that has no reading, "most recently back in service" with the units that
# never left. ``test_every_nullable_sort_column_orders_its_nulls_last``
# compares the two sets instead.
_VEHICLE_NULLS_LAST = frozenset(
    {"vin", "odometer_miles", "archived_at", "updated_at", "moved_to_active_at"}
)

VehicleSortParams = sort_params_for([*_VEHICLE_SORT_COLUMNS, _PERMITS_SORT_KEY])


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
    #: The states in the *reported* window that require chains by law (CO, WA) —
    #: what turns the banner from a seasonal note into a compliance one.  In
    #: season that is a subset of ``states_open``; in pre-season nothing is open
    #: yet and this describes the window about to start, so it is populated
    #: while ``states_open`` is empty.  Read it against ``in_season`` before
    #: wording anything as a requirement *right now*.
    states_required: list[str] = []
    #: e.g. "Chains are required by law in Colorado ($500 fine)." Empty for a
    #: window of recommended states only.
    enforcement_note: str | None = None
    states: list[str] = []
    applies_to: list[str] = []
    tagged: int = 0
    untagged: int = 0
    total: int = 0


def require_chains_enabled(client) -> None:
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


async def _attach_equipment_types(
    db, client_id: int, items: Sequence[VehicleListItem | VehicleRead]
) -> None:
    """Which kinds of device each unit carries — one query for all of them."""
    if not items:
        return
    by_vehicle = await vehicle_equipment_service.equipment_types_by_vehicle(
        db, client_id=client_id, vehicle_ids=[it.id for it in items]
    )
    for it in items:
        it.equipment_types = by_vehicle.get(it.id, [])


@router.get(
    "/",
    response_model=FleetPage[VehicleListItem],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicles",
    openapi_extra=agent_brief(
        "Fleet list of tractors and trailers: status, current driver, permits ready, device types; filter by type, status, text, chains, notes. One unit: get_vehicle.",
        params={
            "type": "tractor (power unit) or trailer.",
            "status": "active, inactive, maintenance or out_of_service.",
            "size": "Page size, 1 to 100. Default 50.",
        },
    ),
)
# The docstring is this route's MCP tool description, so it stays true at every
# pin: only the archived default and the response fields, which are
# unconditional. Its lead says archived units are left out because without it
# the model reported an archived unit as never added (ENG-891). Which filters
# reach the notes belongs on ``search`` and ``has_notes``, which vanish with
# the parameters where core cannot honour them, as a docstring cannot.
async def list_vehicles(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: VehicleSortParams = Depends(),
    type: VehicleType | None = None,
    status: VehicleStatus | None = None,
    search: str | None = Query(
        None, max_length=200, description=VEHICLE_SEARCH_DESCRIPTION
    ),
    archived_only: bool = Query(
        False,
        description=(
            "true lists only archived units (the ones restore_vehicle can bring "
            "back); default false hides archived units."
        ),
    ),
    has_chains: bool | None = Query(
        None, description="Filter by winter-chain tag (true = tagged)."
    ),
    notes: VehicleNotesParams = Depends(),
    exclusion: VehicleStatusExclusionParams = Depends(),
    tag_filter: TagFilterParams = Depends(),
):
    """List a carrier's vehicles. Archived units are left out unless
    ``archived_only=true``, which lists only them: a unit missing from the
    default list may be archived rather than absent.

    Each row carries the unit's ``notes`` — where a carrier records an
    owner-operator leaving and coming back — and ``moved_to_active_at``, which
    ``sort_by`` accepts and which dates the *latest* return and no earlier one.
    """
    stmt = await fleet_service.list_vehicles_stmt(
        client_id=client.id,
        type=type,
        status=status,
        search=search,
        archived_only=archived_only,
        has_chains=has_chains,
        **notes.service_kwargs(),
        **exclusion.service_kwargs(),
    )
    tag_clause = tag_filter.clause("vehicle")
    if tag_clause is not None:
        stmt = stmt.where(tag_clause)

    # Permit-count plumbing (denominator + document_type map), computed once and
    # reused for both the sortable ORDER BY expression and the per-row counts.
    active_permit_types = await _active_permit_types(db, client.id)
    permit_doctype_map = _permit_doctype_map(active_permit_types)
    permit_total = len(active_permit_types)

    allowed_columns = dict(_VEHICLE_SORT_COLUMNS)
    if permit_doctype_map:
        allowed_columns[_PERMITS_SORT_KEY] = _permit_count_expr(
            client.id, permit_doctype_map
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns=allowed_columns,
        default_column=Vehicle.created_at,
        nulls_last=_VEHICLE_NULLS_LAST,
    )

    async def transform(items: list) -> list:
        enriched = await fleet_service.enrich_vehicles_with_current_driver_brief(
            db, items
        )
        result = [VehicleListItem.model_validate(item) for item in enriched]
        await _attach_permit_counts(
            db, client.id, result, permit_doctype_map, permit_total
        )
        await _attach_equipment_types(db, client.id, result)
        await attach_tags(db, client_id=client.id, target="vehicle", items=result)
        return result

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/",
    response_model=VehicleRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="create_vehicle",
    openapi_extra=agent_action(
        "other",
        brief="Adds a tractor or trailer to the fleet. Sends nothing. Check list_vehicles for the unit number first. Assigning a driver is assign_driver_to_vehicle.",
        params={
            "unit_number": "The carrier's own unit number as painted on the truck or trailer, e.g. '104'. Unique per carrier.",
            "type": "tractor (power unit) or trailer.",
            "vin": "17-character vehicle identification number. Decode it with the VIN-decode tool to fill make, model and year.",
            "make": "Manufacturer, e.g. Freightliner.",
            "model": "Model name, e.g. Cascadia.",
            "year": "Model year, four digits.",
            "color": "Body colour.",
            "body_class": "Body type as the VIN decoder reports it, e.g. 'Truck-Tractor'.",
            "engine_type": "Engine description, e.g. 'Diesel'.",
            "fuel_type": "Fuel, e.g. Diesel, CNG.",
            "gvwr": "Gross vehicle weight rating as printed on the registration or door sticker, in pounds, e.g. '80000'.",
            "unloaded_weight_lbs": "Empty (unladen) weight in pounds.",
            "number_of_axles": "Number of axles on the unit.",
            "odometer_miles": "Current odometer reading in miles. Use update_vehicle_odometer to log a reading with its date.",
            "license_plate": "Plate number exactly as shown on the plate.",
            "license_plate_state": "Two-letter code of the state that issued the plate, e.g. TX.",
            "registration_expiry": "When the registration expires, ISO date or datetime (2027-03-31). Not the annual inspection.",
            "inspection_expiry": "When the annual DOT inspection expires, ISO date or datetime (2027-03-31). Not the registration.",
            "registered_address": "Address the vehicle is registered at, one line.",
            "is_owned": "True if the carrier owns the unit; false if leased or owner-operator.",
            "linked_trailer_id": "Id of the trailer this tractor pulls (a vehicle of type trailer); find it with list_vehicles.",
            "has_chains": "True if the unit carries tire chains (winter-chain compliance).",
            "chains_note": "Free text about the chains, e.g. where they are kept or how many sets.",
            "notes": "Free-text notes about the unit.",
            "status": "Operating status: active, inactive, maintenance or out_of_service. Archiving a unit is archive_vehicle, not a status.",
        },
    ),
)
async def create_vehicle(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    vehicle_in: VehicleCreate,
):
    """Create a new vehicle."""
    # Read the ids the failure path reports on *before* the write (ENG-849).
    # A failed flush rolls the transaction back, and a rollback expires every
    # instance in the session whatever ``expire_on_commit`` says — so reading
    # ``client.id`` in the handler below would be a reload rather than a read,
    # and an ORM reload inside an ``except`` clause raises there:
    # ``PendingRollbackError`` while the session still needs its rollback,
    # ``MissingGreenlet`` once one has been issued. The handler then never
    # reaches its own ``raise``, so the caller gets the unhandled 500 instead
    # of the one below and nothing is logged. Ints cannot do IO.
    client_id, user_id = client.id, current_user.id
    try:
        if vehicle_in.has_chains:
            require_chains_enabled(client)
        return await fleet_service.create_vehicle(
            db,
            actor=current_user,
            client_id=client_id,
            data=vehicle_in.model_dump(),
        )
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_vehicle_failed",
            client_id=client_id,
            user_id=user_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create vehicle",
        ) from exc


@router.get(
    "/chains-summary",
    response_model=ChainsSummaryRead,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="get_vehicle_chains_summary",
    openapi_extra=agent_brief(
        "Winter-chains overview: is it on for the carrier, season window, states open or required, units tagged vs untagged. Just enabled=false when off."
    ),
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
        enforcement_note,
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
        states_required=window.states_required,
        enforcement_note=enforcement_note(window) or None,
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
    openapi_extra=agent_action(
        "other",
        brief="Tags/untags up to 500 units as carrying winter chains; messages nobody (asking drivers: start_chains_outreach). Undo with has_chains=false. Needs chains on.",
        params={
            "vehicle_ids": "Ids of the units to change, 1 to 500; find them with list_vehicles. Archived units are skipped.",
            "has_chains": "true marks the units as carrying chains, false clears the tag (and its note).",
            "note": "Detail such as '4 sets, cab box', up to 255 characters. Kept only when tagging.",
        },
    ),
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

    require_chains_enabled(client)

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
    openapi_extra=agent_brief(
        "One unit in full: identity, registration, odometer, status, current primary driver, device types. Many units: list_vehicles; devices: list_vehicle_equipment.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles."
        },
    ),
)
async def get_vehicle_detail(
    vehicle: CarrierVehicleDep,
    db: AsyncSessionDep,
):
    """Get detailed information for a specific vehicle."""
    try:
        response_data = await fleet_service.get_vehicle_with_current_driver(db, vehicle)
        result = VehicleRead.model_validate(response_data)
        await _attach_equipment_types(db, vehicle.client_id, [result])
        await attach_tags(
            db, client_id=vehicle.client_id, target="vehicle", items=[result]
        )
        return result
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "get_vehicle_detail_failed",
            vehicle_id=vehicle.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load vehicle",
        ) from exc


@router.patch(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="update_vehicle",
    openapi_extra=agent_action(
        "other",
        brief="Edits a vehicle's details (plate, VIN, registration, status, linked trailer). Not archiving (archive_vehicle) or driver assignment (assign_driver_to_vehicle).",
        params={
            "unit_number": "The carrier's own unit number as painted on the truck or trailer, e.g. '104'. Unique per carrier.",
            "type": "tractor (power unit) or trailer.",
            "vin": "17-character vehicle identification number. Decode it with the VIN-decode tool to fill make, model and year.",
            "make": "Manufacturer, e.g. Freightliner.",
            "model": "Model name, e.g. Cascadia.",
            "year": "Model year, four digits.",
            "color": "Body colour.",
            "body_class": "Body type as the VIN decoder reports it, e.g. 'Truck-Tractor'.",
            "engine_type": "Engine description, e.g. 'Diesel'.",
            "fuel_type": "Fuel, e.g. Diesel, CNG.",
            "gvwr": "Gross vehicle weight rating as printed on the registration or door sticker, in pounds, e.g. '80000'.",
            "unloaded_weight_lbs": "Empty (unladen) weight in pounds.",
            "number_of_axles": "Number of axles on the unit.",
            "odometer_miles": "Current odometer reading in miles. Use update_vehicle_odometer to log a reading with its date.",
            "license_plate": "Plate number exactly as shown on the plate.",
            "license_plate_state": "Two-letter code of the state that issued the plate, e.g. TX.",
            "registration_expiry": "When the registration expires, ISO date or datetime (2027-03-31). Not the annual inspection.",
            "inspection_expiry": "When the annual DOT inspection expires, ISO date or datetime (2027-03-31). Not the registration.",
            "registered_address": "Address the vehicle is registered at, one line.",
            "is_owned": "True if the carrier owns the unit; false if leased or owner-operator.",
            "linked_trailer_id": "Id of the trailer this tractor pulls (a vehicle of type trailer); find it with list_vehicles.",
            "has_chains": "True if the unit carries tire chains (winter-chain compliance).",
            "chains_note": "Free text about the chains, e.g. where they are kept or how many sets.",
            "notes": "Free-text notes about the unit.",
            "status": "Operating status: active, inactive, maintenance or out_of_service. Archiving a unit is archive_vehicle, not a status.",
            "is_reviewed": "Whether a manager has reviewed the record; a person's call.",
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
        },
    ),
)
async def update_vehicle(
    client: ClientDep,
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    vehicle_in: VehicleUpdate,
):
    """Update vehicle details."""
    # Read before the write: a failed flush expires these instances, so
    # reading one in the handler below would raise from inside the ``except``
    # instead of logging. Same reasoning as ``create_vehicle`` above.
    vehicle_id, user_id = vehicle.id, current_user.id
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
            require_chains_enabled(client)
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
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_vehicle_failed",
            vehicle_id=vehicle_id,
            user_id=user_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update vehicle",
        ) from exc


@router.post(
    "/{vehicle_id}/archive",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="archive_vehicle",
    openapi_extra=agent_action(
        "other",
        brief="Archives a vehicle (hidden, status inactive, binder share links revoked); restore_vehicle undoes it. Not a delete and not a sale record.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "reason": "Why the unit is being retired, in the user's words, e.g. 'sold' or 'totaled'. Optional; kept on the unit.",
        },
    ),
)
async def archive_vehicle(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    # Defaulted because its only field is optional: required, the body made a
    # bare POST a 422, and the agent surface — which sends no body when the
    # model gives no reason — could not archive a vehicle at all.
    data: ArchiveReason = ArchiveReason(),
):
    """Archive a vehicle (soft delete)."""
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
    openapi_extra=agent_action(
        "other",
        brief="Un-archives a vehicle; its status stays inactive until update_vehicle changes it. Errors if the vehicle is not archived.",
        params={
            "vehicle_id": "Id of the ARCHIVED vehicle; find it with list_vehicles (archived_only=true)."
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Overwrites a unit's odometer with a corrected value (may go down); no history entry. For a normal new reading use record_odometer_event.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "miles": "Corrected odometer reading in miles, whole number, 0 or more. Replaces the stored value, even if lower.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Every driver assignment on one unit, active and ended, primary or co-driver, newest first, with driver names. Change them: assign_driver_to_vehicle.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles."
        },
    ),
)
async def list_assignments(
    vehicle: CarrierVehicleDep,
    db: AsyncSessionDep,
):
    """List driver assignments for a vehicle."""
    rows = await fleet_service.list_assignments(db, vehicle)
    return [VehicleAssignmentRead.model_validate(r) for r in rows]


@router.post(
    "/{vehicle_id}/assign",
    response_model=VehicleMoveRead,
    dependencies=[Depends(require_carrier_permission("fleet.assign"))],
    operation_id="assign_driver_to_vehicle",
    openapi_extra=agent_action(
        "link_record",
        brief="Puts a driver on a vehicle (primary/co-driver). replace_current=true moves the driver: ends the current assignment in one step. Sends nothing.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "driver_id": "Id of the driver being assigned (an active driver, not a candidate); find it with list_drivers.",
            "role": "primary (main driver of the unit) or co_driver. Defaults to primary.",
            "replace_current": "true to move the driver: ends their active assignment on any other unit (even an archived one) and creates this one in a single transaction. False (default) refuses while they are active elsewhere.",
        },
    ),
)
async def assign_driver(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: VehicleAssignmentCreate,
    replace_current: bool = Query(
        False,
        description=(
            "Move the driver: end their active assignment(s) elsewhere and "
            "assign here in one transaction. Ended rows come back in "
            "ended_assignments."
        ),
    ),
):
    """Assign a driver to a vehicle; optionally move them in one transaction."""
    try:
        if replace_current:
            row, ended = await move_driver_to_vehicle(
                db,
                actor=current_user,
                vehicle=vehicle,
                driver_id=data.driver_id,
                role=data.role,
            )
            return VehicleMoveRead.model_validate({**row, "ended_assignments": ended})
        row = await fleet_service.assign_driver(
            db,
            actor=current_user,
            vehicle=vehicle,
            driver_id=data.driver_id,
            role=data.role,
        )
        return VehicleMoveRead.model_validate(row)
    except DomainNotFound as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{vehicle_id}/unassign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_carrier_permission("fleet.assign"))],
    operation_id="unassign_driver_from_vehicle",
    openapi_extra=agent_action(
        "link_record",
        brief="Ends a driver's assignment to a vehicle (history kept). Doesn't terminate the driver or archive the unit. assign_driver_to_vehicle re-adds.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "driver_id": "Id of the driver whose assignment ends; find it with list_vehicle_assignments for this unit.",
            "notes": "Why the assignment ended, in the user's words. Optional.",
        },
    ),
)
async def unassign_driver(
    vehicle: CarrierVehicleDep,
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


MAX_REGISTRATION_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# The vision agent retries three times and carries no deadline of its own.
REGISTRATION_SCAN_TIMEOUT_SECONDS = 60.0

# Everything ``preprocess_image`` can hand the vision model: it converts each
# of these rasters to JPEG and passes a PDF through. Refused here rather than
# sent on, so a wrong file is not reported as a failure of the scan.
REGISTRATION_MEDIA_TYPES = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/gif",
        "image/tiff",
        "image/bmp",
        "application/pdf",
    }
)


def _read_text(value: str | None) -> str | None:
    """Trim what the model read off the card; nothing legible reads as None."""
    return (value or "").strip() or None


class RegistrationScanResult(BaseModel):
    """Fields read off a registration or cab card, to prefill the add form.

    This is the form's shape, not the extractor's: the colour, owner, address
    and expiry it also reads are left out, because the form has nowhere to show
    them and nothing unreviewed should reach a create call. Nothing here is
    persisted — the user edits every value first.

    ``extra="forbid"`` because the names differ from the extractor's (``gvwr``
    is its ``gross_vehicle_weight``) and each is mapped by hand: a typo has to
    fail here rather than return null, which is how the VIN decode next door
    came to answer with no year.

    ``unit_number`` needs two things from a fleetmule-core release later than
    the tag this repo pins: the extractor field of the same name, and
    ``VEHICLE_UNIT_NUMBER_MAX_LENGTH``. The second is imported at module
    scope, so an older pin fails at import rather than on a request — loud,
    and before any traffic reaches it. The core release and the pin bump land
    before this does.
    """

    model_config = ConfigDict(extra="forbid")

    vin: str | None = None
    make: str | None = None
    model: str | None = None
    year: int | None = None
    unit_number: str | None = None
    license_plate: str | None = None
    license_plate_state: str | None = None
    vehicle_type: str | None = None
    gvwr: str | None = None
    # 0.0 is the extractor's default for "not stated", not for "no confidence".
    confidence_score: float = 0.0


@scan_router.post(
    "/scan-registration",
    response_model=RegistrationScanResult,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="scan_vehicle_registration",
)
async def scan_registration(
    current_user: CurrentUser,
    client: ClientDep,
    file: UploadFile = File(..., description="Registration / cab card image or PDF"),
):
    """Read vehicle fields off a registration or cab card. No DB writes."""
    from fleetmule_core.integrations.permits.us_states import normalize_permit_state
    from fleetmule_core.services.docs.documents import (
        extract_vehicle_registration_data,
        preprocess_image,
    )

    # Starlette has parsed the part already, so this keeps an oversized upload
    # out of memory; the post-read check below stays the authority.
    if file.size is not None and file.size > MAX_REGISTRATION_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > MAX_REGISTRATION_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")

    # What the bytes are beats what the upload claims: a phone sending a JPEG
    # as application/octet-stream is common, and a renamed file is not. TIFF
    # has no signature the sniffer knows, so the header is the fallback.
    declared = (file.content_type or "").split(";")[0].strip().lower()
    if (detect_content_type(content) or declared) not in REGISTRATION_MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Upload a photo, scan or PDF of the registration",
        )

    try:
        async with asyncio.timeout(REGISTRATION_SCAN_TIMEOUT_SECONDS):
            # A 10 MB resize on the event loop stalls every other request here.
            processed = await asyncio.to_thread(preprocess_image, content)
            data = await extract_vehicle_registration_data(processed)
    except Exception as exc:
        # A cancelled call's str() is empty, so the type has to carry it.
        logger.warning(
            "registration_scan_failed",
            client_id=client.id,
            error_type=type(exc).__name__,
            error=str(exc) or None,
        )
        raise HTTPException(
            status_code=502,
            detail="Could not read that registration — enter the details by hand",
        ) from None

    # A value that cannot be right is dropped rather than shown: a wrong one
    # the user has no reason to doubt is worse than an empty field. Hence
    # "Illinois" resolving to IL but "Baja California" to nothing, rather than
    # a truncated "BA", and a year outside the range a vehicle can hold.
    plate_state = normalize_permit_state(data.license_plate_state)
    this_year = datetime.now(UTC).year
    year = data.year if data.year and 1900 <= data.year <= this_year + 2 else None
    # Same rule for the unit number: a read wider than the column is a
    # mis-read rather than a long unit. Dropped, not truncated — the form
    # would prefill the truncation, the user has no reason to doubt it, and
    # it is the field they cannot submit without.
    unit_number = _read_text(data.unit_number)
    if unit_number and len(unit_number) > VEHICLE_UNIT_NUMBER_MAX_LENGTH:
        unit_number = None

    return RegistrationScanResult(
        # Cards print VINs in spaced groups; the form wants 17 unbroken chars.
        vin="".join((data.vin or "").split()).upper() or None,
        make=_read_text(data.make),
        model=_read_text(data.model),
        year=year,
        unit_number=unit_number,
        license_plate=_read_text(data.license_plate),
        license_plate_state=plate_state if len(plate_state) == 2 else None,
        vehicle_type=_read_text(data.vehicle_type),
        gvwr=_read_text(data.gross_vehicle_weight),
        confidence_score=data.confidence_score,
    )
