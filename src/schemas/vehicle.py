"""Vehicle schemas — Create/Update/Assignment re-exported from core."""

from datetime import datetime

from fleetmule_core.models.driver import VehicleStatus, VehicleType
from fleetmule_core.schemas.vehicle import (  # noqa: F401
    VehicleAssignmentCreate,
    VehicleAssignmentRead,
    VehicleCreate,
    VehicleUpdate,
)
from sqlmodel import Field, SQLModel

from src.schemas.driver import DriverRead
from src.schemas.resource_tag import TagRead


class DriverBrief(SQLModel):
    """Minimal driver info for nested display in vehicle lists."""

    id: int
    first_name: str
    last_name: str


class VehicleListItem(SQLModel):
    """Lightweight vehicle representation for list endpoints."""

    id: int
    client_id: int
    unit_number: str
    type: VehicleType
    vin: str | None = None
    year: int | None = None
    make: str | None = None
    model: str | None = None
    status: VehicleStatus
    odometer_miles: int | None = None
    # The list's Plate column reads these; without them every row is blank.
    license_plate: str | None = None
    license_plate_state: str | None = None
    # On the list and not only VehicleRead: the list is what ``search`` and
    # ``has_notes`` answer, and a row that matched on its note without
    # carrying it gives the caller no way to see why it came back.
    notes: str | None = None
    is_reviewed: bool = False
    has_chains: bool = False
    chains_tagged_at: datetime | None = None
    chains_note: str | None = None
    moved_to_active_at: datetime | None = None
    archived_at: datetime | None = None
    created_at: datetime | None = None
    current_driver: DriverBrief | None = None
    co_driver: DriverBrief | None = None
    datatruck_id: int | None = None
    quickmanage_id: str | None = None
    # Permit documents ready for this vehicle (from the last portal fetch) over
    # the number of configured permit portals — rendered as e.g. "3 / 5" ("0 / 5"
    # when the vehicle has no permit yet). Both are None only when the carrier
    # has no permit portals configured, so the UI renders nothing.
    permits_ready: int | None = None
    permits_total: int | None = None
    # Kinds of device on the unit (``tablet``, ``prepass``, ``ezpass``, …),
    # sorted and distinct. Empty for a unit with none.
    equipment_types: list[str] = Field(default_factory=list)
    #: The unit's tags, alphabetical by key. Null where the route did not
    #: look them up, so it never reads as "no tags".
    tags: list[TagRead] | None = None


class VehicleRead(SQLModel):
    id: int
    client_id: int
    unit_number: str
    vin: str | None = None
    make: str | None = None
    model: str | None = None
    year: int | None = None
    license_plate: str | None = None
    license_plate_state: str | None = None
    type: VehicleType
    status: VehicleStatus
    color: str | None = None
    engine_type: str | None = None
    body_class: str | None = None
    gvwr: str | None = None
    odometer_miles: int | None = None
    registration_expiry: datetime | None = None
    inspection_expiry: datetime | None = None
    registered_address: str | None = None
    number_of_axles: int | None = None
    is_owned: bool | None = None
    unloaded_weight_lbs: int | None = None
    fuel_type: str | None = None
    notes: str | None = None
    linked_trailer_id: int | None = None

    created_at: datetime | None = None
    updated_at: datetime | None = None
    archived_at: datetime | None = None
    archived_reason: str | None = None
    moved_to_active_at: datetime | None = None

    is_reviewed: bool = False
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None

    has_chains: bool = False
    chains_tagged_at: datetime | None = None
    chains_tagged_by: str | None = None
    chains_note: str | None = None
    chains_last_chased_at: datetime | None = None
    chains_chase_count: int = 0

    # Kinds of device on the unit, as on the list. Filled by ``get_vehicle``
    # only: every write route answers with this shape too, and ``[]`` there
    # would say "no devices" about a truck nobody looked at — so ``None`` is
    # "not reported here" and ``[]`` is "none".
    equipment_types: list[str] | None = None
    #: The unit's tags. Filled by ``get_vehicle`` only, like ``equipment_types``.
    tags: list[TagRead] | None = None

    current_driver: DriverRead | None = None


class VehicleMoveRead(VehicleAssignmentRead):
    """The new assignment, plus what ``replace_current`` ended to make room.

    ``ended_assignments`` is additive: empty unless the request moved a driver.
    """

    ended_assignments: list[VehicleAssignmentRead] = Field(default_factory=list)
