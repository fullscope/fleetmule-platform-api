"""How many drivers and units a carrier had active at a past instant.

Nothing stores that number. A driver or vehicle row keeps its current status,
the *latest* ``moved_to_active_at`` (overwritten on every return to active) and
when it was archived (a vehicle's ``archived_at``, a driver's archive activity);
going inactive without being archived stamps no date, and the
audit log records which fields an update changed, not their values. So a past
count is rebuilt from those columns, and is an estimate in both directions:

- **Over**: a row that is not active today but was written after the instant
  asked about may have gone inactive before it, and is still counted; so is a
  row out of service at the instant whose return to active wrote no new stamp
  (the Datatruck sync reactivates that way).
- **Under**: a row that went active → inactive → active since the instant only
  carries its latest activation, which is after it, so it is not counted; nor
  is a row inactive today with no stamp at all, which includes those retired
  before the stamp existed (its backfill only dated the rows active then).

What *is* exact is the exclusion below: a row not active today whose last write
(``updated_at``, or ``created_at`` if it was never updated) precedes the
instant has held today's status since then — every status writer goes through
the ORM (no raw ``UPDATE`` of either table in fm-core, fm-api or fm-tgbot),
whose ``onupdate`` moves ``updated_at`` — so it was not active then.
Without that term every unit taken out of service without being archived
counted as active on every date after its activation. It is also why today's
figure is exact: at the current instant every row not active now was last
written before now, and the reconstruction reduces to the live predicate.

``usage.get_counts_mom``'s "previous month" figure is this count at the month
boundary, so the two cannot disagree about the same instant.
"""

from dataclasses import dataclass
from datetime import datetime

from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.services import driver_archive
from sqlalchemy import ColumnElement, and_, func, not_, or_
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession


@dataclass(frozen=True)
class ActiveCounts:
    drivers: int
    tractors: int
    trailers: int


def _active_at(
    model: type[Driver] | type[Vehicle],
    at: datetime,
    *,
    active_now: ColumnElement[bool],
    not_archived_before: ColumnElement[bool],
) -> ColumnElement[bool]:
    """Rows reconstructed as active immediately before ``at``."""
    last_write = func.coalesce(model.updated_at, model.created_at)
    # A row active today with no stamp became active by a path that does not
    # write one (the Datatruck sync creates and reactivates units that way), so
    # it is dated from its creation. A row *not* active today needs the stamp:
    # without it nothing says it was ever active — every candidate who never
    # became a driver is that row.
    activated_before = or_(
        model.moved_to_active_at < at,  # type: ignore[operator]
        and_(
            active_now,
            model.moved_to_active_at.is_(None),  # type: ignore[union-attr]
            model.created_at < at,
        ),
    )
    return and_(
        activated_before,
        not_archived_before,
        not_(and_(not_(active_now), last_write < at)),
    )


def _driver_active_now() -> ColumnElement[bool]:
    # The Overview card's predicate.
    return Driver.status == DriverStatus.active


def _vehicle_active_now() -> ColumnElement[bool]:
    return Vehicle.status == VehicleStatus.active


async def count_active_at(
    db: AsyncSession, *, client_id: int, instants: list[datetime]
) -> list[ActiveCounts]:
    """Reconstructed active counts at each of ``instants``, in the same order.

    Two statements whatever the number of instants: each instant is a filtered
    aggregate column, not a query of its own.
    """
    if not instants:
        return []

    driver_now = _driver_active_now()
    archived_at = driver_archive.latest_archive_at()
    driver_cols = [
        func.count(Driver.id).filter(
            _active_at(
                Driver,
                at,
                active_now=driver_now,
                not_archived_before=or_(
                    Driver.status != DriverStatus.archived, archived_at >= at
                ),
            )
        )
        for at in instants
    ]
    driver_row = (
        await db.execute(select(*driver_cols).where(Driver.client_id == client_id))
    ).one()

    vehicle_now = _vehicle_active_now()
    vehicle_cols = []
    for at in instants:
        active = _active_at(
            Vehicle,
            at,
            active_now=vehicle_now,
            not_archived_before=or_(
                Vehicle.archived_at.is_(None),  # type: ignore[union-attr]
                Vehicle.archived_at >= at,  # type: ignore[operator]
            ),
        )
        vehicle_cols.append(
            func.count(Vehicle.id).filter(active, Vehicle.type == VehicleType.tractor)
        )
        vehicle_cols.append(
            func.count(Vehicle.id).filter(active, Vehicle.type == VehicleType.trailer)
        )
    vehicle_row = (
        await db.execute(select(*vehicle_cols).where(Vehicle.client_id == client_id))
    ).one()

    return [
        ActiveCounts(
            drivers=int(driver_row[i] or 0),
            tractors=int(vehicle_row[2 * i] or 0),
            trailers=int(vehicle_row[2 * i + 1] or 0),
        )
        for i in range(len(instants))
    ]
