"""Entity deduplication — query helpers to find existing drivers and vehicles."""

from typing import Any

from fleetmule_core.models.driver import Driver, Vehicle
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select


async def _find_driver_by_license(
    db: AsyncSession, client_id: int, license_number: str
) -> Driver | None:
    stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.license_number == license_number,
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_vehicle_by_vin(
    db: AsyncSession, client_id: int, vin: str
) -> Vehicle | None:
    stmt = select(Vehicle).where(
        Vehicle.client_id == client_id,
        Vehicle.vin == vin,
        Vehicle.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_driver_by_name_dob(
    db: AsyncSession, client_id: int, name: str, dob: Any
) -> Driver | None:
    """Attempt to match a driver by name and date of birth."""
    if not name or not dob:
        return None

    parts = name.strip().split()
    if len(parts) < 2:
        return None

    first = parts[0]
    last = parts[-1]

    stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.first_name.ilike(first),  # type: ignore[union-attr]
        Driver.last_name.ilike(last),  # type: ignore[union-attr]
        Driver.date_of_birth == dob,
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_driver_by_name(
    db: AsyncSession, client_id: int, name: str
) -> Driver | None:
    """Attempt to match a driver by first + last name only (no DOB required)."""
    if not name:
        return None

    parts = name.strip().split()
    if len(parts) < 2:
        return None

    first = parts[0]
    last = parts[-1]

    stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.first_name.ilike(first),  # type: ignore[union-attr]
        Driver.last_name.ilike(last),  # type: ignore[union-attr]
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def _find_vehicle_by_unit_number(
    db: AsyncSession, client_id: int, unit_number: str
) -> Vehicle | None:
    """Attempt to match a vehicle by unit number (case-insensitive)."""
    if not unit_number:
        return None

    stmt = select(Vehicle).where(
        Vehicle.client_id == client_id,
        Vehicle.unit_number.ilike(unit_number),  # type: ignore[union-attr]
        Vehicle.archived_at.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()
