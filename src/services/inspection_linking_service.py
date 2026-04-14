"""
Inspection Linking Service — auto-links FMCSA inspections to drivers and vehicles.

Linking methods (in priority order):
  1. auto_vin        — vehicle matched by VIN
  2. auto_cdl        — driver matched by CDL number + state from raw_payload
  3. auto_employment — driver matched by employment window overlap

Rules:
  - Never overwrite link_method == "manual"
  - Caller controls commit; this service only calls db.flush()
  - Process in batches of BATCH_SIZE
"""

from datetime import UTC, date, datetime

import sqlalchemy as sa
import structlog
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.fmcsa import FmcsaInspection
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger(__name__)

BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def link_inspections_for_client(
    client_id: int,
    db: AsyncSession,
    inspection_ids: list[int] | None = None,
) -> dict:
    """Link unlinked inspections to drivers and vehicles.

    When inspection_ids is None, process ALL unlinked inspections for the
    client. When provided, process only those specific inspections.

    Returns {"driver_linked": N, "vehicle_linked": M, "unlinked": K}
    """
    logger.info(
        "inspection_linking_start",
        client_id=client_id,
        inspection_ids=inspection_ids,
    )

    # ── Load reference data ──────────────────────────────────────────────────
    vin_map = await _build_vin_map(db, client_id)
    cdl_map, duplicate_cdls = await _build_cdl_map(db, client_id)

    # ── Load inspections to process ──────────────────────────────────────────
    inspections = await _load_inspections(db, client_id, inspection_ids)

    driver_linked = 0
    vehicle_linked = 0

    # ── Process in batches ───────────────────────────────────────────────────
    for batch_start in range(0, len(inspections), BATCH_SIZE):
        batch = inspections[batch_start : batch_start + BATCH_SIZE]

        for insp in batch:
            # Never overwrite manual links
            if insp.link_method == "manual":
                continue

            # Step 1 — Vehicle VIN Match
            if insp.vehicle_id is None:
                matched_vehicle_id = _match_vehicle(insp, vin_map)
                if matched_vehicle_id is not None:
                    insp.vehicle_id = matched_vehicle_id
                    if insp.link_method is None:
                        insp.link_method = "auto_vin"
                        insp.linked_at = datetime.now(UTC)
                    vehicle_linked += 1
                    db.add(insp)

            # Step 2 — Driver CDL Match
            if insp.driver_id is None:
                matched_driver_id = _match_driver_cdl(insp, cdl_map, duplicate_cdls)
                if matched_driver_id is not None:
                    insp.driver_id = matched_driver_id
                    insp.link_method = "auto_cdl"
                    insp.linked_at = datetime.now(UTC)
                    driver_linked += 1
                    db.add(insp)

        await db.flush()

    # ── Step 3 — Employment Date Match (only still-unlinked) ─────────────────
    # TODO: Pre-load drivers + vehicle assignments into an in-memory map to
    # avoid per-inspection DB queries.  Current approach issues 2 queries per
    # unlinked inspection which is acceptable for typical carrier volumes
    # (<200 inspections) but will need optimization for larger datasets.
    unlinked_after_cdl = [
        insp
        for insp in inspections
        if insp.driver_id is None and insp.link_method != "manual"
    ]

    for batch_start in range(0, len(unlinked_after_cdl), BATCH_SIZE):
        batch = unlinked_after_cdl[batch_start : batch_start + BATCH_SIZE]

        for insp in batch:
            matched_driver_id = await _match_driver_employment(
                db, client_id, insp.inspection_date
            )
            if matched_driver_id is not None:
                insp.driver_id = matched_driver_id
                insp.link_method = "auto_employment"
                insp.linked_at = datetime.now(UTC)
                driver_linked += 1
                db.add(insp)

        await db.flush()

    # ── Tally results ─────────────────────────────────────────────────────────
    unlinked = sum(
        1 for insp in inspections if insp.driver_id is None and insp.vehicle_id is None
    )

    logger.info(
        "inspection_linking_complete",
        client_id=client_id,
        total=len(inspections),
        driver_linked=driver_linked,
        vehicle_linked=vehicle_linked,
        unlinked=unlinked,
    )

    return {
        "driver_linked": driver_linked,
        "vehicle_linked": vehicle_linked,
        "unlinked": unlinked,
    }


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


async def _load_inspections(
    db: AsyncSession,
    client_id: int,
    inspection_ids: list[int] | None,
) -> list[FmcsaInspection]:
    """Load inspections to process. Skips manual-linked ones at query level."""
    stmt = select(FmcsaInspection).where(
        FmcsaInspection.client_id == client_id,
        sa.or_(
            FmcsaInspection.link_method.is_(None),
            FmcsaInspection.link_method != "manual",
        ),
    )

    if inspection_ids is not None:
        stmt = stmt.where(FmcsaInspection.id.in_(inspection_ids))
    else:
        # Only process inspections that are not yet fully linked
        stmt = stmt.where(
            (FmcsaInspection.driver_id.is_(None))
            | (FmcsaInspection.vehicle_id.is_(None))
        )

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def _build_vin_map(db: AsyncSession, client_id: int) -> dict[str, int]:
    """Build {vin_upper: vehicle_id} for all client vehicles with a VIN."""
    stmt = select(Vehicle.id, Vehicle.vin).where(
        Vehicle.client_id == client_id,
        Vehicle.vin.isnot(None),
    )
    result = await db.execute(stmt)
    rows = result.all()

    vin_map: dict[str, int] = {}
    for vehicle_id, vin in rows:
        if vin:
            normalized = vin.upper().strip()
            if normalized:
                vin_map[normalized] = vehicle_id

    return vin_map


async def _build_cdl_map(
    db: AsyncSession, client_id: int
) -> tuple[dict[tuple[str, str], int], set[tuple[str, str]]]:
    """Build {(license_number_upper, license_state_upper): driver_id}.

    Also returns a set of CDL keys that have duplicates (2+ drivers share the
    same CDL) — those are excluded from CDL matching and deferred to employment
    matching.
    """
    stmt = select(Driver.id, Driver.license_number, Driver.license_state).where(
        Driver.client_id == client_id,
        Driver.archived_at.is_(None),
        Driver.license_number.isnot(None),
        Driver.license_state.isnot(None),
    )
    result = await db.execute(stmt)
    rows = result.all()

    # First pass: count occurrences per CDL key
    key_counts: dict[tuple[str, str], int] = {}
    normalized_rows: list[tuple[int, tuple[str, str]]] = []
    for driver_id, license_number, license_state in rows:
        if license_number and license_state:
            key = (license_number.upper().strip(), license_state.upper().strip())
            if key[0] and key[1]:
                normalized_rows.append((driver_id, key))
                key_counts[key] = key_counts.get(key, 0) + 1

    # Identify duplicates
    duplicate_cdls: set[tuple[str, str]] = {
        key for key, count in key_counts.items() if count > 1
    }

    if duplicate_cdls:
        logger.warning(
            "duplicate_cdl_keys_found",
            client_id=client_id,
            count=len(duplicate_cdls),
        )

    # Second pass: build map excluding duplicates
    cdl_map: dict[tuple[str, str], int] = {}
    for driver_id, key in normalized_rows:
        if key not in duplicate_cdls:
            cdl_map[key] = driver_id

    return cdl_map, duplicate_cdls


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------


def _match_vehicle(insp: FmcsaInspection, vin_map: dict[str, int]) -> int | None:
    """Return vehicle_id if inspection VIN (or VIN2) matches the map."""
    if insp.vin:
        vehicle_id = vin_map.get(insp.vin.upper().strip())
        if vehicle_id is not None:
            return vehicle_id
    if insp.vin2:
        vehicle_id = vin_map.get(insp.vin2.upper().strip())
        if vehicle_id is not None:
            return vehicle_id
    return None


def _match_driver_cdl(
    insp: FmcsaInspection,
    cdl_map: dict[tuple[str, str], int],
    duplicate_cdls: set[tuple[str, str]],
) -> int | None:
    """Return driver_id if inspection CDL matches a unique driver.

    NOTE: The FMCSA Socrata inspection datasets (SMS Input ``rbkj-cgst``,
    VIF ``fx4q-ay7w``) do NOT include driver CDL fields.  As a result,
    ``raw_payload.get("license_number")`` will always return ``None`` with
    current data, making this tier inert.  The code is kept for future data
    sources that may include CDL information (e.g., PSP data, manual entry).
    """
    if not insp.raw_payload:
        return None

    license_number = insp.raw_payload.get("license_number")
    license_state = insp.raw_payload.get("license_state")

    if not license_number or not license_state:
        return None

    key = (license_number.upper().strip(), license_state.upper().strip())
    if not key[0] or not key[1]:
        return None

    # Duplicate CDL — skip CDL match, defer to employment
    if key in duplicate_cdls:
        return None

    return cdl_map.get(key)


async def _match_driver_employment(
    db: AsyncSession,
    client_id: int,
    inspection_date: date,
) -> int | None:
    """Return driver_id if exactly one driver was employed on inspection_date.

    A driver is considered employed on that date if:
      - Their date_of_hire <= inspection_date AND they are not terminated
        (or their status transitioned to terminated after inspection_date), OR
      - They had a VehicleAssignment where
        start_date <= inspection_date AND (end_date IS NULL OR end_date >= inspection_date)

    Returns None if 0 or 2+ drivers match.
    """
    insp_dt = datetime(
        inspection_date.year,
        inspection_date.month,
        inspection_date.day,
        tzinfo=UTC,
    )

    matched_ids: set[int] = set()

    # ── Hire-date window ─────────────────────────────────────────────────────
    hire_stmt = select(Driver.id).where(
        Driver.client_id == client_id,
        Driver.archived_at.is_(None),
        Driver.date_of_hire.isnot(None),
        Driver.date_of_hire <= insp_dt,
    )
    # Include drivers who were active/inactive on that date (not terminated),
    # OR terminated drivers whose status change happened on/after inspection_date
    # (we approximate with updated_at >= inspection_date).
    hire_stmt = hire_stmt.where(
        (Driver.status != DriverStatus.terminated) | (Driver.updated_at >= insp_dt)
    )
    hire_result = await db.execute(hire_stmt)
    for (driver_id,) in hire_result.all():
        matched_ids.add(driver_id)

    # ── VehicleAssignment window ─────────────────────────────────────────────
    assignment_stmt = select(VehicleAssignment.driver_id).where(
        VehicleAssignment.client_id == client_id,
        VehicleAssignment.start_date <= insp_dt,
        (VehicleAssignment.end_date.is_(None))
        | (VehicleAssignment.end_date >= insp_dt),
    )
    assign_result = await db.execute(assignment_stmt)
    for (driver_id,) in assign_result.all():
        matched_ids.add(driver_id)

    if len(matched_ids) == 1:
        return next(iter(matched_ids))

    return None
