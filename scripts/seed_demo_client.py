"""Seed a single curated demo tenant into the database.

Creates ONE client ("Fleetmule Demo Carrier") with realistic-looking drivers,
vehicles, vehicle assignments, and activity rows so the product can be demoed
to investors/prospects against the live production database.

The script is:
  - Prod-safe: does NOT check ENV — intentionally runnable against prod when
    invoked explicitly.
  - Idempotent: upserts by natural key; re-running creates 0 new rows.
  - Namespace-isolated: every row is scoped to client_id == demo_client.id.
    Emails use the @fleetmule-demo.local suffix so they can never collide with
    real tenant rows.
  - Reset-capable: --execute --reset tears down all demo rows and recreates.

Usage (from fleetmule-api/):
    uv run python -m scripts.seed_demo_client                    # dry-run
    uv run python -m scripts.seed_demo_client --execute          # seed / upsert
    uv run python -m scripts.seed_demo_client --execute --reset  # tear down + reseed
    uv run python -m scripts.seed_demo_client --client-name "Staging Demo Carrier" --execute
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Allow running as a plain script outside a module context.
_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import structlog  # noqa: E402
from fleetmule_core.constants.required_documents import (  # noqa: E402
    new_carrier_settings,
)
from fleetmule_core.models.client import Activity, AlertSeverity, Client  # noqa: E402
from fleetmule_core.models.driver import (  # noqa: E402
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    DriverType,
    HiringSource,
    LifecycleStage,
    Vehicle,
    VehicleAssignment,
    VehicleStatus,
    VehicleType,
)
from sqlmodel import delete, func, select  # noqa: E402

# Import name/vehicle pools from data_seeder — DO NOT redefine.
from src.bootstrap.data_seeder import (  # noqa: E402
    FIRST_NAMES,
    LAST_NAMES,
    TRAILER_MAKES,
    VEHICLE_MAKES,
)

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Seed data definitions
# ---------------------------------------------------------------------------

_CANDIDATE_STAGES = [
    LifecycleStage.lead,
    LifecycleStage.screening,
    LifecycleStage.background_check,
    LifecycleStage.offer,
    LifecycleStage.onboarding,
]

_ACTIVITY_ROWS = [
    "Demo driver onboarded",
    "Fleet inspection scheduled",
    "New candidate applied",
    "Safety audit passed",
]

# ---------------------------------------------------------------------------
# Reset helpers
# ---------------------------------------------------------------------------


async def _reset_demo_client(db, demo_client: Client) -> None:
    """Delete all demo rows in FK-safe order, then flush."""
    cid = demo_client.id

    for model, label in [
        (VehicleAssignment, "VehicleAssignment"),
        (Activity, "Activity"),
        (Driver, "Driver"),
        (Vehicle, "Vehicle"),
    ]:
        count = (
            await db.execute(
                select(func.count()).select_from(model).where(model.client_id == cid)
            )
        ).scalar_one()
        logger.warning(
            "seed_demo_reset_deleting",
            model=label,
            count=count,
            client_id=cid,
        )
        await db.execute(delete(model).where(model.client_id == cid))
        await db.flush()

    # Delete the client itself last.
    count = (
        await db.execute(
            select(func.count()).select_from(Client).where(Client.id == cid)
        )
    ).scalar_one()
    logger.warning(
        "seed_demo_reset_deleting",
        model="Client",
        count=count,
        client_id=cid,
    )
    await db.execute(delete(Client).where(Client.id == cid))
    await db.flush()
    logger.info("seed_demo_reset_complete", client_id=cid)


# ---------------------------------------------------------------------------
# Seed helpers
# ---------------------------------------------------------------------------


async def _upsert_client(db, client_name: str, execute: bool) -> tuple[Client, bool]:
    """Return (client, created). Upserts by name."""
    existing = (await db.exec(select(Client).where(Client.name == client_name))).first()
    if existing:
        logger.info("seed_demo_client_exists", name=client_name, id=existing.id)
        return existing, False

    client = Client(
        name=client_name,
        usdot_number="9999001",
        mc_number="MC999001",
        address="1000 Demo Highway",
        city="Austin",
        state="TX",
        zip_code="78701",
        settings=new_carrier_settings(),
    )
    if execute:
        db.add(client)
        await db.flush()
        logger.info("seed_demo_client_created", name=client_name, id=client.id)
    else:
        logger.info(
            "seed_demo_client_would_create",
            name=client_name,
            usdot_number=client.usdot_number,
            mc_number=client.mc_number,
            id=None,
        )
    return client, True


async def _upsert_active_drivers(db, client_id: int, execute: bool) -> list[Driver]:
    """Create 15 active drivers if they don't exist. Returns all 15 rows."""
    drivers: list[Driver] = []
    created = 0

    # Fetch all existing demo emails in one query.
    emails_to_check = [
        f"{FIRST_NAMES[i % len(FIRST_NAMES)].lower()}."
        f"{LAST_NAMES[(i + 3) % len(LAST_NAMES)].lower()}"
        f".demo.{i}@fleetmule-demo.local"
        for i in range(15)
    ]
    existing_by_email: dict[str, Driver] = {
        d.email: d
        for d in (
            await db.exec(select(Driver).where(Driver.email.in_(emails_to_check)))
        ).all()
    }

    for i in range(15):
        first = FIRST_NAMES[i % len(FIRST_NAMES)]
        last = LAST_NAMES[(i + 3) % len(LAST_NAMES)]
        email = f"{first.lower()}.{last.lower()}.demo.{i}@fleetmule-demo.local"

        if email in existing_by_email:
            logger.info("seed_demo_active_driver_exists", email=email)
            drivers.append(existing_by_email[email])
            continue

        hire_date = datetime.now(UTC) - timedelta(days=30 + (i * 25) % 365)
        driver = Driver(
            first_name=first,
            last_name=last,
            client_id=client_id,
            status=DriverStatus.active,
            driver_type=DriverType.company if i % 10 < 7 else DriverType.owner_operator,
            email=email,
            phone=f"555-{1000 + i}",
            date_of_hire=hire_date,
            license_number=f"DL{2000000 + i}",
            license_state="TX",
            license_class="A",
            license_expiry=datetime.now(UTC) + timedelta(days=730),
            lifecycle_stage=LifecycleStage.active,
        )
        if execute:
            db.add(driver)
            await db.flush()
            logger.info("seed_demo_active_driver_created", email=email, id=driver.id)
        else:
            logger.info("seed_demo_active_driver_would_create", email=email)
        drivers.append(driver)
        created += 1

    logger.info("seed_demo_active_drivers_done", created=created, total=len(drivers))
    return drivers


async def _upsert_candidate_drivers(db, client_id: int, execute: bool) -> list[Driver]:
    """Create 5 candidate drivers (one per pipeline stage) if they don't exist."""
    candidates: list[Driver] = []
    created = 0

    emails_to_check = [f"candidate.demo.{i}@fleetmule-demo.local" for i in range(5)]
    existing_by_email: dict[str, Driver] = {
        d.email: d
        for d in (
            await db.exec(select(Driver).where(Driver.email.in_(emails_to_check)))
        ).all()
    }

    for i, stage in enumerate(_CANDIDATE_STAGES):
        email = f"candidate.demo.{i}@fleetmule-demo.local"

        if email in existing_by_email:
            logger.info("seed_demo_candidate_exists", email=email, stage=stage.value)
            candidates.append(existing_by_email[email])
            continue

        first = FIRST_NAMES[(20 + i) % len(FIRST_NAMES)]
        last = LAST_NAMES[(20 + i) % len(LAST_NAMES)]
        candidate = Driver(
            first_name=first,
            last_name=last,
            client_id=client_id,
            status=DriverStatus.inactive,
            driver_type=DriverType.company,
            email=email,
            phone=f"555-{2000 + i}",
            lifecycle_stage=stage,
            source=HiringSource.referral if i % 2 == 0 else HiringSource.job_board,
        )
        if execute:
            db.add(candidate)
            await db.flush()
            logger.info(
                "seed_demo_candidate_created",
                email=email,
                stage=stage.value,
                id=candidate.id,
            )
        else:
            logger.info(
                "seed_demo_candidate_would_create",
                email=email,
                stage=stage.value,
            )
        candidates.append(candidate)
        created += 1

    logger.info("seed_demo_candidates_done", created=created, total=len(candidates))
    return candidates


async def _upsert_tractors(db, client_id: int, execute: bool) -> list[Vehicle]:
    """Create 10 tractors if they don't exist."""
    tractors: list[Vehicle] = []
    created = 0

    unit_numbers = [f"T-DEMO-{1000 + i}" for i in range(10)]
    existing_by_unit: dict[str, Vehicle] = {
        v.unit_number: v
        for v in (
            await db.exec(select(Vehicle).where(Vehicle.unit_number.in_(unit_numbers)))
        ).all()
    }

    for i in range(10):
        unit_number = f"T-DEMO-{1000 + i}"

        if unit_number in existing_by_unit:
            logger.info("seed_demo_tractor_exists", unit_number=unit_number)
            tractors.append(existing_by_unit[unit_number])
            continue

        make, model = VEHICLE_MAKES[i % len(VEHICLE_MAKES)]
        tractor = Vehicle(
            client_id=client_id,
            unit_number=unit_number,
            type=VehicleType.tractor,
            status=VehicleStatus.active,
            make=make,
            model=model,
            year=2019 + (i % 6),
            color="White",
            vin=f"1FMDEMO{1000000 + i:07d}",
            license_plate=f"DEMO-T{100 + i}",
            license_plate_state="TX",
        )
        if execute:
            db.add(tractor)
            await db.flush()
            logger.info(
                "seed_demo_tractor_created",
                unit_number=unit_number,
                id=tractor.id,
            )
        else:
            logger.info("seed_demo_tractor_would_create", unit_number=unit_number)
        tractors.append(tractor)
        created += 1

    logger.info("seed_demo_tractors_done", created=created, total=len(tractors))
    return tractors


async def _upsert_trailers(db, client_id: int, execute: bool) -> list[Vehicle]:
    """Create 5 trailers if they don't exist."""
    trailers: list[Vehicle] = []
    created = 0

    unit_numbers = [f"TR-DEMO-{500 + i}" for i in range(5)]
    existing_by_unit: dict[str, Vehicle] = {
        v.unit_number: v
        for v in (
            await db.exec(select(Vehicle).where(Vehicle.unit_number.in_(unit_numbers)))
        ).all()
    }

    for i in range(5):
        unit_number = f"TR-DEMO-{500 + i}"

        if unit_number in existing_by_unit:
            logger.info("seed_demo_trailer_exists", unit_number=unit_number)
            trailers.append(existing_by_unit[unit_number])
            continue

        make, model = TRAILER_MAKES[i % len(TRAILER_MAKES)]
        trailer = Vehicle(
            client_id=client_id,
            unit_number=unit_number,
            type=VehicleType.trailer,
            status=VehicleStatus.active,
            make=make,
            model=model,
            color="White",
            license_plate=f"DEMO-TR{500 + i}",
            license_plate_state="TX",
        )
        if execute:
            db.add(trailer)
            await db.flush()
            logger.info(
                "seed_demo_trailer_created",
                unit_number=unit_number,
                id=trailer.id,
            )
        else:
            logger.info("seed_demo_trailer_would_create", unit_number=unit_number)
        trailers.append(trailer)
        created += 1

    logger.info("seed_demo_trailers_done", created=created, total=len(trailers))
    return trailers


async def _upsert_assignments(
    db, active_drivers: list[Driver], tractors: list[Vehicle], execute: bool
) -> int:
    """Link each active driver to a tractor. Returns count of NEW assignments."""
    if not tractors:
        logger.warning("seed_demo_no_tractors_for_assignments")
        return 0

    created = 0

    for driver in active_drivers:
        # Skip drivers that only exist in memory (dry-run, no id yet).
        if driver.id is None:
            logger.info(
                "seed_demo_assignment_would_create",
                driver_email=driver.email,
            )
            created += 1
            continue

        tractor = tractors[driver.id % len(tractors)]

        # Skip if tractor also only exists in memory.
        if tractor.id is None:
            logger.info(
                "seed_demo_assignment_would_create",
                driver_id=driver.id,
            )
            created += 1
            continue

        existing_assignment = (
            await db.exec(
                select(VehicleAssignment).where(
                    VehicleAssignment.vehicle_id == tractor.id,
                    VehicleAssignment.status == AssignmentStatus.active,
                )
            )
        ).first()
        if existing_assignment:
            logger.info(
                "seed_demo_assignment_exists",
                vehicle_id=tractor.id,
                driver_id=driver.id,
            )
            continue

        assignment = VehicleAssignment(
            vehicle_id=tractor.id,
            driver_id=driver.id,
            client_id=driver.client_id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=driver.date_of_hire or datetime.now(UTC),
        )
        db.add(assignment)
        created += 1
        logger.info(
            "seed_demo_assignment_created",
            vehicle_id=tractor.id,
            driver_id=driver.id,
        )

    if execute and created:
        await db.flush()

    return created


async def _upsert_activities(db, client_id: int, execute: bool) -> int:
    """Insert 4 activity rows unless at least 3 already exist."""
    existing_count = (
        await db.execute(
            select(func.count())
            .select_from(Activity)
            .where(Activity.client_id == client_id)
        )
    ).scalar_one()

    if existing_count >= 3:
        logger.info(
            "seed_demo_activities_skip",
            existing=existing_count,
            reason=">=3 already present",
        )
        return 0

    created = 0
    for text in _ACTIVITY_ROWS:
        activity = Activity(
            client_id=client_id,
            text=text,
            type="driver_event",
            category="operations",
            severity=AlertSeverity.info,
            actor_name="System",
            entity_type="driver",
        )
        if execute:
            db.add(activity)
        created += 1
        logger.info(
            "seed_demo_activity_created"
            if execute
            else "seed_demo_activity_would_create",
            text=text,
        )

    if execute and created:
        await db.flush()

    return created


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main(client_name: str, execute: bool, reset: bool) -> None:
    from fleetmule_core.db.session import AsyncSessionPool  # noqa: PLC0415

    async with AsyncSessionPool() as db:
        logger.info(
            "seed_demo_start",
            client_name=client_name,
            execute=execute,
            reset=reset,
        )

        # ---- reset pass ------------------------------------------------
        if reset:
            if not execute:
                logger.error(
                    "seed_demo_reset_requires_execute",
                    hint="Pass --execute together with --reset",
                )
                sys.exit(1)

            existing_client = (
                await db.exec(select(Client).where(Client.name == client_name))
            ).first()
            if existing_client:
                await _reset_demo_client(db, existing_client)
            else:
                logger.info(
                    "seed_demo_reset_client_not_found",
                    name=client_name,
                    hint="Nothing to delete; proceeding with fresh insert.",
                )

        # ---- upsert / dry-run pass -------------------------------------
        demo_client, client_created = await _upsert_client(db, client_name, execute)
        client_id = demo_client.id  # may be None in dry-run if brand new

        active_drivers = await _upsert_active_drivers(db, client_id, execute)
        candidates = await _upsert_candidate_drivers(db, client_id, execute)
        tractors = await _upsert_tractors(db, client_id, execute)
        trailers = await _upsert_trailers(db, client_id, execute)

        # Count how many new assignments + activities would/will be created.
        # For dry-run the active_drivers list may contain objects without ids.
        assignments_created = await _upsert_assignments(
            db, active_drivers, tractors, execute
        )
        activities_created = await _upsert_activities(db, client_id, execute)

        # ---- plan summary (dry-run) ------------------------------------
        if not execute:
            new_drivers = sum(1 for d in active_drivers if d.id is None)
            new_candidates = sum(1 for d in candidates if d.id is None)
            new_tractors = sum(1 for v in tractors if v.id is None)
            new_trailers = sum(1 for v in trailers if v.id is None)
            new_vehicles = new_tractors + new_trailers
            print(  # noqa: T201
                f"DRY RUN — would create: "
                f"{int(client_created)} client, "
                f"{new_drivers + new_candidates} drivers, "
                f"{new_vehicles} vehicles, "
                f"{assignments_created} assignments, "
                f"{activities_created} activities"
            )
            logger.info(
                "seed_demo_plan",
                clients=int(client_created),
                drivers=new_drivers + new_candidates,
                vehicles=new_vehicles,
                assignments=assignments_created,
                activities=activities_created,
            )
            await db.rollback()
            return

        # ---- commit ----------------------------------------------------
        await db.commit()
        logger.info(
            "seed_demo_complete",
            client_name=client_name,
            client_id=demo_client.id,
            active_drivers=len(active_drivers),
            candidates=len(candidates),
            tractors=len(tractors),
            trailers=len(trailers),
            assignments=assignments_created,
            activities=activities_created,
        )
        print(  # noqa: T201
            f"[SEED DEMO] Done — client_id={demo_client.id} "
            f"drivers={len(active_drivers) + len(candidates)} "
            f"vehicles={len(tractors) + len(trailers)} "
            f"assignments={assignments_created} "
            f"activities={activities_created}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Seed a curated demo tenant into the database. "
            "Runs in dry-run mode by default — pass --execute to write."
        )
    )
    parser.add_argument(
        "--client-name",
        default="Fleetmule Demo Carrier",
        metavar="NAME",
        help="Demo client name (default: 'Fleetmule Demo Carrier').",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Actually write rows to the database. Without this, script is a dry-run.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        default=False,
        help=(
            "Delete all existing demo rows and recreate from scratch. "
            "Requires --execute."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        main(
            client_name=args.client_name,
            execute=args.execute,
            reset=args.reset,
        )
    )
