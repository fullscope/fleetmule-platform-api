"""Move a driver onto a vehicle: end their current assignment(s), assign anew.

``fleet_service.assign_driver`` (fleetmule-core) refuses while the driver is
active on another unit, so moving a driver was two calls, unassign then assign,
and a caller that stopped between them left the driver with no truck (SR-25,
ENG-719 B). Core's two functions each commit, so they cannot be composed into
one transaction from here; this module does the whole move itself.

Transaction semantics: every write (the ends and the new row) happens inside
one SAVEPOINT and is committed once at the end. Any failure inside it, a
refused driver, a lost insert race, a database error, undoes all of it: the
old assignment is still active. Audit rows and share-link revocations are
written after that commit, as the plain unassign/assign paths do, because each
of them commits on its own. Each is guarded on its own: a failure is
logged and never turns a committed move into a 500, and a unit's link
revocation runs before its audit row.
"""

from datetime import UTC, datetime

import structlog
from fleetmule_core.exceptions import NotFound, ValidationError
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.user import User
from fleetmule_core.services import audit_service, fleet_service
from fleetmule_core.services.binder import share_service as binder_share_service
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()

#: Whether the pinned fleetmule-core carries the driver-status seat rule
#: (``fleet_service.require_assignable_driver``, A7). Delete it, and the guard
#: on its one use, in the commit that moves the pin past that release.
SEAT_RULE_IN_CORE = hasattr(fleet_service, "require_assignable_driver")


async def _insert_assignment(
    db: AsyncSession, assignment: VehicleAssignment
) -> VehicleAssignment:
    """Insert the new active row; a lost race degrades to a 400-able error."""
    try:
        async with db.begin_nested():
            db.add(assignment)
            await db.flush()
    except IntegrityError as exc:
        raise ValidationError(
            "Another assignment for this vehicle and role was just created — "
            "please retry."
        ) from exc
    return assignment


async def _recover(db: AsyncSession) -> None:
    """Roll back only a session a failed write left unusable.

    A blanket rollback would expire every ORM object the caller still holds.
    """
    if not db.is_active:
        await db.rollback()


async def _guarded_audit(
    db: AsyncSession,
    *,
    actor: User,
    action: str,
    target_id: int,
    metadata: dict,
    client_id: int,
) -> None:
    """Write an audit row for a move that has already committed.

    A failure is logged, never raised: the caller would answer 500 for a move
    that happened, and the agent retrying it would find nothing left to do.
    """
    try:
        await audit_service.record(
            db,
            actor=actor,
            action=action,
            target_type="vehicle",
            target_id=target_id,
            metadata=metadata,
            client_id=client_id,
        )
    except Exception:
        logger.error(
            "vehicle_move_side_effect_failed",
            effect="audit",
            action=action,
            client_id=client_id,
            vehicle_id=target_id,
            exc_info=True,
        )
        await _recover(db)


def _read(assignment: VehicleAssignment, driver: Driver, vehicle: Vehicle) -> dict:
    data = assignment.model_dump()
    data["driver_first_name"] = driver.first_name
    data["driver_last_name"] = driver.last_name
    data["vehicle_unit_number"] = vehicle.unit_number
    return data


async def move_driver_to_vehicle(
    db: AsyncSession,
    *,
    actor: User,
    vehicle: Vehicle,
    driver_id: int,
    role: AssignmentRole,
) -> tuple[dict, list[dict]]:
    """Put ``driver_id`` on ``vehicle`` as ``role``, ending what they had.

    Ends, in the same transaction:

    * every active assignment the driver holds on any *other* unit, archived or
      not (the source of a move may be archived, as ``unassign`` allows);
    * every active assignment for the same role on ``vehicle`` (core's rule: a
      unit has one driver per role).

    Returns ``(new_assignment, ended_assignments)`` as dicts for
    ``VehicleAssignmentRead``. Raises ``NotFound`` for a driver that is missing
    or belongs to another carrier, ``ValidationError`` when the insert loses a
    race; in both cases nothing has changed.
    """
    # Serialise moves of one driver: two concurrent moves to different units
    # would otherwise both end the same old row and both insert, leaving the
    # driver active on two trucks (no unique index spans a driver's units). The
    # row lock is held to the commit below; the second move then reads the
    # first one's result. A no-op on SQLite, which has no row locks.
    await db.execute(
        select(Driver.id)
        .where(Driver.id == driver_id, Driver.client_id == vehicle.client_id)
        .with_for_update()
    )
    driver = await Driver.find(db, driver_id)
    if not driver or driver.client_id != vehicle.client_id:
        raise NotFound("Driver not found or doesn't belong to the same client.")
    # Same seat rule as core's plain assign: no candidate, terminated or
    # archived (merged-away included) record is put on a truck. At a core pin
    # that predates the rule (A7) the move runs as it did; see
    # ``SEAT_RULE_IN_CORE``.
    if SEAT_RULE_IN_CORE:
        fleet_service.require_assignable_driver(driver)

    now = datetime.now(UTC)
    ended: list[tuple[VehicleAssignment, Vehicle]] = []

    async with db.begin_nested():
        # The driver's seat(s), scoped to the carrier: on other units, and on
        # this one too, so a role change on the same unit ends the old role's
        # row instead of colliding with it on uq_active_driver_vehicle.
        result = await db.execute(
            select(VehicleAssignment, Vehicle)
            .join(Vehicle, VehicleAssignment.vehicle_id == Vehicle.id)
            .where(
                VehicleAssignment.client_id == vehicle.client_id,
                VehicleAssignment.driver_id == driver_id,
                VehicleAssignment.status == AssignmentStatus.active,
            )
            .order_by(VehicleAssignment.id)
        )
        for old, source in result.all():
            old.status = AssignmentStatus.ended
            old.end_date = now
            old.ended_by_user_id = actor.id
            if source.id == vehicle.id:
                old.notes = f"Role changed to {role}"
            else:
                old.notes = (
                    f"Moved to unit {vehicle.unit_number}"
                    if vehicle.unit_number
                    else "Moved to another unit"
                )
            db.add(old)
            ended.append((old, source))

        # Whoever holds this role on the target unit (core's same-role rule).
        result = await db.execute(
            select(VehicleAssignment, Driver)
            .join(Driver, VehicleAssignment.driver_id == Driver.id)
            .where(
                VehicleAssignment.vehicle_id == vehicle.id,
                VehicleAssignment.status == AssignmentStatus.active,
                VehicleAssignment.role == role,
            )
            .order_by(VehicleAssignment.id)
        )
        displaced = result.all()
        already_ended = {old.id for old, _unit in ended}
        for old, _other in displaced:
            if old.id in already_ended:
                continue
            old.status = AssignmentStatus.ended
            old.end_date = now
            old.ended_by_user_id = actor.id
            db.add(old)
            ended.append((old, vehicle))
        await db.flush()

        new_assignment = await _insert_assignment(
            db,
            VehicleAssignment(
                vehicle_id=vehicle.id,
                driver_id=driver_id,
                client_id=vehicle.client_id,
                role=role,
                status=AssignmentStatus.active,
                start_date=now,
            ),
        )

    await db.commit()
    await db.refresh(new_assignment)
    for old, _unit in ended:
        await db.refresh(old)

    # Read-model rows; names for displaced co-holders come from the join above.
    drivers_by_id = {driver_id: driver}
    for _old, other in displaced:
        drivers_by_id[other.id] = other
    ended_rows = [
        _read(old, drivers_by_id.get(old.driver_id, driver), unit)
        for old, unit in ended
    ]
    new_row = _read(new_assignment, driver, vehicle)

    # The move is committed: nothing below may fail the request, and a failed
    # statement rolls the session back and expires every ORM object, so what
    # the side effects need is read into plain values first.
    client_id = vehicle.client_id
    target_id = vehicle.id
    target_label = f"Unit #{vehicle.unit_number}" if vehicle.unit_number else None
    effects = [
        {
            "driver_id": old.driver_id,
            "notes": old.notes,
            "unit_id": unit.id,
            "unit_number": unit.unit_number,
        }
        for old, unit in ended
    ]

    for effect in effects:
        if effect["unit_id"] != target_id:
            # Same as ``unassign``: a hand-off link is a snapshot of a truck the
            # driver no longer drives. Revoked before the audit row, so a broken
            # audit write can never leave a live link behind.
            try:
                revoked = await binder_share_service.revoke_all_for_vehicle(
                    db,
                    client_id=client_id,
                    vehicle_id=effect["unit_id"],
                    channels=binder_share_service.HANDED_OUT_CHANNELS,
                    revoked_by_user_id=actor.id,
                )
                if revoked:
                    logger.info(
                        "vehicle_move_revoked_binder_shares",
                        client_id=client_id,
                        vehicle_id=effect["unit_id"],
                        driver_id=effect["driver_id"],
                        revoked=revoked,
                    )
            except Exception:
                logger.error(
                    "vehicle_move_side_effect_failed",
                    effect="binder_revoke",
                    client_id=client_id,
                    vehicle_id=effect["unit_id"],
                    driver_id=effect["driver_id"],
                    exc_info=True,
                )
                await _recover(db)

        meta: dict = {
            "driver_id": effect["driver_id"],
            "notes": effect["notes"],
            "moved_to_vehicle_id": target_id,
        }
        if effect["unit_number"]:
            meta["target_label"] = f"Unit #{effect['unit_number']}"
        await _guarded_audit(
            db,
            actor=actor,
            action="vehicle.driver_unassigned",
            target_id=effect["unit_id"],
            metadata=meta,
            client_id=client_id,
        )

    assign_meta: dict = {
        "driver_id": driver_id,
        "role": str(role),
        "replace_current": True,
    }
    if target_label:
        assign_meta["target_label"] = target_label
    await _guarded_audit(
        db,
        actor=actor,
        action="vehicle.driver_assigned",
        target_id=target_id,
        metadata=assign_meta,
        client_id=client_id,
    )
    return new_row, ended_rows
