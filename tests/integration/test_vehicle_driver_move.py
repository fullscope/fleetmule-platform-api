"""POST .../vehicles/{vehicle_id}/assign?replace_current=true (SR-25).

Moving a driver to another truck used to be unassign then assign; a turn that
stopped between the two left the driver with no truck (ENG-719 B). The flag
ends the current assignment and creates the new one in one transaction.
"""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    VehicleAssignment,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from tests.integration.test_vehicles import (
    _add_membership,
    _add_viewer_role,
    _make_client,
    _make_driver,
    _make_vehicle,
)


async def _seat(
    db: AsyncSession, carrier_id: int, vehicle_id: int, driver_id: int
) -> VehicleAssignment:
    row = VehicleAssignment(
        vehicle_id=vehicle_id,
        driver_id=driver_id,
        client_id=carrier_id,
        role=AssignmentRole.primary,
        status=AssignmentStatus.active,
        start_date=datetime.now(UTC),
    )
    await row.save(db)
    return row


async def _rows(db: AsyncSession, driver_id: int) -> list[VehicleAssignment]:
    result = await db.execute(
        select(VehicleAssignment)
        .where(VehicleAssignment.driver_id == driver_id)
        .order_by(VehicleAssignment.id)
    )
    rows = list(result.scalars().all())
    for row in rows:
        await db.refresh(row)
    return rows


def _url(carrier_id: int, vehicle_id: int, flag: bool | None) -> str:
    url = f"/api/v1/carriers/{carrier_id}/vehicles/{vehicle_id}/assign"
    return url if flag is None else f"{url}?replace_current={str(flag).lower()}"


class TestAssignWithReplaceCurrent:
    @pytest.mark.asyncio
    async def test_move_ends_the_old_assignment_and_creates_the_new_one(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV111111", "Move Ok")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-A")
        dst = await _make_vehicle(db, tc.id, "MOV-B")
        driver = await _make_driver(db, tc.id, "Mover", "mover@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)

        response = await client.post(
            _url(tc.id, dst.id, True),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "role": "primary"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["vehicle_id"] == dst.id
        assert data["status"] == "active"
        assert data["vehicle_unit_number"] == "MOV-B"
        assert [e["id"] for e in data["ended_assignments"]] == [old.id]
        ended = data["ended_assignments"][0]
        assert ended["status"] == "ended"
        assert ended["vehicle_id"] == src.id
        assert ended["end_date"] is not None
        await db.refresh(old)
        assert old.status == AssignmentStatus.ended
        assert old.ended_by_user_id == admin_user.id
        active = [
            r for r in await _rows(db, driver.id) if r.status == AssignmentStatus.active
        ]
        assert [r.vehicle_id for r in active] == [dst.id]

    @pytest.mark.asyncio
    async def test_move_also_ends_the_target_units_current_primary(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV222222", "Move Displace")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-C")
        dst = await _make_vehicle(db, tc.id, "MOV-D")
        mover = await _make_driver(db, tc.id, "Mover", "m2@example.com")
        sitting = await _make_driver(db, tc.id, "Sitting", "s2@example.com")
        await _seat(db, tc.id, src.id, mover.id)
        held = await _seat(db, tc.id, dst.id, sitting.id)

        response = await client.post(
            _url(tc.id, dst.id, True),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": mover.id},
        )

        assert response.status_code == 200
        assert len(response.json()["ended_assignments"]) == 2
        await db.refresh(held)
        assert held.status == AssignmentStatus.ended

    @pytest.mark.asyncio
    async def test_without_the_flag_the_refusal_is_unchanged(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV333333", "Move Refuse")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-E")
        dst = await _make_vehicle(db, tc.id, "MOV-F")
        driver = await _make_driver(db, tc.id, "Stay", "stay@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)

        for flag in (None, False):
            response = await client.post(
                _url(tc.id, dst.id, flag),
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"driver_id": driver.id},
            )
            assert response.status_code == 400
            assert "already assigned to unit MOV-E" in response.json()["detail"]

        await db.refresh(old)
        assert old.status == AssignmentStatus.active
        assert len(await _rows(db, driver.id)) == 1

    @pytest.mark.asyncio
    async def test_a_failure_partway_leaves_the_old_assignment_active(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV444444", "Move Rollback")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-G")
        dst = await _make_vehicle(db, tc.id, "MOV-H")
        driver = await _make_driver(db, tc.id, "Roll", "roll@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)

        async def _lost_race(db, assignment):
            # The old row has been ended and flushed by now.
            raise DomainValidationError("Another assignment was just created")

        with patch("src.services.driver_move._insert_assignment", _lost_race):
            response = await client.post(
                _url(tc.id, dst.id, True),
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"driver_id": driver.id},
            )

        assert response.status_code == 400
        await db.refresh(old)
        assert old.status == AssignmentStatus.active
        assert old.end_date is None
        rows = await _rows(db, driver.id)
        assert [(r.vehicle_id, r.status) for r in rows] == [
            (src.id, AssignmentStatus.active)
        ]

    @pytest.mark.asyncio
    async def test_a_role_without_fleet_assign_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        tc = await _make_client(db, "MOV555555", "Move 403")
        await _add_viewer_role(db, test_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-I")
        dst = await _make_vehicle(db, tc.id, "MOV-J")
        driver = await _make_driver(db, tc.id, "Viewer", "v@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)

        response = await client.post(
            _url(tc.id, dst.id, True),
            headers={"Authorization": f"Bearer {test_token}"},
            json={"driver_id": driver.id},
        )

        assert response.status_code == 403
        await db.refresh(old)
        assert old.status == AssignmentStatus.active

    @pytest.mark.asyncio
    async def test_another_carriers_driver_or_vehicle_is_not_reachable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_client(db, "MOV666666", "Move Mine")
        theirs = await _make_client(db, "MOV777777", "Move Theirs")
        await _add_membership(db, admin_user, mine)
        my_vehicle = await _make_vehicle(db, mine.id, "MOV-K")
        their_vehicle = await _make_vehicle(db, theirs.id, "MOV-L")
        their_other = await _make_vehicle(db, theirs.id, "MOV-M")
        their_driver = await _make_driver(db, theirs.id, "Other", "o@example.com")
        old = await _seat(db, theirs.id, their_other.id, their_driver.id)
        headers = {"Authorization": f"Bearer {admin_token}"}

        # Their driver onto my vehicle: refused, their seat untouched.
        response = await client.post(
            _url(mine.id, my_vehicle.id, True),
            headers=headers,
            json={"driver_id": their_driver.id},
        )
        assert response.status_code == 400
        await db.refresh(old)
        assert old.status == AssignmentStatus.active

        # Their vehicle through my carrier path: not found.
        response = await client.post(
            _url(mine.id, their_vehicle.id, True),
            headers=headers,
            json={"driver_id": their_driver.id},
        )
        assert response.status_code == 404
        await db.refresh(old)
        assert old.status == AssignmentStatus.active

    @pytest.mark.asyncio
    async def test_an_archived_source_vehicle_can_be_moved_from(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV888888", "Move Archived")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-N", archived=True)
        dst = await _make_vehicle(db, tc.id, "MOV-O")
        driver = await _make_driver(db, tc.id, "Orphan", "orphan@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)

        refused = await client.post(
            _url(tc.id, dst.id, None),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id},
        )
        assert refused.status_code == 400

        response = await client.post(
            _url(tc.id, dst.id, True),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id},
        )

        assert response.status_code == 200
        assert response.json()["ended_assignments"][0]["id"] == old.id
        await db.refresh(old)
        assert old.status == AssignmentStatus.ended

    @pytest.mark.asyncio
    async def test_an_archived_target_is_still_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV999999", "Move Archived Target")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-P")
        dst = await _make_vehicle(db, tc.id, "MOV-Q", archived=True)
        driver = await _make_driver(db, tc.id, "Keep", "keep@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)

        response = await client.post(
            _url(tc.id, dst.id, True),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id},
        )

        assert response.status_code == 400
        await db.refresh(old)
        assert old.status == AssignmentStatus.active


class TestMoveLocksTheDriver:
    @pytest.mark.asyncio
    async def test_the_driver_row_is_locked_before_anything_is_read_or_ended(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Two concurrent moves of one driver must queue on the driver's row,
        or both end the same old seat and both insert (two active trucks).
        SQLite ignores the lock, so the statement itself is what is asserted."""
        from sqlalchemy.dialects import postgresql

        tc = await _make_client(db, "MOV101010", "Move Lock")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-R")
        dst = await _make_vehicle(db, tc.id, "MOV-S")
        driver = await _make_driver(db, tc.id, "Locked", "locked@example.com")
        await _seat(db, tc.id, src.id, driver.id)

        sql: list[str] = []
        real_execute = db.execute

        async def _spy(statement, *args, **kwargs):
            sql.append(
                str(statement.compile(dialect=postgresql.dialect())).replace("\n", " ")
            )
            return await real_execute(statement, *args, **kwargs)

        with patch.object(db, "execute", _spy):
            response = await client.post(
                _url(tc.id, dst.id, True),
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"driver_id": driver.id},
            )

        assert response.status_code == 200
        locks = [i for i, text in enumerate(sql) if text.endswith("FOR UPDATE")]
        assert locks, sql
        assert "FROM drivers" in sql[locks[0]]
        ends = [i for i, text in enumerate(sql) if "FROM vehicle_assignments" in text]
        assert ends and locks[0] < ends[0]


class TestSideEffectsAfterTheCommit:
    @pytest.mark.asyncio
    async def test_a_failing_audit_write_does_not_fail_or_skip_the_revocation(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        from unittest.mock import AsyncMock

        tc = await _make_client(db, "MOV121212", "Move Audit")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-T")
        dst = await _make_vehicle(db, tc.id, "MOV-U")
        driver = await _make_driver(db, tc.id, "Audit", "audit@example.com")
        old = await _seat(db, tc.id, src.id, driver.id)
        calls: list[str] = []

        async def _revoke(*args, **kwargs):
            calls.append("revoke")
            return 1

        async def _audit(*args, **kwargs):
            calls.append("audit")
            raise RuntimeError("audit table unavailable")

        with (
            patch(
                "src.services.driver_move.binder_share_service.revoke_all_for_vehicle",
                AsyncMock(side_effect=_revoke),
            ),
            patch(
                "src.services.driver_move.audit_service.record",
                AsyncMock(side_effect=_audit),
            ),
        ):
            response = await client.post(
                _url(tc.id, dst.id, True),
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"driver_id": driver.id},
            )

        assert response.status_code == 200
        assert response.json()["vehicle_id"] == dst.id
        # Revoked before its audit row, and both audits were still attempted.
        assert calls == ["revoke", "audit", "audit"]
        await db.refresh(old)
        assert old.status == AssignmentStatus.ended

    @pytest.mark.asyncio
    async def test_a_failing_revocation_still_returns_the_move_and_audits(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        from unittest.mock import AsyncMock

        tc = await _make_client(db, "MOV131313", "Move Revoke")
        await _add_membership(db, admin_user, tc)
        src = await _make_vehicle(db, tc.id, "MOV-V")
        dst = await _make_vehicle(db, tc.id, "MOV-W")
        driver = await _make_driver(db, tc.id, "Revoke", "revoke@example.com")
        await _seat(db, tc.id, src.id, driver.id)
        audit = AsyncMock()

        with (
            patch(
                "src.services.driver_move.binder_share_service.revoke_all_for_vehicle",
                AsyncMock(side_effect=RuntimeError("redis down")),
            ),
            patch("src.services.driver_move.audit_service.record", audit),
        ):
            response = await client.post(
                _url(tc.id, dst.id, True),
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"driver_id": driver.id},
            )

        assert response.status_code == 200
        assert audit.await_count == 2


class TestRoleChangeOnTheSameUnit:
    @pytest.mark.asyncio
    async def test_primary_to_co_driver_on_the_same_unit_ends_the_old_role(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV141414", "Move Role")
        await _add_membership(db, admin_user, tc)
        unit = await _make_vehicle(db, tc.id, "MOV-X")
        driver = await _make_driver(db, tc.id, "Role", "role@example.com")
        old = await _seat(db, tc.id, unit.id, driver.id)

        response = await client.post(
            _url(tc.id, unit.id, True),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "role": "co_driver"},
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["role"] == "co_driver"
        assert [e["id"] for e in data["ended_assignments"]] == [old.id]
        await db.refresh(old)
        assert old.status == AssignmentStatus.ended
        active = [
            r for r in await _rows(db, driver.id) if r.status == AssignmentStatus.active
        ]
        assert [(r.vehicle_id, r.role) for r in active] == [
            (unit.id, AssignmentRole.co_driver)
        ]

    @pytest.mark.asyncio
    async def test_the_same_role_on_the_same_unit_is_ended_once_and_recreated(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc = await _make_client(db, "MOV151515", "Move Same")
        await _add_membership(db, admin_user, tc)
        unit = await _make_vehicle(db, tc.id, "MOV-Y")
        driver = await _make_driver(db, tc.id, "Same", "same@example.com")
        old = await _seat(db, tc.id, unit.id, driver.id)

        response = await client.post(
            _url(tc.id, unit.id, True),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "role": "primary"},
        )

        assert response.status_code == 200, response.text
        assert [e["id"] for e in response.json()["ended_assignments"]] == [old.id]
        active = [
            r for r in await _rows(db, driver.id) if r.status == AssignmentStatus.active
        ]
        assert len(active) == 1 and active[0].id != old.id
