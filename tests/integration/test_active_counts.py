"""GET /api/v1/carriers/{client_id}/active-counts — drivers and units on past dates.

The reconstruction's rules live in ``src/services/active_counts.py``; each rule
here is pinned with a row the rule is the only thing keeping out (or in).
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permission import CarrierPermission
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.carrier_role_permission import CarrierRolePermission
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from fleetmule_core.services import driver_archive
from httpx import AsyncClient
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.services import active_counts
from tests.conftest import give_carrier_access

NOW = datetime.now(UTC)
TODAY = NOW.date()
# A past day, and instants either side of its end — the instant it is counted at.
DAY = TODAY - timedelta(days=10)
END_OF_DAY = datetime.combine(DAY + timedelta(days=1), datetime.min.time(), UTC)
BEFORE = END_OF_DAY - timedelta(days=3)
AFTER = END_OF_DAY + timedelta(days=3)


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Counts Co", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _join_as(
    db: AsyncSession, user: User, carrier: Client, *, role: str, actor: User
) -> None:
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )


async def _custom_role(
    db: AsyncSession, carrier: Client, name: str, keys: list[str]
) -> None:
    """A role of the carrier's own holding exactly ``keys``."""
    role = CarrierRole(name=name, carrier_id=carrier.id)
    await role.save(db)
    for key in keys:
        perm = (
            await db.execute(
                select(CarrierPermission).where(CarrierPermission.key == key)
            )
        ).scalar_one()
        db.add(
            CarrierRolePermission(
                carrier_role_id=role.id, carrier_permission_id=perm.id
            )
        )
    await db.flush()


async def _role_keys(db: AsyncSession, role_name: str) -> set[str]:
    rows = await db.execute(
        select(CarrierPermission.key)
        .join(
            CarrierRolePermission,
            CarrierRolePermission.carrier_permission_id == CarrierPermission.id,
        )
        .join(CarrierRole, CarrierRole.id == CarrierRolePermission.carrier_role_id)
        .where(CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None))
    )
    return set(rows.scalars())


async def _vehicle(
    db: AsyncSession,
    carrier: Client,
    unit: str,
    *,
    status: VehicleStatus = VehicleStatus.active,
    type: VehicleType = VehicleType.tractor,
    moved_to_active_at: datetime | None = BEFORE,
    created_at: datetime = BEFORE - timedelta(days=30),
    updated_at: datetime | None = None,
    archived_at: datetime | None = None,
) -> Vehicle:
    vehicle = Vehicle(
        client_id=carrier.id,
        unit_number=unit,
        type=type,
        status=status,
        moved_to_active_at=moved_to_active_at,
        created_at=created_at,
        updated_at=updated_at,
        archived_at=archived_at,
    )
    await vehicle.save(db)
    return vehicle


async def _driver(
    db: AsyncSession,
    carrier: Client,
    name: str,
    *,
    status: DriverStatus = DriverStatus.active,
    moved_to_active_at: datetime | None = BEFORE,
    created_at: datetime = BEFORE - timedelta(days=30),
    updated_at: datetime | None = None,
    archived_at: datetime | None = None,
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name=name,
        last_name="Count",
        email=f"{name.lower()}@counts.example.com",
        status=status,
        moved_to_active_at=moved_to_active_at,
        created_at=created_at,
        updated_at=updated_at,
    )
    await driver.save(db)
    if archived_at is not None:
        # When a driver was archived is on its archive activity.
        await driver_archive.archive(db, driver=driver, actor=None, now=archived_at)
        driver.updated_at = updated_at
        await driver.save(db)
    return driver


async def _count_on(db: AsyncSession, carrier: Client, at: datetime = END_OF_DAY):
    (counts,) = await active_counts.count_active_at(
        db, client_id=carrier.id, instants=[at]
    )
    return counts


class TestActiveCountsAccess:
    async def test_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _carrier(db, "8350001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params={"dates": TODAY.isoformat()},
        )
        assert response.status_code == 401

    async def test_fleet_manager_without_usage_view_is_answered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """The reason the route is not on the usage router: no ``usage.view``."""
        carrier = await _carrier(db, "8350002")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params={"dates": TODAY.isoformat()},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200, response.text
        usage = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert usage.status_code == 403

    async def test_role_without_fleet_view_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """A member (so not refused for membership) lacking ``fleet.view``."""
        carrier = await _carrier(db, "8350003")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="recruiter", actor=admin_user)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params={"dates": TODAY.isoformat()},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    async def test_role_without_drivers_read_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """The other gate: the fleet alone does not show how many drivers."""
        carrier = await _carrier(db, "8350004")
        await give_carrier_access(db, admin_user, carrier)
        await _custom_role(db, carrier, "fleet_only", ["fleet.view"])
        await _join_as(db, test_user, carrier, role="fleet_only", actor=admin_user)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params={"dates": TODAY.isoformat()},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    async def test_mollys_role_holds_both_reads_and_not_usage(self, db: AsyncSession):
        """Why the route is not on the usage router, read off the seeded role."""
        keys = await _role_keys(db, "molly_agent")
        assert {"fleet.view", "drivers.read"} <= keys
        assert "usage.view" not in keys


class TestActiveCountsEndpoint:
    @pytest.fixture
    async def carrier(self, db: AsyncSession, admin_user: User) -> Client:
        carrier = await _carrier(db, "8350010")
        await give_carrier_access(db, admin_user, carrier)
        return carrier

    async def test_counts_each_date_oldest_first_without_duplicates(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, carrier
    ):
        await _vehicle(db, carrier, "T1")
        await _vehicle(db, carrier, "L1", type=VehicleType.trailer)
        await _vehicle(db, carrier, "T2", moved_to_active_at=AFTER)
        await _driver(db, carrier, "Ann")
        earlier = DAY - timedelta(days=7)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params=[
                ("dates", TODAY.isoformat()),
                ("dates", DAY.isoformat()),
                ("dates", earlier.isoformat()),
                ("dates", DAY.isoformat()),
            ],
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["counts"] == [
            {
                "date": earlier.isoformat(),
                "active_drivers": 0,
                "active_units": 0,
                "active_trailers": 0,
                "estimated": True,
            },
            {
                "date": DAY.isoformat(),
                "active_drivers": 1,
                "active_units": 1,
                "active_trailers": 1,
                "estimated": True,
            },
            {
                "date": TODAY.isoformat(),
                "active_drivers": 1,
                "active_units": 2,
                "active_trailers": 1,
                "estimated": False,
            },
        ]

    async def test_a_date_is_counted_at_its_end(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, carrier
    ):
        """Activated at noon on the day: in that day's count, not the day before's."""
        noon = END_OF_DAY - timedelta(hours=12)
        await _vehicle(db, carrier, "NOON", moved_to_active_at=noon)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params=[
                ("dates", (DAY - timedelta(days=1)).isoformat()),
                ("dates", DAY.isoformat()),
            ],
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert [row["active_units"] for row in response.json()["counts"]] == [0, 1]

    async def test_future_date_is_refused_naming_it(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, carrier
    ):
        tomorrow = TODAY + timedelta(days=1)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params=[("dates", DAY.isoformat()), ("dates", tomorrow.isoformat())],
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422
        assert tomorrow.isoformat() in response.json()["detail"]

    async def test_more_dates_than_the_cap_are_refused(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, carrier
    ):
        from src.api.v1.endpoints.active_counts import MAX_DATES

        days = [TODAY - timedelta(days=i) for i in range(MAX_DATES + 1)]
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params=[("dates", d.isoformat()) for d in days],
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    async def test_another_carriers_rows_are_not_counted(
        self, client: AsyncClient, db: AsyncSession, admin_token: str, carrier
    ):
        other = await _carrier(db, "8350011")
        await _vehicle(db, other, "X1")
        await _driver(db, other, "Xavier")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/active-counts",
            params={"dates": DAY.isoformat()},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        (row,) = response.json()["counts"]
        assert (row["active_drivers"], row["active_units"]) == (0, 0)


class TestReconstruction:
    """Each case differs from a counted row by the one column its rule reads."""

    async def test_activated_before_is_counted_and_after_is_not(self, db: AsyncSession):
        carrier = await _carrier(db, "8350020")
        await _vehicle(db, carrier, "IN", moved_to_active_at=BEFORE)
        await _vehicle(db, carrier, "OUT", moved_to_active_at=AFTER)
        assert (await _count_on(db, carrier)).tractors == 1

    async def test_archived_before_is_not_counted_and_after_is(self, db: AsyncSession):
        carrier = await _carrier(db, "8350021")
        # Written after the date too, so only the archive keeps it out.
        await _vehicle(
            db,
            carrier,
            "GONE",
            status=VehicleStatus.inactive,
            archived_at=BEFORE,
            updated_at=AFTER,
        )
        await _vehicle(
            db,
            carrier,
            "LATER",
            status=VehicleStatus.inactive,
            archived_at=AFTER,
            updated_at=AFTER,
        )
        assert (await _count_on(db, carrier)).tractors == 1

    async def test_a_driver_archived_before_is_not_counted_and_after_is(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8350031")
        await _driver(db, carrier, "Gone", archived_at=BEFORE, updated_at=AFTER)
        await _driver(db, carrier, "Later", archived_at=AFTER, updated_at=AFTER)
        assert (await _count_on(db, carrier)).drivers == 1

    async def test_inactive_since_before_the_date_is_not_counted(
        self, db: AsyncSession
    ):
        """Taken out of service without archiving, and untouched since."""
        carrier = await _carrier(db, "8350022")
        await _vehicle(
            db,
            carrier,
            "PARKED",
            status=VehicleStatus.inactive,
            moved_to_active_at=BEFORE - timedelta(days=5),
            updated_at=BEFORE,
        )
        assert (await _count_on(db, carrier)).tractors == 0

    async def test_inactive_written_after_the_date_is_still_counted(
        self, db: AsyncSession
    ):
        """The documented overcount: when it went inactive is not recorded."""
        carrier = await _carrier(db, "8350023")
        await _vehicle(
            db, carrier, "PARKED", status=VehicleStatus.inactive, updated_at=AFTER
        )
        assert (await _count_on(db, carrier)).tractors == 1

    async def test_active_unit_without_a_stamp_is_dated_from_creation(
        self, db: AsyncSession
    ):
        """Units a sync creates active carry no ``moved_to_active_at``."""
        carrier = await _carrier(db, "8350024")
        await _vehicle(
            db, carrier, "SYNCED", moved_to_active_at=None, created_at=BEFORE
        )
        await _vehicle(db, carrier, "NEWER", moved_to_active_at=None, created_at=AFTER)
        assert (await _count_on(db, carrier)).tractors == 1

    async def test_inactive_row_without_a_stamp_is_never_counted(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "8350025")
        await _vehicle(
            db,
            carrier,
            "NEVER",
            status=VehicleStatus.inactive,
            moved_to_active_at=None,
            created_at=BEFORE,
            updated_at=AFTER,
        )
        assert (await _count_on(db, carrier)).tractors == 0

    async def test_candidates_are_not_counted_as_drivers(self, db: AsyncSession):
        """``status`` is active from a candidate's creation; the stage is not."""
        carrier = await _carrier(db, "8350026")
        await _driver(db, carrier, "Hired")
        await _driver(
            db,
            carrier,
            "Applicant",
            status=DriverStatus.screening,
            moved_to_active_at=None,
            updated_at=AFTER,
        )
        assert (await _count_on(db, carrier)).drivers == 1

    async def test_terminated_before_the_date_is_not_counted(self, db: AsyncSession):
        carrier = await _carrier(db, "8350027")
        await _driver(
            db,
            carrier,
            "Left",
            status=DriverStatus.terminated,
            moved_to_active_at=BEFORE - timedelta(days=5),
            updated_at=BEFORE,
        )
        await _driver(
            db,
            carrier,
            "LeftLater",
            status=DriverStatus.terminated,
            updated_at=AFTER,
        )
        assert (await _count_on(db, carrier)).drivers == 1

    async def test_now_matches_the_live_predicate(self, db: AsyncSession):
        """Every row not active now was last written before now."""
        carrier = await _carrier(db, "8350028")
        await _vehicle(db, carrier, "LIVE", moved_to_active_at=None, created_at=BEFORE)
        await _vehicle(
            db, carrier, "DOWN", status=VehicleStatus.maintenance, updated_at=AFTER
        )
        await _driver(db, carrier, "Live")
        await _driver(
            db,
            carrier,
            "Off",
            status=DriverStatus.inactive,
            updated_at=AFTER,
        )
        counts = await _count_on(db, carrier, at=datetime.now(UTC))
        assert (counts.drivers, counts.tractors) == (1, 1)

    async def test_two_statements_whatever_the_number_of_dates(self, db: AsyncSession):
        carrier = await _carrier(db, "8350029")
        statements: list[str] = []

        def _record(conn, cursor, statement, *args):
            statements.append(statement)

        engine = db.bind.sync_engine
        event.listen(engine, "before_cursor_execute", _record)
        try:
            await active_counts.count_active_at(
                db, client_id=carrier.id, instants=[END_OF_DAY]
            )
            one = len(statements)
            statements.clear()
            await active_counts.count_active_at(
                db,
                client_id=carrier.id,
                instants=[END_OF_DAY - timedelta(days=i) for i in range(10)],
            )
            ten = len(statements)
        finally:
            event.remove(engine, "before_cursor_execute", _record)
        assert one == ten == 2


class TestCountsMoMAgrees:
    async def test_mom_previous_equals_the_months_last_day(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """One definition of "active then", so the two routes cannot disagree."""
        carrier = await _carrier(db, "8350030")
        await give_carrier_access(db, admin_user, carrier)
        month_start = datetime.now(UTC).replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )
        long_ago = month_start - timedelta(days=60)
        await _vehicle(db, carrier, "RUN", moved_to_active_at=long_ago)
        await _vehicle(
            db,
            carrier,
            "PARKED",
            status=VehicleStatus.inactive,
            moved_to_active_at=long_ago,
            updated_at=month_start - timedelta(days=10),
        )
        await _driver(db, carrier, "Dee", moved_to_active_at=long_ago)

        headers = {"Authorization": f"Bearer {admin_token}"}
        mom = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/usage/counts-mom", headers=headers
            )
        ).json()
        last_day = (month_start - timedelta(days=1)).date()
        (on_last_day,) = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/active-counts",
                params={"dates": last_day.isoformat()},
                headers=headers,
            )
        ).json()["counts"]

        assert mom["active_units"]["previous"] == on_last_day["active_units"] == 1
        assert mom["active_drivers"]["previous"] == on_last_day["active_drivers"] == 1
