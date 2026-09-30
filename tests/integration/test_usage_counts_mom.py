"""Integration tests for Task B: active driver/unit counts MoM endpoint.

Covers:
  GET /api/v1/carriers/{client_id}/usage/counts-mom

Assertions:
  - 401 for unauthenticated requests
  - 403 without carrier membership (usage.view permission)
  - 403 for cross-tenant access
  - 200 with correct structure
  - Current-cycle driver and unit counts reflect live state, and the driver
    count is the Overview card's (candidates excluded)
  - Delta and delta_pct computed correctly
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    LifecycleStage,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(
    db: AsyncSession, usdot: str, name: str = "MoM Test Co"
) -> Client:
    carrier = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _give_access(db: AsyncSession, user: User, carrier: Client) -> None:
    from fleetmule_core.models.carrier import UserClientMembership

    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_active_driver(
    db: AsyncSession,
    carrier: Client,
    *,
    suffix: str = "",
    moved_to_active_at: datetime | None = None,
    archived_at: datetime | None = None,
    status: DriverStatus = DriverStatus.active,
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name=f"MoM{suffix}",
        last_name="Driver",
        email=f"mom{suffix}@example.com",
        status=status,
        driver_type="company",
        lifecycle_stage=LifecycleStage.active
        if status == DriverStatus.active
        else LifecycleStage.terminated,
        moved_to_active_at=moved_to_active_at,
        archived_at=archived_at,
    )
    await driver.save(db)
    return driver


async def _make_active_vehicle(
    db: AsyncSession,
    carrier: Client,
    *,
    suffix: str = "",
    vehicle_type: VehicleType = VehicleType.tractor,
    moved_to_active_at: datetime | None = None,
    archived_at: datetime | None = None,
    status: VehicleStatus = VehicleStatus.active,
) -> Vehicle:
    vehicle = Vehicle(
        client_id=carrier.id,
        unit_number=f"UNIT-{suffix}",
        type=vehicle_type,
        status=status,
        moved_to_active_at=moved_to_active_at,
        archived_at=archived_at,
    )
    await vehicle.save(db)
    return vehicle


# ---------------------------------------------------------------------------
# Auth / RBAC
# ---------------------------------------------------------------------------


class TestCountsMoMAuth:
    """Authentication and RBAC gate tests."""

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No Bearer token → 401."""
        carrier = await _make_carrier(db, usdot="7710001")
        response = await client.get(f"/api/v1/carriers/{carrier.id}/usage/counts-mom")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_no_carrier_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User without carrier membership → 403."""
        carrier = await _make_carrier(db, usdot="7710002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_cross_tenant_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User with access to Carrier A cannot see Carrier B's MoM counts."""
        carrier_a = await _make_carrier(db, usdot="7710010", name="MoM A")
        carrier_b = await _make_carrier(db, usdot="7710011", name="MoM B")
        await _give_access(db, admin_user, carrier_a)

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Response structure
# ---------------------------------------------------------------------------


class TestCountsMoMResponse:
    """Tests for response shape and field correctness."""

    @pytest.mark.asyncio
    async def test_response_structure(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful request returns the expected top-level shape."""
        carrier = await _make_carrier(db, usdot="7720001")
        await _give_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        assert data["carrier_id"] == carrier.id
        assert "current_billing_month" in data
        assert "previous_billing_month" in data

        for metric_key in ("active_drivers", "active_units"):
            assert metric_key in data
            metric = data[metric_key]
            assert "current" in metric
            assert "previous" in metric
            assert "delta" in metric
            assert "delta_pct" in metric

    @pytest.mark.asyncio
    async def test_empty_carrier_returns_zeros(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier with no drivers or vehicles → all counts are 0, delta is 0."""
        carrier = await _make_carrier(db, usdot="7720002")
        await _give_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        assert data["active_drivers"]["current"] == 0
        assert data["active_drivers"]["previous"] == 0
        assert data["active_drivers"]["delta"] == 0
        assert data["active_drivers"]["delta_pct"] is None  # previous = 0

        assert data["active_units"]["current"] == 0
        assert data["active_units"]["previous"] == 0
        assert data["active_units"]["delta"] == 0

    @pytest.mark.asyncio
    async def test_current_driver_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Active non-archived drivers count in the current metric."""
        carrier = await _make_carrier(db, usdot="7720003")
        await _give_access(db, admin_user, carrier)

        # 2 active drivers
        await _make_active_driver(db, carrier, suffix="c1")
        await _make_active_driver(db, carrier, suffix="c2")
        # 1 inactive driver (should not be counted)
        await _make_active_driver(
            db, carrier, suffix="c3", status=DriverStatus.inactive
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["active_drivers"]["current"] == 2

    @pytest.mark.asyncio
    async def test_current_unit_count_only_tractors(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Only active tractor-type vehicles count in active_units."""
        carrier = await _make_carrier(db, usdot="7720004")
        await _give_access(db, admin_user, carrier)

        # 2 active tractors
        await _make_active_vehicle(
            db, carrier, suffix="t1", vehicle_type=VehicleType.tractor
        )
        await _make_active_vehicle(
            db, carrier, suffix="t2", vehicle_type=VehicleType.tractor
        )
        # 1 active trailer — should NOT count
        await _make_active_vehicle(
            db, carrier, suffix="tr1", vehicle_type=VehicleType.trailer
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["active_units"]["current"] == 2

    @pytest.mark.asyncio
    async def test_delta_and_delta_pct_computed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """delta = current - previous; delta_pct computed from previous."""
        carrier = await _make_carrier(db, usdot="7720005")
        await _give_access(db, admin_user, carrier)

        now = datetime.now(UTC)
        prev_month_dt = now - timedelta(days=40)  # definitely last month

        # 1 driver was active last month (moved to active 40 days ago, not archived)
        await _make_active_driver(
            db, carrier, suffix="p1", moved_to_active_at=prev_month_dt
        )
        # 1 more driver active this month
        await _make_active_driver(db, carrier, suffix="curr1")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        # current = 2 active drivers (both still active)
        # previous = 1 driver was active at end of last month
        assert data["active_drivers"]["current"] == 2
        assert data["active_drivers"]["previous"] == 1
        assert data["active_drivers"]["delta"] == 1
        assert data["active_drivers"]["delta_pct"] == 100.0

    @pytest.mark.asyncio
    async def test_archived_driver_excluded_from_current(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Archived drivers are excluded from the current count."""
        carrier = await _make_carrier(db, usdot="7720006")
        await _give_access(db, admin_user, carrier)

        now = datetime.now(UTC)
        # 1 active driver
        await _make_active_driver(db, carrier, suffix="a1")
        # 1 driver archived today
        await _make_active_driver(db, carrier, suffix="a2", archived_at=now)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        # Only the non-archived active driver counts in current
        assert data["active_drivers"]["current"] == 1

    @pytest.mark.asyncio
    async def test_current_driver_count_excludes_candidates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate is ``status == active`` from creation; it is not a driver."""
        carrier = await _make_carrier(db, usdot="7720018")
        await _give_access(db, admin_user, carrier)
        await _make_active_driver(db, carrier, suffix="d1")
        candidate = Driver(
            client_id=carrier.id,
            first_name="MoMlead",
            last_name="Candidate",
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.lead,
        )
        await candidate.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["active_drivers"]["current"] == 1

    @pytest.mark.asyncio
    async def test_current_driver_count_matches_the_overview_card(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The delta is shown under the carrier's ``active_driver_count``."""
        carrier = await _make_carrier(db, usdot="7720019")
        await _give_access(db, admin_user, carrier)
        await _make_active_driver(db, carrier, suffix="m1")
        await _make_active_driver(db, carrier, suffix="m2")
        await _make_active_driver(
            db, carrier, suffix="m3", status=DriverStatus.terminated
        )
        await _make_active_driver(
            db, carrier, suffix="m4", archived_at=datetime.now(UTC)
        )
        for stage in (LifecycleStage.lead, LifecycleStage.screening):
            await Driver(
                client_id=carrier.id,
                first_name=f"MoM{stage}",
                last_name="Candidate",
                status=DriverStatus.active,
                lifecycle_stage=stage,
            ).save(db)
        headers = {"Authorization": f"Bearer {admin_token}"}

        card = await client.get(f"/api/v1/carriers/{carrier.id}", headers=headers)
        mom = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom", headers=headers
        )

        assert card.status_code == 200
        assert mom.status_code == 200
        assert card.json()["active_driver_count"] == 2
        assert mom.json()["active_drivers"]["current"] == 2

    @pytest.mark.asyncio
    async def test_month_labels_are_consecutive(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """current_billing_month and previous_billing_month are consecutive months."""
        from datetime import date

        carrier = await _make_carrier(db, usdot="7720007")
        await _give_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        current_str = data["current_billing_month"]
        previous_str = data["previous_billing_month"]

        # Parse both months and verify they are consecutive
        current_date = date.fromisoformat(current_str + "-01")
        previous_date = date.fromisoformat(previous_str + "-01")

        # previous should be exactly one month before current
        if current_date.month == 1:
            assert previous_date.year == current_date.year - 1
            assert previous_date.month == 12
        else:
            assert previous_date.year == current_date.year
            assert previous_date.month == current_date.month - 1


class TestCountsMoMPreviousExcludesParkedUnits:
    @pytest.mark.asyncio
    async def test_unit_parked_before_the_month_is_not_in_previous(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Taken out of service without archiving, before the month ended, and
        untouched since: it was not active at the month's end."""
        carrier = await _make_carrier(db, usdot="7720008")
        await _give_access(db, admin_user, carrier)
        month_start = datetime.now(UTC).replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )
        long_ago = month_start - timedelta(days=60)
        await _make_active_vehicle(
            db, carrier, suffix="run", moved_to_active_at=long_ago
        )
        parked = await _make_active_vehicle(
            db,
            carrier,
            suffix="parked",
            moved_to_active_at=long_ago,
            status=VehicleStatus.inactive,
        )
        parked.updated_at = month_start - timedelta(days=10)
        await parked.save(db)

        mom = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/usage/counts-mom",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        ).json()
        assert mom["active_units"]["previous"] == 1
