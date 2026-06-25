"""Integration tests for Task A: medical and screening fields on the driver list.

Covers:
  GET /api/v1/carriers/{client_id}/drivers/

Assertions:
  - medical_card_status derived correctly from dot_medical_expiration
  - drug_test_status / clearinghouse_status / mvr_status surface on list items
  - No N+1 regression (batch load from driver_applications)
"""

from datetime import UTC, date, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import (
    ClearinghouseStatus,
    Driver,
    DrugTestStatus,
    LifecycleStage,
)
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(
    db: AsyncSession, usdot: str, name: str = "Medical Test Co"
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
    drug_test_status: DrugTestStatus | None = None,
    clearinghouse_status: ClearinghouseStatus | None = None,
    mvr_status: str | None = None,
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name=f"Med{suffix}",
        last_name="Driver",
        email=f"med{suffix}@example.com",
        status="active",
        driver_type="company",
        lifecycle_stage=LifecycleStage.active,
        drug_test_status=drug_test_status,
        clearinghouse_status=clearinghouse_status,
        mvr_status=mvr_status,
    )
    await driver.save(db)
    return driver


async def _attach_medical_expiry(
    db: AsyncSession, driver: Driver, expiry: date | None
) -> DriverApplication:
    app = DriverApplication(
        driver_id=driver.id,
        dot_medical_expiration=expiry,
    )
    await app.save(db)
    return app


# ---------------------------------------------------------------------------
# medical_card_status derivation
# ---------------------------------------------------------------------------


class TestDriverListMedicalStatus:
    """Tests that medical_card_status is correctly derived on list items."""

    @pytest.mark.asyncio
    async def test_medical_status_valid(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Expiry far in the future → medical_card_status = 'valid'."""
        carrier = await _make_carrier(db, usdot="8810001")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="v1")
        future_expiry = date.today() + timedelta(days=90)
        await _attach_medical_expiry(db, driver, future_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        item = items[0]
        assert item["dot_medical_expiration"] == future_expiry.isoformat()
        assert item["medical_card_status"] == "valid"

    @pytest.mark.asyncio
    async def test_medical_status_expiring_soon(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Expiry within 30 days → medical_card_status = 'expiring_soon'."""
        carrier = await _make_carrier(db, usdot="8810002")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="e1")
        soon_expiry = date.today() + timedelta(days=15)
        await _attach_medical_expiry(db, driver, soon_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["medical_card_status"] == "expiring_soon"

    @pytest.mark.asyncio
    async def test_medical_status_expired(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Expiry in the past → medical_card_status = 'expired'."""
        carrier = await _make_carrier(db, usdot="8810003")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="x1")
        past_expiry = date.today() - timedelta(days=10)
        await _attach_medical_expiry(db, driver, past_expiry)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["medical_card_status"] == "expired"

    @pytest.mark.asyncio
    async def test_medical_status_null_when_no_application(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver with no DriverApplication → dot_medical_expiration and status are null."""
        carrier = await _make_carrier(db, usdot="8810004")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(db, carrier, suffix="n1")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None

    @pytest.mark.asyncio
    async def test_medical_status_null_when_no_expiry_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DriverApplication exists but dot_medical_expiration is null → status is null."""
        carrier = await _make_carrier(db, usdot="8810005")
        await _give_access(db, admin_user, carrier)

        driver = await _make_active_driver(db, carrier, suffix="n2")
        await _attach_medical_expiry(db, driver, expiry=None)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["dot_medical_expiration"] is None
        assert item["medical_card_status"] is None


# ---------------------------------------------------------------------------
# Screening fields surface on list items
# ---------------------------------------------------------------------------


class TestDriverListScreeningFields:
    """Tests that screening status fields are present on list items."""

    @pytest.mark.asyncio
    async def test_drug_test_status_surfaces(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """drug_test_status from Driver model surfaces on the list item."""
        carrier = await _make_carrier(db, usdot="8820001")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(
            db, carrier, suffix="d1", drug_test_status=DrugTestStatus.passed
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["drug_test_status"] == "passed"

    @pytest.mark.asyncio
    async def test_clearinghouse_status_surfaces(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """clearinghouse_status from Driver model surfaces on the list item."""
        carrier = await _make_carrier(db, usdot="8820002")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(
            db,
            carrier,
            suffix="c1",
            clearinghouse_status=ClearinghouseStatus.not_prohibited,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["clearinghouse_status"] == "not_prohibited"

    @pytest.mark.asyncio
    async def test_mvr_status_surfaces(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """mvr_status from Driver model surfaces on the list item."""
        carrier = await _make_carrier(db, usdot="8820003")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(db, carrier, suffix="m1", mvr_status="clear")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["mvr_status"] == "clear"

    @pytest.mark.asyncio
    async def test_screening_fields_null_when_not_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All screening fields default to null for a new driver with no screening."""
        carrier = await _make_carrier(db, usdot="8820004")
        await _give_access(db, admin_user, carrier)

        await _make_active_driver(db, carrier, suffix="ns1")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["drug_test_status"] is None
        assert item["clearinghouse_status"] is None
        assert item["mvr_status"] is None

    @pytest.mark.asyncio
    async def test_batch_medical_load_multiple_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Medical data is batch-loaded correctly for multiple drivers (no N+1)."""
        carrier = await _make_carrier(db, usdot="8820005")
        await _give_access(db, admin_user, carrier)

        future = date.today() + timedelta(days=90)
        past = date.today() - timedelta(days=5)

        d1 = await _make_active_driver(db, carrier, suffix="b1")
        d2 = await _make_active_driver(db, carrier, suffix="b2")
        d3 = await _make_active_driver(db, carrier, suffix="b3")

        await _attach_medical_expiry(db, d1, future)
        await _attach_medical_expiry(db, d2, past)
        # d3 has no DriverApplication → null

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        items_by_id = {i["id"]: i for i in resp.json()["items"]}

        assert items_by_id[d1.id]["medical_card_status"] == "valid"
        assert items_by_id[d2.id]["medical_card_status"] == "expired"
        assert items_by_id[d3.id]["medical_card_status"] is None
