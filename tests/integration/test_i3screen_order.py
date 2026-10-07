"""Integration tests — i3screen order and prefill endpoints.

The i3screen HTTP client is patched so no outbound call is ever made.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fleetmule_core.integrations.i3screen.client import (
    I3ScreenClient,
    I3ScreenCreateOrderResult,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _make_carrier(db: AsyncSession, owner: User, *, usdot: str) -> Client:
    carrier = Client(
        name="i3screen Order Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings={"default_providers": {"drug_test": "i3screen"}},
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    carrier.owner_id = owner.id
    await carrier.save(db)
    return carrier


async def _make_candidate(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Casey",
        last_name="Driver",
        license_number="DL999888",
        license_state="CO",
        date_of_birth=date(1990, 4, 1),
        phone="3035550100",
        email="casey@example.com",
        status=DriverStatus.screening,
    )
    await driver.save(db)
    app = DriverApplication(
        driver_id=driver.id,
        drug_alcohol_consent=True,
        street_address="100 Dallas Ave",
        city="Dallas",
        state_province="TX",
        zip_postal="75201",
        phone="3035550100",
        email="casey@example.com",
    )
    await app.save(db)
    return driver


async def _viewer_token(
    db: AsyncSession, carrier: Client, admin_user: User, *, suffix: str
) -> str:
    """Carrier member with the viewer role — lacks hiring.manage."""
    user = User(
        email=f"i3viewer{suffix}@test.com",
        first_name="Viewer",
        last_name="Only",
        hashed_password=get_password_hash("viewer_password"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name="viewer",
        actor=admin_user,
    )
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


@pytest.fixture
def i3screen_credentials(monkeypatch):
    from fleetmule_core.integrations.i3screen import credentials as creds_mod

    monkeypatch.setattr(
        creds_mod,
        "_load_config",
        lambda: creds_mod.I3ScreenConfig(
            environment="dev",
            username="partner",
            password="secret",
            org_id="123456",
            location_code="loc-1",
            package_code="ND5PU",
        ),
    )


def _prefill_url(client_id: int, candidate_id: int) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        "/drug-test/i3screen/prefill"
    )


def _order_url(client_id: int, candidate_id: int) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        "/drug-test/i3screen/order"
    )


class TestI3ScreenPrefill:
    @pytest.mark.asyncio
    async def test_returns_candidate_defaults(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3ORD01")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.get(
            _prefill_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["first_name"] == "Casey"
        assert body["last_name"] == "Driver"
        assert body["license_number"] == "DL999888"
        assert body["address"] == "100 Dallas Ave"
        assert body["credentials_configured"] is True
        assert "email" in body

    @pytest.mark.asyncio
    async def test_403_for_viewer_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3ORD02")
        candidate = await _make_candidate(db, carrier.id)
        viewer_token = await _viewer_token(db, carrier, admin_user, suffix="02")

        resp = await client.get(
            _prefill_url(carrier.id, candidate.id),
            headers=_auth(viewer_token),
        )

        assert resp.status_code == 403


class TestI3ScreenOrder:
    @pytest.mark.asyncio
    async def test_orders_and_returns_case(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3ORD03")
        candidate = await _make_candidate(db, carrier.id)

        async def fake_create_order(self, payload):
            return I3ScreenCreateOrderResult(
                success=True,
                case_number="2018090110001",
                cases=["2018090110001"],
                scheduling_url="https://demo.i3screen.net/order/?x=1",
                expiration="2018-09-06 23:59:59",
                drug_test_window_update=False,
                raw={
                    "success": True,
                    "case_number": "2018090110001",
                    "case_data": {
                        "scheduling_url": "https://demo.i3screen.net/order/?x=1",
                        "expiration": "2018-09-06 23:59:59",
                        "cases": ["2018090110001"],
                    },
                },
            )

        monkeypatch.setattr(I3ScreenClient, "create_order", fake_create_order)

        resp = await client.post(
            _order_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={
                "address": "9501 Northfield Blvd",
                "city": "Denver",
                "region": "CO",
                "postal_code": "80204",
                "scheduling_mode": "client_api",
            },
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["case_number"] == "2018090110001"
        assert body["cases"] == ["2018090110001"]
        assert body["order_reference_number"]
        assert body["order_reference_number"].startswith(
            f"{carrier.id}-{candidate.id}-"
        )

        await db.refresh(candidate)
        assert candidate.drug_test_status == "pending"
        notes = candidate.drug_test_notes or {}
        assert notes["provider"] == "i3screen"
        assert notes["case_number"] == "2018090110001"
        assert notes["scheduling_mode"] == "client_api"

    @pytest.mark.asyncio
    async def test_403_for_viewer_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3ORD04")
        candidate = await _make_candidate(db, carrier.id)
        viewer_token = await _viewer_token(db, carrier, admin_user, suffix="04")

        resp = await client.post(
            _order_url(carrier.id, candidate.id),
            headers=_auth(viewer_token),
            json={
                "address": "9501 Northfield Blvd",
                "city": "Denver",
                "region": "CO",
                "postal_code": "80204",
            },
        )

        assert resp.status_code == 403
