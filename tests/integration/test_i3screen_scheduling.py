"""Integration tests — i3screen Scheduling API endpoints.

Covers the two candidate-scoped routes that back the collection-site picker:

* ``POST .../drug-test/i3screen/collection-sites``
* ``POST .../drug-test/i3screen/schedule``

The i3screen HTTP client is patched at the ``I3ScreenClient`` methods so no
outbound call is ever made; a real network call would surface as a failure.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fleetmule_core.integrations.i3screen.client import I3ScreenClient, I3ScreenError
from fleetmule_core.integrations.i3screen.scheduling import (
    parse_schedule_response,
    parse_sites_response,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

CASE_NUMBER = "2018012210021"

SITE_RAW = {
    "distance_miles_numeric": "2.71",
    "collection_site_id": "3339",
    "collection_site_name": "DRUG TESTING SERVICES INC",
    "collection_site_address": "1570 HUMBOLDT STREET",
    "collection_site_city": "Denver",
    "collection_site_state": "CO",
    "collection_site_zip": "80218",
    "collection_site_phone": "3038308092",
    "resulting_vendor_name": "Quest Diagnostics",
    "collection_site_link_id": "8679",
    "echain": "1",
    "collection_type_name": "THIRD",
    "thur_open": "8:00 AM",
    "thur_close": "5:30 PM",
    "thur_lunch": "Open",
    "thur_24": "N",
    "contract_price": "$28.03",
}


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _make_carrier(db: AsyncSession, owner: User, *, usdot: str) -> Client:
    carrier = Client(
        name="i3screen Scheduling Carrier",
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


async def _make_candidate(
    db: AsyncSession, client_id: int, *, notes: dict | None = None
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Casey",
        last_name="Driver",
        license_number="DL999888",
        license_state="CO",
        date_of_birth=date(1990, 4, 1),
        status=DriverStatus.screening,
        drug_test_status="pending" if notes else None,
        drug_test_notes=notes,
    )
    await driver.save(db)
    return driver


def _ordered_notes(**overrides) -> dict:
    base = {
        "provider": "i3screen",
        "case_number": CASE_NUMBER,
        "cases": [CASE_NUMBER],
        "i3screen_cases": {CASE_NUMBER: {}},
        "scheduling_mode": "client_api",
        "i3screen_status": "Ordered, Not Scheduled",
    }
    return {**base, **overrides}


async def _viewer_token(
    db: AsyncSession, carrier: Client, admin_user: User, *, suffix: str
) -> str:
    user = User(
        email=f"i3sched-viewer{suffix}@test.com",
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
    """Make credential resolution succeed without real env vars."""
    from fleetmule_core.integrations.i3screen import credentials as creds_mod

    monkeypatch.setattr(
        creds_mod,
        "_load_config",
        lambda: creds_mod.I3ScreenConfig(
            environment="dev", username="partner", password="secret"
        ),
    )


def _sites_url(client_id: int, candidate_id: int) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        "/drug-test/i3screen/collection-sites"
    )


def _schedule_url(client_id: int, candidate_id: int) -> str:
    return (
        f"/api/v1/carriers/{client_id}/candidates/{candidate_id}"
        "/drug-test/i3screen/schedule"
    )


class TestI3ScreenCollectionSites:
    @pytest.mark.asyncio
    async def test_requires_authentication(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED01")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        resp = await client.post(_sites_url(carrier.id, candidate.id), json={})

        assert resp.status_code in (401, 403)

    @pytest.mark.asyncio
    async def test_400_when_candidate_has_no_case(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        i3screen_credentials,
    ):
        """Scheduling is only meaningful after Create Order returns a case."""
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED02")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            _sites_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"postal_code": "80204"},
        )

        assert resp.status_code == 400
        assert "order" in resp.text.lower()

    @pytest.mark.asyncio
    async def test_403_for_viewer_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED01B")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())
        viewer_token = await _viewer_token(db, carrier, admin_user, suffix="01B")

        resp = await client.post(
            _sites_url(carrier.id, candidate.id),
            headers=_auth(viewer_token),
            json={"postal_code": "80204"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_returns_sites_nearest_first(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED03")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        seen: dict[str, object] = {}

        async def fake_list_sites(self, **kwargs):
            seen.update(kwargs)
            return parse_sites_response(
                {"success": True, "message": "", "sites": [SITE_RAW]}
            )

        monkeypatch.setattr(I3ScreenClient, "list_sites", fake_list_sites)

        resp = await client.post(
            _sites_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"postal_code": "80204", "search_radius": 50},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["case_number"] == CASE_NUMBER
        assert body["search_radius"] == 50
        assert len(body["sites"]) == 1

        site = body["sites"][0]
        assert site["collection_site_link_id"] == "8679"
        assert site["collection_site_id"] == "3339"
        assert site["distance_miles"] == pytest.approx(2.71)
        assert site["contract_price"] == "$28.03"
        assert site["is_electronic_ordering"] is True

        thursday = next(h for h in site["hours"] if h["day"] == "thur")
        assert thursday["opens"] == "8:00 AM"

        assert seen["case_number"] == CASE_NUMBER
        assert seen["postal_code"] == "80204"

    @pytest.mark.asyncio
    async def test_business_refusal_is_a_200_not_an_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        i3screen_credentials,
    ):
        """ "Case has already been scheduled" is actionable, not a failure."""
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED04")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        async def fake_list_sites(self, **kwargs):
            return parse_sites_response(
                {
                    "success": False,
                    "message": "Case has already been scheduled",
                    "sites": [],
                }
            )

        monkeypatch.setattr(I3ScreenClient, "list_sites", fake_list_sites)

        resp = await client.post(
            _sites_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"postal_code": "80204"},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is False
        assert body["message"] == "Case has already been scheduled"
        assert body["reason"] == "already_scheduled"
        assert body["sites"] == []

    @pytest.mark.asyncio
    async def test_credentials_rejected_surfaces_as_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED05")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        async def fake_list_sites(self, **kwargs):
            raise I3ScreenError(
                "i3screen rejected the Scheduling API credentials (403).",
                status_code=403,
            )

        monkeypatch.setattr(I3ScreenClient, "list_sites", fake_list_sites)

        resp = await client.post(
            _sites_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"postal_code": "80204"},
        )

        assert resp.status_code == 400
        assert "credentials" in resp.text.lower()

    @pytest.mark.asyncio
    async def test_wrong_provider_is_blocked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        i3screen_credentials,
    ):
        carrier = Client(
            name="Quest Carrier",
            usdot_number="I3SCHED06",
            driver_count=0,
            vehicle_count=0,
            settings={"default_providers": {"drug_test": "quest"}},
        )
        await carrier.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        carrier.owner_id = admin_user.id
        await carrier.save(db)
        candidate = await _make_candidate(
            db, carrier.id, notes=_ordered_notes(provider="quest")
        )

        resp = await client.post(
            _sites_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"postal_code": "80204"},
        )

        assert resp.status_code == 400


class TestI3ScreenSchedule:
    @pytest.mark.asyncio
    async def test_403_for_viewer_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED07B")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())
        viewer_token = await _viewer_token(db, carrier, admin_user, suffix="07B")

        resp = await client.post(
            _schedule_url(carrier.id, candidate.id),
            headers=_auth(viewer_token),
            json={"collection_site_link_id": "8679"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_schedules_and_stamps_the_site(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED07")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        seen: dict[str, object] = {}

        async def fake_schedule(self, **kwargs):
            seen.update(kwargs)
            return parse_schedule_response(
                {"success": True, "message": "", "scheduled": True}
            )

        monkeypatch.setattr(I3ScreenClient, "schedule", fake_schedule)

        resp = await client.post(
            _schedule_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={
                "collection_site_link_id": "8679",
                "site": {
                    "collection_site_link_id": "8679",
                    "name": "DRUG TESTING SERVICES INC",
                    "city": "Denver",
                    "state": "CO",
                    "resulting_vendor_name": "Quest Diagnostics",
                },
            },
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["collection_site_link_id"] == "8679"
        assert body["case_number"] == CASE_NUMBER

        # The link id, not the site id, is what i3screen was given.
        assert seen["collection_site_link_id"] == "8679"
        assert seen["case_number"] == CASE_NUMBER

        await db.refresh(candidate)
        assert candidate.drug_test_status == "scheduled"
        notes = candidate.drug_test_notes or {}
        assert notes["collection_site_link_id"] == "8679"
        assert notes["i3screen_status"] == "Scheduled"
        assert notes["scheduled_site"]["name"] == "DRUG TESTING SERVICES INC"
        assert notes["scheduled_at"]

    @pytest.mark.asyncio
    async def test_refusal_does_not_mark_scheduled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        i3screen_credentials,
    ):
        """A 200 with success:false must not move the candidate forward."""
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED08")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        async def fake_schedule(self, **kwargs):
            return parse_schedule_response(
                {
                    "success": False,
                    "message": (
                        "There was an error submitting the request. Please try "
                        "again. Reason: Order not found."
                    ),
                    "scheduled ": [],
                }
            )

        monkeypatch.setattr(I3ScreenClient, "schedule", fake_schedule)

        resp = await client.post(
            _schedule_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={"collection_site_link_id": "8679"},
        )

        assert resp.status_code == 400
        assert "Order not found" in resp.text

        await db.refresh(candidate)
        assert candidate.drug_test_status == "pending"
        assert "collection_site_link_id" not in (candidate.drug_test_notes or {})

    @pytest.mark.asyncio
    async def test_link_id_is_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        i3screen_credentials,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED09")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        resp = await client.post(
            _schedule_url(carrier.id, candidate.id),
            headers=_auth(admin_token),
            json={},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_requires_authentication(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user, usdot="I3SCHED10")
        candidate = await _make_candidate(db, carrier.id, notes=_ordered_notes())

        resp = await client.post(
            _schedule_url(carrier.id, candidate.id),
            json={"collection_site_link_id": "8679"},
        )

        assert resp.status_code in (401, 403)
