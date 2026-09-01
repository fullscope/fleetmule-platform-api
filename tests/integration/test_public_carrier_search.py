"""Integration tests — public carrier name-search autocomplete endpoint.

SearchMule is primary; FMCSA is fallback. Upstream failures degrade to an
empty list (HTTP 200), never a 5xx.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from fleetmule_core.models.driver_application import EmploymentHistory
from fleetmule_core.schemas.research import CarrierSuggestion
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select


async def _make_driver_with_app(db: AsyncSession, *, usdot: str) -> Driver:
    carrier = Client(
        name=f"Carrier Search Test Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Test",
        last_name="Driver",
        application_status=ApplicationStatus.in_progress,
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


class TestPublicCarrierSearchEndpoint:
    async def test_search_returns_searchmule_results(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300001")
        token = driver.application_token

        with patch(
            "src.api.v1.endpoints.public.search_employer_carriers",
            new=AsyncMock(
                return_value=[
                    CarrierSuggestion(
                        legal_name="Robertson Freight",
                        dba_name="Robertson",
                        dot_number="1234567",
                        mc_number="999888",
                        phone="(555) 010-1234",
                        email="hr@robertson.example",
                        address="1 Main St",
                        city="Dallas",
                        state="TX",
                        zip="75201",
                    )
                ]
            ),
        ) as mock_search:
            resp = await client.get(
                f"/api/v1/public/apply/{token}/carriers/search",
                params={"q": "Robertson"},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert len(body) == 1
        assert body[0]["legal_name"] == "Robertson Freight"
        assert body[0]["dot_number"] == "1234567"
        assert body[0]["mc_number"] == "999888"
        mock_search.assert_awaited_once_with("Robertson")

    async def test_search_returns_empty_on_total_failure(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300002")
        token = driver.application_token

        with patch(
            "src.api.v1.endpoints.public.search_employer_carriers",
            new=AsyncMock(return_value=[]),
        ):
            resp = await client.get(
                f"/api/v1/public/apply/{token}/carriers/search",
                params={"q": "Robertson"},
            )

        assert resp.status_code == 200
        assert resp.json() == []

    async def test_search_unhandled_error_returns_empty(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300004")
        token = driver.application_token

        with patch(
            "src.api.v1.endpoints.public.search_employer_carriers",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ):
            resp = await client.get(
                f"/api/v1/public/apply/{token}/carriers/search",
                params={"q": "Robertson"},
            )

        assert resp.status_code == 200
        assert resp.json() == []

    async def test_search_query_below_min_length_returns_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300003")
        token = driver.application_token

        resp = await client.get(
            f"/api/v1/public/apply/{token}/carriers/search",
            params={"q": "Ro"},
        )

        assert resp.status_code == 422


class TestUpdateEmploymentUnsetSemantics:
    """``update_employment`` uses ``exclude_unset``, not ``exclude_none``.

    An explicit JSON null must clear the field (the applicant retyped the
    employer name by hand, so the matched carrier's data no longer applies),
    while an omitted key must leave the stored value untouched. Autosave sends
    one field at a time, so conflating the two silently destroys applicant data.
    """

    async def _seed_entry(self, client: AsyncClient, token: str) -> int:
        resp = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Robertson Freight",
                "employer_dot": "1234567",
                "employer_mc": "999888",
                "employer_officer": "Jane Doe",
                "position_held": "Driver",
            },
        )
        assert resp.status_code == 200
        entries = resp.json()["application"]["employment_history"]
        return entries[-1]["id"]

    async def _get_entry(self, db: AsyncSession, entry_id: int) -> EmploymentHistory:
        db.expire_all()
        result = await db.exec(
            select(EmploymentHistory).where(EmploymentHistory.id == entry_id)
        )
        return result.one()

    async def test_explicit_null_clears_the_field(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300005")
        token = driver.application_token
        entry_id = await self._seed_entry(client, token)

        resp = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_id}",
            json={"employer_name": "Robertson Trucking", "employer_dot": None},
        )
        assert resp.status_code == 200

        entry = await self._get_entry(db, entry_id)
        assert entry.employer_dot is None
        assert entry.employer_name == "Robertson Trucking"

    async def test_omitted_key_preserves_the_stored_value(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300006")
        token = driver.application_token
        entry_id = await self._seed_entry(client, token)

        resp = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_id}",
            json={"reason_for_leaving": "Better pay"},
        )
        assert resp.status_code == 200

        entry = await self._get_entry(db, entry_id)
        assert entry.reason_for_leaving == "Better pay"
        assert entry.employer_dot == "1234567"
        assert entry.employer_mc == "999888"
        assert entry.employer_officer == "Jane Doe"
        assert entry.employer_name == "Robertson Freight"

    async def test_null_clears_only_the_named_field(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300007")
        token = driver.application_token
        entry_id = await self._seed_entry(client, token)

        resp = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_id}",
            json={"employer_officer": None},
        )
        assert resp.status_code == 200

        entry = await self._get_entry(db, entry_id)
        assert entry.employer_officer is None
        assert entry.employer_dot == "1234567"
        assert entry.employer_mc == "999888"


class TestEmploymentFieldLengthCaps:
    """Overlong values must be a 422, not a Postgres StringDataRightTruncation 500.

    SQLModel disables validation on ``table=True`` models, so the width is only
    enforced by ``max_length`` on ``EmploymentHistoryCreate``. These pass on
    SQLite regardless of the column width, which is why the cap is the test.
    """

    async def test_overlong_values_are_rejected_on_create(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300008")
        token = driver.application_token

        resp = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Robertson Freight",
                "employer_officer": "X" * 5000,
                "employer_mc": "Y" * 200,
            },
        )

        assert resp.status_code == 422
        flagged = {tuple(e["loc"])[-1] for e in resp.json()["detail"]}
        assert {"employer_officer", "employer_mc"} <= flagged

    async def test_overlong_values_are_rejected_on_update(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300009")
        token = driver.application_token
        create = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "Robertson Freight"},
        )
        entry_id = create.json()["application"]["employment_history"][-1]["id"]

        resp = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_id}",
            json={"employer_mc": "Y" * 200},
        )

        assert resp.status_code == 422

    async def test_values_at_the_cap_are_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300010")
        token = driver.application_token

        resp = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Robertson Freight",
                "employer_mc": "M" * 20,
                "employer_operating_status": "S" * 40,
                "employer_officer": "O" * 255,
            },
        )

        assert resp.status_code == 200
