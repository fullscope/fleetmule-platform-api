"""Integration tests — public carrier name-search autocomplete endpoint.

SearchMule is primary; FMCSA is fallback. Upstream failures degrade to an
empty list (HTTP 200), never a 5xx.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from fleetmule_core.schemas.research import CarrierSuggestion
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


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
