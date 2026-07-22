"""Integration tests — public carrier name-search autocomplete endpoint.

Covers the FMCSA carrier search endpoint used for employment-history
auto-fill on the public application form, in particular that upstream
FMCSA failures are logged with enough detail to diagnose (error_type,
status_code) and degrade gracefully (empty list, not a 5xx).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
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
    async def test_search_returns_results_on_success(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300001")
        token = driver.application_token

        mock_fmcsa = AsyncMock()
        mock_fmcsa.get_carriers_by_name = AsyncMock(return_value=[])

        with patch(
            "src.api.v1.endpoints.public.get_fmcsa_service",
            return_value=mock_fmcsa,
        ):
            resp = await client.get(
                f"/api/v1/public/apply/{token}/carriers/search",
                params={"q": "Robertson"},
            )

        assert resp.status_code == 200
        assert resp.json() == []
        mock_fmcsa.get_carriers_by_name.assert_awaited_once_with("Robertson")

    async def test_search_logs_status_code_and_returns_empty_on_upstream_504(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="C3300002")
        token = driver.application_token

        request = httpx.Request(
            "GET", "https://mobile.fmcsa.dot.gov/qc/services/carriers/name/Robertson"
        )
        response = httpx.Response(504, request=request)
        error = httpx.HTTPStatusError(
            "Server error '504 Gateway Time-out'", request=request, response=response
        )

        mock_fmcsa = AsyncMock()
        mock_fmcsa.get_carriers_by_name = AsyncMock(side_effect=error)

        with (
            patch(
                "src.api.v1.endpoints.public.get_fmcsa_service",
                return_value=mock_fmcsa,
            ),
            patch("src.api.v1.endpoints.public.logger") as mock_logger,
        ):
            resp = await client.get(
                f"/api/v1/public/apply/{token}/carriers/search",
                params={"q": "Robertson"},
            )

        assert resp.status_code == 200
        assert resp.json() == []

        mock_logger.warning.assert_called_once()
        args, kwargs = mock_logger.warning.call_args
        assert args[0] == "fmcsa_carrier_search_failed"
        assert kwargs["error_type"] == "HTTPStatusError"
        assert kwargs["status_code"] == 504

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
