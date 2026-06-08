"""Unit tests for the FMCSA PSP provider — payload structure."""

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    DriverType,
    LifecycleStage,
)
from fleetmule_core.services.psp_service.fmcsa_provider import FmcsaPSPService

_TEST_MOTOR_CARRIER_ID = "5170822"


def _make_driver(middle_name: str | None = None) -> Driver:
    return Driver(
        id=1,
        client_id=1,
        first_name="John",
        last_name="Doe",
        middle_name=middle_name,
        date_of_birth=date(1985, 6, 15),
        license_number="DL123456",
        license_state="TX",
        status=DriverStatus.active,
        driver_type=DriverType.company,
        lifecycle_stage=LifecycleStage.active,
        contact_attempts=0,
        application_progress=0,
    )


def _make_success_response() -> list[dict]:
    return [
        {
            "driverInformationResponse": {
                "status": 0,
                "transKey": "TEST-KEY-123",
                "authCode": None,
            },
            "driverReportSummaryResponse": {
                "numInspections": "5",
                "numCrashes": "0",
                "driverOutOfServiceRate": "0.0",
            },
            "inspectionViolationSummary": [],
        }
    ]


class TestFmcsaPspPayload:
    """Verify the PSP request payload has the expected structure."""

    @pytest.mark.asyncio
    async def test_payload_contains_required_fields(self):
        """Request payload must include driver name, DOB, license, motorCarrierId, and blank dotNumber."""
        driver = _make_driver()

        captured_payload: list[dict] = []

        async def mock_post(url, headers, json):
            captured_payload.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        with patch("fleetmule_core.settings.get_settings") as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            ms.return_value.fmcsa_psp.motor_carrier_id = _TEST_MOTOR_CARRIER_ID
            svc = FmcsaPSPService()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = mock_post

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await svc.order_psp(driver)

        assert len(captured_payload) == 1
        payload = captured_payload[0]
        assert payload["driverFirstName"] == "John"
        assert payload["driverLastName"] == "Doe"
        assert payload["driverDOB"] == "06/15/1985"
        assert payload["motorCarrierId"] == _TEST_MOTOR_CARRIER_ID
        assert payload["dotNumber"] == ""
        assert payload["driverConsent"] is True
        assert "licenseQueries" in payload
        assert result.status == "clear"

    @pytest.mark.asyncio
    async def test_license_query_structure(self):
        """License query must include dlNum, dlFirstName, dlLastName, dlState."""
        driver = _make_driver()

        captured_payload: list[dict] = []

        async def mock_post(url, headers, json):
            captured_payload.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        with patch("fleetmule_core.settings.get_settings") as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            ms.return_value.fmcsa_psp.motor_carrier_id = _TEST_MOTOR_CARRIER_ID
            svc = FmcsaPSPService()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = mock_post

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        assert len(captured_payload) == 1
        lq = captured_payload[0]["licenseQueries"]
        assert len(lq) == 1
        assert lq[0]["dlNum"] == "DL123456"
        assert lq[0]["dlFirstName"] == "John"
        assert lq[0]["dlLastName"] == "Doe"
        assert lq[0]["dlState"] == "TX"

    @pytest.mark.asyncio
    async def test_result_status_clear_on_success(self):
        """A successful PSP response with status=0 should return result.status == 'clear'."""
        driver = _make_driver()

        async def mock_post(url, headers, json):
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        with patch("fleetmule_core.settings.get_settings") as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            ms.return_value.fmcsa_psp.motor_carrier_id = _TEST_MOTOR_CARRIER_ID
            svc = FmcsaPSPService()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = mock_post

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await svc.order_psp(driver)

        assert result.status == "clear"
        assert result.order_id == "TEST-KEY-123"
