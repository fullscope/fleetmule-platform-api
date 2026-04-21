"""Unit tests for the FMCSA PSP provider — middle name inclusion."""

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


class TestFmcsaPspMiddleName:
    """Verify that middle_name is included in the payload iff it is populated."""

    @pytest.mark.asyncio
    async def test_middle_name_included_when_present(self):
        """driverMiddleName key must appear in payload when driver has a middle name."""
        driver = _make_driver(middle_name="Michael")

        captured_payload: list[dict] = []

        async def mock_post(url, headers, json):
            captured_payload.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.get_settings"
        ) as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            svc = FmcsaPSPService()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = mock_post

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await svc.order_psp(driver, dot_number="1234567")

        assert len(captured_payload) == 1
        assert "driverMiddleName" in captured_payload[0]
        assert captured_payload[0]["driverMiddleName"] == "Michael"
        assert result.status == "clear"

    @pytest.mark.asyncio
    async def test_middle_name_omitted_when_none(self):
        """driverMiddleName must NOT appear in payload when driver.middle_name is None."""
        driver = _make_driver(middle_name=None)

        captured_payload: list[dict] = []

        async def mock_post(url, headers, json):
            captured_payload.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.get_settings"
        ) as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            svc = FmcsaPSPService()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = mock_post

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await svc.order_psp(driver, dot_number="1234567")

        assert len(captured_payload) == 1
        assert "driverMiddleName" not in captured_payload[0]
        assert result.status == "clear"

    @pytest.mark.asyncio
    async def test_middle_name_omitted_when_empty_string(self):
        """driverMiddleName must NOT appear when middle_name is an empty string."""
        driver = _make_driver(middle_name="")

        captured_payload: list[dict] = []

        async def mock_post(url, headers, json):
            captured_payload.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.get_settings"
        ) as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            svc = FmcsaPSPService()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = mock_post

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver, dot_number="1234567")

        assert len(captured_payload) == 1
        assert "driverMiddleName" not in captured_payload[0]
