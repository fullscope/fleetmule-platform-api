"""Unit tests for FMCSA PSP payload normalization and error handling.

Covers three production failure modes:
1. Driver license numbers rejected (statusDetail 24) — dashes, spaces, whitespace
2. /Records payload sends motorCarrierId (PSP account number) + blank dotNumber
3. StatusDetail 18 vs 24 mapping to user-actionable error messages
"""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    DriverType,
    LifecycleStage,
)
from fleetmule_core.services.psp_service.fmcsa_provider import (
    FmcsaPSPService,
    _parse_status_detail,
    normalize_dl_number,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_driver(
    *,
    first_name: str = "John",
    last_name: str = "Doe",
    license_number: str = "DL123456",
    license_state: str = "TX",
) -> Driver:
    return Driver(
        id=1,
        client_id=1,
        first_name=first_name,
        last_name=last_name,
        date_of_birth=date(1985, 6, 15),
        license_number=license_number,
        license_state=license_state,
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
                "authCode": "AUTH123456789",
            },
            "driverReportSummaryResponse": {
                "numInspections": "5",
                "numCrashes": "0",
                "driverOutOfServiceRate": "0.0",
            },
            "inspectionViolationSummary": [],
        }
    ]


_TEST_MOTOR_CARRIER_ID = "5170822"


def _make_fmcsa_service() -> FmcsaPSPService:
    with patch("fleetmule_core.settings.get_settings") as ms:
        ms.return_value.fmcsa_psp.api_key = "test-key"
        ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
        ms.return_value.fmcsa_psp.motor_carrier_id = _TEST_MOTOR_CARRIER_ID
        return FmcsaPSPService()


def _make_mock_http_client(post_fn):
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = post_fn
    return mock_client


# ===========================================================================
# FAILURE MODE 1: DL number normalization
# ===========================================================================


class TestNormalizeDlNumber:
    """Test the normalize_dl_number() function directly."""

    def test_removes_dashes(self):
        assert normalize_dl_number("B234-780-14-400-0") == "B234780144000"

    def test_removes_internal_spaces(self):
        assert normalize_dl_number("D251 894 911 750") == "D251894911750"

    def test_strips_trailing_whitespace(self):
        assert normalize_dl_number("D251894911750 ") == "D251894911750"
        assert normalize_dl_number("D251894911750  ") == "D251894911750"

    def test_strips_leading_whitespace(self):
        assert normalize_dl_number("  D251894911750") == "D251894911750"

    def test_uppercases(self):
        assert normalize_dl_number("abc123def") == "ABC123DEF"

    def test_truncates_to_25_chars(self):
        long_dl = "A" * 30
        result = normalize_dl_number(long_dl)
        assert len(result) == 25
        assert result == "A" * 25

    def test_mixed_normalization(self):
        """Real production example: dashes + mixed case."""
        assert normalize_dl_number("B217-513-66-500-0") == "B217513665000"

    def test_none_returns_empty(self):
        assert normalize_dl_number(None) == ""

    def test_empty_returns_empty(self):
        assert normalize_dl_number("") == ""

    def test_already_clean_unchanged(self):
        assert normalize_dl_number("DL123456") == "DL123456"

    def test_special_characters_removed(self):
        assert normalize_dl_number("DL#123.456") == "DL123456"

    def test_only_dashes_returns_empty(self):
        assert normalize_dl_number("---") == ""

    def test_whitespace_only_returns_empty(self):
        assert normalize_dl_number("   ") == ""


class TestPayloadNormalization:
    """Verify the outbound PSP payload applies normalization."""

    @pytest.mark.asyncio
    async def test_dl_number_dashes_removed_in_payload(self):
        """DL number with dashes should be cleaned in the outgoing payload."""
        driver = _make_driver(license_number="B234-780-14-400-0")
        captured: list[dict] = []

        async def mock_post(url, headers, json):
            captured.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        lq = captured[0]["licenseQueries"][0]
        assert lq["dlNum"] == "B234780144000"

    @pytest.mark.asyncio
    async def test_dl_number_trailing_whitespace_stripped(self):
        """DL number with trailing whitespace should be cleaned."""
        driver = _make_driver(license_number="D251894911750 ")
        captured: list[dict] = []

        async def mock_post(url, headers, json):
            captured.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        lq = captured[0]["licenseQueries"][0]
        assert lq["dlNum"] == "D251894911750"

    @pytest.mark.asyncio
    async def test_name_fields_stripped_in_payload(self):
        """Name fields with leading/trailing spaces should be stripped."""
        driver = _make_driver(first_name="WINSTON ", last_name=" Diallo Babou")
        captured: list[dict] = []

        async def mock_post(url, headers, json):
            captured.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        payload = captured[0]
        assert payload["driverFirstName"] == "WINSTON"
        assert payload["driverLastName"] == "Diallo Babou"
        lq = payload["licenseQueries"][0]
        assert lq["dlFirstName"] == "WINSTON"
        assert lq["dlLastName"] == "Diallo Babou"

    @pytest.mark.asyncio
    async def test_dl_number_uppercased_in_payload(self):
        """DL number should be uppercased in the outgoing payload."""
        driver = _make_driver(license_number="abc123def")
        captured: list[dict] = []

        async def mock_post(url, headers, json):
            captured.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        lq = captured[0]["licenseQueries"][0]
        assert lq["dlNum"] == "ABC123DEF"


# ===========================================================================
# RECORDS PAYLOAD: motorCarrierId + blank dotNumber
# ===========================================================================


class TestRecordsPayloadMotorCarrierId:
    """Verify /Records payload uses motorCarrierId and blank dotNumber."""

    @pytest.mark.asyncio
    async def test_records_payload_has_motor_carrier_id(self):
        """The /Records payload must include motorCarrierId from config."""
        driver = _make_driver()
        captured: list[dict] = []

        async def mock_post(url, headers, json):
            captured.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        payload = captured[0]
        assert payload["motorCarrierId"] == _TEST_MOTOR_CARRIER_ID

    @pytest.mark.asyncio
    async def test_records_payload_has_blank_dot_number(self):
        """The /Records payload must have dotNumber set to empty string."""
        driver = _make_driver()
        captured: list[dict] = []

        async def mock_post(url, headers, json):
            captured.extend(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = _make_success_response()
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await svc.order_psp(driver)

        payload = captured[0]
        assert payload["dotNumber"] == ""

    @pytest.mark.asyncio
    async def test_missing_motor_carrier_id_raises(self):
        """order_psp raises RuntimeError when motor_carrier_id is empty."""
        with patch("fleetmule_core.settings.get_settings") as ms:
            ms.return_value.fmcsa_psp.api_key = "test-key"
            ms.return_value.fmcsa_psp.api_base_url = "https://example.com"
            ms.return_value.fmcsa_psp.motor_carrier_id = ""
            svc = FmcsaPSPService()

        driver = _make_driver()
        with pytest.raises(RuntimeError, match="MOTOR_CARRIER_ID"):
            await svc.order_psp(driver)


# ===========================================================================
# PDF download payload: authCode + returnType only
# ===========================================================================


class TestPdfDownloadPayload:
    """Verify download_report_pdf sends only authCode + returnType."""

    @pytest.mark.asyncio
    async def test_download_payload_is_auth_code_and_return_type_only(self):
        """The /Record PDF download payload must have only authCode + returnType."""
        captured_payload: dict = {}

        async def mock_post(url, headers, json):
            captured_payload.update(json)
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.content = b"%PDF-1.4 fake pdf content"
            mock_resp.headers = {"content-type": "application/pdf"}
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await svc.download_report_pdf("AUTH123456789")

        assert result is not None
        assert captured_payload == {
            "authCode": "AUTH123456789",
            "returnType": "PDF",
        }

    @pytest.mark.asyncio
    async def test_download_returns_none_on_http_error(self):
        """HTTP 400 from /Record should return None (no raise)."""

        async def mock_post(url, headers, json):
            mock_resp = MagicMock()
            mock_resp.status_code = 400
            mock_resp.text = json_module.dumps(
                {"status": "Error", "statusDetail": 18}
            )
            return mock_resp

        import json as json_module

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            result = await svc.download_report_pdf("AUTH123456789")

        assert result is None


# ===========================================================================
# FAILURE MODE 3: statusDetail 18 vs 24 error mapping
# ===========================================================================


class TestParseStatusDetail:
    """Test the _parse_status_detail() helper."""

    def test_parses_status_detail_18(self):
        body = json.dumps(
            {
                "status": "Error",
                "statusDetail": 18,
                "statusDescription": "The Motor Carrier ID or DOT Number provided is not correct.",
            }
        )
        detail, desc = _parse_status_detail(body)
        assert detail == 18
        assert "Motor Carrier" in desc

    def test_parses_status_detail_24(self):
        body = json.dumps(
            {
                "status": "Error",
                "statusDetail": 24,
                "statusDescription": "Driver's license number: B234-780-14-400-0 contained invalid characters",
            }
        )
        detail, desc = _parse_status_detail(body)
        assert detail == 24
        assert "license number" in desc

    def test_returns_none_for_non_json(self):
        detail, desc = _parse_status_detail("not json at all")
        assert detail is None
        assert desc is None

    def test_returns_none_for_empty_string(self):
        detail, desc = _parse_status_detail("")
        assert detail is None
        assert desc is None

    def test_returns_none_for_no_status_detail_key(self):
        body = json.dumps({"status": "Error"})
        detail, desc = _parse_status_detail(body)
        assert detail is None
        assert desc is None


class TestStatusDetailErrorMessages:
    """Verify HTTP 400 responses with statusDetail produce actionable errors."""

    @pytest.mark.asyncio
    async def test_status_detail_18_raises_account_error(self):
        """statusDetail 18 should raise a PSP account error message."""
        error_body = json.dumps(
            {
                "status": "Error",
                "statusDetail": 18,
                "statusDescription": "The Motor Carrier ID or DOT Number provided is not correct.",
            }
        )

        async def mock_post(url, headers, json):
            mock_resp = MagicMock()
            mock_resp.status_code = 400
            mock_resp.text = error_body
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(ValueError, match="PSP account"):
                driver = _make_driver()
                await svc.order_psp(driver)

    @pytest.mark.asyncio
    async def test_status_detail_24_raises_license_error(self):
        """statusDetail 24 should raise a license-specific error message."""
        error_body = json.dumps(
            {
                "status": "Error",
                "statusDetail": 24,
                "statusDescription": "Driver's license number contained invalid characters",
            }
        )

        async def mock_post(url, headers, json):
            mock_resp = MagicMock()
            mock_resp.status_code = 400
            mock_resp.text = error_body
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(ValueError, match="license number"):
                driver = _make_driver()
                await svc.order_psp(driver)

    @pytest.mark.asyncio
    async def test_unknown_status_detail_raises_generic_error(self):
        """Unknown statusDetail should fall back to the generic error message."""
        error_body = json.dumps(
            {
                "status": "Error",
                "statusDetail": 99,
                "statusDescription": "Some unknown error",
            }
        )

        async def mock_post(url, headers, json):
            mock_resp = MagicMock()
            mock_resp.status_code = 400
            mock_resp.text = error_body
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(ValueError, match="PSP provider returned an error"):
                driver = _make_driver()
                await svc.order_psp(driver)

    @pytest.mark.asyncio
    async def test_non_json_error_body_raises_generic_error(self):
        """Non-JSON error body should fall back to the generic error message."""

        async def mock_post(url, headers, json):
            mock_resp = MagicMock()
            mock_resp.status_code = 500
            mock_resp.text = "Internal Server Error"
            return mock_resp

        svc = _make_fmcsa_service()
        mock_client = _make_mock_http_client(mock_post)

        with patch(
            "fleetmule_core.services.psp_service.fmcsa_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(ValueError, match="PSP provider returned an error"):
                driver = _make_driver()
                await svc.order_psp(driver)
