"""
Unit tests for FMCSASocrataService
"""

from datetime import date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.fmcsa import (
    BASIC_CATEGORY_MAP,
    VIOLATION_CODE_DESCRIPTIONS,
)
from fleetmule_core.integrations.fmcsa.fmcsa_socrata_service import (
    FMCSASocrataService,
    _parse_date,
    _safe_int,
    _violation_type_from_code,
    get_socrata_service,
)
from fleetmule_core.models.fmcsa import (
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)

# ---------------------------------------------------------------------------
# Pure helper function tests (no DB, no network)
# ---------------------------------------------------------------------------


class TestParseDateHelper:
    """Tests for the _parse_date utility function."""

    def test_parse_date_yyyymmdd(self):
        assert _parse_date("20250115") == date(2025, 1, 15)

    def test_parse_date_dd_mmm_yyyy(self):
        assert _parse_date("31-OCT-2025") == date(2025, 10, 31)

    def test_parse_date_dd_mmm_yy(self):
        result = _parse_date("31-OCT-25")
        assert result is not None
        assert result.month == 10
        assert result.day == 31

    def test_parse_date_iso_format(self):
        assert _parse_date("2025-01-15T00:00:00.000") == date(2025, 1, 15)

    def test_parse_date_iso_date_only(self):
        assert _parse_date("2025-06-30") == date(2025, 6, 30)

    def test_parse_date_none(self):
        assert _parse_date(None) is None

    def test_parse_date_empty_string(self):
        assert _parse_date("") is None

    def test_parse_date_invalid_string(self):
        assert _parse_date("not-a-date") is None

    def test_parse_date_whitespace_stripped(self):
        assert _parse_date("  20250115  ") == date(2025, 1, 15)


class TestSafeIntHelper:
    """Tests for the _safe_int utility function."""

    def test_safe_int_from_string(self):
        assert _safe_int("42") == 42

    def test_safe_int_from_int(self):
        assert _safe_int(7) == 7

    def test_safe_int_from_none(self):
        assert _safe_int(None) == 0

    def test_safe_int_custom_default(self):
        assert _safe_int(None, default=None) is None

    def test_safe_int_from_invalid_string(self):
        assert _safe_int("abc") == 0

    def test_safe_int_from_empty_string(self):
        assert _safe_int("") == 0

    def test_safe_int_zero(self):
        assert _safe_int("0") == 0

    def test_safe_int_from_float_string(self):
        # "1.0" is not a valid int string — returns default
        assert _safe_int("1.0") == 0


class TestViolationTypeHelper:
    """Tests for the _violation_type_from_code utility function."""

    def test_driver_part_391(self):
        assert _violation_type_from_code("391.11B3") == ViolationType.driver

    def test_driver_part_392(self):
        assert _violation_type_from_code("392.16") == ViolationType.driver

    def test_driver_part_395(self):
        assert _violation_type_from_code("395.8") == ViolationType.driver

    def test_driver_part_382(self):
        assert _violation_type_from_code("382.305") == ViolationType.driver

    def test_vehicle_part_393(self):
        assert _violation_type_from_code("393.9A") == ViolationType.vehicle

    def test_vehicle_part_396(self):
        assert _violation_type_from_code("396.3A1") == ViolationType.vehicle

    def test_vehicle_part_unknown(self):
        assert _violation_type_from_code("999.X") == ViolationType.vehicle


class TestConstantMaps:
    """Sanity checks on module-level constant dictionaries."""

    def test_basic_category_map_has_unsafe_driving(self):
        assert BASIC_CATEGORY_MAP["1"] == "Unsafe Driving"

    def test_basic_category_map_has_vehicle_maintenance(self):
        assert BASIC_CATEGORY_MAP["5"] == "Vehicle Maintenance"
        assert BASIC_CATEGORY_MAP["16"] == "Vehicle Maintenance"

    def test_violation_code_descriptions_spot_check(self):
        assert "391.11B3" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.17D" in VIOLATION_CODE_DESCRIPTIONS
        assert "seat belt" in VIOLATION_CODE_DESCRIPTIONS["392.16"].lower()
        assert "392.2-SLLTL" in VIOLATION_CODE_DESCRIPTIONS


# ---------------------------------------------------------------------------
# Service class tests (mocked DB + network)
# ---------------------------------------------------------------------------


class TestFMCSASocrataServiceSingleton:
    def test_get_socrata_service_returns_same_instance(self):
        svc1 = get_socrata_service()
        svc2 = get_socrata_service()
        assert svc1 is svc2
        assert isinstance(svc1, FMCSASocrataService)


class TestFetchSocrata:
    """Tests for the _fetch_socrata internal method (network mocked)."""

    @pytest.mark.asyncio
    async def test_fetch_single_page(self):
        svc = FMCSASocrataService()
        mock_response = MagicMock()
        mock_response.json.return_value = [{"id": "1"}, {"id": "2"}]
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            result = await svc._fetch_socrata("test.json", {"dot_number": "123456"})

        assert len(result) == 2
        assert result[0]["id"] == "1"

    @pytest.mark.asyncio
    async def test_fetch_multiple_pages(self):
        """Returns PAGE_SIZE records on first page → fetches second page."""
        from fleetmule_core.integrations.fmcsa.fmcsa_socrata_service import PAGE_SIZE

        svc = FMCSASocrataService()
        page1 = [{"id": str(i)} for i in range(PAGE_SIZE)]
        page2 = [{"id": "last"}]

        call_count = 0

        async def fake_get(url, params, headers):
            nonlocal call_count
            call_count += 1
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            if call_count == 1:
                resp.json.return_value = page1
            else:
                resp.json.return_value = page2
            return resp

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            result = await svc._fetch_socrata("test.json", {"dot_number": "123"})

        assert len(result) == PAGE_SIZE + 1
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_an_http_error_is_raised_not_read_as_no_records(self):
        """fm-core raises ``SocrataFetchError`` on an HTTP error: an empty list
        would read as "FMCSA has no records"."""
        import httpx
        from fleetmule_core.integrations.fmcsa.fmcsa_socrata_service import (
            SocrataFetchError,
        )

        svc = FMCSASocrataService()

        async def fake_get(url, params, headers):
            mock_resp = MagicMock()
            mock_resp.status_code = 500
            raise httpx.HTTPStatusError(
                "server error", request=MagicMock(), response=mock_resp
            )

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = fake_get
            mock_client_cls.return_value = mock_client

            with pytest.raises(SocrataFetchError, match="HTTP 500"):
                await svc._fetch_socrata("test.json", {})

    @pytest.mark.asyncio
    async def test_fetch_adds_app_token_header_when_configured(self):
        """If SOCRATA_APP_TOKEN is set, the X-App-Token header should be sent."""
        svc = FMCSASocrataService()

        captured_headers: dict = {}

        async def fake_get(url, params, headers):
            captured_headers.update(headers)
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            resp.json.return_value = []
            return resp

        with patch.object(svc._settings, "SOCRATA_APP_TOKEN", "mytoken123"):
            with patch("httpx.AsyncClient") as mock_client_cls:
                mock_client = AsyncMock()
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=False)
                mock_client.get = fake_get
                mock_client_cls.return_value = mock_client

                await svc._fetch_socrata("test.json", {})

        assert captured_headers.get("X-App-Token") == "mytoken123"


# ---------------------------------------------------------------------------
# sync_inspections — DB tests
# ---------------------------------------------------------------------------


class TestSyncInspections:
    @pytest.mark.asyncio
    async def test_sync_inspections_inserts_new_records(self, db):
        """sync_inspections should insert new inspection records into the DB."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Test Carrier", usdot_number="1234567", driver_count=5, vehicle_count=5
        )
        await client.save(db)

        sms_data = [
            {
                "report_number": "INSP001",
                "insp_date": "20240315",
                "report_state": "TX",
                "insp_level_id": "1",
                "insp_level_description": "Full Inspection",
                "vin": "1hgcm82633a004352",
                "unit_make": "PETE",
                "unit_type_desc": "Truck-Tractor",
                "vehicle_oos_total": "0",
                "driver_oos_total": "0",
                "hazmat_placard_req": "N",
                "viol_total": "2",
                "vehicle_viol_total": "1",
                "driver_viol_total": "1",
                "oos_total": "0",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = [sms_data, []]  # SMS returns data, VIF empty
            result = await svc.sync_inspections(
                client_id=client.id, usdot="1234567", db=db
            )

        assert result["records_found"] == 1
        assert result["records_upserted"] == 1

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaInspection).where(FmcsaInspection.report_number == "INSP001")
        )
        insp = res.one_or_none()
        assert insp is not None
        assert insp.inspection_date == date(2024, 3, 15)
        assert insp.vin == "1HGC M82633A004352".replace(" ", "")
        assert insp.state == "TX"
        assert insp.total_violations_count == 2

    @pytest.mark.asyncio
    async def test_sync_inspections_merges_sms_and_vif(self, db):
        """When the same report_number appears in both datasets, SMS fields
        should win and the VIF inspection_id should be preserved."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Merge Carrier",
            usdot_number="9999991",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        sms_data = [
            {
                "report_number": "MERGE001",
                "insp_date": "20240101",
                "vin": "SMSVIN0000000001",
                "unit_make": "KENWORTH",
                "vehicle_oos_total": "0",
                "driver_oos_total": "0",
                "viol_total": "0",
                "vehicle_viol_total": "0",
                "driver_viol_total": "0",
                "oos_total": "0",
            }
        ]
        vif_data = [
            {
                "report_number": "MERGE001",
                "insp_date": "20240101",
                "inspection_id": "VIF-INSP-42",
                "vehicle_id_number": "VIFVIN0000000002",
                "vehicle_make": "FREIGHTLINER",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = [sms_data, vif_data]
            result = await svc.sync_inspections(
                client_id=client.id, usdot="9999991", db=db
            )

        assert result["records_found"] == 1
        assert result["records_upserted"] == 1

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaInspection).where(FmcsaInspection.report_number == "MERGE001")
        )
        insp = res.one_or_none()
        assert insp is not None
        # SMS VIN should win
        assert insp.vin == "SMSVIN0000000001"
        # VIF inspection_id should be preserved
        assert insp.fmcsa_inspection_id == "VIF-INSP-42"

    @pytest.mark.asyncio
    async def test_sync_inspections_updates_existing_record(self, db):
        """Calling sync_inspections a second time should update existing rows."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Update Carrier",
            usdot_number="7777771",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        first_data = [
            {
                "report_number": "UPD001",
                "insp_date": "20240101",
                "viol_total": "1",
                "vehicle_oos_total": "0",
                "driver_oos_total": "0",
                "vehicle_viol_total": "0",
                "driver_viol_total": "1",
                "oos_total": "0",
            }
        ]
        second_data = [
            {
                "report_number": "UPD001",
                "insp_date": "20240101",
                "viol_total": "3",
                "vehicle_oos_total": "1",
                "driver_oos_total": "0",
                "vehicle_viol_total": "2",
                "driver_viol_total": "1",
                "oos_total": "1",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = [first_data, []]
            await svc.sync_inspections(client_id=client.id, usdot="7777771", db=db)

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = [second_data, []]
            await svc.sync_inspections(client_id=client.id, usdot="7777771", db=db)

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaInspection).where(FmcsaInspection.report_number == "UPD001")
        )
        insp = res.one_or_none()
        assert insp is not None
        assert insp.total_violations_count == 3
        assert insp.oos_vehicle is True

    @pytest.mark.asyncio
    async def test_sync_inspections_skips_record_without_date(self, db):
        """Records with no parseable insp_date should be skipped gracefully."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Skip Carrier", usdot_number="5555551", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        bad_data = [
            {
                "report_number": "NODATE001",
                "insp_date": None,
                "viol_total": "0",
                "vehicle_oos_total": "0",
                "driver_oos_total": "0",
                "vehicle_viol_total": "0",
                "driver_viol_total": "0",
                "oos_total": "0",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = [bad_data, []]
            result = await svc.sync_inspections(
                client_id=client.id, usdot="5555551", db=db
            )

        # Records found = 1 (report_number exists), but upserted = 0 (no date)
        assert result["records_found"] == 1
        assert result["records_upserted"] == 0

    @pytest.mark.asyncio
    async def test_sync_inspections_writes_sync_log(self, db):
        """sync_inspections should create/update a FmcsaSyncLog entry."""
        from fleetmule_core.models.carrier import Carrier as Client
        from sqlmodel import select

        client = Client(
            name="Log Carrier", usdot_number="3333331", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = []
            await svc.sync_inspections(client_id=client.id, usdot="3333331", db=db)

        res = await db.exec(
            select(FmcsaSyncLog).where(
                FmcsaSyncLog.client_id == client.id,
                FmcsaSyncLog.data_type == FmcsaDataType.inspections,
            )
        )
        log = res.one_or_none()
        assert log is not None
        assert log.status == FmcsaSyncStatus.success


# ---------------------------------------------------------------------------
# sync_violations — DB tests
# ---------------------------------------------------------------------------


class TestSyncViolations:
    @pytest.mark.asyncio
    async def test_sync_violations_inserts_records(self, db):
        """sync_violations should fetch and store violation records."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Viol Carrier", usdot_number="2222221", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        insp = FmcsaInspection(
            client_id=client.id,
            carrier_usdot="2222221",
            report_number="VINSP001",
            inspection_date=date(2024, 1, 1),
            fmcsa_inspection_id="FMCSA-001",
        )
        await insp.save(db)

        viol_data = [
            {
                "inspection_id": "FMCSA-001",
                "part_no": "393",
                "part_no_section": "9A",
                "out_of_service_indicator": "Y",
                "insp_violation_category_id": "5",
            },
            {
                "inspection_id": "FMCSA-001",
                "part_no": "395",
                "part_no_section": "8",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "2",
            },
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = viol_data
            result = await svc.sync_violations(client_id=client.id, db=db)

        assert result["inspections_processed"] == 1
        assert result["violations_found"] == 2

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaViolation).where(FmcsaViolation.inspection_id == insp.id)
        )
        violations = res.all()
        assert len(violations) == 2

        codes = {v.violation_code for v in violations}
        assert "393.9A" in codes
        assert "395.8" in codes

    @pytest.mark.asyncio
    async def test_sync_violations_replaces_existing(self, db):
        """A second sync_violations call should delete old records and insert fresh ones."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Replace Carrier",
            usdot_number="4444441",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        insp = FmcsaInspection(
            client_id=client.id,
            carrier_usdot="4444441",
            report_number="REPLVINSP",
            inspection_date=date(2024, 2, 1),
            fmcsa_inspection_id="FMCSA-REPL",
        )
        await insp.save(db)

        first_violations = [
            {
                "inspection_id": "FMCSA-REPL",
                "part_no": "393",
                "part_no_section": "9A",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "5",
            },
        ]
        second_violations = [
            {
                "inspection_id": "FMCSA-REPL",
                "part_no": "396",
                "part_no_section": "17D",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "5",
            },
            {
                "inspection_id": "FMCSA-REPL",
                "part_no": "396",
                "part_no_section": "3A1",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "5",
            },
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = first_violations
            await svc.sync_violations(client_id=client.id, db=db)

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = second_violations
            result = await svc.sync_violations(client_id=client.id, db=db)

        assert result["violations_found"] == 2

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaViolation).where(FmcsaViolation.inspection_id == insp.id)
        )
        violations = res.all()
        assert len(violations) == 2
        codes = {v.violation_code for v in violations}
        assert "393.9A" not in codes  # old one gone
        assert "396.17D" in codes

    @pytest.mark.asyncio
    async def test_sync_violations_skips_inspection_without_fmcsa_id(self, db):
        """Inspections without fmcsa_inspection_id should not trigger API calls."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="NoID Carrier", usdot_number="6666661", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        insp = FmcsaInspection(
            client_id=client.id,
            carrier_usdot="6666661",
            report_number="NOID001",
            inspection_date=date(2024, 3, 1),
            fmcsa_inspection_id=None,
        )
        await insp.save(db)

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            result = await svc.sync_violations(client_id=client.id, db=db)
            mock_fetch.assert_not_called()

        assert result["inspections_processed"] == 0
        assert result["violations_found"] == 0

    @pytest.mark.asyncio
    async def test_sync_violations_maps_violation_type_correctly(self, db):
        """Driver CFR parts should map to ViolationType.driver."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Type Carrier", usdot_number="8888881", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        insp = FmcsaInspection(
            client_id=client.id,
            carrier_usdot="8888881",
            report_number="TYPEINSP",
            inspection_date=date(2024, 4, 1),
            fmcsa_inspection_id="FMCSA-TYPE",
        )
        await insp.save(db)

        viol_data = [
            {
                "inspection_id": "FMCSA-TYPE",
                "part_no": "391",
                "part_no_section": "11B3",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "3",
            },
            {
                "inspection_id": "FMCSA-TYPE",
                "part_no": "393",
                "part_no_section": "9A",
                "out_of_service_indicator": "N",
                "insp_violation_category_id": "5",
            },
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = viol_data
            await svc.sync_violations(client_id=client.id, db=db)

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaViolation).where(FmcsaViolation.inspection_id == insp.id)
        )
        violations = res.all()
        by_code = {v.violation_code: v for v in violations}

        assert by_code["391.11B3"].violation_type == ViolationType.driver
        assert by_code["393.9A"].violation_type == ViolationType.vehicle


# ---------------------------------------------------------------------------
# sync_crashes — DB tests
# ---------------------------------------------------------------------------


class TestSyncCrashes:
    @pytest.mark.asyncio
    async def test_sync_crashes_inserts_new_records(self, db):
        """sync_crashes should insert new crash records."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Crash Carrier",
            usdot_number="1111112",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        crash_data = [
            {
                "report_number": "CRASH001",
                "report_date": "20240601",
                "report_state": "CA",
                "fatalities": "1",
                "injuries": "2",
                "tow_away": "Y",
                "hazmat_released": "N",
                "vehicle_id_number": "crashvin00000001",
                "vehicle_make": "VOLVO",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = crash_data
            result = await svc.sync_crashes(client_id=client.id, usdot="1111112", db=db)

        assert result["records_found"] == 1
        assert result["records_upserted"] == 1

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaCrash).where(FmcsaCrash.report_number == "CRASH001")
        )
        crash = res.one_or_none()
        assert crash is not None
        assert crash.crash_date == date(2024, 6, 1)
        assert crash.fatalities == 1
        assert crash.injuries == 2
        assert crash.tow_away is True
        assert crash.hazmat_released is False
        assert crash.vehicle_vin == "CRASHVIN00000001"

    @pytest.mark.asyncio
    async def test_sync_crashes_updates_existing_record(self, db):
        """sync_crashes should update an existing crash on second sync."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="CrashUpdate Carrier",
            usdot_number="2222212",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        first_data = [
            {
                "report_number": "CRSHUPD001",
                "report_date": "20240101",
                "fatalities": "0",
                "injuries": "1",
                "tow_away": "N",
                "hazmat_released": "N",
            }
        ]
        second_data = [
            {
                "report_number": "CRSHUPD001",
                "report_date": "20240101",
                "fatalities": "1",
                "injuries": "3",
                "tow_away": "Y",
                "hazmat_released": "N",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = first_data
            await svc.sync_crashes(client_id=client.id, usdot="2222212", db=db)

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = second_data
            await svc.sync_crashes(client_id=client.id, usdot="2222212", db=db)

        from sqlmodel import select

        res = await db.exec(
            select(FmcsaCrash).where(FmcsaCrash.report_number == "CRSHUPD001")
        )
        crash = res.one_or_none()
        assert crash is not None
        assert crash.fatalities == 1
        assert crash.tow_away is True

    @pytest.mark.asyncio
    async def test_sync_crashes_skips_record_without_date(self, db):
        """Crash records without a parseable date are skipped."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="NoDate Carrier",
            usdot_number="3333312",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        bad_data = [
            {
                "report_number": "NODATE001",
                "report_date": None,
                "fatalities": "0",
                "injuries": "0",
                "tow_away": "N",
                "hazmat_released": "N",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = bad_data
            result = await svc.sync_crashes(client_id=client.id, usdot="3333312", db=db)

        assert result["records_found"] == 1
        assert result["records_upserted"] == 0

    @pytest.mark.asyncio
    async def test_sync_crashes_skips_record_without_report_number(self, db):
        """Crash records without a report_number are skipped."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="NoRN Carrier", usdot_number="4444412", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        bad_data = [
            {
                "report_number": None,
                "report_date": "20240101",
                "fatalities": "0",
                "injuries": "0",
                "tow_away": "N",
                "hazmat_released": "N",
            }
        ]

        svc = FMCSASocrataService()

        with patch.object(svc, "_fetch_socrata", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = bad_data
            result = await svc.sync_crashes(client_id=client.id, usdot="4444412", db=db)

        assert result["records_found"] == 1
        assert result["records_upserted"] == 0


# ---------------------------------------------------------------------------
# sync_all — orchestration tests
# ---------------------------------------------------------------------------


class TestSyncAll:
    @pytest.mark.asyncio
    async def test_sync_all_returns_combined_result(self, db):
        """sync_all should call all three sub-syncs and combine results."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="All Carrier", usdot_number="5555512", driver_count=1, vehicle_count=1
        )
        await client.save(db)

        svc = FMCSASocrataService()

        with (
            patch.object(svc, "sync_inspections", new_callable=AsyncMock) as mock_insp,
            patch.object(svc, "sync_violations", new_callable=AsyncMock) as mock_viol,
            patch.object(svc, "sync_crashes", new_callable=AsyncMock) as mock_crash,
        ):
            mock_insp.return_value = {"records_found": 5, "records_upserted": 5}
            mock_viol.return_value = {
                "inspections_processed": 5,
                "violations_found": 12,
            }
            mock_crash.return_value = {"records_found": 2, "records_upserted": 2}

            result = await svc.sync_all(client_id=client.id, usdot="5555512", db=db)

        assert result["inspections"]["records_found"] == 5
        assert result["violations"]["violations_found"] == 12
        assert result["crashes"]["records_found"] == 2

        mock_insp.assert_awaited_once()
        mock_viol.assert_awaited_once()
        mock_crash.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_sync_all_continues_after_inspections_error(self, db):
        """If sync_inspections fails, sync_violations and sync_crashes still run."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Partial Carrier",
            usdot_number="6666612",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        svc = FMCSASocrataService()

        with (
            patch.object(svc, "sync_inspections", new_callable=AsyncMock) as mock_insp,
            patch.object(svc, "sync_violations", new_callable=AsyncMock) as mock_viol,
            patch.object(svc, "sync_crashes", new_callable=AsyncMock) as mock_crash,
        ):
            mock_insp.side_effect = RuntimeError("API down")
            mock_viol.return_value = {"inspections_processed": 0, "violations_found": 0}
            mock_crash.return_value = {"records_found": 1, "records_upserted": 1}

            result = await svc.sync_all(client_id=client.id, usdot="6666612", db=db)

        assert "error" in result["inspections"]
        assert result["violations"]["violations_found"] == 0
        assert result["crashes"]["records_found"] == 1


# ---------------------------------------------------------------------------
# get_sync_status — DB test
# ---------------------------------------------------------------------------


class TestGetSyncStatus:
    @pytest.mark.asyncio
    async def test_get_sync_status_returns_log_entries(self, db):
        """get_sync_status should return serialized FmcsaSyncLog entries."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Status Carrier",
            usdot_number="7777712",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        log = FmcsaSyncLog(
            client_id=client.id,
            data_type=FmcsaDataType.inspections,
            last_synced_at=datetime(2025, 1, 1, 12, 0, 0),
            record_count=42,
            status=FmcsaSyncStatus.success,
            error_message=None,
        )
        await log.save(db)

        svc = FMCSASocrataService()
        statuses = await svc.get_sync_status(client_id=client.id, db=db)

        assert len(statuses) == 1
        entry = statuses[0]
        assert entry["data_type"] == "inspections"
        assert entry["record_count"] == 42
        assert entry["status"] == "success"
        assert entry["error_message"] is None
        assert "2025-01-01" in entry["last_synced_at"]

    @pytest.mark.asyncio
    async def test_get_sync_status_returns_empty_for_no_logs(self, db):
        """get_sync_status returns empty list when no logs exist."""
        from fleetmule_core.models.carrier import Carrier as Client

        client = Client(
            name="Empty Carrier",
            usdot_number="8888812",
            driver_count=1,
            vehicle_count=1,
        )
        await client.save(db)

        svc = FMCSASocrataService()
        statuses = await svc.get_sync_status(client_id=client.id, db=db)
        assert statuses == []
