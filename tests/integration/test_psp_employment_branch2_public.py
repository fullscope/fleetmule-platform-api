"""Integration tests — PSP Branch 2 Step 4: public apply API."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from fleetmule_core.schemas.research import CarrierDossier
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_RAW_WITH_INSPECTIONS = {
    "driverInformationResponse": {
        "driverRecord": {
            "inspectionRecords": [
                {
                    "usdotNumber": "91569",
                    "carrierName": "VARIETY WHOLESALERS INC",
                    "inspectionDate": "05172023",
                },
                {
                    "usdotNumber": "3241045",
                    "carrierName": "TRANS-XTEND LOGISTICS LLC",
                    "inspectionDate": "03112026",
                },
            ],
        },
    },
}


async def _make_driver_with_app(
    db: AsyncSession,
    *,
    usdot: str,
    psp_raw: dict | None = None,
) -> Driver:
    carrier = Client(
        name=f"Branch2 Public Carrier {usdot}",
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
        psp_raw_response=psp_raw,
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


class TestPspEmploymentPublicStatus:
    async def test_no_psp_data_returns_matches_null(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="B2400001", psp_raw=None)
        token = driver.application_token

        resp = await client.get(f"/api/v1/public/apply/{token}/application")
        assert resp.status_code == 200
        psp = resp.json()["psp_employment"]
        assert psp["available"] is False
        assert psp["matches"] is None

    async def test_psp_employers_without_app_rows_reports_mismatch(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2400002", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        resp = await client.get(f"/api/v1/public/apply/{token}/application")
        assert resp.status_code == 200
        psp = resp.json()["psp_employment"]
        assert psp["available"] is True
        assert psp["matches"] is False
        missing = psp["mismatches"]["missing_from_application"]
        assert len(missing) == 2
        dots = {m["dot"] for m in missing}
        assert dots == {"91569", "3241045"}

    async def test_matching_employers_by_dot_reports_match(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2400003", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        for dot, name in (
            ("91569", "VARIETY WHOLESALERS INC"),
            ("3241045", "TRANS-XTEND LOGISTICS LLC"),
        ):
            r = await client.post(
                f"/api/v1/public/apply/{token}/application/employment",
                json={"employer_name": name, "employer_dot": dot},
            )
            assert r.status_code == 200

        resp = await client.get(f"/api/v1/public/apply/{token}/application")
        psp = resp.json()["psp_employment"]
        assert psp["available"] is True
        assert psp["matches"] is True
        assert psp["mismatches"]["missing_from_application"] == []
        assert psp["mismatches"]["extra_on_application"] == []

    async def test_extra_application_employer_allowed_when_psp_covered(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2400004", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "VARIETY WHOLESALERS INC",
                "employer_dot": "91569",
            },
        )
        await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "TRANS-XTEND LOGISTICS LLC",
                "employer_dot": "3241045",
            },
        )
        await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "Unrelated Carrier", "employer_dot": "9999999"},
        )

        resp = await client.get(f"/api/v1/public/apply/{token}/application")
        psp = resp.json()["psp_employment"]
        assert psp["available"] is True
        assert psp["matches"] is True
        assert psp["mismatches"]["missing_from_application"] == []
        assert len(psp["mismatches"]["extra_on_application"]) == 1
        assert psp["mismatches"]["extra_on_application"][0]["employer_dot"] == "9999999"

    async def test_incomplete_psp_entries_reported_in_status(
        self, client: AsyncClient, db: AsyncSession
    ):
        from fleetmule_core.models.driver_application import EmploymentHistory

        driver = await _make_driver_with_app(
            db, usdot="B2400006", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token
        app = await driver.get_application(db)

        entry = EmploymentHistory(
            driver_application_id=app.id,
            employer_name="VARIETY WHOLESALERS INC",
            employer_dot="91569",
            employer_city="Raleigh",
            employer_state="NC",
            source="psp",
        )
        await entry.save(db)

        resp = await client.get(f"/api/v1/public/apply/{token}/application")
        psp = resp.json()["psp_employment"]
        assert len(psp["incomplete_psp_entries"]) == 1
        assert psp["incomplete_psp_entries"][0]["missing_start_date"] is True
        assert psp["incomplete_psp_entries"][0]["missing_end_date"] is True


class TestPspEmploymentFromPspEndpoint:
    async def test_from_psp_creates_employment_rows(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2400005", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        mock_fmcsa = AsyncMock()
        mock_fmcsa.get_carrier_by_dot = AsyncMock(
            return_value=CarrierDossier(
                legal_name="VARIETY WHOLESALERS INC",
                phone="555-0100",
                city="Raleigh",
                state="NC",
            )
        )

        with patch(
            "fleetmule_core.integrations.fmcsa.fmcsa_service.get_fmcsa_service",
            return_value=mock_fmcsa,
        ):
            resp = await client.post(
                f"/api/v1/public/apply/{token}/application/employment/from-psp"
            )

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["employment_history"]) == 2
        assert all(e["source"] == "psp" for e in body["employment_history"])
        assert all(e["start_date"] is None for e in body["employment_history"])
        psp = body["psp_employment"]
        assert psp["available"] is True
        assert psp["matches"] is True

    async def test_from_psp_is_idempotent(self, client: AsyncClient, db: AsyncSession):
        driver = await _make_driver_with_app(
            db, usdot="B2400006", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        mock_fmcsa = AsyncMock()
        mock_fmcsa.get_carrier_by_dot = AsyncMock(return_value=None)

        with patch(
            "fleetmule_core.integrations.fmcsa.fmcsa_service.get_fmcsa_service",
            return_value=mock_fmcsa,
        ):
            first = await client.post(
                f"/api/v1/public/apply/{token}/application/employment/from-psp"
            )
            second = await client.post(
                f"/api/v1/public/apply/{token}/application/employment/from-psp"
            )

        assert first.status_code == 200
        assert second.status_code == 200
        assert len(first.json()["employment_history"]) == 2
        assert len(second.json()["employment_history"]) == 2
