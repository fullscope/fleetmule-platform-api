"""Integration tests — PSP Branch 2 Step 5: submit gate on sign."""

from __future__ import annotations

from unittest.mock import patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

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

_SIGN_BODY = {
    "signer_name": "Test Driver",
    "signature_data": "data:image/png;base64,abc",
}


async def _make_driver_with_app(
    db: AsyncSession,
    *,
    usdot: str,
    psp_raw: dict | None = None,
) -> Driver:
    carrier = Client(
        name=f"Submit Gate Carrier {usdot}",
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


def _complete_app_patch():
    return patch(
        "fleetmule_core.models.driver_application.DriverApplication.get_progress",
        return_value=(100, [], []),
    )


class TestPspEmploymentSubmitGate:
    async def test_sign_allowed_when_no_psp_employers(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="B2500001", psp_raw=None)
        token = driver.application_token

        with _complete_app_patch():
            resp = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=_SIGN_BODY,
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.submitted

    async def test_sign_blocked_when_psp_employers_missing_from_application(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2500002", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        with _complete_app_patch():
            resp = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=_SIGN_BODY,
            )

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert "psp_employment" in detail
        assert detail["psp_employment"]["matches"] is False
        assert (
            len(detail["psp_employment"]["mismatches"]["missing_from_application"]) == 2
        )

        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.in_progress

    async def test_sign_allowed_when_extra_application_employer(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2500003", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        for dot, name in (
            ("91569", "VARIETY WHOLESALERS INC"),
            ("3241045", "TRANS-XTEND LOGISTICS LLC"),
        ):
            await client.post(
                f"/api/v1/public/apply/{token}/application/employment",
                json={"employer_name": name, "employer_dot": dot},
            )
        await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "Extra Carrier", "employer_dot": "8888888"},
        )

        with _complete_app_patch():
            resp = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=_SIGN_BODY,
            )

        assert resp.status_code == 200
        detail = resp.json()
        assert "psp_employment" not in detail

        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.submitted

    async def test_sign_allowed_when_employers_match_psp(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2500004", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        for dot, name in (
            ("91569", "VARIETY WHOLESALERS INC"),
            ("3241045", "TRANS-XTEND LOGISTICS LLC"),
        ):
            await client.post(
                f"/api/v1/public/apply/{token}/application/employment",
                json={"employer_name": name, "employer_dot": dot},
            )

        with _complete_app_patch():
            resp = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=_SIGN_BODY,
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.submitted

    async def test_incomplete_application_still_blocked_before_psp_gate(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(
            db, usdot="B2500005", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token

        resp = await client.post(
            f"/api/v1/public/apply/{token}/sign",
            json=_SIGN_BODY,
        )

        assert resp.status_code == 422
        assert "Application incomplete" in resp.json()["detail"]

        result = await db.exec(select(Driver).where(Driver.id == driver.id))
        refreshed = result.one()
        assert refreshed.application_status == ApplicationStatus.in_progress

    async def test_sign_blocked_when_psp_entry_missing_dates(
        self, client: AsyncClient, db: AsyncSession
    ):
        from fleetmule_core.models.driver_application import EmploymentHistory

        driver = await _make_driver_with_app(
            db, usdot="B2500006", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token
        app = await driver.get_application(db)

        for dot, name in (
            ("91569", "VARIETY WHOLESALERS INC"),
            ("3241045", "TRANS-XTEND LOGISTICS LLC"),
        ):
            entry = EmploymentHistory(
                driver_application_id=app.id,
                employer_name=name,
                employer_dot=dot,
                employer_city="Raleigh",
                employer_state="NC",
                source="psp",
                start_date=None,
                end_date=None,
            )
            await entry.save(db)

        with _complete_app_patch():
            resp = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=_SIGN_BODY,
            )

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert len(detail["psp_employment"]["incomplete_psp_entries"]) == 2

        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.in_progress

    async def test_sign_allowed_when_psp_entries_have_dates(
        self, client: AsyncClient, db: AsyncSession
    ):
        from datetime import date

        from fleetmule_core.models.driver_application import EmploymentHistory

        driver = await _make_driver_with_app(
            db, usdot="B2500007", psp_raw=_RAW_WITH_INSPECTIONS
        )
        token = driver.application_token
        app = await driver.get_application(db)

        for dot, name in (
            ("91569", "VARIETY WHOLESALERS INC"),
            ("3241045", "TRANS-XTEND LOGISTICS LLC"),
        ):
            entry = EmploymentHistory(
                driver_application_id=app.id,
                employer_name=name,
                employer_dot=dot,
                employer_city="Raleigh",
                employer_state="NC",
                source="psp",
                start_date=date(2022, 1, 1),
                end_date=date(2023, 1, 1),
            )
            await entry.save(db)

        with _complete_app_patch():
            resp = await client.post(
                f"/api/v1/public/apply/{token}/sign",
                json=_SIGN_BODY,
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.submitted
