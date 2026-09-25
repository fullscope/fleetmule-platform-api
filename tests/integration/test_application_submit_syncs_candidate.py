"""POST /api/v1/public/apply/{token}/sign mirrors the application onto the Driver.

ENG-768: an applicant's license data lived only on ``DriverApplication``, so
the application review screen showed the issuing state while Edit Candidate
still showed its empty placeholder — and the screening orders that read the
``Driver`` row refused to start for want of a state that had been collected.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_SIGN_PAYLOAD = {"signer_name": "Tynisha Rivers"}


def _complete_app_patch():
    return patch(
        "fleetmule_core.models.driver_application.DriverApplication.get_progress",
        return_value=(100, [], []),
    )


async def _make_candidate(db: AsyncSession, *, usdot: str, **driver_kwargs) -> Driver:
    carrier = Client(
        name=f"Submit Sync Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Tynisha",
        last_name="Rivers",
        application_status=ApplicationStatus.in_progress,
        **driver_kwargs,
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


class TestApplicationSubmitSyncsCandidate:
    async def test_submit_backfills_the_candidate_license_fields(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_candidate(db, usdot="B7680001")
        app_obj = await driver.get_application(db)
        # The apply form collects the issuing state as free text.
        app_obj.license_state = "Arkansas"
        app_obj.license_number = "921012726"
        app_obj.license_class = "A"
        app_obj.license_expiration = date(2028, 7, 29)
        app_obj.date_of_birth = date(1988, 7, 29)
        await app_obj.save(db)

        with _complete_app_patch():
            response = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/sign",
                json=_SIGN_PAYLOAD,
            )

        assert response.status_code == 200

        await db.refresh(driver)
        assert driver.license_state == "AR"
        assert driver.license_number == "921012726"
        assert driver.license_class == "A"
        # Compared as a date: the test DB is SQLite, which has no timestamptz
        # and hands the value back naive. The aware-datetime shape written to
        # the column is pinned by the fleetmule-core unit test.
        assert driver.license_expiry.date() == date(2028, 7, 29)
        assert driver.date_of_birth == date(1988, 7, 29)

    async def test_submit_does_not_overwrite_a_recruiters_own_entry(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_candidate(
            db,
            usdot="B7680002",
            license_state="TX",
            license_number="RECRUITER-1",
        )
        app_obj = await driver.get_application(db)
        app_obj.license_state = "AR"
        app_obj.license_number = "921012726"
        await app_obj.save(db)

        with _complete_app_patch():
            response = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/sign",
                json=_SIGN_PAYLOAD,
            )

        assert response.status_code == 200

        await db.refresh(driver)
        assert driver.license_state == "TX"
        assert driver.license_number == "RECRUITER-1"

    async def test_submit_still_succeeds_when_the_application_has_no_license(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_candidate(db, usdot="B7680003")

        with _complete_app_patch():
            response = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/sign",
                json=_SIGN_PAYLOAD,
            )

        assert response.status_code == 200

        await db.refresh(driver)
        assert driver.application_status == ApplicationStatus.submitted
        assert driver.license_state is None
