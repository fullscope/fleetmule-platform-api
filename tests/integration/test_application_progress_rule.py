"""One rule for the application percentage a recruiter sees (ENG-1112)."""

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.application_progress import persist_progress


async def _candidate(db: AsyncSession, *, usdot: str, **fields) -> Driver:
    carrier = Client(
        name=f"Progress Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name="Pat",
        last_name="Progress",
        application_consent_last_sent_at=datetime.now(UTC).replace(tzinfo=None)
        - timedelta(hours=1),
        **fields,
    )
    await driver.save(db)
    return driver


class TestProgressIsRecalculatedByOneRule:
    async def test_signing_emailed_consents_keeps_the_portals_number(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A driver at 80% on the portal used to drop to the carrier copy's."""
        driver = await _candidate(
            db,
            usdot="7720001",
            application_status=ApplicationStatus.in_progress,
            application_progress=80,
            portal_progress={"progress": 80, "sections": {}},
        )

        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"fcra_consent": True},
        )

        assert response.status_code == 200, response.text
        await db.refresh(driver)
        assert driver.application_progress == 80

    async def test_a_submitted_application_does_not_go_back_down(
        self, db: AsyncSession
    ):
        """Submitted on the portal at 100; the carrier's copy reads short."""
        driver = await _candidate(
            db,
            usdot="7720002",
            application_status=ApplicationStatus.submitted,
            application_progress=100,
        )
        app = await driver.get_application(db)
        assert app.get_progress()[0] < 100

        await persist_progress(driver, app, db)

        await db.refresh(driver)
        assert driver.application_progress == 100

    async def test_an_application_in_progress_follows_the_carriers_copy(
        self, db: AsyncSession
    ):
        driver = await _candidate(
            db,
            usdot="7720003",
            application_status=ApplicationStatus.in_progress,
            application_progress=95,
        )
        app = await driver.get_application(db)
        expected = app.get_progress()[0]

        await persist_progress(driver, app, db)

        await db.refresh(driver)
        assert driver.application_progress == expected < 95
