"""What ``PATCH /public/apply/{token}/consents`` may and may not do (ENG-1111).

"Consents submitted" tells the recruiter the forms are signed, notifies the
hiring team and can advance the candidate's stage, so it has to mean a
signature and the consents the screening orders wait on. A consent once given
stays given.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    Driver,
    DriverStatus,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_NOTIFY = "fleetmule_core.services.notification_service.notify_consents_completed"

_SIGNED = {
    "fcra_consent": True,
    "psp_consent": True,
    "drug_alcohol_consent": True,
    "signature_name": "Casey Driver",
}


async def _candidate(db: AsyncSession, *, usdot: str) -> Driver:
    carrier = Client(
        name=f"Consent Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name="Casey",
        last_name="Driver",
        status=DriverStatus.lead,
        application_status=ApplicationStatus.in_progress,
        application_consent_status=ApplicationConsentStatus.link_sent,
        application_consent_last_sent_at=datetime.now(UTC).replace(tzinfo=None)
        - timedelta(hours=1),
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


def _url(driver: Driver) -> str:
    return f"/api/v1/public/apply/{driver.application_token}/consents"


class TestConsentsSubmittedMeansSigned:
    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"phone": "6055550100"},
            {"signature_name": "Casey Driver"},
            {"fcra_consent": True, "psp_consent": True, "drug_alcohol_consent": True},
            {**_SIGNED, "drug_alcohol_consent": False},
            {**_SIGNED, "signature_name": "   "},
        ],
        ids=[
            "empty",
            "phone only",
            "signature only",
            "consents unsigned",
            "one screening consent refused",
            "blank signature",
        ],
    )
    async def test_an_incomplete_request_is_not_a_submission(
        self, client: AsyncClient, db: AsyncSession, body: dict
    ):
        driver = await _candidate(db, usdot="7710001")

        with patch(_NOTIFY, new_callable=AsyncMock) as notify:
            response = await client.patch(_url(driver), json=body)

        assert response.status_code == 200, response.text
        notify.assert_not_awaited()
        await db.refresh(driver)
        assert driver.application_consent_status == ApplicationConsentStatus.link_sent
        assert driver.status == DriverStatus.lead

    async def test_signed_consents_are_submitted_and_announced_once(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _candidate(db, usdot="7710002")

        with patch(_NOTIFY, new_callable=AsyncMock) as notify:
            first = await client.patch(_url(driver), json=_SIGNED)
            again = await client.patch(_url(driver), json=_SIGNED)

        assert first.status_code == again.status_code == 200
        notify.assert_awaited_once()
        await db.refresh(driver)
        assert driver.application_consent_status == ApplicationConsentStatus.submitted

    async def test_consents_given_across_two_requests_are_submitted_on_the_second(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _candidate(db, usdot="7710003")

        with patch(_NOTIFY, new_callable=AsyncMock) as notify:
            await client.patch(
                _url(driver), json={"fcra_consent": True, "psp_consent": True}
            )
            await db.refresh(driver)
            assert (
                driver.application_consent_status == ApplicationConsentStatus.link_sent
            )
            await client.patch(
                _url(driver),
                json={"drug_alcohol_consent": True, "signature_name": "Casey Driver"},
            )

        notify.assert_awaited_once()
        await db.refresh(driver)
        assert driver.application_consent_status == ApplicationConsentStatus.submitted


class TestAConsentGivenStaysGiven:
    @pytest.mark.parametrize("retraction", [None, False], ids=["null", "false"])
    async def test_a_signed_consent_cannot_be_cleared(
        self, client: AsyncClient, db: AsyncSession, retraction: bool | None
    ):
        driver = await _candidate(db, usdot="7710004")
        with patch(_NOTIFY, new_callable=AsyncMock):
            await client.patch(_url(driver), json=_SIGNED)

            response = await client.patch(
                _url(driver),
                json={
                    "fcra_consent": retraction,
                    "psp_consent": retraction,
                    "signature_name": None,
                },
            )

        assert response.status_code == 200, response.text
        assert response.json()["fcra_consent"] is True
        assert response.json()["psp_consent"] is True
        assert response.json()["signature_name"] == "Casey Driver"
        app = await driver.get_application(db)
        await db.refresh(app)
        assert app.fcra_consent is True
        assert app.psp_consent is True
        assert app.signature_name == "Casey Driver"


class TestTheCopyGoesToAnEmailAddress:
    @pytest.mark.parametrize(
        "address", ["not-an-address", "a@b", "https://evil.example/collect"]
    )
    async def test_anything_else_is_refused_before_it_is_signed(
        self, client: AsyncClient, db: AsyncSession, address: str
    ):
        driver = await _candidate(db, usdot="7710005")

        response = await client.patch(
            _url(driver), json={**_SIGNED, "send_copy_email": address}
        )

        assert response.status_code == 422
        await db.refresh(driver)
        assert driver.application_consent_status == ApplicationConsentStatus.link_sent

    async def test_a_blank_address_means_no_copy(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _candidate(db, usdot="7710006")

        with patch(_NOTIFY, new_callable=AsyncMock):
            response = await client.patch(
                _url(driver), json={**_SIGNED, "send_copy_email": "  "}
            )

        assert response.status_code == 200, response.text


class TestAWithdrawnConsentRequestIsClosed:
    """ENG-1114: withdrawing has to stop the link, not only relabel it."""

    @pytest.mark.parametrize(
        ("method", "suffix", "kwargs"),
        [
            ("get", "", {}),
            ("get", "/values", {}),
            ("patch", "", {"json": _SIGNED}),
        ],
        ids=["GET consents", "GET values", "PATCH consents"],
    )
    async def test_the_link_answers_410_and_nothing_is_signed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        method: str,
        suffix: str,
        kwargs: dict,
    ):
        driver = await _candidate(db, usdot="7710007")
        driver.application_consent_status = ApplicationConsentStatus.withdrawn
        await driver.save(db)

        with patch(_NOTIFY, new_callable=AsyncMock) as notify:
            response = await client.request(method, _url(driver) + suffix, **kwargs)

        assert response.status_code == 410, response.text
        assert "withdrawn" in response.json()["detail"]
        notify.assert_not_awaited()
        await db.refresh(driver)
        assert driver.application_consent_status == ApplicationConsentStatus.withdrawn
        app = await driver.get_application(db)
        assert app.fcra_consent is not True
        assert app.signature_name is None
