"""
Integration tests verifying that the public consents endpoints expose and
persist the driver's phone number alongside SMS consent.

Covers:
  - GET /apply/{token}/consents/values includes ``phone`` key (None when no app).
  - GET /apply/{token}/consents/values returns ``app.phone`` when an application exists.
  - PATCH /apply/{token}/consents with ``phone`` persists it to DriverApplication.phone.
  - PATCH /apply/{token}/consents response includes the ``phone`` key.
"""

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def _naive_utc_now() -> datetime:
    """Return the current UTC time as a naive datetime (SQLite-safe)."""
    return datetime.now(UTC).replace(tzinfo=None)


async def _make_driver_with_app(
    db: AsyncSession,
    *,
    usdot: str,
    phone: str | None = None,
) -> Driver:
    """Create a Carrier + Driver with an active consent token and a DriverApplication row.

    ``application_consent_last_sent_at`` is set so the consent endpoints pass
    their 404 gate.  ``phone`` is written directly on the DriverApplication so
    tests can assert round-trip behaviour without going through a separate
    application-data endpoint.
    """
    carrier = Client(
        name=f"Phone Test Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Phone",
        last_name="Test",
        application_status=ApplicationStatus.in_progress,
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)

    # Trigger DriverApplication row creation.
    app = await driver.get_application(db)
    if phone is not None:
        app.phone = phone
        await app.save(db)

    return driver


async def _make_driver_no_app(db: AsyncSession, *, usdot: str) -> Driver:
    """Create a Driver with consent link sent but without a DriverApplication row."""
    carrier = Client(
        name=f"No App Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="No",
        last_name="App",
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)
    # Deliberately do NOT call driver.get_application() so no DriverApplication row exists.
    return driver


class TestGetConsentValuesPhone:
    """GET /apply/{token}/consents/values — phone field contract."""

    async def test_get_consent_values_returns_phone_null_when_no_app(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When no DriverApplication exists the response must include ``phone: null``."""
        driver = await _make_driver_no_app(db, usdot="6660001")
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert "phone" in data
        assert data["phone"] is None

    async def test_get_consent_values_returns_phone_null_when_app_has_no_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When DriverApplication exists but phone is NULL, response returns ``phone: null``."""
        driver = await _make_driver_with_app(db, usdot="6660002", phone=None)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert "phone" in data
        assert data["phone"] is None

    async def test_get_consent_values_returns_phone_when_app_has_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When DriverApplication.phone is set, GET returns that value under ``phone``."""
        driver = await _make_driver_with_app(
            db, usdot="6660003", phone="+15551234567"
        )
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["phone"] == "+15551234567"


class TestPatchConsentsPhone:
    """PATCH /apply/{token}/consents — phone field contract."""

    async def test_patch_consents_persists_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """PATCH with ``phone`` persists the value to DriverApplication.phone."""
        driver = await _make_driver_with_app(db, usdot="6660004")

        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"phone": "+15559876543"},
        )
        assert response.status_code == 200

        # Reload the application and assert the phone was persisted.
        app = await driver.get_application(db)
        assert app is not None
        await db.refresh(app)
        assert app.phone == "+15559876543"

    async def test_patch_consents_response_includes_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """PATCH response dict must include the ``phone`` key after update."""
        driver = await _make_driver_with_app(db, usdot="6660005")

        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"phone": "+15550001111"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "phone" in data
        assert data["phone"] == "+15550001111"

    async def test_patch_consents_phone_does_not_interfere_with_consent_fields(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Submitting phone alongside consent fields works; consent irrevocability is intact."""
        driver = await _make_driver_with_app(db, usdot="6660006")

        # First submission: set sms_consent=True.
        r1 = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"sms_consent": True, "phone": "+15552223333"},
        )
        assert r1.status_code == 200
        assert r1.json()["sms_consent"] is True
        assert r1.json()["phone"] == "+15552223333"

        # Second submission: attempt to revoke sms_consent — must stay True (irrevocable).
        # Also update phone to a new value (phone IS revocable).
        r2 = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"sms_consent": False, "phone": "+15554445555"},
        )
        assert r2.status_code == 200
        assert r2.json()["sms_consent"] is True  # irrevocable — stays True
        assert r2.json()["phone"] == "+15554445555"  # phone can be updated

    async def test_patch_consents_without_phone_does_not_clear_existing_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When PATCH body omits ``phone``, the existing app.phone is not cleared."""
        driver = await _make_driver_with_app(
            db, usdot="6660007", phone="+15556667777"
        )

        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"sms_consent": True},
        )
        assert response.status_code == 200

        app = await driver.get_application(db)
        assert app is not None
        await db.refresh(app)
        # Phone was set before the PATCH and the PATCH did not include phone — must be unchanged.
        assert app.phone == "+15556667777"
