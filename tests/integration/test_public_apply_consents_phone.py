"""
Integration tests verifying that the public consents endpoints expose and
persist the driver's phone number alongside SMS consent.

Covers:
  - GET /apply/{token}/consents/values includes ``phone`` key (None when no app
    and driver.phone is also None).
  - GET /apply/{token}/consents/values falls back to ``driver.phone`` when
    ``app.phone`` is null/unset.
  - GET /apply/{token}/consents/values prefers ``driver.phone`` when both are set
    and differ (driver.phone is the SMS source of truth).
  - GET /apply/{token}/consents/values returns ``driver.phone`` when no
    DriverApplication row exists.
  - PATCH /apply/{token}/consents with ``phone`` persists it to BOTH
    DriverApplication.phone AND Driver.phone.
  - PATCH with an empty-string phone does NOT wipe an existing phone.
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
    app_phone: str | None = None,
    driver_phone: str | None = None,
) -> Driver:
    """Create a Carrier + Driver with an active consent token and a DriverApplication row.

    ``application_consent_last_sent_at`` is set so the consent endpoints pass
    their 404 gate.  ``app_phone`` is written on DriverApplication.phone;
    ``driver_phone`` is written on Driver.phone — allowing tests to exercise
    the fallback logic independently.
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
        phone=driver_phone,
    )
    await driver.save(db)

    # Trigger DriverApplication row creation.
    app = await driver.get_application(db)
    if app_phone is not None:
        app.phone = app_phone
        await app.save(db)

    return driver


async def _make_driver_no_app(
    db: AsyncSession, *, usdot: str, driver_phone: str | None = None
) -> Driver:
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
        phone=driver_phone,
    )
    await driver.save(db)
    # Deliberately do NOT call driver.get_application() so no DriverApplication row exists.
    return driver


class TestGetConsentValuesPhone:
    """GET /apply/{token}/consents/values — phone field contract."""

    async def test_get_consent_values_returns_phone_null_when_no_app_and_no_driver_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When no DriverApplication exists and driver.phone is None, response returns ``phone: null``."""
        driver = await _make_driver_no_app(db, usdot="6660001", driver_phone=None)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert "phone" in data
        assert data["phone"] is None

    async def test_get_consent_values_returns_driver_phone_when_no_app(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When no DriverApplication exists, GET falls back to driver.phone."""
        driver = await _make_driver_no_app(
            db, usdot="6660008", driver_phone="+15550000001"
        )
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["phone"] == "+15550000001"

    async def test_get_consent_values_returns_phone_null_when_app_has_no_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When DriverApplication exists but app.phone and driver.phone are both NULL, returns null."""
        driver = await _make_driver_with_app(
            db, usdot="6660002", app_phone=None, driver_phone=None
        )
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert "phone" in data
        assert data["phone"] is None

    async def test_get_consent_values_falls_back_to_driver_phone_when_app_phone_is_null(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When app.phone is null but driver.phone is set, GET returns driver.phone."""
        driver = await _make_driver_with_app(
            db, usdot="6660009", app_phone=None, driver_phone="+15550000002"
        )
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["phone"] == "+15550000002"

    async def test_get_consent_values_prefers_driver_phone_over_app_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When both app.phone and driver.phone are set (and differ), driver.phone takes precedence."""
        driver = await _make_driver_with_app(
            db,
            usdot="6660010",
            app_phone="+15550000003",
            driver_phone="+15550000004",
        )
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["phone"] == "+15550000004"

    async def test_get_consent_values_returns_phone_when_app_has_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When DriverApplication.phone is set, GET returns that value under ``phone``."""
        driver = await _make_driver_with_app(
            db, usdot="6660003", app_phone="+15551234567"
        )
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["phone"] == "+15551234567"


class TestPatchConsentsPhone:
    """PATCH /apply/{token}/consents — phone field contract."""

    async def test_patch_consents_persists_phone_to_both_app_and_driver(
        self, client: AsyncClient, db: AsyncSession
    ):
        """PATCH with ``phone`` persists the value to BOTH DriverApplication.phone and Driver.phone."""
        driver = await _make_driver_with_app(db, usdot="6660004")

        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"phone": "+15559876543"},
        )
        assert response.status_code == 200

        # Reload the application and assert the phone was persisted on app.
        app = await driver.get_application(db)
        assert app is not None
        await db.refresh(app)
        assert app.phone == "+15559876543"

        # Also assert driver.phone was updated.
        await db.refresh(driver)
        assert driver.phone == "+15559876543"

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
            db, usdot="6660007", app_phone="+15556667777"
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

    async def test_patch_consents_empty_string_phone_does_not_wipe_existing_phone(
        self, client: AsyncClient, db: AsyncSession
    ):
        """PATCH with an empty-string ``phone`` does NOT overwrite an existing saved phone."""
        driver = await _make_driver_with_app(
            db, usdot="6660011", app_phone="+15557778888", driver_phone="+15557778888"
        )

        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"phone": ""},
        )
        assert response.status_code == 200

        # app.phone must be unchanged
        app = await driver.get_application(db)
        assert app is not None
        await db.refresh(app)
        assert app.phone == "+15557778888"

        # driver.phone must also be unchanged
        await db.refresh(driver)
        assert driver.phone == "+15557778888"

        # Response should surface the existing phone via fallback
        data = response.json()
        assert data["phone"] == "+15557778888"
