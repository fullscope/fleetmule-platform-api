"""
Integration tests verifying that public /apply endpoints reject expired
application tokens with 410 Gone.

Security regression guard for the token-expiry check added to inline
driver-by-token lookups in public.py.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def _naive_utc_now() -> datetime:
    """Return the current UTC time as a naive datetime.

    SQLite (used in tests) stores datetimes without timezone info.  When values
    are read back they are naive, so comparisons against ``datetime.now(UTC)``
    (which is timezone-aware) would raise ``TypeError``.  Storing naive UTC
    datetimes avoids that mismatch while still exercising the expiry logic.
    """
    return datetime.now(UTC).replace(tzinfo=None)


async def _make_expired_driver(db: AsyncSession) -> Driver:
    """Create a Driver whose application_token_expires_at is in the past.

    Sets application_consent_last_sent_at so that the consent endpoints
    pass the 404 gate and reach the expiry check.
    """
    carrier = Client(
        name="Expiry Test Co",
        usdot_number="9990001",
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Expired",
        last_name="Token",
        application_token_expires_at=_naive_utc_now() - timedelta(hours=1),
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=2),
    )
    await driver.save(db)
    return driver


async def _make_active_driver(db: AsyncSession) -> Driver:
    """Create a Driver with no expiry set (should not return 410)."""
    carrier = Client(
        name="Active Test Co",
        usdot_number="9990002",
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Active",
        last_name="Driver",
        application_token_expires_at=None,
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)
    return driver


async def _make_future_expiry_driver(db: AsyncSession) -> Driver:
    """Create a Driver whose token expires in the future (should not return 410)."""
    carrier = Client(
        name="Future Expiry Co",
        usdot_number="9990003",
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Future",
        last_name="Expiry",
        application_token_expires_at=_naive_utc_now() + timedelta(hours=24),
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)
    return driver


class TestPublicEndpointTokenExpiry:
    """All public /apply endpoints must return 410 when application token is expired."""

    async def test_get_consent_info_expired_token_returns_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /apply/{token}/consents must return 410 when token is expired."""
        driver = await _make_expired_driver(db)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents"
        )
        assert response.status_code == 410

    async def test_get_consent_values_expired_token_returns_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /apply/{token}/consents/values must return 410 when token is expired."""
        driver = await _make_expired_driver(db)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/values"
        )
        assert response.status_code == 410

    async def test_patch_consents_expired_token_returns_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """PATCH /apply/{token}/consents must return 410 when token is expired."""
        driver = await _make_expired_driver(db)
        response = await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"signature": "test"},
        )
        assert response.status_code == 410

    async def test_chat_with_agent_expired_token_returns_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """POST /apply/{token}/chat must return 410 when token is expired."""
        driver = await _make_expired_driver(db)
        response = await client.post(
            f"/api/v1/public/apply/{driver.application_token}/chat",
            data={"message": "test"},
        )
        assert response.status_code == 410

    async def test_link_telegram_account_expired_token_returns_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """POST /apply/{token}/telegram/link must return 410 when token is expired."""
        driver = await _make_expired_driver(db)
        response = await client.post(
            f"/api/v1/public/apply/{driver.application_token}/telegram/link",
            json={"telegram_chat_id": 12345, "telegram_username": "test"},
        )
        assert response.status_code == 410

    async def test_export_public_consent_pdf_expired_token_returns_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /apply/{token}/consents/export-pdf must return 410 when token is expired."""
        driver = await _make_expired_driver(db)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents/export-pdf",
            params={"consent_type": "fcra"},
        )
        assert response.status_code == 410

    async def test_get_consent_info_no_expiry_does_not_return_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /apply/{token}/consents with no expiry set must not return 410."""
        driver = await _make_active_driver(db)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents"
        )
        assert response.status_code != 410

    async def test_get_consent_info_future_expiry_does_not_return_410(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /apply/{token}/consents with future expiry must not return 410."""
        driver = await _make_future_expiry_driver(db)
        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents"
        )
        assert response.status_code != 410


async def _make_archived_driver(db: AsyncSession, *, merged: bool = False) -> Driver:
    """An archived record whose link is otherwise live.

    What every record archived before ENG-1106 looks like: the token was never
    expired, so the status is the only thing that can close the link.
    """
    carrier = Client(
        name="Archive Test Co",
        usdot_number="9990004",
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    survivor = None
    if merged:
        survivor = Driver(client_id=carrier.id, first_name="Kept", last_name="Record")
        await survivor.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name="Archived",
        last_name="Candidate",
        status=DriverStatus.archived,
        merged_into_driver_id=survivor.id if survivor else None,
        application_token_expires_at=_naive_utc_now() + timedelta(days=20),
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
        application_link_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)
    return driver


_TOKEN_ROUTES = [
    ("get", "", {}),
    ("get", "/consents", {}),
    ("get", "/consents/values", {}),
    ("patch", "/consents", {"json": {"fcra_consent": True}}),
    ("get", "/consents/export-pdf", {"params": {"consent_type": "all"}}),
    ("get", "/application", {}),
    ("patch", "/application", {"json": {"city": "Roswell"}}),
    ("post", "/sign", {"json": {"signer_name": "A Candidate"}}),
    ("post", "/chat", {"data": {"message": "hello"}}),
    ("post", "/telegram/link", {"json": {"telegram_chat_id": 12345}}),
    ("get", "/application/export-pdf", {}),
    ("get", "/documents", {}),
    (
        "post",
        "/documents",
        {"files": {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}},
    ),
]


class TestAnArchivedRecordsLinkIsClosed:
    """ENG-1106: archiving closes the link, whatever the token's expiry says."""

    @pytest.mark.parametrize("merged", [False, True], ids=["archived", "merged"])
    @pytest.mark.parametrize(
        ("method", "suffix", "kwargs"),
        _TOKEN_ROUTES,
        ids=[f"{m.upper()} {s or '/'}" for m, s, _ in _TOKEN_ROUTES],
    )
    async def test_every_token_route_answers_410(
        self,
        client: AsyncClient,
        db: AsyncSession,
        method: str,
        suffix: str,
        kwargs: dict,
        merged: bool,
    ):
        driver = await _make_archived_driver(db, merged=merged)

        response = await client.request(
            method,
            f"/api/v1/public/apply/{driver.application_token}{suffix}",
            **kwargs,
        )

        assert response.status_code == 410, response.text

    async def test_a_signed_consent_does_not_land_on_an_archived_record(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_archived_driver(db)

        await client.patch(
            f"/api/v1/public/apply/{driver.application_token}/consents",
            json={"fcra_consent": True, "signature_name": "Archived Candidate"},
        )

        await db.refresh(driver)
        assert driver.application_consent_status is None


class TestALinkOfACarrierThatLeftIsClosed:
    """ENG-1110: a consent or upload link does not outlive its carrier."""

    async def _candidate(self, db: AsyncSession, *, left: str | None) -> Driver:
        now = _naive_utc_now()
        carrier = Client(
            name="Gone Carrier Co",
            usdot_number="9990005",
            driver_count=1,
            vehicle_count=0,
            deleted_at=now if left else None,
            archived_at=now if left == "archived" else None,
        )
        await carrier.save(db)
        driver = Driver(
            client_id=carrier.id,
            first_name="Still",
            last_name="Applying",
            status=DriverStatus.screening,
            application_token_expires_at=now + timedelta(days=20),
            application_consent_last_sent_at=now - timedelta(hours=1),
            application_link_last_sent_at=now - timedelta(hours=1),
        )
        await driver.save(db)
        return driver

    @pytest.mark.parametrize("left", ["archived", "deleted"])
    @pytest.mark.parametrize(
        ("method", "suffix", "kwargs"),
        [*_TOKEN_ROUTES, ("get", "/documents/request", {})],
        ids=[
            *(f"{m.upper()} {s or '/'}" for m, s, _ in _TOKEN_ROUTES),
            "GET /documents/request",
        ],
    )
    async def test_every_token_route_answers_410(
        self,
        client: AsyncClient,
        db: AsyncSession,
        method: str,
        suffix: str,
        kwargs: dict,
        left: str,
    ):
        driver = await self._candidate(db, left=left)

        response = await client.request(
            method,
            f"/api/v1/public/apply/{driver.application_token}{suffix}",
            **kwargs,
        )

        assert response.status_code == 410, response.text

    async def test_a_live_carriers_link_still_opens(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await self._candidate(db, left=None)

        response = await client.get(
            f"/api/v1/public/apply/{driver.application_token}/consents"
        )

        assert response.status_code == 200, response.text
