"""
Integration tests for Safety Events endpoints.

Routes: /api/v1/carriers/{client_id}/safety-events/
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.driver import Driver, DriverStatus, LifecycleStage
from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(
    db: AsyncSession, user: User, *, usdot: str = "2000001"
) -> Client:
    """Create a carrier and give the user carrier_owner access."""
    carrier = Client(
        name="Safety Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_integration(db: AsyncSession, carrier: Client) -> CarrierIntegration:
    """Create a CarrierIntegration for the given carrier."""
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted="test-encrypted-token",
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
        sync_interval_minutes=60,
    )
    await integration.save(db)
    return integration


async def _make_driver(
    db: AsyncSession, carrier: Client, *, email: str = "driver@example.com"
) -> Driver:
    """Create a Driver belonging to the given carrier."""
    driver = Driver(
        client_id=carrier.id,
        first_name="Test",
        last_name="Driver",
        email=email,
        status="active",
        driver_type="company",
        lifecycle_stage=LifecycleStage.active,
    )
    await driver.save(db)
    return driver


async def _make_safety_event(
    db: AsyncSession,
    carrier: Client,
    integration: CarrierIntegration,
    *,
    external_event_id: str = "evt-001",
    event_state: SafetyEventState = SafetyEventState.needs_review,
    behavior_labels: list[str] | None = None,
    driver_id: int | None = None,
) -> SafetyEvent:
    """Create a SafetyEvent in the database."""
    now = datetime.now(UTC)
    event = SafetyEvent(
        client_id=carrier.id,
        integration_id=integration.id,
        driver_id=driver_id,
        external_event_id=external_event_id,
        event_state=event_state,
        behavior_labels=behavior_labels or ["MobileUsage"],
        event_time=now,
        created_at_source=now,
    )
    await event.save(db)
    return event


class TestSafetyEventsListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/safety-events/"""

    @pytest.mark.asyncio
    async def test_list_safety_events_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can list safety events."""
        carrier = await _make_carrier(db, admin_user, usdot="2100001")
        integration = await _make_integration(db, carrier)
        await _make_safety_event(db, carrier, integration)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["external_event_id"] == "evt-001"

    @pytest.mark.asyncio
    async def test_list_safety_events_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _make_carrier(db, admin_user, usdot="2100002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_safety_events_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot list safety events."""
        carrier = await _make_carrier(db, admin_user, usdot="2100003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_list_safety_events_filter_by_driver_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Safety events can be filtered by driver_id."""
        carrier = await _make_carrier(db, admin_user, usdot="2100004")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="filterdriver@example.com")

        # Event assigned to the driver.
        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-driver",
            driver_id=driver.id,
        )
        # Event NOT assigned to any driver.
        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-no-driver",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert all(e["driver_id"] == driver.id for e in data)
        assert any(e["external_event_id"] == "evt-driver" for e in data)

    @pytest.mark.asyncio
    async def test_list_safety_events_filter_by_event_state(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Safety events can be filtered by event_state."""
        carrier = await _make_carrier(db, admin_user, usdot="2100005")
        integration = await _make_integration(db, carrier)

        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-needs-review",
            event_state=SafetyEventState.needs_review,
        )
        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-reviewed",
            event_state=SafetyEventState.reviewed,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/?event_state=needs_review",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert all(e["event_state"] == "needs_review" for e in data)
        assert all(e["external_event_id"] == "evt-needs-review" for e in data)

    @pytest.mark.asyncio
    async def test_list_safety_events_filter_by_integration_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Each telematics card must see its own events, not a shared 500-row mix."""
        carrier = await _make_carrier(db, admin_user, usdot="2100006")
        integration_a = await _make_integration(db, carrier)
        integration_b = CarrierIntegration(
            client_id=carrier.id,
            provider=TelematicsProvider.motive,
            api_token_encrypted="other-token",
            region=IntegrationRegion.us,
            status=IntegrationStatus.active,
            sync_interval_minutes=60,
        )
        await integration_b.save(db)

        await _make_safety_event(db, carrier, integration_a, external_event_id="evt-a")
        await _make_safety_event(db, carrier, integration_b, external_event_id="evt-b")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/"
            f"?integration_id={integration_a.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert [e["external_event_id"] for e in data] == ["evt-a"]

    @pytest.mark.asyncio
    async def test_list_safety_events_driver_and_integration_paginates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """driver_id + integration_id must filter in SQL, not after limit."""
        carrier = await _make_carrier(db, admin_user, usdot="2100007")
        integration_a = await _make_integration(db, carrier)
        integration_b = CarrierIntegration(
            client_id=carrier.id,
            provider=TelematicsProvider.motive,
            api_token_encrypted="other-token",
            region=IntegrationRegion.us,
            status=IntegrationStatus.active,
            sync_interval_minutes=60,
        )
        await integration_b.save(db)
        driver = await _make_driver(db, carrier, email="both@example.com")

        for i in range(3):
            await _make_safety_event(
                db,
                carrier,
                integration_a,
                external_event_id=f"evt-a-{i}",
                driver_id=driver.id,
            )
        await _make_safety_event(
            db,
            carrier,
            integration_b,
            external_event_id="evt-b",
            driver_id=driver.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/"
            f"?driver_id={driver.id}&integration_id={integration_b.id}&limit=2",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert [e["external_event_id"] for e in data] == ["evt-b"]


class TestSafetyEventsSummaryEndpoint:
    """Test GET /api/v1/carriers/{client_id}/safety-events/summary"""

    @pytest.mark.asyncio
    async def test_get_summary_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary endpoint returns a valid response shape for a carrier with no events."""
        carrier = await _make_carrier(db, admin_user, usdot="2200001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total_events"] == 0
        assert data["needs_review_count"] == 0
        assert data["behavior_counts"] == {}
        assert data["last_event_time"] is None

    @pytest.mark.asyncio
    async def test_get_summary_with_events_returns_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary counts reflect events that exist in the database."""
        carrier = await _make_carrier(db, admin_user, usdot="2200002")
        integration = await _make_integration(db, carrier)

        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-summary-1",
            event_state=SafetyEventState.needs_review,
            behavior_labels=["MobileUsage"],
        )
        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-summary-2",
            event_state=SafetyEventState.reviewed,
            behavior_labels=["HarshBraking", "MobileUsage"],
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total_events"] == 2
        assert data["needs_review_count"] == 1
        assert data["behavior_counts"]["MobileUsage"] == 2
        assert data["behavior_counts"]["HarshBraking"] == 1
        assert data["last_event_time"] is not None


class TestDriverSafetyEventsEndpoint:
    """Test GET /api/v1/carriers/{client_id}/safety-events/driver/{driver_id}"""

    @pytest.mark.asyncio
    async def test_list_driver_safety_events_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver-specific endpoint returns only that driver's events."""
        carrier = await _make_carrier(db, admin_user, usdot="2300001")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="specificdriver@example.com")

        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-for-driver",
            driver_id=driver.id,
        )
        # Another event not linked to this driver — should not appear.
        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-unlinked",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["driver_id"] == driver.id
        assert data[0]["external_event_id"] == "evt-for-driver"

    @pytest.mark.asyncio
    async def test_list_driver_safety_events_returns_empty_for_no_events(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver with no safety events returns an empty list (not 404)."""
        carrier = await _make_carrier(db, admin_user, usdot="2300002")
        driver = await _make_driver(db, carrier, email="noevents@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data == []


class TestSafetyEventMediaUrlsEndpoint:
    """Test GET /api/v1/carriers/{client_id}/safety-events/{event_id}/media-urls"""

    @pytest.mark.asyncio
    async def test_get_media_urls_returns_fresh_urls(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: Samsara returns fresh URLs which are saved and returned."""
        carrier = await _make_carrier(db, admin_user, usdot="2400001")
        integration = await _make_integration(db, carrier)
        event = await _make_safety_event(
            db, carrier, integration, external_event_id="evt-media-001"
        )

        fresh_urls = [
            "https://samsara.com/video/forward.mp4",
            "https://samsara.com/video/inward.mp4",
        ]

        mock_samsara = AsyncMock()
        mock_samsara.fetch_single_safety_event.return_value = {
            "id": "evt-media-001",
            "downloadForwardVideoUrl": fresh_urls[0],
            "downloadInwardVideoUrl": fresh_urls[1],
        }
        mock_encryption = MagicMock()
        mock_encryption.decrypt.return_value = "decrypted-token"

        with (
            patch(
                "src.api.v1.endpoints.safety_events.get_samsara_service",
                return_value=mock_samsara,
            ),
            patch(
                "src.api.v1.endpoints.safety_events.get_encryption_service",
                return_value=mock_encryption,
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/safety-events/{event.id}/media-urls",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["refreshed"] is True
        assert data["media_urls"] == fresh_urls

    @pytest.mark.asyncio
    async def test_get_media_urls_event_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent event_id returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="2400002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/999999/media-urls",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_media_urls_wrong_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Event belonging to a different carrier returns 404 (tenant isolation)."""
        # Carrier that the user has access to.
        carrier_a = await _make_carrier(db, admin_user, usdot="2400003")
        # Another carrier with an event the user must NOT see.
        carrier_b = Client(
            name="Other Carrier",
            usdot_number="2400099",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier_b.save(db)
        integration_b = await _make_integration(db, carrier_b)
        event_b = await _make_safety_event(
            db, carrier_b, integration_b, external_event_id="evt-other-carrier"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/safety-events/{event_b.id}/media-urls",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_media_urls_uses_cache_when_fresh(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Event updated recently with existing media_urls is returned from cache
        without calling Samsara."""
        carrier = await _make_carrier(db, admin_user, usdot="2400004")
        integration = await _make_integration(db, carrier)

        cached_urls = ["https://cached.example.com/video.mp4"]
        now = datetime.now(UTC)
        event = SafetyEvent(
            client_id=carrier.id,
            integration_id=integration.id,
            external_event_id="evt-cached-001",
            event_state=SafetyEventState.needs_review,
            behavior_labels=["MobileUsage"],
            event_time=now,
            created_at_source=now,
            media_urls=cached_urls,
            # Set updated_at explicitly so the cache check sees a recent timestamp.
            # onupdate only fires on SQL UPDATE, not INSERT, so we set it directly.
            updated_at=now,
        )
        await event.save(db)

        mock_samsara = AsyncMock()
        mock_encryption = MagicMock()

        with (
            patch(
                "src.api.v1.endpoints.safety_events.get_samsara_service",
                return_value=mock_samsara,
            ),
            patch(
                "src.api.v1.endpoints.safety_events.get_encryption_service",
                return_value=mock_encryption,
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/safety-events/{event.id}/media-urls",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["refreshed"] is False
        assert data["media_urls"] == cached_urls
        # Samsara should not have been called.
        mock_samsara.fetch_single_safety_event.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_media_urls_samsara_failure(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """502 is returned when the Samsara API call raises an exception."""
        carrier = await _make_carrier(db, admin_user, usdot="2400005")
        integration = await _make_integration(db, carrier)
        event = await _make_safety_event(
            db, carrier, integration, external_event_id="evt-fail-001"
        )

        mock_samsara = AsyncMock()
        mock_samsara.fetch_single_safety_event.side_effect = RuntimeError(
            "Samsara API unreachable"
        )
        mock_encryption = MagicMock()
        mock_encryption.decrypt.return_value = "decrypted-token"

        with (
            patch(
                "src.api.v1.endpoints.safety_events.get_samsara_service",
                return_value=mock_samsara,
            ),
            patch(
                "src.api.v1.endpoints.safety_events.get_encryption_service",
                return_value=mock_encryption,
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/safety-events/{event.id}/media-urls",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 502
        assert "Failed to refresh" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_get_media_urls_no_media_from_samsara(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 when Samsara finds the event but it has no video URLs."""
        carrier = await _make_carrier(db, admin_user, usdot="2400006")
        integration = await _make_integration(db, carrier)
        event = await _make_safety_event(
            db, carrier, integration, external_event_id="evt-novideo-001"
        )

        # Samsara returns the event but without any video URL fields.
        mock_samsara = AsyncMock()
        mock_samsara.fetch_single_safety_event.return_value = {
            "id": "evt-novideo-001",
            "coachingState": "needsReview",
        }
        mock_encryption = MagicMock()
        mock_encryption.decrypt.return_value = "decrypted-token"

        with (
            patch(
                "src.api.v1.endpoints.safety_events.get_samsara_service",
                return_value=mock_samsara,
            ),
            patch(
                "src.api.v1.endpoints.safety_events.get_encryption_service",
                return_value=mock_encryption,
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/safety-events/{event.id}/media-urls",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 404
        assert "No video footage" in response.json()["detail"]
