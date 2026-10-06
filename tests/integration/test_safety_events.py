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
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash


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
        driver_type="company",
        status=DriverStatus.active,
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


class TestDriverSafetyPeriodSummaryEndpoint:
    """Test GET .../safety-events/driver/{id}/period-summary"""

    @pytest.mark.asyncio
    async def test_period_summary_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2500001")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="period@example.com")
        await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id="evt-period-1",
            driver_id=driver.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/period-summary"
            "?period=this_month",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["period"] == "this_month"
        assert data["current"]["total_events"] == 1
        assert data["current"]["needs_review_count"] == 1

    @pytest.mark.asyncio
    async def test_period_summary_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2500002")
        driver = await _make_driver(db, carrier, email="period-403@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/period-summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_period_summary_other_carrier_driver_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier_a = await _make_carrier(db, admin_user, usdot="2500003")
        carrier_b = await _make_carrier(db, admin_user, usdot="2500004")
        driver_b = await _make_driver(db, carrier_b, email="other-carrier@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/safety-events/driver/{driver_b.id}/period-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_period_summary_custom_without_start_date_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2500005")
        driver = await _make_driver(db, carrier, email="custom-422@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/period-summary"
            "?period=custom",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_period_summary_since_reset_uses_current_month_score(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.models.driver_evaluation_reset import (
            DriverEvaluationReset,
            EvaluationResetReason,
        )
        from fleetmule_core.models.driver_safety_score_snapshot import (
            DriverSafetyScoreSnapshot,
            SafetyScorePeriodType,
        )
        from fleetmule_core.services.driver_safety_score_service import (
            calendar_month_bounds,
        )

        carrier = await _make_carrier(db, admin_user, usdot="2500006")
        driver = await _make_driver(db, carrier, email="since-reset-score@example.com")
        reset_at = datetime.now(UTC) - timedelta(days=95)
        reset = DriverEvaluationReset(
            client_id=carrier.id,
            driver_id=driver.id,
            reset_at=reset_at,
            reason=EvaluationResetReason.coaching,
        )
        await reset.save(db)

        month_start, month_end = calendar_month_bounds(datetime.now(UTC).date())
        snap = DriverSafetyScoreSnapshot(
            client_id=carrier.id,
            driver_id=driver.id,
            provider=TelematicsProvider.samsara,
            period_type=SafetyScorePeriodType.calendar_month,
            period_start=month_start,
            period_end=month_end,
            score=77,
            score_normalized=77,
            is_final=False,
            synced_at=datetime.now(UTC),
        )
        await snap.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/period-summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["period"] == "since_reset"
        assert data["score_current"] is not None
        assert data["score_current"]["score"] == 77


class TestDriverScoreSnapshotsEndpoint:
    """Test GET .../safety-events/driver/{id}/score-snapshots"""

    @pytest.mark.asyncio
    async def test_list_score_snapshots_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from datetime import date

        from fleetmule_core.models.driver_safety_score_snapshot import (
            DriverSafetyScoreSnapshot,
            SafetyScorePeriodType,
        )

        carrier = await _make_carrier(db, admin_user, usdot="2510001")
        driver = await _make_driver(db, carrier, email="snap@example.com")
        snap = DriverSafetyScoreSnapshot(
            client_id=carrier.id,
            driver_id=driver.id,
            provider=TelematicsProvider.samsara,
            period_type=SafetyScorePeriodType.calendar_month,
            period_start=date(2026, 8, 1),
            period_end=date(2026, 8, 31),
            score=88,
            score_normalized=88,
            is_final=True,
            synced_at=datetime.now(UTC),
        )
        await snap.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/score-snapshots",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["score"] == 88
        assert data[0]["is_final"] is True
        assert "client_id" not in data[0]
        assert "driver_id" not in data[0]

    @pytest.mark.asyncio
    async def test_list_score_snapshots_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2510002")
        driver = await _make_driver(db, carrier, email="snap-403@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/score-snapshots",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_list_score_snapshots_other_carrier_driver_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier_a = await _make_carrier(db, admin_user, usdot="2510003")
        carrier_b = await _make_carrier(db, admin_user, usdot="2510004")
        driver_b = await _make_driver(db, carrier_b, email="snap-other@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/safety-events/driver/{driver_b.id}/score-snapshots",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestDriverEvaluationResetsEndpoint:
    """Test GET/POST .../drivers/{id}/evaluation-resets"""

    @pytest.mark.asyncio
    async def test_create_and_list_evaluation_reset(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2520001")
        driver = await _make_driver(db, carrier, email="reset@example.com")

        # Empty body must be accepted (all fields optional — MCP agent surface).
        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/evaluation-resets",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert created.status_code == 201
        body = created.json()
        assert body["reason"] == "coaching"
        assert body["note"] is None

        listed = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/evaluation-resets",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert listed.status_code == 200
        assert len(listed.json()) == 1

    @pytest.mark.asyncio
    async def test_list_evaluation_resets_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2520002")
        driver = await _make_driver(db, carrier, email="reset-403@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/evaluation-resets",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_create_evaluation_reset_viewer_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
    ):
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        carrier = await _make_carrier(db, admin_user, usdot="2520003")
        driver = await _make_driver(db, carrier, email="reset-viewer@example.com")
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/evaluation-resets",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"reason": "coaching"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_evaluation_reset_other_carrier_driver_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier_a = await _make_carrier(db, admin_user, usdot="2520004")
        carrier_b = await _make_carrier(db, admin_user, usdot="2520005")
        driver_b = await _make_driver(db, carrier_b, email="reset-other@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/drivers/{driver_b.id}/evaluation-resets",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_create_evaluation_reset_future_reset_at_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2520006")
        driver = await _make_driver(db, carrier, email="reset-future@example.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/evaluation-resets",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"reset_at": "2099-01-01T00:00:00Z"},
        )

        assert response.status_code == 422


class TestDriverSafetyEventsDateFilter:
    @pytest.mark.asyncio
    async def test_malformed_start_date_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="2530001")
        driver = await _make_driver(db, carrier, email="bad-date@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}"
            "?start_date=not-a-date",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422


async def _member_token(
    db: AsyncSession,
    *,
    actor: User,
    carrier: Client,
    email: str,
    role: str,
) -> str:
    user = User(
        email=email,
        first_name="Role",
        last_name=role.replace("_", " ").title(),
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


class TestSafetyViewPermission:
    """recruiter and billing_manager are the carrier roles that lack safety.view."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", ["recruiter", "billing_manager"])
    async def test_safety_view_gates_reject_roles_without_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        role: str,
    ):
        suffix = "1" if role == "recruiter" else "2"
        carrier = await _make_carrier(db, admin_user, usdot=f"254000{suffix}")
        driver = await _make_driver(db, carrier, email=f"sv-{role}@example.com")
        integration = await _make_integration(db, carrier)
        event = await _make_safety_event(
            db,
            carrier,
            integration,
            external_event_id=f"evt-sv-{role}",
            driver_id=driver.id,
        )
        token = await _member_token(
            db,
            actor=admin_user,
            carrier=carrier,
            email=f"{role}.sv@example.com",
            role=role,
        )
        headers = {"Authorization": f"Bearer {token}"}
        paths = [
            f"/api/v1/carriers/{carrier.id}/safety-events/",
            f"/api/v1/carriers/{carrier.id}/safety-events/summary",
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}",
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/period-summary",
            f"/api/v1/carriers/{carrier.id}/safety-events/driver/{driver.id}/score-snapshots",
            f"/api/v1/carriers/{carrier.id}/safety-events/{event.id}/media-urls",
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/evaluation-resets",
        ]
        for path in paths:
            response = await client.get(path, headers=headers)
            assert response.status_code == 403, path


class TestSafetyEventDateFilters:
    """A malformed date raised an unhandled ValueError, a 500 (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("param", ["start_date", "end_date"])
    async def test_a_malformed_date_is_a_422_naming_the_parameter(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        param: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot=f"29900{len(param)}")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/safety-events/",
            params={param: "last tuesday"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422, response.text
        assert param in response.json()["detail"]
