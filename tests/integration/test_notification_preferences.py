"""
Integration tests for notification preferences endpoints.

Covers:
  GET  /api/v1/notification-events
  GET  /api/v1/users/me/notification-preferences
  PUT  /api/v1/users/me/notification-preferences
"""

import pytest
from fleetmule_core.models.notification_preferences import (
    EVENT_CATALOG,
    NotificationEventType,
    UserNotificationPreference,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# URL constants — these match the route prefixes in src/api/v1/api.py
# ---------------------------------------------------------------------------

EVENTS_URL = "/api/v1/notification-events"
PREFS_URL = "/api/v1/users/me/notification-preferences"

# Expected categories in the catalog
EXPECTED_CATEGORIES = {
    "hiring",
    "compliance",
    "documents",
    "fleet",
    "esign",
    "tasks",
    "system",
}

# Total number of events in the catalog (21 as of current core version)
TOTAL_CATALOG_EVENTS = len(EVENT_CATALOG)


# ---------------------------------------------------------------------------
# TestNotificationEventCatalog
# ---------------------------------------------------------------------------


class TestNotificationEventCatalog:
    """Tests for GET /api/v1/notification-events"""

    @pytest.mark.asyncio
    async def test_list_event_catalog_returns_all_events(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Catalog endpoint returns all events in EVENT_CATALOG."""
        response = await client.get(
            EVENTS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == TOTAL_CATALOG_EVENTS

    @pytest.mark.asyncio
    async def test_list_event_catalog_has_expected_categories(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Catalog covers all expected categories: hiring, compliance, fleet, etc."""
        response = await client.get(
            EVENTS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        categories = {item["category"] for item in response.json()}
        assert EXPECTED_CATEGORIES.issubset(categories)

    @pytest.mark.asyncio
    async def test_list_event_catalog_items_have_required_fields(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Each catalog item has event_type, label, description, category, and default_channels."""
        response = await client.get(
            EVENTS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        for item in response.json():
            assert "event_type" in item
            assert "label" in item
            assert "description" in item
            assert "category" in item
            assert "default_channels" in item

    @pytest.mark.asyncio
    async def test_list_event_catalog_requires_auth(
        self,
        client: AsyncClient,
    ):
        """No auth token → 401."""
        response = await client.get(EVENTS_URL)
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_event_catalog_accessible_by_admin(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """Admin user can also retrieve the event catalog."""
        response = await client.get(
            EVENTS_URL,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert len(response.json()) == TOTAL_CATALOG_EVENTS


# ---------------------------------------------------------------------------
# TestGetNotificationPreferences
# ---------------------------------------------------------------------------


class TestGetNotificationPreferences:
    """Tests for GET /api/v1/users/me/notification-preferences"""

    @pytest.mark.asyncio
    async def test_get_preferences_returns_defaults_for_new_user(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A new user with no saved prefs gets defaults from the EVENT_CATALOG."""
        response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)
        # At least one event should be present
        assert len(data) > 0

    @pytest.mark.asyncio
    async def test_get_preferences_returns_all_event_types(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Response contains an entry for every event in the catalog."""
        response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        catalog_keys = {et.value for et in NotificationEventType}
        assert catalog_keys == set(data.keys())

    @pytest.mark.asyncio
    async def test_get_preferences_each_event_has_channel_booleans(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Each event entry contains channel keys mapped to booleans."""
        response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for event_key, channels in data.items():
            assert isinstance(channels, dict), f"{event_key} should map to a dict"
            for channel_key, value in channels.items():
                assert isinstance(value, bool), (
                    f"{event_key}.{channel_key} should be a bool"
                )

    @pytest.mark.asyncio
    async def test_get_preferences_respects_saved_overrides(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A saved preference row overrides the catalog default."""
        # Manually save a preference row that disables in_app for candidate_application_submitted
        pref = UserNotificationPreference(
            user_id=test_user.id,
            event_type=NotificationEventType.candidate_application_submitted,
            channel="in_app",
            enabled=False,
        )
        await pref.save(db)

        response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["candidate_application_submitted"]["in_app"] is False

    @pytest.mark.asyncio
    async def test_get_preferences_requires_auth(
        self,
        client: AsyncClient,
    ):
        """No auth token → 401."""
        response = await client.get(PREFS_URL)
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_preferences_default_channels_enabled(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Default channels listed in EVENT_CATALOG are enabled by default."""
        response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()

        # candidate_application_submitted has in_app + email as defaults
        prefs = data.get("candidate_application_submitted", {})
        assert prefs.get("in_app") is True
        assert prefs.get("email") is True
        # telegram is NOT a default channel for this event
        assert prefs.get("telegram") is False


# ---------------------------------------------------------------------------
# TestUpdateNotificationPreferences
# ---------------------------------------------------------------------------


class TestUpdateNotificationPreferences:
    """Tests for PUT /api/v1/users/me/notification-preferences"""

    @pytest.mark.asyncio
    async def test_update_single_preference(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Updating a single event preference returns the updated value."""
        payload = {
            "preferences": {
                "candidate_application_submitted": {
                    "in_app": False,
                }
            }
        }
        response = await client.put(
            PREFS_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["candidate_application_submitted"]["in_app"] is False

    @pytest.mark.asyncio
    async def test_update_bulk_preferences(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Updating multiple events at once returns all updated preferences."""
        payload = {
            "preferences": {
                "candidate_application_submitted": {"in_app": False, "email": False},
                "task_assigned": {"in_app": True, "telegram": True},
            }
        }
        response = await client.put(
            PREFS_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["candidate_application_submitted"]["in_app"] is False
        assert data["candidate_application_submitted"]["email"] is False
        assert data["task_assigned"]["in_app"] is True
        assert data["task_assigned"]["telegram"] is True

    @pytest.mark.asyncio
    async def test_update_persists_across_requests(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A preference saved via PUT is visible in a subsequent GET."""
        payload = {
            "preferences": {
                "document_uploaded": {"email": True},
            }
        }
        put_response = await client.put(
            PREFS_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert put_response.status_code == 200

        get_response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert get_response.status_code == 200
        data = get_response.json()
        assert data["document_uploaded"]["email"] is True

    @pytest.mark.asyncio
    async def test_update_unknown_event_type_ignored(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Unknown event types are silently skipped; the response is still 200."""
        payload = {
            "preferences": {
                "nonexistent_event_type_xyz": {"in_app": True},
                "task_assigned": {"in_app": False},
            }
        }
        response = await client.put(
            PREFS_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # The valid event is updated
        assert data["task_assigned"]["in_app"] is False
        # The unknown key is NOT present in the returned preferences
        assert "nonexistent_event_type_xyz" not in data

    @pytest.mark.asyncio
    async def test_update_requires_auth(
        self,
        client: AsyncClient,
    ):
        """No auth token → 401."""
        payload = {"preferences": {"task_assigned": {"in_app": False}}}
        response = await client.put(PREFS_URL, json=payload)
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_update_preferences_isolated_per_user(
        self,
        client: AsyncClient,
        test_token: str,
        admin_token: str,
    ):
        """Preferences saved for one user do not affect another user."""
        # Save pref for test_user — disable in_app for task_assigned
        payload = {"preferences": {"task_assigned": {"in_app": False}}}
        await client.put(
            PREFS_URL,
            json=payload,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Admin user still has the default (in_app enabled by default)
        admin_response = await client.get(
            PREFS_URL,
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert admin_response.status_code == 200
        # task_assigned default for in_app is True (it's in default_channels)
        assert admin_response.json()["task_assigned"]["in_app"] is True
