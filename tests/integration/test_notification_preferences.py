"""
Integration tests for notification preferences endpoints.

Covers:
  GET  /api/v1/notification-events
  GET  /api/v1/users/me/notification-preferences
  PUT  /api/v1/users/me/notification-preferences
  RBAC filtering via notify_client_users_rbac()
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.notification_preferences import (
    EVENT_CATALOG,
    NotificationEventType,
    UserNotificationPreference,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services.notification_service import notify_client_users_rbac
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import get_password_hash

# ---------------------------------------------------------------------------
# URL constants — these match the route prefixes in src/api/v1/api.py
# ---------------------------------------------------------------------------

EVENTS_URL = "/api/v1/notification-events"
PREFS_URL = "/api/v1/users/me/notification-preferences"
INBOX_CHANNELS_URL = "/api/v1/users/me/inbox-channel-notifications"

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

        # candidate_application_submitted has in_app + email + telegram as defaults
        prefs = data.get("candidate_application_submitted", {})
        assert prefs.get("in_app") is True
        assert prefs.get("email") is True
        # telegram IS a default channel for high-priority events
        assert prefs.get("telegram") is True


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
    async def test_update_unknown_event_type_returns_422(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """An unknown event type is refused, and nothing in the payload lands.

        ``bulk_set_preferences`` skips the key and returns normally, so without
        the schema guard this answers 200 with the *unchanged* preferences —
        indistinguishable from a write that worked. Molly reads that as done.
        """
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

        assert response.status_code == 422
        assert "nonexistent_event_type_xyz" in response.text

        # Validation runs before the service, so the valid sibling key in the
        # same payload is not written either — the call is all-or-nothing.
        after = await client.get(
            PREFS_URL, headers={"Authorization": f"Bearer {test_token}"}
        )
        assert after.status_code == 200
        assert after.json()["task_assigned"]["in_app"] is True

    @pytest.mark.asyncio
    async def test_update_unknown_channel_returns_422(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """An unknown channel under a valid event is refused the same way."""
        response = await client.put(
            PREFS_URL,
            json={"preferences": {"task_assigned": {"carrier_pigeon": False}}},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422
        assert "carrier_pigeon" in response.text

    @pytest.mark.asyncio
    async def test_update_miscased_event_type_returns_422(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A miscased key is refused, because core would skip it.

        ``NotificationEventType`` is a ``CIEnum`` and accepts any casing, but
        ``bulk_set_preferences`` gates on the literal ``.value`` set before it
        ever constructs the enum — so ``TASK_ASSIGNED`` is skipped, not
        applied. The schema mirrors that gate rather than the enum.
        """
        response = await client.put(
            PREFS_URL,
            json={"preferences": {"TASK_ASSIGNED": {"in_app": False}}},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_422_on_a_near_miss_names_the_intended_key(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A near-miss key is answered with the real one, so a retry can fix it.

        The manifest publishes ``preferences`` as an open string map, so a
        model supplies key names from memory or from the catalog. Naming the
        closest valid key is what turns the refusal into one retry instead of
        a guessing loop.
        """
        response = await client.put(
            PREFS_URL,
            json={"preferences": {"task_assigend": {"in_app": False}}},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422
        assert "task_assigned" in response.text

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
    async def test_update_malformed_body_returns_422(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Structurally invalid body returns 422."""
        response = await client.put(
            PREFS_URL,
            json={"preferences": "not_a_dict"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 422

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


# ---------------------------------------------------------------------------
# TestInboxChannelNotifications
# ---------------------------------------------------------------------------


class TestInboxChannelNotifications:
    """Tests for GET/PUT /api/v1/users/me/inbox-channel-notifications"""

    @pytest.mark.asyncio
    async def test_get_defaults_all_enabled_for_new_user(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A user with no saved row gets every channel enabled."""
        response = await client.get(
            INBOX_CHANNELS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json() == {"email": True, "telegram": True, "phone": True}

    @pytest.mark.asyncio
    async def test_partial_update_only_changes_named_channel(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A partial PUT mutes only the named channel and leaves the rest enabled."""
        response = await client.put(
            INBOX_CHANNELS_URL,
            json={"phone": False},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json() == {"email": True, "telegram": True, "phone": False}

    @pytest.mark.asyncio
    async def test_update_persists_across_requests(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """A muted channel saved via PUT is visible in a later GET, and a second
        partial PUT does not resurrect it."""
        first = await client.put(
            INBOX_CHANNELS_URL,
            json={"telegram": False},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert first.status_code == 200

        # A subsequent partial update of a different channel must preserve the
        # previously muted telegram channel.
        second = await client.put(
            INBOX_CHANNELS_URL,
            json={"email": False},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert second.status_code == 200

        get_response = await client.get(
            INBOX_CHANNELS_URL,
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert get_response.status_code == 200
        assert get_response.json() == {
            "email": False,
            "telegram": False,
            "phone": True,
        }

    @pytest.mark.asyncio
    async def test_requires_auth(
        self,
        client: AsyncClient,
    ):
        """No auth token → 401 on both GET and PUT."""
        assert (await client.get(INBOX_CHANNELS_URL)).status_code == 401
        assert (
            await client.put(INBOX_CHANNELS_URL, json={"phone": False})
        ).status_code == 401

    @pytest.mark.asyncio
    async def test_isolated_per_user(
        self,
        client: AsyncClient,
        test_token: str,
        admin_token: str,
    ):
        """Muting a channel for one user does not affect another user."""
        await client.put(
            INBOX_CHANNELS_URL,
            json={"phone": False},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        admin_response = await client.get(
            INBOX_CHANNELS_URL,
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert admin_response.status_code == 200
        assert admin_response.json()["phone"] is True


# ---------------------------------------------------------------------------
# TestRBACNotificationFiltering
# ---------------------------------------------------------------------------


async def _get_carrier_role_by_name(db: AsyncSession, name: str) -> CarrierRole:
    """Fetch a seeded CarrierRole row by name (e.g. 'recruiter')."""
    result = await db.execute(select(CarrierRole).where(CarrierRole.name == name))
    role = result.scalars().first()
    assert role is not None, (
        f"CarrierRole '{name}' not found — RBAC seed may not have run"
    )
    return role


class TestRBACNotificationFiltering:
    """Tests that notify_client_users_rbac() filters recipients by carrier role."""

    @pytest.mark.asyncio
    async def test_rbac_filtering_excludes_unpermissioned_role(
        self,
        db: AsyncSession,
    ):
        """A user whose carrier role is NOT in relevant_roles must not receive the notification.

        candidate_application_submitted has relevant_roles=['carrier_owner',
        'carrier_admin', 'recruiter'].  A fleet_manager should be excluded.
        """
        # Create a carrier (client)
        carrier = Client(
            name="RBAC Test Carrier",
            usdot_number="RBAC0001",
        )
        await carrier.save(db)

        # Create user_a with the recruiter role
        user_a = User(
            email="rbac_recruiter@example.com",
            first_name="Recruiter",
            hashed_password=get_password_hash("test_pass_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await user_a.save(db)

        # Create user_b with the fleet_manager role
        user_b = User(
            email="rbac_fleet_manager@example.com",
            first_name="FleetManager",
            hashed_password=get_password_hash("test_pass_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await user_b.save(db)

        # Assign carrier roles via UserCarrierRole
        recruiter_role = await _get_carrier_role_by_name(db, "recruiter")
        fleet_manager_role = await _get_carrier_role_by_name(db, "fleet_manager")

        ucr_a = UserCarrierRole(
            user_id=user_a.id,
            carrier_id=carrier.id,
            carrier_role_id=recruiter_role.id,
        )
        await ucr_a.save(db)

        ucr_b = UserCarrierRole(
            user_id=user_b.id,
            carrier_id=carrier.id,
            carrier_role_id=fleet_manager_role.id,
        )
        await ucr_b.save(db)

        # Dispatch RBAC-aware notification for candidate_application_submitted
        # (relevant_roles = ['carrier_owner', 'carrier_admin', 'recruiter'])
        notifications = await notify_client_users_rbac(
            client_id=carrier.id,
            event_type=NotificationEventType.candidate_application_submitted,
            title="New Application",
            message="A driver has submitted their application.",
            db=db,
        )

        notified_user_ids = {n.user_id for n in notifications}

        # user_a (recruiter) should be notified
        assert user_a.id in notified_user_ids, (
            "recruiter should receive candidate_application_submitted notification"
        )

        # user_b (fleet_manager) should NOT be notified
        assert user_b.id not in notified_user_ids, (
            "fleet_manager must NOT receive candidate_application_submitted notification"
        )

    @pytest.mark.asyncio
    async def test_rbac_filtering_notifies_all_when_no_role_restriction(
        self,
        db: AsyncSession,
    ):
        """When relevant_roles is None, every carrier member receives the notification.

        system_announcement has relevant_roles=None, meaning all carrier roles
        are eligible.
        """
        # Create a carrier
        carrier = Client(
            name="RBAC Announce Carrier",
            usdot_number="RBAC0002",
        )
        await carrier.save(db)

        # Create two users with different carrier roles
        user_a = User(
            email="rbac_announce_recruiter@example.com",
            first_name="Recruiter2",
            hashed_password=get_password_hash("test_pass_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await user_a.save(db)

        user_b = User(
            email="rbac_announce_fleet@example.com",
            first_name="Fleet2",
            hashed_password=get_password_hash("test_pass_123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await user_b.save(db)

        recruiter_role = await _get_carrier_role_by_name(db, "recruiter")
        fleet_manager_role = await _get_carrier_role_by_name(db, "fleet_manager")

        ucr_a = UserCarrierRole(
            user_id=user_a.id,
            carrier_id=carrier.id,
            carrier_role_id=recruiter_role.id,
        )
        await ucr_a.save(db)

        ucr_b = UserCarrierRole(
            user_id=user_b.id,
            carrier_id=carrier.id,
            carrier_role_id=fleet_manager_role.id,
        )
        await ucr_b.save(db)

        # Dispatch notification for system_announcement (relevant_roles=None → all roles)
        notifications = await notify_client_users_rbac(
            client_id=carrier.id,
            event_type=NotificationEventType.system_announcement,
            title="Platform Update",
            message="Scheduled maintenance window tonight.",
            db=db,
        )

        notified_user_ids = {n.user_id for n in notifications}

        # Both users must be notified
        assert user_a.id in notified_user_ids, (
            "recruiter should receive system_announcement notification"
        )
        assert user_b.id in notified_user_ids, (
            "fleet_manager should receive system_announcement notification"
        )
