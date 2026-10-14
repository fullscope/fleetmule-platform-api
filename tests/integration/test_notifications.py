"""
Integration tests for Notification endpoints.

Covers:
  GET  /api/v1/notifications/
  GET  /api/v1/notifications/unread-count
  GET  /api/v1/notifications/calendar
  GET  /api/v1/notifications/category-counts
  POST /api/v1/notifications/{notification_id}/read
  POST /api/v1/notifications/read-all
  DELETE /api/v1/notifications/{notification_id}
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.notification import (
    NotificationPriority,
    NotificationType,
    UserNotification,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


async def _create_notification(
    db: AsyncSession,
    user_id: int,
    *,
    is_read: bool = False,
    title: str = "Test notification",
    message: str = "Test message",
    **kwargs,
) -> UserNotification:
    """Create and persist a UserNotification for the given user."""
    n = UserNotification(
        user_id=user_id,
        type=NotificationType.system,
        title=title,
        message=message,
        priority=NotificationPriority.normal,
        is_read=is_read,
        **kwargs,
    )
    await n.save(db)
    return n


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Assign carrier_owner role to *user* on *carrier* (canonical membership row)."""
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Test Co"
) -> Client:
    """Create and persist a minimal carrier for a single test."""
    carrier = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


# ---------------------------------------------------------------------------
# TestListNotificationsEndpoint
# ---------------------------------------------------------------------------


class TestListNotificationsEndpoint:
    """Tests for GET /api/v1/notifications/"""

    @pytest.mark.asyncio
    async def test_list_empty(self, client: AsyncClient, test_token: str):
        """No notifications → items list is empty."""
        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_list_own_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Create 3 notifications for test_user — all 3 are returned."""
        for i in range(3):
            await _create_notification(db, test_user.id, title=f"Notification {i}")

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["items"]) == 3

    @pytest.mark.asyncio
    async def test_list_filtered_by_is_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """?is_read=false returns only unread notifications."""
        await _create_notification(db, test_user.id, is_read=False, title="Unread 1")
        await _create_notification(db, test_user.id, is_read=False, title="Unread 2")
        await _create_notification(db, test_user.id, is_read=True, title="Read 1")

        response = await client.get(
            "/api/v1/notifications/?is_read=false",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert all(not item["is_read"] for item in data["items"])

    @pytest.mark.asyncio
    async def test_list_filtered_by_is_read_true(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """?is_read=true returns only read notifications."""
        await _create_notification(db, test_user.id, is_read=False, title="Unread 1")
        await _create_notification(db, test_user.id, is_read=True, title="Read 1")
        await _create_notification(db, test_user.id, is_read=True, title="Read 2")

        response = await client.get(
            "/api/v1/notifications/?is_read=true",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert all(item["is_read"] for item in data["items"])

    @pytest.mark.asyncio
    async def test_list_does_not_show_other_users_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
    ):
        """Notifications created for admin_user are not visible to test_user."""
        await _create_notification(db, admin_user.id, title="Admin notification")
        await _create_notification(db, test_user.id, title="My notification")

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["items"][0]["title"] == "My notification"
        assert data["items"][0]["user_id"] == test_user.id

    @pytest.mark.asyncio
    async def test_list_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.get("/api/v1/notifications/")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestUnreadCountEndpoint
# ---------------------------------------------------------------------------


class TestUnreadCountEndpoint:
    """Tests for GET /api/v1/notifications/unread-count"""

    @pytest.mark.asyncio
    async def test_unread_count_zero(self, client: AsyncClient, test_token: str):
        """No notifications → count is 0."""
        response = await client.get(
            "/api/v1/notifications/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 0

    @pytest.mark.asyncio
    async def test_unread_count_only_unread(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """2 unread + 1 read → count returns 2."""
        await _create_notification(db, test_user.id, is_read=False, title="Unread 1")
        await _create_notification(db, test_user.id, is_read=False, title="Unread 2")
        await _create_notification(db, test_user.id, is_read=True, title="Read 1")

        response = await client.get(
            "/api/v1/notifications/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2

    @pytest.mark.asyncio
    async def test_unread_count_does_not_include_other_users(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
    ):
        """Unread notifications of other users are excluded from the count."""
        await _create_notification(
            db, admin_user.id, is_read=False, title="Admin unread"
        )
        await _create_notification(db, test_user.id, is_read=False, title="My unread")

        response = await client.get(
            "/api/v1/notifications/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["count"] == 1

    @pytest.mark.asyncio
    async def test_unread_count_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.get("/api/v1/notifications/unread-count")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestMarkAsReadEndpoint
# ---------------------------------------------------------------------------


class TestMarkAsReadEndpoint:
    """Tests for POST /api/v1/notifications/{notification_id}/read"""

    @pytest.mark.asyncio
    async def test_mark_single_as_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Unread notification is marked read and read_at is populated."""
        notification = await _create_notification(
            db, test_user.id, is_read=False, title="To be read"
        )

        response = await client.post(
            f"/api/v1/notifications/{notification.id}/read",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == notification.id
        assert data["is_read"] is True
        assert data["read_at"] is not None

    @pytest.mark.asyncio
    async def test_mark_already_read_is_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Marking an already-read notification succeeds (idempotent)."""
        notification = await _create_notification(
            db, test_user.id, is_read=True, title="Already read"
        )

        response = await client.post(
            f"/api/v1/notifications/{notification.id}/read",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_read"] is True

    @pytest.mark.asyncio
    async def test_cannot_mark_other_users_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_token: str,
    ):
        """Attempting to mark another user's notification as read → 404."""
        notification = await _create_notification(
            db, admin_user.id, is_read=False, title="Admin's notification"
        )

        response = await client.post(
            f"/api/v1/notifications/{notification.id}/read",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_mark_nonexistent_returns_404(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Non-existent notification ID → 404."""
        response = await client.post(
            "/api/v1/notifications/999999/read",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_mark_as_read_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """No token → 401."""
        notification = await _create_notification(db, test_user.id)
        response = await client.post(f"/api/v1/notifications/{notification.id}/read")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestMarkAllAsReadEndpoint
# ---------------------------------------------------------------------------


class TestMarkAllAsReadEndpoint:
    """Tests for POST /api/v1/notifications/read-all"""

    @pytest.mark.asyncio
    async def test_mark_all_as_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """3 unread notifications → updated=3 and all are marked read."""
        for i in range(3):
            await _create_notification(
                db, test_user.id, is_read=False, title=f"Unread {i}"
            )

        response = await client.post(
            "/api/v1/notifications/read-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["updated"] == 3

    @pytest.mark.asyncio
    async def test_mark_all_when_none_unread(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """All notifications already read → updated=0."""
        await _create_notification(db, test_user.id, is_read=True, title="Already read")

        response = await client.post(
            "/api/v1/notifications/read-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["updated"] == 0

    @pytest.mark.asyncio
    async def test_mark_all_when_no_notifications(
        self, client: AsyncClient, test_token: str
    ):
        """No notifications at all → updated=0."""
        response = await client.post(
            "/api/v1/notifications/read-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["updated"] == 0

    @pytest.mark.asyncio
    async def test_mark_all_only_affects_own(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
        admin_token: str,
    ):
        """read-all only marks the authenticated user's own notifications."""
        # Create unread notifications for both users
        await _create_notification(db, test_user.id, is_read=False, title="My unread 1")
        await _create_notification(db, test_user.id, is_read=False, title="My unread 2")
        await _create_notification(
            db, admin_user.id, is_read=False, title="Admin unread"
        )

        response = await client.post(
            "/api/v1/notifications/read-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["updated"] == 2

        # Admin's unread count should remain 1
        count_response = await client.get(
            "/api/v1/notifications/unread-count",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert count_response.json()["count"] == 1

    @pytest.mark.asyncio
    async def test_mark_all_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.post("/api/v1/notifications/read-all")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestDeleteNotificationEndpoint
# ---------------------------------------------------------------------------


class TestDeleteNotificationEndpoint:
    """Tests for DELETE /api/v1/notifications/{notification_id}"""

    @pytest.mark.asyncio
    async def test_delete_own_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Deleting own notification returns 204."""
        notification = await _create_notification(db, test_user.id, title="To delete")

        response = await client.delete(
            f"/api/v1/notifications/{notification.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_delete_own_notification_removes_it(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """After deletion the notification no longer appears in the list."""
        notification = await _create_notification(db, test_user.id, title="To delete")

        await client.delete(
            f"/api/v1/notifications/{notification.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        list_response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert list_response.json()["total"] == 0

    @pytest.mark.asyncio
    async def test_a_deleted_keyed_notification_is_not_sent_again(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        monkeypatch,
    ):
        """The keyed row is the sender's dedup ledger.

        Deleting it outright let the next sweep find no row under the key and
        send the notification again — bell, email, Telegram and the carrier's
        automation rules.
        """
        from datetime import UTC, datetime, timedelta
        from unittest.mock import MagicMock

        import celery
        from fleetmule_core.services import notification_service
        from sqlmodel import func, select

        carrier = await _make_carrier(db, usdot="7700991")
        await _give_carrier_access(db, test_user, carrier)
        app = MagicMock()
        monkeypatch.setattr(celery, "current_app", app)
        send = {
            "client_id": carrier.id,
            "document_id": 4401,
            "document_type": "Medical Card",
            "entity_name": "Jane Doe",
            "expiry_date": datetime.now(UTC) + timedelta(days=10),
            "db": db,
        }
        await notification_service.notify_document_expiring_soon(**send)
        await db.commit()
        key = notification_service.document_expiring_dedup_key(
            carrier.id, 4401, send["expiry_date"]
        )
        (row,) = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == test_user.id,
                    UserNotification.dedup_key == key,
                )
            )
        ).all()
        assert app.send_task.called, "the fixture's first send must go out"

        headers = {"Authorization": f"Bearer {test_token}"}
        deleted = await client.delete(
            f"/api/v1/notifications/{row.id}", headers=headers
        )
        assert deleted.status_code == 204

        app.reset_mock()
        await notification_service.notify_document_expiring_soon(**send)
        await db.commit()

        assert app.send_task.call_args_list == []
        count = (
            await db.exec(
                select(func.count())
                .select_from(UserNotification)
                .where(UserNotification.dedup_key == key)
            )
        ).one()
        assert count == 1
        listed = await client.get("/api/v1/notifications/", headers=headers)
        assert listed.json()["total"] == 0
        unread = await client.get("/api/v1/notifications/unread-count", headers=headers)
        assert unread.json()["count"] == 0
        again = await client.delete(f"/api/v1/notifications/{row.id}", headers=headers)
        assert again.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_other_users_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_token: str,
    ):
        """Attempting to delete another user's notification → 404."""
        notification = await _create_notification(
            db, admin_user.id, title="Admin's notification"
        )

        response = await client.delete(
            f"/api/v1/notifications/{notification.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, client: AsyncClient, test_token: str):
        """Non-existent notification ID → 404."""
        response = await client.delete(
            "/api/v1/notifications/999999",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """No token → 401."""
        notification = await _create_notification(db, test_user.id)
        response = await client.delete(f"/api/v1/notifications/{notification.id}")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestNotificationsCarrierScoping (ENG-314)
#
# A UserNotification is visible only when client_id IS NULL (global) or
# client_id is in the caller's CURRENT user_carrier_roles membership set.
# There is no admin bypass: membership is required for every carrier-scoped
# notification, regardless of system role. The same predicate must be applied
# consistently to list, unread-count, calendar and category-counts so the
# unread badge never counts notifications the list endpoint hides.
# ---------------------------------------------------------------------------


class TestNotificationsCarrierScoping:
    """Carrier-access scoping for list / unread-count / calendar / category-counts."""

    @pytest.mark.asyncio
    async def test_list_excludes_notification_for_non_member_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User is a member of carrier A but not carrier B: B's notification is
        excluded from the list; A's and the global (client_id=None) one are kept.
        """
        carrier_a = await _make_carrier(db, usdot="1000001", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="1000002", name="Carrier B")
        await _give_carrier_access(db, test_user, carrier_a)

        await _create_notification(
            db, test_user.id, title="Carrier A notif", client_id=carrier_a.id
        )
        await _create_notification(
            db, test_user.id, title="Carrier B notif", client_id=carrier_b.id
        )
        await _create_notification(
            db, test_user.id, title="Global notif", client_id=None
        )

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        titles = {item["title"] for item in data["items"]}
        assert titles == {"Carrier A notif", "Global notif"}
        assert data["total"] == 2

    @pytest.mark.asyncio
    async def test_list_excludes_notification_for_unassigned_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A notification for a carrier the user was later unassigned from is hidden."""
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select as sm_select

        carrier = await _make_carrier(db, usdot="1000003", name="Removed Carrier")
        await _give_carrier_access(db, test_user, carrier)

        await _create_notification(
            db, test_user.id, title="Soon to be hidden", client_id=carrier.id
        )

        # Revoke membership — simulate the user being removed from the carrier.
        result = await db.execute(
            sm_select(UserCarrierRole).where(
                UserCarrierRole.user_id == test_user.id,
                UserCarrierRole.carrier_id == carrier.id,
            )
        )
        for role_row in result.scalars().all():
            await role_row.delete(db)

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["total"] == 0

    @pytest.mark.asyncio
    async def test_unread_count_excludes_non_member_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Unread badge count matches the visible-list scoping."""
        carrier_a = await _make_carrier(db, usdot="1000004", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="1000005", name="Carrier B")
        await _give_carrier_access(db, test_user, carrier_a)

        await _create_notification(
            db, test_user.id, is_read=False, title="A unread", client_id=carrier_a.id
        )
        await _create_notification(
            db, test_user.id, is_read=False, title="B unread", client_id=carrier_b.id
        )
        await _create_notification(
            db, test_user.id, is_read=False, title="Global unread", client_id=None
        )

        response = await client.get(
            "/api/v1/notifications/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["count"] == 2

    @pytest.mark.asyncio
    async def test_calendar_excludes_non_member_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """The calendar aggregate only counts notifications from accessible carriers."""
        from datetime import UTC, datetime

        carrier_a = await _make_carrier(db, usdot="1000006", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="1000007", name="Carrier B")
        await _give_carrier_access(db, test_user, carrier_a)

        today = datetime.now(UTC)
        month_str = today.strftime("%Y-%m")

        await _create_notification(
            db, test_user.id, title="A notif", client_id=carrier_a.id
        )
        await _create_notification(
            db, test_user.id, title="B notif", client_id=carrier_b.id
        )
        await _create_notification(
            db, test_user.id, title="Global notif", client_id=None
        )

        response = await client.get(
            f"/api/v1/notifications/calendar?month={month_str}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["count"] == 2  # Carrier A + global, not Carrier B

    @pytest.mark.asyncio
    async def test_category_counts_excludes_non_member_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Category totals only reflect notifications from accessible carriers."""
        carrier_a = await _make_carrier(db, usdot="1000008", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="1000009", name="Carrier B")
        await _give_carrier_access(db, test_user, carrier_a)

        await _create_notification(
            db,
            test_user.id,
            is_read=False,
            title="A notif",
            client_id=carrier_a.id,
        )
        await _create_notification(
            db,
            test_user.id,
            is_read=False,
            title="B notif",
            client_id=carrier_b.id,
        )
        await _create_notification(
            db,
            test_user.id,
            is_read=False,
            title="Global notif",
            client_id=None,
        )

        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        system_category = next(item for item in data if item["category"] == "system")
        # Default NotificationType.system → "system" category.
        # Only Carrier A + global count; Carrier B is excluded.
        assert system_category["total"] == 2
        assert system_category["unread"] == 2

    @pytest.mark.asyncio
    async def test_admin_without_membership_does_not_see_carrier_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No admin bypass: an admin lacking explicit carrier membership does
        not see that carrier's notification, even though it targets them.
        """
        carrier = await _make_carrier(db, usdot="1000010", name="No Access Carrier")
        await _create_notification(
            db, admin_user.id, title="Carrier notif", client_id=carrier.id
        )
        await _create_notification(
            db, admin_user.id, title="Global notif", client_id=None
        )

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["items"][0]["title"] == "Global notif"

    @pytest.mark.asyncio
    async def test_list_excludes_notification_for_soft_deleted_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Phantom carrier regression (ENG-451): a carrier soft-delete leaves the
        user's ``user_carrier_roles`` row behind, so without filtering on
        ``deleted_at`` in ``get_carrier_ids`` its notification would keep showing
        up even though the carrier no longer appears anywhere else in the UI.
        """
        from datetime import UTC, datetime

        carrier = await _make_carrier(db, usdot="1000011", name="Deleted Carrier")
        await _give_carrier_access(db, test_user, carrier)

        await _create_notification(
            db, test_user.id, title="Phantom notif", client_id=carrier.id
        )
        await _create_notification(
            db, test_user.id, title="Global notif", client_id=None
        )

        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["items"][0]["title"] == "Global notif"

    @pytest.mark.asyncio
    async def test_list_includes_carrier_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Each notification is attributed to its carrier by name so a user on
        multiple carriers can tell them apart (ENG-451).
        """
        carrier = await _make_carrier(db, usdot="1000012", name="Acme Trucking")
        await _give_carrier_access(db, test_user, carrier)

        await _create_notification(
            db, test_user.id, title="Carrier notif", client_id=carrier.id
        )
        await _create_notification(
            db, test_user.id, title="Global notif", client_id=None
        )

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = {item["title"]: item for item in response.json()["items"]}
        assert items["Carrier notif"]["carrier_name"] == "Acme Trucking"
        assert items["Global notif"]["carrier_name"] is None


# ---------------------------------------------------------------------------
# Ledger rows must never reach the bell
# ---------------------------------------------------------------------------


class TestSuppressedRowsAreNotNotifications:
    """``in_app_suppressed`` rows are dedup bookkeeping, not notifications.

    A keyed send writes a row for *every* recipient it reached, including one
    who turned in-app off for that type — that row is the ledger the key
    matches on next run, and skipping it is what would let a rerun re-send the
    email. The flag carries the preference instead, and every in-app read has
    to exclude it (``in_app_visible`` in fleetmule-core).

    Without that, turning a notification type off does the opposite of what it
    says: the email stops and the bell entry appears anyway.
    """

    @pytest.mark.asyncio
    async def test_a_ledger_row_is_not_listed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        await _create_notification(db, test_user.id, title="Visible")
        await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )

        response = await client.get(
            "/api/v1/notifications/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert [n["title"] for n in data["items"]] == ["Visible"]
        assert data["total"] == 1

    @pytest.mark.asyncio
    async def test_a_ledger_row_is_not_in_the_unread_badge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        await _create_notification(db, test_user.id, title="Visible")
        await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )

        response = await client.get(
            "/api/v1/notifications/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["count"] == 1

    @pytest.mark.asyncio
    async def test_a_ledger_row_is_not_in_the_category_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        await _create_notification(db, test_user.id, title="Visible")
        await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )

        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        total = sum(c["total"] for c in response.json())
        assert total == 1

    @pytest.mark.asyncio
    async def test_a_ledger_row_is_not_on_the_calendar(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """The calendar builds its own query rather than reusing the listing's,
        so the shared predicate reaching it is worth asserting rather than
        assuming."""
        from datetime import UTC, datetime

        await _create_notification(db, test_user.id, title="Visible")
        await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )
        month = datetime.now(UTC).strftime("%Y-%m")

        response = await client.get(
            f"/api/v1/notifications/calendar?month={month}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert sum(day["count"] for day in response.json()) == 1

    @pytest.mark.asyncio
    async def test_a_ledger_row_cannot_be_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Deleting one would drop the dedup state that stops the next run
        mailing this recipient again."""
        ledger = await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )

        response = await client.delete(
            f"/api/v1/notifications/{ledger.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404
        assert await db.get(UserNotification, ledger.id) is not None

    @pytest.mark.asyncio
    async def test_a_ledger_row_cannot_be_fetched_by_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """It is not the recipient's notification to read or delete."""
        ledger = await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )

        response = await client.post(
            f"/api/v1/notifications/{ledger.id}/read",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_read_all_leaves_ledger_rows_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Marking one read is what proves the recipient saw it. A row they
        were never shown must not acquire that claim."""
        ledger = await _create_notification(
            db, test_user.id, title="Ledger only", in_app_suppressed=True
        )

        response = await client.post(
            "/api/v1/notifications/read-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        await db.refresh(ledger)
        assert ledger.is_read is False
