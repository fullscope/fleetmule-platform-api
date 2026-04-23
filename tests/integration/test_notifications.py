"""
Integration tests for Notification endpoints.

Covers:
  GET  /api/v1/notifications/
  GET  /api/v1/notifications/unread-count
  POST /api/v1/notifications/{notification_id}/read
  POST /api/v1/notifications/read-all
  DELETE /api/v1/notifications/{notification_id}
"""

import pytest
from fleetmule_core.models.notification import (
    NotificationPriority,
    NotificationType,
    UserNotification,
)
from fleetmule_core.models.user import User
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
