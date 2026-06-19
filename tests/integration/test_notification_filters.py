"""
Integration tests for new notification filter/aggregation endpoints.

Covers:
  GET  /api/v1/notifications/?category=...
  GET  /api/v1/notifications/?date_from=...&date_to=...
  GET  /api/v1/notifications/calendar?month=YYYY-MM
  GET  /api/v1/notifications/category-counts
"""

from datetime import UTC, datetime, timedelta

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
# Helpers
# ---------------------------------------------------------------------------


async def _create_notification(
    db: AsyncSession,
    user_id: int,
    *,
    notif_type: NotificationType = NotificationType.system,
    is_read: bool = False,
    title: str = "Test notification",
    created_at: datetime | None = None,
) -> UserNotification:
    n = UserNotification(
        user_id=user_id,
        type=notif_type,
        title=title,
        message="Test message",
        priority=NotificationPriority.normal,
        is_read=is_read,
    )
    await n.save(db)
    # Override created_at after saving (SQLite doesn't enforce NOT NULL on defaults)
    if created_at is not None:
        n.created_at = created_at
        await n.save(db)
    return n


# ---------------------------------------------------------------------------
# TestNotificationCategoryFilter
# ---------------------------------------------------------------------------


class TestNotificationCategoryFilter:
    """Tests for GET /api/v1/notifications/?category=..."""

    @pytest.mark.asyncio
    async def test_filter_by_system_category(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """system category returns only system-type notifications."""
        await _create_notification(db, test_user.id, notif_type=NotificationType.system_announcement)
        await _create_notification(db, test_user.id, notif_type=NotificationType.system)
        await _create_notification(db, test_user.id, notif_type=NotificationType.task_assigned)

        response = await client.get(
            "/api/v1/notifications/?category=system",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2  # system + system_announcement both in "system"

    @pytest.mark.asyncio
    async def test_filter_by_tasks_category(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """tasks category returns only task-type notifications."""
        await _create_notification(db, test_user.id, notif_type=NotificationType.task_assigned)
        await _create_notification(db, test_user.id, notif_type=NotificationType.task_completed)
        await _create_notification(db, test_user.id, notif_type=NotificationType.system_announcement)

        response = await client.get(
            "/api/v1/notifications/?category=tasks",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert all(
            item["type"] in ("task_assigned", "task_completed", "task_due_soon")
            for item in data["items"]
        )

    @pytest.mark.asyncio
    async def test_filter_by_hiring_category(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """hiring category returns candidate-related notifications."""
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.candidate_application_submitted
        )
        await _create_notification(db, test_user.id, notif_type=NotificationType.task_assigned)

        response = await client.get(
            "/api/v1/notifications/?category=hiring",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["items"][0]["type"] == "candidate_application_submitted"

    @pytest.mark.asyncio
    async def test_invalid_category_returns_400(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Invalid category value → 400."""
        response = await client.get(
            "/api/v1/notifications/?category=bogus",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_category_combined_with_is_read_filter(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """category and is_read filters can be combined."""
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned, is_read=False
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned, is_read=True
        )

        response = await client.get(
            "/api/v1/notifications/?category=tasks&is_read=false",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert not data["items"][0]["is_read"]


# ---------------------------------------------------------------------------
# TestNotificationDateRangeFilter
# ---------------------------------------------------------------------------


class TestNotificationDateRangeFilter:
    """Tests for GET /api/v1/notifications/?date_from=...&date_to=..."""

    @pytest.mark.asyncio
    async def test_filter_date_from(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """date_from param is accepted and returns a valid response."""
        await _create_notification(db, test_user.id, title="A notification")

        # Use params dict so httpx handles URL encoding of the datetime
        now = datetime.now(UTC)
        cutoff = (now - timedelta(days=1)).isoformat()

        response = await client.get(
            "/api/v1/notifications/",
            params={"date_from": cutoff},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "total" in data

    @pytest.mark.asyncio
    async def test_filter_date_to(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """date_to param is accepted and returns a valid response."""
        await _create_notification(db, test_user.id, title="A notification")

        now = datetime.now(UTC)
        past = (now - timedelta(days=1)).isoformat()

        response = await client.get(
            "/api/v1/notifications/",
            params={"date_to": past},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# TestNotificationCalendar
# ---------------------------------------------------------------------------


class TestNotificationCalendar:
    """Tests for GET /api/v1/notifications/calendar"""

    @pytest.mark.asyncio
    async def test_calendar_empty_month(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """No notifications in the month → empty list."""
        response = await client.get(
            "/api/v1/notifications/calendar?month=2020-01",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_calendar_invalid_month_format(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Invalid month format → 422 (fails regex pattern validation)."""
        response = await client.get(
            "/api/v1/notifications/calendar?month=June-2026",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_calendar_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.get("/api/v1/notifications/calendar?month=2026-06")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_calendar_month_required(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Missing month parameter → 422."""
        response = await client.get(
            "/api/v1/notifications/calendar",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_calendar_response_structure(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Calendar endpoint returns correctly structured entries."""
        await _create_notification(db, test_user.id, title="A notification")

        # Use a future month that won't have any notifications — just test structure
        response = await client.get(
            "/api/v1/notifications/calendar?month=2026-06",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        # Each item must have date, count, has_unread, categories
        for item in items:
            assert "date" in item
            assert "count" in item
            assert "has_unread" in item
            assert "categories" in item
            assert isinstance(item["count"], int)
            assert isinstance(item["has_unread"], bool)
            assert isinstance(item["categories"], dict)

    @pytest.mark.asyncio
    async def test_calendar_categories_breakdown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Calendar response includes per-category counts for each day."""
        from datetime import date

        # Force all test notifications into 2020-03-15 via created_at override
        target_dt = datetime(2020, 3, 15, 12, 0, 0, tzinfo=UTC)

        n1 = await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned
        )
        n1.created_at = target_dt
        await n1.save(db)

        n2 = await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_completed
        )
        n2.created_at = target_dt
        await n2.save(db)

        n3 = await _create_notification(
            db, test_user.id, notif_type=NotificationType.system_announcement
        )
        n3.created_at = target_dt
        await n3.save(db)

        response = await client.get(
            "/api/v1/notifications/calendar?month=2020-03",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        # There should be exactly one day entry
        assert len(items) == 1
        day = items[0]
        assert day["date"] == "2020-03-15"
        assert day["count"] == 3
        # tasks category: 2 (task_assigned + task_completed)
        assert day["categories"].get("tasks") == 2
        # system category: 1 (system_announcement)
        assert day["categories"].get("system") == 1

    @pytest.mark.asyncio
    async def test_calendar_only_own_user_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
    ):
        """Calendar aggregation only counts the authenticated user's notifications."""
        target_dt = datetime(2020, 4, 10, 8, 0, 0, tzinfo=UTC)

        n_mine = await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned
        )
        n_mine.created_at = target_dt
        await n_mine.save(db)

        n_other = await _create_notification(
            db, admin_user.id, notif_type=NotificationType.task_assigned
        )
        n_other.created_at = target_dt
        await n_other.save(db)

        response = await client.get(
            "/api/v1/notifications/calendar?month=2020-04",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["count"] == 1  # only own notification counted


# ---------------------------------------------------------------------------
# TestNotificationCategoryCounts
# ---------------------------------------------------------------------------


class TestNotificationCategoryCounts:
    """Tests for GET /api/v1/notifications/category-counts"""

    @pytest.mark.asyncio
    async def test_category_counts_empty(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """No notifications → all categories return zero counts."""
        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 7  # 7 categories
        for item in items:
            assert item["total"] == 0
            assert item["unread"] == 0

    @pytest.mark.asyncio
    async def test_category_counts_with_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """task_assigned notifications increment tasks category."""
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned, is_read=False
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned, is_read=True
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.system_announcement, is_read=False
        )

        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        category_map = {item["category"]: item for item in items}

        tasks = category_map["tasks"]
        assert tasks["total"] == 2
        assert tasks["unread"] == 1

        system = category_map["system"]
        assert system["total"] == 1
        assert system["unread"] == 1

    @pytest.mark.asyncio
    async def test_category_counts_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.get("/api/v1/notifications/category-counts")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_category_counts_structure(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Response has expected fields."""
        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        expected_categories = {
            "compliance",
            "monitoring",
            "system",
            "hiring",
            "documents",
            "tasks",
            "safety",
        }
        returned_categories = {item["category"] for item in items}
        assert returned_categories == expected_categories
