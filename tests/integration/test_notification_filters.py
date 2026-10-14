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
from fleetmule_core.models.notification_preferences import EVENT_CATALOG
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints.notifications import (
    _PAGE_CATEGORY_FOR_CATALOG,
    _PAGE_CATEGORY_OVERRIDES,
    NOTIFICATION_CATEGORY_MAP,
)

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
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.system_announcement
        )
        await _create_notification(db, test_user.id, notif_type=NotificationType.system)
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned
        )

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
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_completed
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.system_announcement
        )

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
            db,
            test_user.id,
            notif_type=NotificationType.candidate_application_submitted,
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned
        )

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
    @pytest.mark.parametrize("month", ["2026-13", "2026-00", "0000-01"])
    async def test_calendar_month_that_does_not_exist_returns_422(
        self,
        client: AsyncClient,
        test_token: str,
        month: str,
    ):
        """A value the YYYY-MM pattern admits but no calendar has → 422, not 500."""
        response = await client.get(
            f"/api/v1/notifications/calendar?month={month}",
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


class TestNotificationCalendarFilters:
    """The calendar takes the list's filters, so a day's count matches its items."""

    @pytest.mark.asyncio
    async def test_calendar_counts_only_the_filtered_items(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        day = datetime(2020, 5, 6, 12, 0, tzinfo=UTC)
        await _create_notification(
            db,
            test_user.id,
            notif_type=NotificationType.candidate_lead_created,
            created_at=day,
        )
        await _create_notification(
            db,
            test_user.id,
            notif_type=NotificationType.candidate_flagged,
            is_read=True,
            created_at=day,
        )
        await _create_notification(
            db,
            test_user.id,
            notif_type=NotificationType.vehicle_pm_due,
            created_at=day,
        )
        headers = {"Authorization": f"Bearer {test_token}"}

        async def count(query: str) -> int | None:
            response = await client.get(
                f"/api/v1/notifications/calendar?month=2020-05{query}", headers=headers
            )
            assert response.status_code == 200, response.text
            days = response.json()
            return days[0]["count"] if days else None

        assert await count("") == 3
        assert await count("&category=hiring") == 2
        assert await count("&is_read=false") == 2
        assert await count("&category=hiring&is_read=false") == 1
        assert await count("&category=tasks") is None

    @pytest.mark.asyncio
    async def test_calendar_invalid_category_returns_400(
        self, client: AsyncClient, test_token: str
    ):
        response = await client.get(
            "/api/v1/notifications/calendar?month=2020-05&category=recruiting",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400


class TestNotificationCalendarTimezone:
    """Days and the month window are taken in the caller's ``tz``."""

    async def _calendar(self, client: AsyncClient, token: str, query: str) -> dict:
        response = await client.get(
            f"/api/v1/notifications/calendar?{query}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, response.text
        return {d["date"]: d["count"] for d in response.json()}

    @pytest.mark.asyncio
    async def test_late_evening_in_chicago_stays_on_its_local_day(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """23:30 CDT on Oct 31 is 04:30Z on Nov 1: October in Chicago, November in UTC."""
        await _create_notification(
            db, test_user.id, created_at=datetime(2026, 11, 1, 4, 30, tzinfo=UTC)
        )

        chicago = "tz=America/Chicago"
        assert await self._calendar(client, test_token, f"month=2026-10&{chicago}") == {
            "2026-10-31": 1
        }
        assert (
            await self._calendar(client, test_token, f"month=2026-11&{chicago}") == {}
        )
        assert await self._calendar(client, test_token, "month=2026-11") == {
            "2026-11-01": 1
        }

    @pytest.mark.asyncio
    async def test_chicago_month_with_the_dst_change_on_its_first_day(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """DST ends 02:00 CDT on 2026-11-01; both window ends use their own offset."""
        stamps = [
            datetime(2026, 11, 1, 4, 59, tzinfo=UTC),  # Oct 31 23:59 CDT
            datetime(2026, 11, 1, 5, 30, tzinfo=UTC),  # Nov 1 00:30 CDT
            datetime(2026, 11, 2, 5, 30, tzinfo=UTC),  # Nov 1 23:30 CST
            datetime(2026, 12, 1, 5, 30, tzinfo=UTC),  # Nov 30 23:30 CST
            datetime(2026, 12, 1, 6, 0, tzinfo=UTC),  # Dec 1 00:00 CST
        ]
        for stamp in stamps:
            await _create_notification(db, test_user.id, created_at=stamp)

        days = await self._calendar(
            client, test_token, "month=2026-11&tz=America/Chicago"
        )

        assert days == {"2026-11-01": 2, "2026-11-30": 1}

    @pytest.mark.asyncio
    async def test_kolkata_half_hour_offset(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """19:00Z on Oct 31 is 00:30 IST on Nov 1."""
        await _create_notification(
            db, test_user.id, created_at=datetime(2026, 10, 31, 19, 0, tzinfo=UTC)
        )

        assert await self._calendar(
            client, test_token, "month=2026-11&tz=Asia/Kolkata"
        ) == {"2026-11-01": 1}
        assert await self._calendar(client, test_token, "month=2026-10") == {
            "2026-10-31": 1
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tz", ["Mars/Olympus", "../../etc/passwd", ""])
    async def test_unknown_timezone_returns_422(
        self, client: AsyncClient, test_token: str, tz: str
    ):
        response = await client.get(
            "/api/v1/notifications/calendar",
            params={"month": "2026-10", "tz": tz},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422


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
        assert len(items) == len(NOTIFICATION_CATEGORY_MAP)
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
            db,
            test_user.id,
            notif_type=NotificationType.system_announcement,
            is_read=False,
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
            "claims",
            "autopilot",
            "molly",
            "billing",
        }
        returned_categories = {item["category"] for item in items}
        assert returned_categories == expected_categories

    @pytest.mark.asyncio
    async def test_category_unread_counts_add_up_to_the_bell(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """One unread notification of every type: the categories hold them all."""
        for notif_type in NotificationType:
            await _create_notification(db, test_user.id, notif_type=notif_type)
        headers = {"Authorization": f"Bearer {test_token}"}

        counts = await client.get(
            "/api/v1/notifications/category-counts", headers=headers
        )
        bell = await client.get("/api/v1/notifications/unread-count", headers=headers)

        assert bell.json()["count"] == len(NotificationType)
        assert sum(c["unread"] for c in counts.json()) == len(NotificationType)


class TestNotificationCategoryMap:
    """Every stored notification type has exactly one page category."""

    def test_every_notification_type_has_one_category(self):
        mapped = [t for types in NOTIFICATION_CATEGORY_MAP.values() for t in types]

        assert len(mapped) == len(set(mapped)), "a type sits in two categories"
        assert set(mapped) == set(NotificationType)

    def test_catalog_events_keep_the_catalog_category(self):
        """Derived from the catalog, translated only where the page's name differs."""
        type_to_category = {
            t: cat for cat, types in NOTIFICATION_CATEGORY_MAP.items() for t in types
        }
        checked = 0
        for event, config in EVENT_CATALOG.items():
            notif_type = NotificationType(event.value)
            if notif_type in _PAGE_CATEGORY_OVERRIDES:
                continue
            expected = _PAGE_CATEGORY_FOR_CATALOG.get(config.category, config.category)
            assert type_to_category[notif_type] == expected, notif_type
            checked += 1
        assert checked > 30


# ---------------------------------------------------------------------------
# TestNotificationDesignTabCategories
# ---------------------------------------------------------------------------
# The Pencil 2.1/2.2 design has three named category tabs:
#   Compliance, Monitoring, System
# These map directly to the category values in NOTIFICATION_CATEGORY_MAP.
# ---------------------------------------------------------------------------


class TestNotificationDesignTabCategories:
    """Verify the three Pencil design tab categories work end-to-end."""

    @pytest.mark.asyncio
    async def test_compliance_tab_returns_compliance_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """compliance tab: document_expiring_soon, clearinghouse, mvr, psp, pev,
        background_check types are all included; task types are excluded."""
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.document_expiring_soon
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.mvr_completed
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.psp_completed
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.task_assigned
        )

        response = await client.get(
            "/api/v1/notifications/?category=compliance",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        returned_types = {item["type"] for item in data["items"]}
        assert "task_assigned" not in returned_types

    @pytest.mark.asyncio
    async def test_monitoring_tab_returns_fleet_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """monitoring tab: vehicle_inspection_found, vehicle_pm_due,
        work_order_created are included; compliance types are excluded."""
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.vehicle_inspection_found
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.vehicle_pm_due
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.work_order_created
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.document_expiring_soon
        )

        response = await client.get(
            "/api/v1/notifications/?category=monitoring",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        returned_types = {item["type"] for item in data["items"]}
        assert "document_expiring_soon" not in returned_types

    @pytest.mark.asyncio
    async def test_system_tab_returns_system_notifications(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """system tab: system and system_announcement types included."""
        await _create_notification(db, test_user.id, notif_type=NotificationType.system)
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.system_announcement
        )
        await _create_notification(
            db, test_user.id, notif_type=NotificationType.vehicle_pm_due
        )

        response = await client.get(
            "/api/v1/notifications/?category=system",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        returned_types = {item["type"] for item in data["items"]}
        assert "vehicle_pm_due" not in returned_types

    @pytest.mark.asyncio
    async def test_calendar_compliance_category_in_breakdown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Calendar per-day breakdown includes compliance category for colored pills."""
        target_dt = datetime(2025, 6, 20, 10, 0, 0, tzinfo=UTC)

        n = await _create_notification(
            db, test_user.id, notif_type=NotificationType.document_expiring_soon
        )
        n.created_at = target_dt
        await n.save(db)

        n2 = await _create_notification(
            db, test_user.id, notif_type=NotificationType.vehicle_inspection_found
        )
        n2.created_at = target_dt
        await n2.save(db)

        response = await client.get(
            "/api/v1/notifications/calendar?month=2025-06",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        day = items[0]
        assert day["date"] == "2025-06-20"
        assert day["count"] == 2
        # Colored pills: compliance=1 (document_expiring_soon), monitoring=1 (vehicle_inspection_found)
        assert day["categories"].get("compliance") == 1
        assert day["categories"].get("monitoring") == 1

    @pytest.mark.asyncio
    async def test_calendar_system_category_in_breakdown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Calendar per-day breakdown includes system category for colored pills."""
        target_dt = datetime(2025, 7, 15, 9, 0, 0, tzinfo=UTC)

        n = await _create_notification(
            db, test_user.id, notif_type=NotificationType.system_announcement
        )
        n.created_at = target_dt
        await n.save(db)

        response = await client.get(
            "/api/v1/notifications/calendar?month=2025-07",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["categories"].get("system") == 1

    @pytest.mark.asyncio
    async def test_category_counts_compliance_tab(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """category-counts endpoint returns compliance counts for the Compliance tab badge."""
        await _create_notification(
            db,
            test_user.id,
            notif_type=NotificationType.clearinghouse_completed,
            is_read=False,
        )
        await _create_notification(
            db,
            test_user.id,
            notif_type=NotificationType.background_check_completed,
            is_read=True,
        )

        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        cat_map = {item["category"]: item for item in items}
        compliance = cat_map["compliance"]
        assert compliance["total"] == 2
        assert compliance["unread"] == 1

    @pytest.mark.asyncio
    async def test_category_counts_monitoring_tab(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """category-counts endpoint returns monitoring counts for the Monitoring tab badge."""
        await _create_notification(
            db,
            test_user.id,
            notif_type=NotificationType.work_order_created,
            is_read=False,
        )

        response = await client.get(
            "/api/v1/notifications/category-counts",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        cat_map = {item["category"]: item for item in items}
        monitoring = cat_map["monitoring"]
        assert monitoring["total"] == 1
        assert monitoring["unread"] == 1
