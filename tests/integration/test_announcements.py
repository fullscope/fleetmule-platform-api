"""
Integration tests for Announcement endpoints.

Covers:
  GET  /api/v1/announcements/
  GET  /api/v1/announcements/unread-count
  GET  /api/v1/announcements/{announcement_id}
  POST /api/v1/announcements/
  PATCH /api/v1/announcements/{announcement_id}
  DELETE /api/v1/announcements/{announcement_id}
  POST /api/v1/announcements/{announcement_id}/view
  POST /api/v1/announcements/view-all
  POST /api/v1/announcements/image
  GET  /api/v1/announcements/image/{filename}
"""

import re
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.announcement import Announcement
from fleetmule_core.models.announcement_view import AnnouncementView
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_announcement(
    db: AsyncSession,
    *,
    title: str = "Test Announcement",
    content: str = "Test content",
    is_published: bool = True,
    created_by_id: int | None = None,
    published_at: datetime | None = None,
) -> Announcement:
    """Persist and return an Announcement.

    ``published_at`` overrides the default timestamp (now when published,
    None when draft) — used by the account-age cutoff tests.
    """
    announcement = Announcement(
        title=title,
        content=content,
        is_published=is_published,
        published_at=published_at or (datetime.now(UTC) if is_published else None),
        created_by_id=created_by_id,
    )
    await announcement.save(db)
    return announcement


async def _mark_viewed(db: AsyncSession, announcement_id: int, user_id: int) -> None:
    """Insert an AnnouncementView row directly."""
    from datetime import UTC, datetime

    view = AnnouncementView(
        announcement_id=announcement_id,
        user_id=user_id,
        viewed_at=datetime.now(UTC),
    )
    await view.save(db)


# ---------------------------------------------------------------------------
# TestAnnouncementsListEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsListEndpoint:
    """Tests for GET /api/v1/announcements/"""

    @pytest.mark.asyncio
    async def test_list_returns_published_announcements(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Published announcements are visible to any authenticated user."""
        await _create_announcement(db, title="Published 1", is_published=True)
        await _create_announcement(db, title="Published 2", is_published=True)

        response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2

    @pytest.mark.asyncio
    async def test_list_hides_drafts_from_regular_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Unpublished announcements are not visible to regular users."""
        await _create_announcement(db, title="Published", is_published=True)
        await _create_announcement(db, title="Draft", is_published=False)

        response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["items"][0]["title"] == "Published"

    @pytest.mark.asyncio
    async def test_list_admin_can_see_drafts_with_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can see drafts when ?include_drafts=true."""
        await _create_announcement(db, title="Published", is_published=True)
        await _create_announcement(db, title="Draft", is_published=False)

        response = await client.get(
            "/api/v1/announcements/?include_drafts=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2

    @pytest.mark.asyncio
    async def test_list_regular_user_cannot_see_drafts_with_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user still can't see drafts even with ?include_drafts=true."""
        await _create_announcement(db, title="Published", is_published=True)
        await _create_announcement(db, title="Draft", is_published=False)

        response = await client.get(
            "/api/v1/announcements/?include_drafts=true",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1

    @pytest.mark.asyncio
    async def test_list_is_viewed_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """is_viewed is True for announcements the user has viewed, False otherwise."""
        viewed = await _create_announcement(db, title="Viewed")
        await _create_announcement(db, title="Not Viewed")

        await _mark_viewed(db, viewed.id, test_user.id)

        response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = {item["title"]: item for item in response.json()["items"]}
        assert items["Viewed"]["is_viewed"] is True
        assert items["Not Viewed"]["is_viewed"] is False

    @pytest.mark.asyncio
    async def test_list_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.get("/api/v1/announcements/")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_empty(self, client: AsyncClient, test_token: str):
        """No announcements → empty list."""
        response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        assert response.json()["total"] == 0


# ---------------------------------------------------------------------------
# TestAnnouncementsUnreadCountEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsUnreadCountEndpoint:
    """Tests for GET /api/v1/announcements/unread-count"""

    @pytest.mark.asyncio
    async def test_unread_count_zero_when_no_announcements(
        self, client: AsyncClient, test_token: str
    ):
        """No announcements → count is 0."""
        response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        assert response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_unread_count_correct(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """3 published, 1 viewed → count is 2."""
        a1 = await _create_announcement(db, title="A1")
        await _create_announcement(db, title="A2")
        await _create_announcement(db, title="A3")
        await _mark_viewed(db, a1.id, test_user.id)

        response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        assert response.json()["count"] == 2

    @pytest.mark.asyncio
    async def test_unread_count_excludes_drafts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Drafts are not counted in the unread count."""
        await _create_announcement(db, title="Published", is_published=True)
        await _create_announcement(db, title="Draft", is_published=False)

        response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        assert response.json()["count"] == 1

    @pytest.mark.asyncio
    async def test_unread_count_decreases_after_viewing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """After marking as viewed, unread count decreases."""
        announcement = await _create_announcement(db)

        # Initially unread
        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert count_response.json()["count"] == 1

        # Mark as viewed via the API
        await client.post(
            f"/api/v1/announcements/{announcement.id}/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert count_response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_unread_count_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.get("/api/v1/announcements/unread-count")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsGetEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsGetEndpoint:
    """Tests for GET /api/v1/announcements/{announcement_id}"""

    @pytest.mark.asyncio
    async def test_get_published_announcement(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Published announcement is accessible to any user."""
        announcement = await _create_announcement(db, title="My Announcement")

        response = await client.get(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == announcement.id
        assert data["title"] == "My Announcement"
        assert data["is_viewed"] is False

    @pytest.mark.asyncio
    async def test_get_draft_returns_404_for_regular_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Draft announcements return 404 for regular users."""
        announcement = await _create_announcement(db, is_published=False)

        response = await client.get(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_draft_accessible_to_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Admins can retrieve draft announcements."""
        announcement = await _create_announcement(db, is_published=False)

        response = await client.get(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["is_published"] is False

    @pytest.mark.asyncio
    async def test_get_nonexistent_returns_404(
        self, client: AsyncClient, test_token: str
    ):
        """Non-existent ID → 404."""
        response = await client.get(
            "/api/v1/announcements/999999",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_requires_auth(self, client: AsyncClient, db: AsyncSession):
        """No token → 401."""
        announcement = await _create_announcement(db)
        response = await client.get(f"/api/v1/announcements/{announcement.id}")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsCreateEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsCreateEndpoint:
    """Tests for POST /api/v1/announcements/"""

    @pytest.mark.asyncio
    async def test_create_announcement_as_admin(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create an announcement."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "New Feature", "content": "Details here"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["title"] == "New Feature"
        assert data["content"] == "Details here"
        assert data["is_published"] is False
        assert data["published_at"] is None
        assert data["created_by_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_create_announcement_as_super_admin(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can create an announcement."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "SA Announcement", "content": "Content"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_announcement_sets_published_at_when_published(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """When is_published=True, published_at is set automatically."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "Live Now", "content": "Content", "is_published": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["is_published"] is True
        assert data["published_at"] is not None

    @pytest.mark.asyncio
    async def test_create_announcement_forbidden_for_regular_user(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Regular user gets 403 when creating an announcement."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "Unauthorized", "content": "Content"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "No Auth", "content": "Content"},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsUpdateEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsUpdateEndpoint:
    """Tests for PATCH /api/v1/announcements/{announcement_id}"""

    @pytest.mark.asyncio
    async def test_partial_update_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Partial update only changes the specified fields."""
        announcement = await _create_announcement(
            db, title="Old Title", content="Old Content"
        )

        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={"title": "New Title"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "New Title"
        assert data["content"] == "Old Content"

    @pytest.mark.asyncio
    async def test_update_publish_sets_published_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Transitioning is_published from False to True auto-sets published_at."""
        announcement = await _create_announcement(db, is_published=False)
        assert announcement.published_at is None

        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={"is_published": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_published"] is True
        assert data["published_at"] is not None

    @pytest.mark.asyncio
    async def test_update_already_published_does_not_reset_published_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Updating an already-published announcement doesn't reset published_at."""
        announcement = await _create_announcement(db, is_published=True)

        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={"title": "Updated Title", "is_published": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # published_at should remain unchanged
        assert data["published_at"] is not None

    @pytest.mark.asyncio
    async def test_republish_keeps_first_published_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
        test_token: str,
    ):
        """Unpublish then republish keeps the first ``published_at``: news that
        predates an account stays viewed for it, and the list order holds."""
        old = await _create_announcement(
            db, title="Old News", published_at=datetime.now(UTC) - timedelta(days=30)
        )
        await _create_announcement(
            db, title="Newer News", published_at=datetime.now(UTC) - timedelta(days=1)
        )
        admin = {"Authorization": f"Bearer {admin_token}"}
        before = (
            await client.get(f"/api/v1/announcements/{old.id}", headers=admin)
        ).json()["published_at"]

        for is_published in (False, True):
            response = await client.patch(
                f"/api/v1/announcements/{old.id}",
                json={"is_published": is_published},
                headers=admin,
            )
            assert response.status_code == 200
        assert response.json()["published_at"] == before

        user = {"Authorization": f"Bearer {test_token}"}
        count = await client.get("/api/v1/announcements/unread-count", headers=user)
        assert count.json()["count"] == 0
        items = (await client.get("/api/v1/announcements/", headers=user)).json()[
            "items"
        ]
        assert [item["title"] for item in items] == ["Newer News", "Old News"]
        assert items[1]["is_viewed"] is True

    @pytest.mark.asyncio
    async def test_update_forbidden_for_regular_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Regular user gets 403 when updating an announcement."""
        announcement = await _create_announcement(db)

        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={"title": "Hacked"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_update_nonexistent_returns_404(
        self, client: AsyncClient, admin_token: str
    ):
        """Non-existent announcement → 404."""
        response = await client.patch(
            "/api/v1/announcements/999999",
            json={"title": "Ghost"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_requires_auth(self, client: AsyncClient, db: AsyncSession):
        """No token → 401."""
        announcement = await _create_announcement(db)
        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={"title": "No Auth"},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsDeleteEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsDeleteEndpoint:
    """Tests for DELETE /api/v1/announcements/{announcement_id}"""

    @pytest.mark.asyncio
    async def test_delete_announcement_as_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Admin can delete an announcement → 204."""
        announcement = await _create_announcement(db)

        response = await client.delete(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_delete_announcement_as_super_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        """Super admin can delete an announcement."""
        announcement = await _create_announcement(db)

        response = await client.delete(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_delete_forbidden_for_regular_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Regular user gets 403 when deleting an announcement."""
        announcement = await _create_announcement(db)

        response = await client.delete(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_removes_announcement(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """After deletion, the announcement is no longer listed."""
        announcement = await _create_announcement(db)

        await client.delete(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        list_response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_response.json()["total"] == 0

    @pytest.mark.asyncio
    async def test_delete_nonexistent_returns_404(
        self, client: AsyncClient, admin_token: str
    ):
        """Non-existent announcement → 404."""
        response = await client.delete(
            "/api/v1/announcements/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_requires_auth(self, client: AsyncClient, db: AsyncSession):
        """No token → 401."""
        announcement = await _create_announcement(db)
        response = await client.delete(f"/api/v1/announcements/{announcement.id}")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsViewEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsViewEndpoint:
    """Tests for POST /api/v1/announcements/{announcement_id}/view"""

    @pytest.mark.asyncio
    async def test_mark_as_viewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Marking as viewed returns 204 and decrements unread count."""
        announcement = await _create_announcement(db)

        response = await client.post(
            f"/api/v1/announcements/{announcement.id}/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 204

        # Verify it shows as viewed
        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert count_response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_mark_as_viewed_is_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Marking as viewed twice doesn't raise an error (idempotent)."""
        announcement = await _create_announcement(db)

        response1 = await client.post(
            f"/api/v1/announcements/{announcement.id}/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        response2 = await client.post(
            f"/api/v1/announcements/{announcement.id}/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response1.status_code == 204
        assert response2.status_code == 204

    @pytest.mark.asyncio
    async def test_view_draft_is_tolerated_for_regular_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Marking a draft/unpublished announcement as viewed is tolerated
        (204), not 404 — recording a view is harmless and never exposes
        content. This covers the case where an announcement is unpublished
        while a user still has the popup open and then dismisses it."""
        announcement = await _create_announcement(db, is_published=False)

        response = await client.post(
            f"/api/v1/announcements/{announcement.id}/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_view_nonexistent_returns_404(
        self, client: AsyncClient, test_token: str
    ):
        """Non-existent announcement → 404."""
        response = await client.post(
            "/api/v1/announcements/999999/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_view_requires_auth(self, client: AsyncClient, db: AsyncSession):
        """No token → 401."""
        announcement = await _create_announcement(db)
        response = await client.post(f"/api/v1/announcements/{announcement.id}/view")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsViewAllEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementsViewAllEndpoint:
    """Tests for POST /api/v1/announcements/view-all"""

    @pytest.mark.asyncio
    async def test_view_all_marks_all_published_as_viewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """view-all marks all published announcements as viewed."""
        await _create_announcement(db, title="A1")
        await _create_announcement(db, title="A2")
        await _create_announcement(db, title="A3")

        response = await client.post(
            "/api/v1/announcements/view-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 204

        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert count_response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_view_all_skips_already_viewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """view-all is idempotent — already-viewed announcements are skipped."""
        a1 = await _create_announcement(db, title="Already Viewed")
        await _create_announcement(db, title="Unviewed")
        await _mark_viewed(db, a1.id, test_user.id)

        # Call view-all
        response = await client.post(
            "/api/v1/announcements/view-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 204

        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert count_response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_view_all_survives_a_concurrent_single_view(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A view recorded between view-all's read and its insert costs only
        that row: every announcement still ends up viewed."""
        a1 = await _create_announcement(db, title="A1")
        a2 = await _create_announcement(db, title="A2")
        a3 = await _create_announcement(db, title="A3")
        # Plain ints: a failed commit expires every ORM instance in the session.
        ids, user_id = sorted([a1.id, a2.id, a3.id]), test_user.id

        original_execute = db.execute
        raced = []

        async def racing_execute(statement, *args, **kwargs):
            result = await original_execute(statement, *args, **kwargs)
            sql = str(statement)
            if not raced and "FROM announcements" in sql and "INSERT" not in sql:
                raced.append(True)
                await _mark_viewed(db, ids[1], user_id)
            return result

        monkeypatch.setattr(db, "execute", racing_execute)
        response = await client.post(
            "/api/v1/announcements/view-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        monkeypatch.undo()

        assert raced, "the competing view was never inserted"
        assert response.status_code == 204
        rows = await db.execute(
            select(AnnouncementView.announcement_id).where(
                AnnouncementView.user_id == user_id
            )
        )
        assert sorted(rows.scalars().all()) == ids

    @pytest.mark.asyncio
    async def test_view_all_does_not_mark_drafts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Drafts are not marked as viewed by view-all."""
        await _create_announcement(db, title="Published", is_published=True)
        await _create_announcement(db, title="Draft", is_published=False)

        await client.post(
            "/api/v1/announcements/view-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # After view-all, only published one is marked — draft is still unread
        # (but drafts are excluded from unread count anyway)
        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert count_response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_view_all_only_affects_own_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
        admin_token: str,
    ):
        """view-all only marks announcements as viewed for the calling user."""
        await _create_announcement(db, title="Shared")

        # test_user marks all as viewed
        await client.post(
            "/api/v1/announcements/view-all",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # admin_user's count should still be 1
        count_response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert count_response.json()["count"] == 1

    @pytest.mark.asyncio
    async def test_view_all_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.post("/api/v1/announcements/view-all")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestAnnouncementsValidationErrors
# ---------------------------------------------------------------------------


class TestAnnouncementsValidationErrors:
    """Tests for 422 validation errors."""

    @pytest.mark.asyncio
    async def test_create_empty_title_returns_422(
        self, client: AsyncClient, admin_token: str
    ):
        """Empty title string fails validation → 422."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "", "content": "Some content"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_missing_title_returns_422(
        self, client: AsyncClient, admin_token: str
    ):
        """Missing title field fails validation → 422."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"content": "Some content"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_missing_content_returns_422(
        self, client: AsyncClient, admin_token: str
    ):
        """Missing content field fails validation → 422."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "A title"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_title_too_long_returns_422(
        self, client: AsyncClient, admin_token: str
    ):
        """Title exceeding 255 characters fails validation → 422."""
        response = await client.post(
            "/api/v1/announcements/",
            json={"title": "x" * 256, "content": "Some content"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_title_too_long_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Title exceeding 255 characters on PATCH fails validation → 422."""
        announcement = await _create_announcement(db)
        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={"title": "x" * 256},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["title", "content", "is_published"])
    async def test_update_explicit_null_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
        field: str,
    ):
        """An explicit null on a NOT NULL field is refused, not a 500."""
        announcement = await _create_announcement(db)
        response = await client.patch(
            f"/api/v1/announcements/{announcement.id}",
            json={field: None},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# TestAnnouncementImageUploadEndpoint
# ---------------------------------------------------------------------------

_UUID_IMAGE_FILENAME_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"\.(png|jpg|jpeg|gif|webp)$"
)


class TestAnnouncementImageUploadEndpoint:
    """Tests for POST /api/v1/announcements/image"""

    @pytest.mark.asyncio
    async def test_upload_forbidden_for_regular_user(
        self,
        client: AsyncClient,
        test_token: str,
    ):
        """Regular user gets 403 — requires system.announcements.create."""
        response = await client.post(
            "/api/v1/announcements/image",
            headers={"Authorization": f"Bearer {test_token}"},
            files={"file": ("pic.png", b"fake-png-bytes", "image/png")},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_upload_requires_auth(self, client: AsyncClient):
        """No token → 401."""
        response = await client.post(
            "/api/v1/announcements/image",
            files={"file": ("pic.png", b"fake-png-bytes", "image/png")},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_upload_succeeds_for_admin(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """Admin can upload — 201, mocked S3, url points at serve endpoint."""
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.post(
                "/api/v1/announcements/image",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("pic.png", b"fake-png-bytes", "image/png")},
            )

        assert response.status_code == 201
        data = response.json()
        assert _UUID_IMAGE_FILENAME_RE.match(data["filename"])
        assert data["url"].endswith(f"/api/v1/announcements/image/{data['filename']}")

        # Verify the S3 key used matches announcements/images/<uuid>.<ext>
        upload_kwargs = mock_s3.upload_file.call_args.kwargs
        s3_key_used = upload_kwargs["object_name"]
        assert s3_key_used == f"announcements/images/{data['filename']}"
        assert re.match(
            r"^announcements/images/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
            r"[0-9a-f]{4}-[0-9a-f]{12}\.png$",
            s3_key_used,
        )

    @pytest.mark.asyncio
    async def test_upload_succeeds_for_super_admin(
        self,
        client: AsyncClient,
        super_admin_token: str,
    ):
        """Super admin can also upload."""
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.post(
                "/api/v1/announcements/image",
                headers={"Authorization": f"Bearer {super_admin_token}"},
                files={"file": ("pic.webp", b"fake-webp-bytes", "image/webp")},
            )
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_upload_rejects_non_image_content_type(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """Non-image content type → 400, and S3 is never called."""
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.post(
                "/api/v1/announcements/image",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("evil.pdf", b"%PDF-fake", "application/pdf")},
            )

        assert response.status_code == 400
        mock_s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_rejects_oversized_file(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """File larger than 10MB → 413, and S3 is never called."""
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        oversized_content = b"x" * (10 * 1024 * 1024 + 1)

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.post(
                "/api/v1/announcements/image",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("big.png", oversized_content, "image/png")},
            )

        assert response.status_code == 413
        mock_s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_upload_accepts_file_exactly_at_limit(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """A 10MB file is allowed although the multipart body around it is
        larger than 10MB; the whole file reaches S3."""
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True

        content = b"x" * (10 * 1024 * 1024)

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.post(
                "/api/v1/announcements/image",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("big.png", content, "image/png")},
            )

        assert response.status_code == 201
        assert mock_s3.upload_file.call_args.kwargs["file_content"] == content

    @pytest.mark.asyncio
    async def test_upload_returns_500_when_s3_upload_fails(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        """S3 upload_file failure surfaces as 500, not a silent success."""
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = False

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.post(
                "/api/v1/announcements/image",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("pic.gif", b"fake-gif-bytes", "image/gif")},
            )

        assert response.status_code == 500


# ---------------------------------------------------------------------------
# TestAnnouncementImageServeEndpoint
# ---------------------------------------------------------------------------


class TestAnnouncementImageServeEndpoint:
    """Tests for GET /api/v1/announcements/image/{filename}"""

    @pytest.mark.asyncio
    async def test_serve_valid_filename_redirects_with_cache_control(
        self,
        client: AsyncClient,
    ):
        """A valid UUID-shaped filename → 302 redirect to a presigned URL,
        with Cache-Control set, and NO auth required."""
        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://bucket.s3.amazonaws.com/announcements/images/"
            "11111111-2222-3333-4444-555555555555.png?X-Amz-Signature=abc"
        )

        filename = "11111111-2222-3333-4444-555555555555.png"

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.get(
                f"/api/v1/announcements/image/{filename}",
                follow_redirects=False,
            )

        assert response.status_code == 302
        assert "Location" in response.headers
        assert (
            response.headers["Location"]
            == mock_s3.get_presigned_download_url.return_value
        )
        assert response.headers["Cache-Control"] == "public, max-age=300"

        mock_s3.object_exists.assert_called_once_with(
            f"announcements/images/{filename}"
        )

    @pytest.mark.asyncio
    async def test_serve_does_not_require_auth(self, client: AsyncClient):
        """Calling without an Authorization header must not be 401 — the
        route has no CurrentUser dependency (invalid filename → 404, not
        401, proving no auth dependency is enforced)."""
        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = "https://example.com/x.png"

        filename = "11111111-2222-3333-4444-555555555555.png"

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.get(
                f"/api/v1/announcements/image/{filename}",
                follow_redirects=False,
            )

        assert response.status_code != 401
        assert response.status_code == 302

    @pytest.mark.asyncio
    async def test_serve_invalid_filename_pattern_returns_404(
        self, client: AsyncClient
    ):
        """A filename that doesn't match the UUID pattern → 404."""
        response = await client.get(
            "/api/v1/announcements/image/not-a-valid-uuid.png",
            follow_redirects=False,
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_serve_path_traversal_attempt_returns_404(self, client: AsyncClient):
        """A path-traversal-style filename never reaches S3 and 404s."""
        response = await client.get(
            "/api/v1/announcements/image/..%2F..%2Fetc%2Fpasswd",
            follow_redirects=False,
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_serve_disallowed_extension_returns_404(self, client: AsyncClient):
        """A UUID-shaped filename with an unsupported extension → 404."""
        response = await client.get(
            "/api/v1/announcements/image/11111111-2222-3333-4444-555555555555.exe",
            follow_redirects=False,
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_serve_missing_s3_object_returns_404(self, client: AsyncClient):
        """Valid filename shape but S3 object doesn't exist → 404."""
        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = False

        filename = "11111111-2222-3333-4444-555555555555.jpg"

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.get(
                f"/api/v1/announcements/image/{filename}",
                follow_redirects=False,
            )

        assert response.status_code == 404
        mock_s3.get_presigned_download_url.assert_not_called()

    @pytest.mark.asyncio
    async def test_serve_presign_failure_returns_404(self, client: AsyncClient):
        """Object exists but presign generation fails → 404, not 500."""
        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = None

        filename = "11111111-2222-3333-4444-555555555555.jpeg"

        with patch(
            "src.api.v1.endpoints.announcements.get_s3_service",
            return_value=mock_s3,
        ):
            response = await client.get(
                f"/api/v1/announcements/image/{filename}",
                follow_redirects=False,
            )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestAnnouncementsAccountAgeCutoff
# ---------------------------------------------------------------------------


class TestAnnouncementsAccountAgeCutoff:
    """Announcements that predate the user's account are treated as viewed.

    A brand-new user must not be greeted with the entire historical back
    catalog in the "What's new" auto-popup / unread badge (they remain
    browsable in the list, just never "unread").
    """

    @pytest.mark.asyncio
    async def test_list_pre_account_announcement_is_viewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Published before the account existed -> is_viewed True without any view row."""
        await _create_announcement(
            db,
            title="Ancient News",
            published_at=datetime.now(UTC) - timedelta(days=365),
        )

        response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = {item["title"]: item for item in response.json()["items"]}
        assert items["Ancient News"]["is_viewed"] is True

    @pytest.mark.asyncio
    async def test_list_post_account_announcement_is_unviewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Published after the account was created -> still unviewed until viewed."""
        await _create_announcement(
            db,
            title="Fresh News",
            published_at=datetime.now(UTC) + timedelta(minutes=5),
        )

        response = await client.get(
            "/api/v1/announcements/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = {item["title"]: item for item in response.json()["items"]}
        assert items["Fresh News"]["is_viewed"] is False

    @pytest.mark.asyncio
    async def test_unread_count_excludes_pre_account_announcements(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Only announcements published after account creation count as unread."""
        await _create_announcement(
            db,
            title="Ancient 1",
            published_at=datetime.now(UTC) - timedelta(days=365),
        )
        await _create_announcement(
            db,
            title="Ancient 2",
            published_at=datetime.now(UTC) - timedelta(days=30),
        )
        await _create_announcement(
            db,
            title="Fresh",
            published_at=datetime.now(UTC) + timedelta(minutes=5),
        )

        response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["count"] == 1

    @pytest.mark.asyncio
    async def test_view_still_flips_post_account_announcement(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """POST /{id}/view still works for post-account announcements."""
        announcement = await _create_announcement(
            db,
            title="Fresh Viewable",
            published_at=datetime.now(UTC) + timedelta(minutes=5),
        )

        view_response = await client.post(
            f"/api/v1/announcements/{announcement.id}/view",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert view_response.status_code in (200, 201, 204)

        response = await client.get(
            "/api/v1/announcements/unread-count",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.json()["count"] == 0

    @pytest.mark.asyncio
    async def test_get_single_pre_account_announcement_is_viewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """Single-item endpoint applies the same cutoff."""
        announcement = await _create_announcement(
            db,
            title="Ancient Single",
            published_at=datetime.now(UTC) - timedelta(days=100),
        )

        response = await client.get(
            f"/api/v1/announcements/{announcement.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["is_viewed"] is True

    @pytest.mark.asyncio
    async def test_unpublished_draft_uses_created_at_for_cutoff(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """published_at NULL falls back to created_at for the cutoff (drafts
        visible to admins created after them count as viewed)."""
        draft = await _create_announcement(
            db,
            title="Old Draft",
            is_published=False,
        )
        # Force the draft's created_at into the past, before the admin account.
        draft.created_at = datetime.now(UTC) - timedelta(days=365)
        await draft.save(db)

        response = await client.get(
            "/api/v1/announcements/?include_drafts=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = {item["title"]: item for item in response.json()["items"]}
        assert items["Old Draft"]["is_viewed"] is True
