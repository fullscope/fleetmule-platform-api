"""Integration tests for subtask endpoints.

All subtask routes are nested under:
  /api/v1/carriers/{client_id}/tasks/{task_id}/subtasks
"""

from datetime import timedelta
from unittest.mock import MagicMock

import celery
import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession,
    usdot: str = "7770001",
    name: str = "Subtask Carrier LLC",
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=2,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_task(
    db: AsyncSession,
    client_id: int,
    title: str = "Test task",
    **kwargs,
) -> Task:
    task = Task(client_id=client_id, title=title, **kwargs)
    await task.save(db)
    return task


async def _make_non_admin_member(
    db: AsyncSession,
    carrier: Client,
    owner: User,
    email: str,
    role_name: str = "recruiter",
) -> tuple[User, str]:
    """Create a non-admin carrier member with the given role. Returns (user, token)."""
    from src.core.security import create_access_token, get_password_hash

    user = User(
        email=email,
        first_name="Regular",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)

    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)

    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name=role_name,
        actor=owner,
    )

    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=24))
    return user, token


async def _create_task(
    client_http: AsyncClient, client_id: int, token: str, **overrides
):
    """Helper to create a task and return its data."""
    data = {"title": "Test Task", **overrides}
    resp = await client_http.post(
        f"/api/v1/carriers/{client_id}/tasks/",
        json=data,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 201
    return resp.json()


async def _create_subtask(
    client_http: AsyncClient, client_id: int, task_id: int, token: str, **overrides
):
    """Helper to create a subtask and return its data."""
    data = {"title": "Test Subtask", **overrides}
    resp = await client_http.post(
        f"/api/v1/carriers/{client_id}/tasks/{task_id}/subtasks",
        json=data,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 201
    return resp.json()


# ---------------------------------------------------------------------------
# TestSubtaskCRUD
# ---------------------------------------------------------------------------


class TestSubtaskCRUD:
    """Tests for basic subtask CRUD operations."""

    @pytest.mark.asyncio
    async def test_create_subtask_minimal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with just title returns 201 with defaults (is_completed=False, sort_order=1)."""
        carrier = await _make_carrier(db, "7771001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Parent task")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            json={"title": "First subtask"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 201
        data = resp.json()
        assert data["title"] == "First subtask"
        assert data["is_completed"] is False
        assert data["sort_order"] == 1
        assert data["task_id"] == task.id
        assert data["client_id"] == carrier.id
        assert data["assignee_id"] is None
        assert data["completed_at"] is None
        assert data["completed_by"] is None
        assert data["created_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_create_subtask_with_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """POST with assignee_id persists the assigned user."""
        carrier = await _make_carrier(db, "7771002")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, test_user, carrier)
        task = await _make_task(db, carrier.id, title="Assigned parent")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            json={"title": "Assigned subtask", "assignee_id": test_user.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 201
        data = resp.json()
        assert data["assignee_id"] == test_user.id

    @pytest.mark.asyncio
    async def test_list_subtasks_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET on task with no subtasks returns empty list."""
        carrier = await _make_carrier(db, "7771003")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Empty parent")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_list_subtasks_ordered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET returns subtasks ordered by sort_order ascending."""
        carrier = await _make_carrier(db, "7771004")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Ordered parent")

        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="First"
        )
        sub2 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Second"
        )
        sub3 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Third"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 3
        assert items[0]["id"] == sub1["id"]
        assert items[1]["id"] == sub2["id"]
        assert items[2]["id"] == sub3["id"]
        # Verify sort_order is ascending
        assert items[0]["sort_order"] < items[1]["sort_order"] < items[2]["sort_order"]

    @pytest.mark.asyncio
    async def test_update_subtask_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT with new title updates the subtask title."""
        carrier = await _make_carrier(db, "7771005")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Update parent")
        sub = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Original title"
        )

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub['id']}",
            json={"title": "Updated title"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["title"] == "Updated title"
        assert resp.json()["id"] == sub["id"]

    @pytest.mark.asyncio
    async def test_toggle_subtask_on(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH toggle on incomplete subtask sets is_completed=True, completed_at, completed_by."""
        carrier = await _make_carrier(db, "7771006")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Toggle parent")
        sub = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Toggle me"
        )

        assert sub["is_completed"] is False

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub['id']}/toggle",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["is_completed"] is True
        assert data["completed_at"] is not None
        assert data["completed_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_toggle_subtask_off(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Toggling twice restores is_completed=False and clears completed_at."""
        carrier = await _make_carrier(db, "7771007")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Toggle-off parent")
        sub = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Toggle twice"
        )

        subtask_url = (
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub['id']}/toggle"
        )
        headers = {"Authorization": f"Bearer {admin_token}"}

        # First toggle: on
        await client.patch(subtask_url, headers=headers)

        # Second toggle: off
        resp = await client.patch(subtask_url, headers=headers)

        assert resp.status_code == 200
        data = resp.json()
        assert data["is_completed"] is False
        assert data["completed_at"] is None
        assert data["completed_by"] is None

    @pytest.mark.asyncio
    async def test_delete_subtask(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE returns 204 and subsequent GET returns empty list."""
        carrier = await _make_carrier(db, "7771008")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Delete parent")
        sub = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Delete me"
        )

        headers = {"Authorization": f"Bearer {admin_token}"}

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub['id']}",
            headers=headers,
        )
        assert delete_resp.status_code == 204

        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            headers=headers,
        )
        assert list_resp.status_code == 200
        assert list_resp.json() == []

    @pytest.mark.asyncio
    async def test_reorder_subtasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST reorder with reversed IDs changes sort_order accordingly."""
        carrier = await _make_carrier(db, "7771009")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Reorder parent")

        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Alpha"
        )
        sub2 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Beta"
        )
        sub3 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Gamma"
        )

        # Reverse the order
        reversed_ids = [sub3["id"], sub2["id"], sub1["id"]]

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/reorder",
            json={"subtask_ids": reversed_ids},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 3
        # The response is sorted by new sort_order, so first item should be sub3
        returned_ids = [i["id"] for i in items]
        assert returned_ids == reversed_ids

    @pytest.mark.asyncio
    async def test_create_subtask_auto_increments_sort_order(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating 3 subtasks assigns sort_order 1, 2, 3."""
        carrier = await _make_carrier(db, "7771010")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Auto-increment parent")

        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="First"
        )
        sub2 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Second"
        )
        sub3 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Third"
        )

        assert sub1["sort_order"] == 1
        assert sub2["sort_order"] == 2
        assert sub3["sort_order"] == 3


# ---------------------------------------------------------------------------
# TestSubtaskAssignmentNotifications
# ---------------------------------------------------------------------------


async def _task_assigned_notifications(
    db: AsyncSession, task_id: int
) -> list[UserNotification]:
    result = await db.exec(
        select(UserNotification).where(
            UserNotification.type == NotificationType.task_assigned,
            UserNotification.entity_type == "task",
            UserNotification.entity_id == task_id,
        )
    )
    return list(result.all())


class TestSubtaskAssignmentNotifications:
    """Assigning a subtask must reach its assignee, like assigning a task does."""

    @pytest.mark.asyncio
    async def test_create_subtask_with_assignee_notifies_them(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """POST with assignee_id creates a task_assigned notification for them."""
        carrier = await _make_carrier(db, "7773001")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, test_user, carrier)
        task = await _make_task(db, carrier.id, title="Onboard Jane Doe")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            json={"title": "Collect MVR", "assignee_id": test_user.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 201

        notifications = await _task_assigned_notifications(db, task.id)
        assert [n.user_id for n in notifications] == [test_user.id]
        assert "Collect MVR" in notifications[0].message
        assert "Onboard Jane Doe" in notifications[0].message
        assert notifications[0].client_id == carrier.id

    @pytest.mark.asyncio
    async def test_create_subtask_assigned_to_self_notifies_nobody(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Self-assignment is silent — you already know you did it."""
        carrier = await _make_carrier(db, "7773002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Self parent")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            json={"title": "Mine", "assignee_id": admin_user.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 201

        assert await _task_assigned_notifications(db, task.id) == []

    @pytest.mark.asyncio
    async def test_reassigning_a_subtask_notifies_the_new_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """PUT that changes assignee_id notifies the new owner exactly once."""
        carrier = await _make_carrier(db, "7773003")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, test_user, carrier)
        task = await _make_task(db, carrier.id, title="Reassign parent")
        subtask = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Unowned step"
        )

        assert await _task_assigned_notifications(db, task.id) == []

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{subtask['id']}",
            json={"assignee_id": test_user.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

        notifications = await _task_assigned_notifications(db, task.id)
        assert [n.user_id for n in notifications] == [test_user.id]

    @pytest.mark.asyncio
    async def test_editing_a_subtask_without_reassigning_notifies_nobody(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """A title edit must not re-notify the existing assignee."""
        carrier = await _make_carrier(db, "7773004")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, test_user, carrier)
        task = await _make_task(db, carrier.id, title="Edit parent")
        subtask = await _create_subtask(
            client,
            carrier.id,
            task.id,
            admin_token,
            title="Owned step",
            assignee_id=test_user.id,
        )
        assert len(await _task_assigned_notifications(db, task.id)) == 1

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{subtask['id']}",
            json={"title": "Owned step (renamed)"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

        assert len(await _task_assigned_notifications(db, task.id)) == 1


# ---------------------------------------------------------------------------
# TestSubtaskAssignmentCrossTenant
# ---------------------------------------------------------------------------


class TestSubtaskAssignmentCrossTenant:
    """A subtask assignee must hold membership on the task's own carrier.

    Regression coverage for the cross-tenant leak api#544 introduced: an
    assignee whose only carrier membership is a *different* carrier used to
    be accepted (201) and then notified with this carrier's task/subtask
    title over in-app, email and Telegram.
    """

    @pytest.mark.asyncio
    async def test_create_subtask_with_outsider_assignee_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """An assignee who only belongs to a different carrier is rejected."""
        carrier = await _make_carrier(db, "7774001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Onboard Jane Doe")

        other_carrier = await _make_carrier(db, "7774002", "Other Carrier LLC")
        outsider, _ = await _make_non_admin_member(
            db, other_carrier, admin_user, "outsider_subtask@example.com"
        )

        send_task = MagicMock()
        monkeypatch.setattr(celery.current_app, "send_task", send_task)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            json={"title": "Collect MVR", "assignee_id": outsider.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422
        assert await _task_assigned_notifications(db, task.id) == []
        send_task.assert_not_called()

        # The subtask itself must not have been persisted either.
        sub_result = await db.exec(select(Subtask).where(Subtask.task_id == task.id))
        assert sub_result.first() is None

    @pytest.mark.asyncio
    async def test_reassigning_a_subtask_to_an_outsider_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Reassigning to a non-member is rejected the same way as create."""
        carrier = await _make_carrier(db, "7774003")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Reassign parent")
        subtask = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Unowned step"
        )

        other_carrier = await _make_carrier(db, "7774004", "Other Carrier LLC 2")
        outsider, _ = await _make_non_admin_member(
            db, other_carrier, admin_user, "outsider_reassign@example.com"
        )

        send_task = MagicMock()
        monkeypatch.setattr(celery.current_app, "send_task", send_task)

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{subtask['id']}",
            json={"assignee_id": outsider.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422
        assert await _task_assigned_notifications(db, task.id) == []
        send_task.assert_not_called()

        # The subtask's assignee must be unchanged (still unassigned).
        sub_result = await db.exec(select(Subtask).where(Subtask.id == subtask["id"]))
        persisted = sub_result.one()
        assert persisted.assignee_id is None


# ---------------------------------------------------------------------------
# TestSubtaskAutoClose
# ---------------------------------------------------------------------------


class TestSubtaskAutoClose:
    """Tests for Linear-style auto-complete and auto-reopen behaviour."""

    @pytest.mark.asyncio
    async def test_complete_all_subtasks_auto_completes_parent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Toggling all subtasks done auto-completes the parent task to 'done'."""
        carrier = await _make_carrier(db, "7772001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Auto-complete parent")

        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Sub A"
        )
        sub2 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Sub B"
        )

        headers = {"Authorization": f"Bearer {admin_token}"}

        # Toggle first subtask — parent should still be open
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub1['id']}/toggle",
            headers=headers,
        )

        task_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert task_resp.json()["status"] != "done"

        # Toggle second subtask — now all done, parent should auto-complete
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub2['id']}/toggle",
            headers=headers,
        )

        task_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert task_resp.json()["status"] == "done"

    @pytest.mark.asyncio
    async def test_complete_parent_auto_completes_subtasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /{task_id}/complete auto-marks all open subtasks as completed."""
        carrier = await _make_carrier(db, "7772002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Complete parent")

        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub A")
        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub B")

        headers = {"Authorization": f"Bearer {admin_token}"}

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
            headers=headers,
        )
        assert resp.status_code == 200

        # Verify both subtasks are now completed
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            headers=headers,
        )
        subtasks = list_resp.json()
        assert all(s["is_completed"] for s in subtasks)
        assert all(s["completed_by"] == admin_user.id for s in subtasks)

    @pytest.mark.asyncio
    async def test_create_subtask_on_done_parent_reopens_parent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a subtask on a done parent task reopens it to 'in_progress'."""
        carrier = await _make_carrier(db, "7772003")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(
            db, carrier.id, title="Done parent", status=TaskStatus.done
        )

        headers = {"Authorization": f"Bearer {admin_token}"}

        # Verify parent is done
        task_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert task_resp.json()["status"] == "done"

        # Create a subtask — should reopen parent
        await _create_subtask(
            client, carrier.id, task.id, admin_token, title="New subtask"
        )

        task_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert task_resp.json()["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_update_parent_to_done_auto_completes_subtasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT parent with status=done auto-completes all open subtasks."""
        carrier = await _make_carrier(db, "7772004")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Update-to-done parent")

        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub A")
        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub B")

        headers = {"Authorization": f"Bearer {admin_token}"}

        update_resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            json={"status": "done"},
            headers=headers,
        )
        assert update_resp.status_code == 200
        assert update_resp.json()["status"] == "done"

        # All subtasks should be completed
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            headers=headers,
        )
        subtasks = list_resp.json()
        assert all(s["is_completed"] for s in subtasks)

    @pytest.mark.asyncio
    async def test_untoggle_subtask_reopens_done_parent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Toggling a subtask back to incomplete reopens a done parent."""
        carrier = await _make_carrier(db, "7772005")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Reopen parent")

        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Sub A"
        )
        sub2 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Sub B"
        )

        headers = {"Authorization": f"Bearer {admin_token}"}

        # Complete both subtasks → parent should auto-complete
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub1['id']}/toggle",
            headers=headers,
        )
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub2['id']}/toggle",
            headers=headers,
        )
        task_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert task_resp.json()["status"] == "done"

        # Un-toggle one subtask → parent should reopen
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub1['id']}/toggle",
            headers=headers,
        )
        task_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert task_resp.json()["status"] == "in_progress"


# ---------------------------------------------------------------------------
# TestSubtaskCascadeAndValidation
# ---------------------------------------------------------------------------


class TestSubtaskCascadeAndValidation:
    """Tests for cascade delete and validation edge cases."""

    @pytest.mark.asyncio
    async def test_delete_parent_cascades_to_subtasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a parent task returns 404 when listing subtasks via the old URL."""
        carrier = await _make_carrier(db, "7773001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Cascade parent")

        await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Orphan sub"
        )

        headers = {"Authorization": f"Bearer {admin_token}"}
        task_id = task.id

        # Delete the parent task
        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task_id}",
            headers=headers,
        )
        assert delete_resp.status_code == 204

        # Listing subtasks via the deleted task's URL should return 404
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task_id}/subtasks",
            headers=headers,
        )
        assert list_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_subtask_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT/DELETE with a non-existent subtask_id returns 404."""
        carrier = await _make_carrier(db, "7773002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="404 parent")

        headers = {"Authorization": f"Bearer {admin_token}"}

        put_resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/999999",
            json={"title": "Ghost update"},
            headers=headers,
        )
        assert put_resp.status_code == 404

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/999999",
            headers=headers,
        )
        assert delete_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_subtask_wrong_task_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Accessing a subtask via a different task's URL returns 404."""
        carrier = await _make_carrier(db, "7773003")
        await _add_membership(db, admin_user, carrier)
        task_a = await _make_task(db, carrier.id, title="Task A")
        task_b = await _make_task(db, carrier.id, title="Task B")

        headers = {"Authorization": f"Bearer {admin_token}"}

        # Create subtask under task_a
        sub = await _create_subtask(
            client, carrier.id, task_a.id, admin_token, title="A's subtask"
        )

        # Try to access it via task_b's URL
        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task_b.id}/subtasks/{sub['id']}",
            json={"title": "Cross-task update"},
            headers=headers,
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# TestSubtaskPermissions
# ---------------------------------------------------------------------------


class TestSubtaskPermissions:
    """Tests for subtask permission enforcement."""

    @pytest.mark.asyncio
    async def test_create_subtask_requires_tasks_edit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier member with only tasks.view permission gets 403 when creating a subtask."""
        carrier = await _make_carrier(db, "7774001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(
            db, carrier.id, title="Permission parent", created_by=admin_user.id
        )

        # viewer role has tasks.view but not tasks.edit
        viewer, viewer_token = await _make_non_admin_member(
            db, carrier, admin_user, "viewer_perm1@example.com", role_name="viewer"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            json={"title": "Should fail"},
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_list_subtasks_requires_tasks_view(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request to list subtasks returns 401."""
        carrier = await _make_carrier(db, "7774002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Auth parent")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
        )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_subtask_visibility_follows_task_visibility(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin user who is neither creator nor assignee gets 404 when listing subtasks."""
        carrier = await _make_carrier(db, "7774003")
        await _add_membership(db, admin_user, carrier)

        # Task created by admin — recruiter has no relationship to it
        task = await _make_task(
            db, carrier.id, title="Hidden task", created_by=admin_user.id
        )
        await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Hidden sub"
        )

        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_vis_sub@example.com"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )
        # _ensure_task_visible raises 404 before subtasks are queried
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# TestSubtaskCountsOnTaskList
# ---------------------------------------------------------------------------


class TestSubtaskCountsOnTaskList:
    """Tests that subtask counts are included in task list and detail responses."""

    @pytest.mark.asyncio
    async def test_task_list_includes_subtask_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET task list includes subtask_count and subtask_completed_count per task."""
        carrier = await _make_carrier(db, "7775001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Counted task")

        headers = {"Authorization": f"Bearer {admin_token}"}

        # Create 3 subtasks
        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Sub 1"
        )
        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub 2")
        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub 3")

        # Complete 1 subtask
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub1['id']}/toggle",
            headers=headers,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers=headers,
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        item = items[0]
        assert item["subtask_count"] == 3
        assert item["subtask_completed_count"] == 1

    @pytest.mark.asyncio
    async def test_task_detail_includes_subtask_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /{task_id} detail includes subtask_count and subtask_completed_count."""
        carrier = await _make_carrier(db, "7775002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Detail counted task")

        headers = {"Authorization": f"Bearer {admin_token}"}

        # Create 3 subtasks
        sub1 = await _create_subtask(
            client, carrier.id, task.id, admin_token, title="Sub 1"
        )
        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub 2")
        await _create_subtask(client, carrier.id, task.id, admin_token, title="Sub 3")

        # Complete 1 subtask
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/subtasks/{sub1['id']}/toggle",
            headers=headers,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["subtask_count"] == 3
        assert data["subtask_completed_count"] == 1
        # Detail endpoint also includes full subtask list
        assert len(data["subtasks"]) == 3
