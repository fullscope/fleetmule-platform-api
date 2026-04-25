"""Integration tests for the Tasks CRUD endpoints."""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# Base URL pattern: /api/v1/carriers/{client_id}/tasks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession,
    usdot: str = "9990001",
    name: str = "Test Carrier LLC",
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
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


# ---------------------------------------------------------------------------
# List
# ---------------------------------------------------------------------------


class TestTasksListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/tasks/"""

    @pytest.mark.asyncio
    async def test_list_tasks_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No tasks exist — returns empty list."""
        carrier = await _make_carrier(db, "9990001")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_list_tasks_as_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list tasks for any client."""
        carrier = await _make_carrier(db, "9990002")
        await _add_membership(db, admin_user, carrier)

        await _make_task(db, carrier.id, title="Alpha task")
        await _make_task(db, carrier.id, title="Beta task")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        titles = {t["title"] for t in data["items"]}
        assert titles == {"Alpha task", "Beta task"}

    @pytest.mark.asyncio
    async def test_list_tasks_filter_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """status_filter param returns only tasks matching that status."""
        carrier = await _make_carrier(db, "9990003")
        await _add_membership(db, admin_user, carrier)

        await _make_task(db, carrier.id, title="Todo task", status=TaskStatus.todo)
        await _make_task(db, carrier.id, title="Done task", status=TaskStatus.done)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"status_filter": "todo"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["title"] == "Todo task"
        assert data["items"][0]["status"] == "todo"

    @pytest.mark.asyncio
    async def test_list_tasks_filter_by_priority(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """priority param returns only tasks matching that priority."""
        carrier = await _make_carrier(db, "9990004")
        await _add_membership(db, admin_user, carrier)

        await _make_task(
            db, carrier.id, title="Urgent task", priority=TaskPriority.urgent
        )
        await _make_task(
            db, carrier.id, title="Normal task", priority=TaskPriority.normal
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"priority": "urgent"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["title"] == "Urgent task"
        assert data["items"][0]["priority"] == "urgent"

    @pytest.mark.asyncio
    async def test_list_tasks_filter_by_module(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """module param returns only tasks for that module."""
        carrier = await _make_carrier(db, "9990005")
        await _add_membership(db, admin_user, carrier)

        await _make_task(db, carrier.id, title="Driver task", module="drivers")
        await _make_task(db, carrier.id, title="General task", module="general")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"module": "drivers"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["title"] == "Driver task"

    @pytest.mark.asyncio
    async def test_list_tasks_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No auth token returns 401."""
        carrier = await _make_carrier(db, "9990006")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_tasks_filter_by_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """assignee_id filter returns only tasks assigned to that user."""
        carrier = await _make_carrier(db, "9990007")
        await _add_membership(db, admin_user, carrier)

        await _make_task(
            db, carrier.id, title="Assigned task", assignee_id=test_user.id
        )
        await _make_task(db, carrier.id, title="Unassigned task")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"assignee_id": test_user.id},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["title"] == "Assigned task"
        assert data["items"][0]["assignee_id"] == test_user.id


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


class TestTasksCreateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/tasks/"""

    @pytest.mark.asyncio
    async def test_create_task_minimal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Only title is required — creates task with defaults."""
        carrier = await _make_carrier(db, "9991001")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Minimal task"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["title"] == "Minimal task"
        assert data["status"] == "todo"
        assert data["priority"] == "normal"
        assert data["module"] == "general"
        assert data["client_id"] == carrier.id
        assert data["created_by"] == admin_user.id
        assert data["completed_at"] is None
        assert data["completed_by"] is None

    @pytest.mark.asyncio
    async def test_create_task_all_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """All optional fields are accepted and persisted."""
        carrier = await _make_carrier(db, "9991002")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "title": "Full task",
                "description": "A detailed description",
                "priority": "high",
                "status": "in_progress",
                "assignee_id": test_user.id,
                "due_date": "2026-12-31",
                "module": "drivers",
                "linked_entity_type": "driver",
                "linked_entity_id": 42,
                "notes": "Some notes here",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["title"] == "Full task"
        assert data["description"] == "A detailed description"
        assert data["priority"] == "high"
        assert data["status"] == "in_progress"
        assert data["assignee_id"] == test_user.id
        assert data["due_date"] == "2026-12-31"
        assert data["module"] == "drivers"
        assert data["linked_entity_type"] == "driver"
        assert data["linked_entity_id"] == 42
        assert data["notes"] == "Some notes here"

    @pytest.mark.asyncio
    async def test_create_task_as_done_sets_completion(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a task with status=done auto-sets completed_at and completed_by."""
        carrier = await _make_carrier(db, "9991003")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Already done", "status": "done"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "done"
        assert data["completed_at"] is not None
        assert data["completed_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_create_task_missing_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing required title field returns 422."""
        carrier = await _make_carrier(db, "9991004")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"priority": "high"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_task_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No auth token returns 401."""
        carrier = await _make_carrier(db, "9991005")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            json={"title": "Ghost task"},
        )

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Get single
# ---------------------------------------------------------------------------


class TestTasksGetEndpoint:
    """Test GET /api/v1/carriers/{client_id}/tasks/{task_id}"""

    @pytest.mark.asyncio
    async def test_get_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns the task detail by id."""
        carrier = await _make_carrier(db, "9992001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Fetch me", module="compliance")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == task.id
        assert data["title"] == "Fetch me"
        assert data["module"] == "compliance"
        assert data["client_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_get_task_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent task id returns 404."""
        carrier = await _make_carrier(db, "9992002")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_wrong_client(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Task belonging to a different client returns 404 (tenant isolation)."""
        carrier_a = await _make_carrier(db, "9992003")
        carrier_b = await _make_carrier(db, "9992004")
        await _add_membership(db, admin_user, carrier_a)
        await _add_membership(db, admin_user, carrier_b)

        # Task belongs to carrier_a
        task = await _make_task(db, carrier_a.id, title="Carrier A task")

        # Attempt to fetch via carrier_b's URL
        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------


class TestTasksUpdateEndpoint:
    """Test PUT /api/v1/carriers/{client_id}/tasks/{task_id}"""

    @pytest.mark.asyncio
    async def test_update_task_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating the title field persists the new value."""
        carrier = await _make_carrier(db, "9993001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Original title")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Updated title"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Updated title"
        assert data["id"] == task.id

    @pytest.mark.asyncio
    async def test_update_task_status_to_done(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating status to done sets completed_at and completed_by."""
        carrier = await _make_carrier(db, "9993002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(
            db, carrier.id, title="In-flight task", status=TaskStatus.todo
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "done"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "done"
        assert data["completed_at"] is not None
        assert data["completed_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_update_task_status_from_done(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Moving a done task back to todo clears completed_at and completed_by."""
        from datetime import UTC, datetime

        carrier = await _make_carrier(db, "9993003")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(
            db,
            carrier.id,
            title="Was done",
            status=TaskStatus.done,
            completed_at=datetime.now(UTC),
            completed_by=admin_user.id,
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "todo"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "todo"
        assert data["completed_at"] is None
        assert data["completed_by"] is None

    @pytest.mark.asyncio
    async def test_update_task_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating a non-existent task returns 404."""
        carrier = await _make_carrier(db, "9993004")
        await _add_membership(db, admin_user, carrier)

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Ghost update"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_task_ignores_unknown_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unknown fields are silently ignored (extra='ignore')."""
        carrier = await _make_carrier(db, "9993005")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Stable task")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Clean update", "unknown_field": "should_be_ignored"},
        )

        assert response.status_code == 200
        assert response.json()["title"] == "Clean update"


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestTasksDeleteEndpoint:
    """Test DELETE /api/v1/carriers/{client_id}/tasks/{task_id}"""

    @pytest.mark.asyncio
    async def test_delete_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE returns 204 and the task is gone afterwards."""
        carrier = await _make_carrier(db, "9994001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Delete me")

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert delete_resp.status_code == 204

        # Confirm it is gone
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_task_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a non-existent task returns 404."""
        carrier = await _make_carrier(db, "9994002")
        await _add_membership(db, admin_user, carrier)

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_task_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No auth token returns 401."""
        carrier = await _make_carrier(db, "9994003")

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/1",
        )

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Complete
# ---------------------------------------------------------------------------


class TestTasksCompleteEndpoint:
    """Test POST /api/v1/carriers/{client_id}/tasks/{task_id}/complete"""

    @pytest.mark.asyncio
    async def test_complete_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /{id}/complete sets status=done, completed_at, and completed_by."""
        carrier = await _make_carrier(db, "9995001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="To be completed")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "done"
        assert data["completed_at"] is not None
        assert data["completed_by"] == admin_user.id
        assert data["id"] == task.id

    @pytest.mark.asyncio
    async def test_complete_task_already_done(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Completing an already-done task is idempotent — returns 200."""
        from datetime import UTC, datetime

        carrier = await _make_carrier(db, "9995002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(
            db,
            carrier.id,
            title="Already complete",
            status=TaskStatus.done,
            completed_at=datetime.now(UTC),
            completed_by=admin_user.id,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "done"
        assert data["completed_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_complete_task_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Completing a non-existent task returns 404."""
        carrier = await _make_carrier(db, "9995003")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/999999/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_complete_task_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No auth token returns 401."""
        carrier = await _make_carrier(db, "9995004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/1/complete",
        )

        assert response.status_code == 401
