"""Integration tests for the Tasks CRUD endpoints."""

from datetime import UTC, date, datetime, timedelta

import pytest
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.dispute import Dispute, DisputeStatus, Lawyer
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import (
    Task,
    TaskCreatedSource,
    TaskPriority,
    TaskStatus,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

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
    # Back-compat: accept a single ``assignee_id`` and fold it into the
    # ``assignee_ids`` list the model now uses.
    if "assignee_id" in kwargs:
        aid = kwargs.pop("assignee_id")
        kwargs["assignee_ids"] = [aid] if aid is not None else []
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
    """Create a regular (non-admin) carrier member with the given role.

    Returns ``(user, token)`` where token is a JWT for that user.
    """
    from datetime import timedelta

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

    # Give membership row (required for ClientDep to resolve the user's carrier).
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)

    # Assign the requested carrier role (owner acts as the assigning actor).
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name=role_name,
        actor=owner,
    )

    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=24))
    return user, token


async def _completed_notifications(
    db: AsyncSession, task_id: int
) -> list[UserNotification]:
    result = await db.exec(
        select(UserNotification).where(
            UserNotification.type == NotificationType.task_completed,
            UserNotification.entity_id == task_id,
        )
    )
    return list(result.all())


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
        assert data["items"][0]["assignee_ids"] == [test_user.id]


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
        # Human-created tasks default to the human provenance with no
        # conversation backlink.
        assert data["created_source"] == "human"
        assert data["source_conversation_id"] is None

    @pytest.mark.asyncio
    async def test_a_request_cannot_say_where_a_task_came_from(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Provenance is recorded by the code that creates a task. Taken from the
        body, a person's task would read as the agent's — in Molly's activity
        feed, as her work — or hold a key the agent task sweep needs."""
        carrier = await _make_carrier(db, "9991009")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "title": "Looks like Molly's",
                "created_source": "ai_agent",
                "ai_dedup_key": "mvr:42",
                "source_conversation_id": 7,
                "source_message_id": 8,
            },
        )

        assert response.status_code == 201, response.text
        task = await db.get(Task, response.json()["id"])
        await db.refresh(task)
        assert (
            task.created_source,
            task.ai_dedup_key,
            task.source_conversation_id,
            task.source_message_id,
        ) == (TaskCreatedSource.human, None, None, None)

    def test_the_request_schema_offers_everything_but_provenance(self):
        """Derived from core's ``TaskCreate``, so it drifts only by a rename —
        which would quietly start accepting the renamed field — or by core adding
        something other than a field, which would not be carried over."""
        from src.schemas.task import (
            TASK_PROVENANCE_FIELDS,
            TaskCreate,
            TaskCreateRequest,
        )

        assert TASK_PROVENANCE_FIELDS <= set(TaskCreate.model_fields)
        assert set(TaskCreateRequest.model_fields) == (
            set(TaskCreate.model_fields) - TASK_PROVENANCE_FIELDS
        )
        decorators = TaskCreate.__pydantic_decorators__
        assert not (
            decorators.field_validators
            or decorators.model_validators
            or decorators.field_serializers
            or decorators.model_serializers
            or decorators.computed_fields
        )
        # ``model_config`` is dropped by ``create_model`` too, and unlike the
        # decorators above core's ``TaskCreate`` is not empty of it. These two
        # keys are the ones it carries today and neither matters to a request
        # parsed from JSON: ``from_attributes`` is for reading off ORM objects,
        # and ``registry`` is SQLModel's own. A third key appearing here is the
        # signal to decide whether it has to be carried across.
        assert set(TaskCreate.model_config) == {"from_attributes", "registry"}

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
                "assignee_ids": [test_user.id],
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
        assert data["assignee_ids"] == [test_user.id]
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
    @pytest.mark.parametrize(
        "body",
        [
            {"title": ""},
            {"title": "   "},
            {"title": "x" * 501},
            {"title": "Fine", "module": "m" * 51},
        ],
    )
    async def test_create_task_refuses_a_title_the_column_cannot_hold(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        body: dict,
    ):
        carrier = await _make_carrier(db, "9991006")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=body,
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_task_strips_the_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "9991007")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "  Call Dan  ", "module": "hiring"},
        )

        assert response.status_code == 201
        assert response.json()["title"] == "Call Dan"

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

    @pytest.mark.asyncio
    async def test_get_task_hidden_from_non_creator_non_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin who is neither creator nor assignee gets 404 on task detail."""
        carrier = await _make_carrier(db, "9992005")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_get1@example.com"
        )
        # Task created by admin, not assigned to recruiter
        task = await _make_task(
            db, carrier.id, title="Invisible", created_by=admin_user.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_visible_to_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assignee can fetch task detail even if they didn't create it."""
        carrier = await _make_carrier(db, "9992006")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_get2@example.com"
        )
        # Task created by admin, assigned to recruiter
        task = await _make_task(
            db,
            carrier.id,
            title="Assigned",
            created_by=admin_user.id,
            assignee_id=recruiter.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 200
        assert response.json()["title"] == "Assigned"

    @pytest.mark.asyncio
    async def test_subtask_assignee_can_open_and_list_the_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Notified "assigned you a task" for a subtask, they can open the task."""
        carrier = await _make_carrier(db, "9992008")
        await _add_membership(db, admin_user, carrier)
        holder, holder_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_get4@example.com"
        )
        other, other_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_get5@example.com"
        )
        task = await _make_task(
            db, carrier.id, title="Parent", created_by=admin_user.id
        )
        await Subtask(
            task_id=task.id,
            client_id=carrier.id,
            title="Call the employer",
            assignee_id=holder.id,
        ).save(db)
        base = f"/api/v1/carriers/{carrier.id}/tasks"

        detail = await client.get(
            f"{base}/{task.id}", headers={"Authorization": f"Bearer {holder_token}"}
        )
        listed = await client.get(
            f"{base}/", headers={"Authorization": f"Bearer {holder_token}"}
        )
        bulk = await client.post(
            f"{base}/bulk-status",
            headers={"Authorization": f"Bearer {holder_token}"},
            json={"task_ids": [task.id], "status": "in_progress"},
        )
        outsider = await client.get(
            f"{base}/{task.id}", headers={"Authorization": f"Bearer {other_token}"}
        )
        outsider_list = await client.get(
            f"{base}/", headers={"Authorization": f"Bearer {other_token}"}
        )

        assert detail.status_code == 200
        assert [t["id"] for t in listed.json()["items"]] == [task.id]
        assert bulk.json()["updated_ids"] == [task.id]
        assert outsider.status_code == 404
        assert outsider_list.json()["items"] == []

    @pytest.mark.asyncio
    async def test_get_task_visible_to_creator(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creator can always fetch their own task detail."""
        carrier = await _make_carrier(db, "9992007")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_get3@example.com"
        )
        # Task created by recruiter, not assigned to anyone
        task = await _make_task(
            db, carrier.id, title="My task", created_by=recruiter.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 200
        assert response.json()["title"] == "My task"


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
    @pytest.mark.parametrize(
        "body",
        [
            {"title": None},
            {"title": " "},
            {"title": "x" * 501},
            {"status": None},
            {"priority": None},
            {"assignee_ids": None},
            {"module": None},
        ],
    )
    async def test_update_task_refuses_what_the_columns_cannot_hold(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        body: dict,
    ):
        """``null`` for a NOT NULL column was an IntegrityError and a 500."""
        carrier = await _make_carrier(db, "9993006")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Keep me")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=body,
        )

        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", *body]

    @pytest.mark.asyncio
    async def test_update_task_still_clears_a_nullable_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "9993007")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Due", due_date=date(2026, 1, 2))

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"due_date": None, "notes": None},
        )

        assert response.status_code == 200
        assert response.json()["due_date"] is None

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
    async def test_completing_twice_keeps_the_first_completion(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A repeat /complete restamps nothing, audits nothing, notifies no one."""
        carrier = await _make_carrier(db, "9995005")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Double clicked")
        url = f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete"
        headers = {"Authorization": f"Bearer {admin_token}"}

        first = await client.post(url, headers=headers)
        assert first.status_code == 200
        notifications = await _completed_notifications(db, task.id)
        assert len(notifications) >= 1

        second = await client.post(url, headers=headers)

        assert second.status_code == 200
        assert second.json()["completed_at"] == first.json()["completed_at"]
        assert len(await _completed_notifications(db, task.id)) == len(notifications)
        audits = await db.exec(
            select(AuditLog).where(
                AuditLog.target_type == "task",
                AuditLog.target_id == str(task.id),
                AuditLog.action == "task.completed",
            )
        )
        assert len(audits.all()) == 1

    @pytest.mark.asyncio
    async def test_put_done_on_a_done_task_notifies_no_one(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "9995006")
        await _add_membership(db, admin_user, carrier)
        done_at = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        task = await _make_task(
            db,
            carrier.id,
            title="Already done",
            status=TaskStatus.done,
            completed_at=done_at,
            completed_by=admin_user.id,
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "done", "notes": "edited"},
        )

        assert response.status_code == 200
        assert response.json()["completed_at"].startswith("2026-01-02T03:04:05")
        assert await _completed_notifications(db, task.id) == []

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


# ---------------------------------------------------------------------------
# Ownership — visibility (list)
# ---------------------------------------------------------------------------


class TestTasksVisibilityOwnership:
    """Non-admin users only see tasks they created or are assigned to."""

    @pytest.mark.asyncio
    async def test_list_tasks_non_admin_sees_own_created_tasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A recruiter only sees tasks they created, not unrelated ones."""
        carrier = await _make_carrier(db, "9996001")
        await _add_membership(db, admin_user, carrier)

        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_vis1@example.com"
        )

        # Recruiter creates one task; admin creates another.
        recruiter_task = await _make_task(
            db, carrier.id, title="My task", created_by=recruiter.id
        )
        await _make_task(db, carrier.id, title="Admin task", created_by=admin_user.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        ids = [t["id"] for t in data["items"]]
        assert recruiter_task.id in ids
        # Admin's unrelated task is NOT visible to the recruiter.
        assert len(ids) == 1

    @pytest.mark.asyncio
    async def test_list_tasks_non_admin_sees_assigned_tasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A recruiter sees a task assigned to them even if someone else created it."""
        carrier = await _make_carrier(db, "9996002")
        await _add_membership(db, admin_user, carrier)

        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_vis2@example.com"
        )

        # Admin creates a task and assigns it to the recruiter.
        assigned_task = await _make_task(
            db,
            carrier.id,
            title="Assigned to me",
            created_by=admin_user.id,
            assignee_id=recruiter.id,
        )
        # Another task not related to the recruiter.
        await _make_task(db, carrier.id, title="Not mine", created_by=admin_user.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        ids = [t["id"] for t in data["items"]]
        assert assigned_task.id in ids
        assert len(ids) == 1

    @pytest.mark.asyncio
    async def test_list_tasks_admin_sees_all_tasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier_owner (task admin) sees all tasks regardless of creator."""
        carrier = await _make_carrier(db, "9996003")
        await _add_membership(db, admin_user, carrier)

        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_vis3@example.com"
        )

        # Two tasks created by different users, neither assigned to admin.
        await _make_task(db, carrier.id, title="Task A", created_by=recruiter.id)
        await _make_task(db, carrier.id, title="Task B", created_by=recruiter.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2


# ---------------------------------------------------------------------------
# Ownership — delete
# ---------------------------------------------------------------------------


class TestTasksDeleteOwnership:
    """Only the task creator or a task-admin can delete a task."""

    @pytest.mark.asyncio
    async def test_delete_task_by_creator_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The creator of a task can delete it even without tasks.delete permission."""
        carrier = await _make_carrier(db, "9997001")
        await _add_membership(db, admin_user, carrier)

        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_del1@example.com"
        )

        task = await _make_task(
            db, carrier.id, title="Creator deletes this", created_by=recruiter.id
        )

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_delete_task_by_non_creator_non_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A non-creator without tasks.delete returns 403."""
        carrier = await _make_carrier(db, "9997002")
        await _add_membership(db, admin_user, carrier)

        recruiter_a, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_del2a@example.com"
        )
        recruiter_b, recruiter_b_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_del2b@example.com"
        )

        # Task created by recruiter_a; recruiter_b tries to delete it.
        task = await _make_task(
            db, carrier.id, title="Not yours to delete", created_by=recruiter_a.id
        )

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_b_token}"},
        )

        assert response.status_code == 403
        assert "creator" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_delete_task_by_task_admin_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier_owner (task admin) can delete any task regardless of creator."""
        carrier = await _make_carrier(db, "9997003")
        await _add_membership(db, admin_user, carrier)

        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_del3@example.com"
        )

        # Task created by recruiter; admin deletes it.
        task = await _make_task(
            db, carrier.id, title="Admin can delete this", created_by=recruiter.id
        )

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204


# ---------------------------------------------------------------------------
# Ownership — reassign
# ---------------------------------------------------------------------------


class TestTasksReassignOwnership:
    """Only the task creator or a task-admin can change assignee_id."""

    @pytest.mark.asyncio
    async def test_reassign_task_by_creator_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The creator can change assignee_id."""
        carrier = await _make_carrier(db, "9998001")
        await _add_membership(db, admin_user, carrier)

        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea1@example.com"
        )
        other, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea1b@example.com"
        )

        task = await _make_task(
            db, carrier.id, title="Reassignable", created_by=recruiter.id
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_token}"},
            json={"assignee_ids": [other.id]},
        )

        assert response.status_code == 200
        assert response.json()["assignee_ids"] == [other.id]

    @pytest.mark.asyncio
    async def test_reassign_task_by_non_creator_non_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A non-creator without tasks.delete cannot change assignee_id."""
        carrier = await _make_carrier(db, "9998002")
        await _add_membership(db, admin_user, carrier)

        recruiter_a, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea2a@example.com"
        )
        recruiter_b, recruiter_b_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea2b@example.com"
        )

        task = await _make_task(
            db, carrier.id, title="Created by A", created_by=recruiter_a.id
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_b_token}"},
            json={"assignee_ids": [recruiter_b.id]},
        )

        assert response.status_code == 403
        assert "creator" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_reassign_task_by_task_admin_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier_owner can reassign any task."""
        carrier = await _make_carrier(db, "9998003")
        await _add_membership(db, admin_user, carrier)

        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea3@example.com"
        )

        task = await _make_task(
            db, carrier.id, title="Admin reassigns", created_by=recruiter.id
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"assignee_ids": [admin_user.id]},
        )

        assert response.status_code == 200
        assert response.json()["assignee_ids"] == [admin_user.id]

    @pytest.mark.asyncio
    async def test_non_creator_non_admin_can_edit_other_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A non-creator can still edit non-assignee fields (e.g. title, status)."""
        carrier = await _make_carrier(db, "9998004")
        await _add_membership(db, admin_user, carrier)

        recruiter_a, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea4a@example.com"
        )
        recruiter_b, recruiter_b_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea4b@example.com"
        )

        task = await _make_task(
            db,
            carrier.id,
            title="Editable by others",
            created_by=recruiter_a.id,
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {recruiter_b_token}"},
            json={"title": "Updated by B"},
        )

        assert response.status_code == 200
        assert response.json()["title"] == "Updated by B"

    @pytest.mark.asyncio
    async def test_assignee_resending_unchanged_assignees_can_save(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """The edit form resends the stored list; an unchanged set is not a reassign."""
        carrier = await _make_carrier(db, "9998005")
        await _add_membership(db, admin_user, carrier)
        creator, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea5a@example.com"
        )
        assignee, assignee_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea5b@example.com"
        )
        task = await _make_task(
            db,
            carrier.id,
            title="Follow up",
            created_by=creator.id,
            assignee_ids=[creator.id, assignee.id],
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {assignee_token}"},
            # Same set, different order.
            json={"assignee_ids": [assignee.id, creator.id], "due_date": "2026-11-02"},
        )

        assert response.status_code == 200
        assert response.json()["due_date"] == "2026-11-02"

    @pytest.mark.asyncio
    async def test_assignee_changing_the_assignee_set_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        carrier = await _make_carrier(db, "9998006")
        await _add_membership(db, admin_user, carrier)
        creator, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea6a@example.com"
        )
        assignee, assignee_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_rea6b@example.com"
        )
        task = await _make_task(
            db,
            carrier.id,
            title="Follow up",
            created_by=creator.id,
            assignee_ids=[assignee.id],
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {assignee_token}"},
            json={"assignee_ids": [assignee.id, creator.id], "due_date": "2026-11-02"},
        )

        assert response.status_code == 403
        await db.refresh(task)
        assert task.assignee_ids == [assignee.id]
        assert task.due_date is None


class TestFormerAssignees:
    @pytest.mark.asyncio
    async def test_lists_open_task_assignees_who_left_the_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Removed and deactivated members still holding open work are named, so
        the board can filter to it; current members and closed work are not."""
        carrier = await _make_carrier(db, "9998101")
        await _add_membership(db, admin_user, carrier)
        member, _ = await _make_non_admin_member(
            db, carrier, admin_user, "former_member@example.com"
        )
        deactivated, _ = await _make_non_admin_member(
            db, carrier, admin_user, "former_deactivated@example.com"
        )
        deactivated.is_active = False
        await deactivated.save(db)
        removed = User(
            email="former_removed@example.com",
            first_name="Rita",
            last_name="Removed",
            hashed_password="x",
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await removed.save(db)
        closed_only = User(
            email="former_closed@example.com",
            first_name="Cal",
            hashed_password="x",
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await closed_only.save(db)
        await _make_task(
            db,
            carrier.id,
            title="Open",
            assignee_ids=[member.id, deactivated.id, removed.id, 987654],
        )
        await _make_task(
            db,
            carrier.id,
            title="Closed",
            status=TaskStatus.done,
            assignee_ids=[closed_only.id],
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/former-assignees",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == sorted(
            [
                {"id": deactivated.id, "name": "Regular User"},
                {"id": removed.id, "name": "Rita Removed"},
                {"id": 987654, "name": None},
            ],
            key=lambda r: r["id"],
        )

    @pytest.mark.asyncio
    async def test_a_member_sees_only_former_assignees_of_tasks_they_see(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        carrier = await _make_carrier(db, "9998102")
        await _add_membership(db, admin_user, carrier)
        member, member_token = await _make_non_admin_member(
            db, carrier, admin_user, "former_viewer@example.com"
        )
        await _make_task(db, carrier.id, title="Not theirs", assignee_ids=[987001])
        await _make_task(
            db,
            carrier.id,
            title="Theirs",
            created_by=member.id,
            assignee_ids=[987002],
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/former-assignees",
            headers={"Authorization": f"Bearer {member_token}"},
        )

        assert response.json() == [{"id": 987002, "name": None}]


# ---------------------------------------------------------------------------
# Notifications on assignment
# ---------------------------------------------------------------------------


class TestTasksAssignmentNotifications:
    """Test that task assignment triggers in-app notifications."""

    @pytest.mark.asyncio
    async def test_create_task_with_assignee_sends_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a task with assignee_id sends notification to the assignee."""
        carrier = await _make_carrier(db, "9999001")
        await _add_membership(db, admin_user, carrier)
        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_notif1@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Notified task", "assignee_ids": [recruiter.id]},
        )

        assert response.status_code == 201

        # Check that a notification was created for the assignee.
        result = await db.exec(
            select(UserNotification).where(
                UserNotification.user_id == recruiter.id,
                UserNotification.entity_type == "task",
            )
        )
        notification = result.first()
        assert notification is not None
        assert "Notified task" in notification.message
        assert notification.entity_id == response.json()["id"]

    @pytest.mark.asyncio
    async def test_create_task_self_assign_no_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Self-assigning a task does NOT send a notification."""
        carrier = await _make_carrier(db, "9999002")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Self-assigned", "assignee_ids": [admin_user.id]},
        )

        assert response.status_code == 201

        # No notification for the creator (self-assign).
        result = await db.exec(
            select(UserNotification).where(
                UserNotification.user_id == admin_user.id,
                UserNotification.entity_type == "task",
            )
        )
        assert result.first() is None

    @pytest.mark.asyncio
    async def test_update_task_assign_new_user_sends_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Changing assignee_id on update sends notification to the new assignee."""
        carrier = await _make_carrier(db, "9999003")
        await _add_membership(db, admin_user, carrier)
        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_notif3@example.com"
        )

        # Create task with no assignee.
        task = await _make_task(db, carrier.id, title="Reassign me")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"assignee_ids": [recruiter.id]},
        )

        assert response.status_code == 200

        # Notification created for the new assignee.
        result = await db.exec(
            select(UserNotification).where(
                UserNotification.user_id == recruiter.id,
                UserNotification.entity_type == "task",
            )
        )
        notification = result.first()
        assert notification is not None
        assert "Reassign me" in notification.message

    @pytest.mark.asyncio
    async def test_update_task_same_assignee_no_notification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Setting assignee_id to the same value does NOT send a notification."""
        carrier = await _make_carrier(db, "9999004")
        await _add_membership(db, admin_user, carrier)
        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_notif4@example.com"
        )

        # Create task already assigned to recruiter.
        task = await _make_task(
            db, carrier.id, title="No double notif", assignee_id=recruiter.id
        )

        # Update with same assignee — no actual change.
        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"assignee_ids": [recruiter.id]},
        )

        assert response.status_code == 200

        # No notification since assignee didn't change.
        result = await db.exec(
            select(UserNotification).where(
                UserNotification.user_id == recruiter.id,
                UserNotification.entity_type == "task",
            )
        )
        assert result.first() is None


# ---------------------------------------------------------------------------
# Attachment visibility
# ---------------------------------------------------------------------------


class TestTaskAttachmentVisibility:
    """Attachment and history endpoints enforce the same creator/assignee visibility as get_task."""

    @pytest.mark.asyncio
    async def test_download_attachment_hidden_from_unrelated_non_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin who is neither creator nor assignee gets 404 on download."""
        carrier = await _make_carrier(db, "8881001")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_att_dl1@example.com"
        )
        # Task created by admin, not assigned to recruiter.
        task = await _make_task(
            db, carrier.id, title="Invisible task", created_by=admin_user.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/999999/download",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        # 404 from visibility check (before attachment lookup).
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_download_attachment_visible_to_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assignee can reach the download endpoint (may still 404 on non-existent attachment)."""
        carrier = await _make_carrier(db, "8881002")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_att_dl2@example.com"
        )
        # Task created by admin, assigned to recruiter.
        task = await _make_task(
            db,
            carrier.id,
            title="Assigned task",
            created_by=admin_user.id,
            assignee_id=recruiter.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/999999/download",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        # Visibility check passes; 404 comes from the missing attachment record.
        assert response.status_code == 404
        assert response.json()["detail"] == "Attachment not found"

    @pytest.mark.asyncio
    async def test_download_attachment_visible_to_creator(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creator can reach the download endpoint."""
        carrier = await _make_carrier(db, "8881003")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_att_dl3@example.com"
        )
        # Task created by recruiter, not assigned to anyone.
        task = await _make_task(
            db, carrier.id, title="Creator task", created_by=recruiter.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/999999/download",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        # Visibility check passes; 404 from missing attachment.
        assert response.status_code == 404
        assert response.json()["detail"] == "Attachment not found"

    @pytest.mark.asyncio
    async def test_delete_attachment_hidden_from_unrelated_non_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin unrelated to task gets 404 when deleting attachment."""
        carrier = await _make_carrier(db, "8882001")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_att_del1@example.com"
        )
        task = await _make_task(
            db, carrier.id, title="Hidden delete task", created_by=admin_user.id
        )

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/999999",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_history_hidden_from_unrelated_non_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin unrelated to task gets 404 on task history."""
        carrier = await _make_carrier(db, "8883001")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_hist1@example.com"
        )
        task = await _make_task(
            db, carrier.id, title="Hidden history task", created_by=admin_user.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/history",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_history_visible_to_assignee(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assignee can access task history."""
        carrier = await _make_carrier(db, "8883002")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_hist2@example.com"
        )
        task = await _make_task(
            db,
            carrier.id,
            title="Assigned history task",
            created_by=admin_user.id,
            assignee_id=recruiter.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/history",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_get_task_history_admin_sees_any_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Task-admin (carrier_owner) can access history for any task."""
        carrier = await _make_carrier(db, "8883003")
        await _add_membership(db, admin_user, carrier)
        recruiter, _ = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_hist3@example.com"
        )
        # Task created by recruiter — admin has no direct relationship.
        task = await _make_task(
            db, carrier.id, title="Admin history task", created_by=recruiter.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/history",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_presign_attachment_hidden_from_unrelated_non_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin unrelated to task gets 404 on presign endpoint."""
        carrier = await _make_carrier(db, "8884001")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_presign1@example.com"
        )
        task = await _make_task(
            db, carrier.id, title="Hidden presign task", created_by=admin_user.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/presign",
            headers={"Authorization": f"Bearer {recruiter_token}"},
            json={"filename": "test.pdf", "content_type": "application/pdf"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_record_attachment_hidden_from_unrelated_non_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-admin unrelated to task gets 404 on record-attachment endpoint."""
        carrier = await _make_carrier(db, "8885001")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter_record1@example.com"
        )
        task = await _make_task(
            db, carrier.id, title="Hidden record task", created_by=admin_user.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments",
            headers={"Authorization": f"Bearer {recruiter_token}"},
            json={
                "s3_key": f"clients/{carrier.id}/tasks/{task.id}/attachments/abc123def456/file.pdf",
                "filename": "file.pdf",
                "mime_type": "application/pdf",
                "size_bytes": 1024,
            },
        )

        assert response.status_code == 404


class TestOverdueFilterAndBulkStatus:
    """Derived Overdue grouping (list filter) + bulk status transitions."""

    @pytest.mark.asyncio
    async def test_list_tasks_overdue_filter(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """overdue=true returns only open tasks whose due_date has passed."""
        carrier = await _make_carrier(db, "9990801")
        await _add_membership(db, admin_user, carrier)
        today = datetime.now(UTC).date()

        overdue = await _make_task(
            db,
            carrier.id,
            title="Overdue task",
            status=TaskStatus.todo,
            due_date=today - timedelta(days=2),
        )
        await _make_task(
            db,
            carrier.id,
            title="Future task",
            status=TaskStatus.todo,
            due_date=today + timedelta(days=2),
        )
        await _make_task(
            db,
            carrier.id,
            title="Done overdue",
            status=TaskStatus.done,
            due_date=today - timedelta(days=2),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"overdue": "true"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        assert [t["title"] for t in items] == ["Overdue task"]
        assert items[0]["id"] == overdue.id

    @pytest.mark.asyncio
    async def test_overdue_filter_counts_from_the_callers_today(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """8:30 pm in Chicago is already tomorrow in UTC; a task due on the
        user's today is not overdue for them, whatever UTC says."""
        carrier = await _make_carrier(db, "9990803")
        await _add_membership(db, admin_user, carrier)
        utc_today = datetime.now(UTC).date()
        local_today = utc_today - timedelta(days=1)
        await _make_task(db, carrier.id, title="Due today", due_date=local_today)
        url = f"/api/v1/carriers/{carrier.id}/tasks/"
        headers = {"Authorization": f"Bearer {admin_token}"}

        by_utc = await client.get(url, headers=headers, params={"overdue": "true"})
        by_local = await client.get(
            url,
            headers=headers,
            params={"overdue": "true", "today": local_today.isoformat()},
        )
        far_off = await client.get(
            url,
            headers=headers,
            params={
                "overdue": "true",
                "today": (utc_today + timedelta(days=30)).isoformat(),
            },
        )

        assert [t["title"] for t in by_utc.json()["items"]] == ["Due today"]
        assert by_local.json()["items"] == []
        assert far_off.status_code == 422

    @pytest.mark.asyncio
    async def test_bulk_status_to_done(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Bulk-transition several tasks to done in one call."""
        carrier = await _make_carrier(db, "9990802")
        await _add_membership(db, admin_user, carrier)
        t1 = await _make_task(db, carrier.id, title="A", status=TaskStatus.todo)
        t2 = await _make_task(db, carrier.id, title="B", status=TaskStatus.in_progress)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/bulk-status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"task_ids": [t1.id, t2.id], "status": "done"},
        )
        assert response.status_code == 200
        body = response.json()
        assert set(body["updated_ids"]) == {t1.id, t2.id}
        assert body["skipped_ids"] == []

        for tid in (t1.id, t2.id):
            refreshed = await db.get(Task, tid)
            await db.refresh(refreshed)
            assert refreshed.status == TaskStatus.done
            assert refreshed.completed_by == admin_user.id
            assert refreshed.completed_at is not None
            # The team hears about a bulk close as it does a single one.
            assert await _completed_notifications(db, tid) != []

    @pytest.mark.asyncio
    async def test_bulk_status_to_todo_clears_completion(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Moving a done task back to todo clears completion metadata."""
        carrier = await _make_carrier(db, "9990803")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(
            db,
            carrier.id,
            title="Reopen me",
            status=TaskStatus.done,
            completed_by=admin_user.id,
            completed_at=datetime.now(UTC),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/bulk-status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"task_ids": [task.id], "status": "todo"},
        )
        assert response.status_code == 200
        assert response.json()["updated_ids"] == [task.id]
        refreshed = await db.get(Task, task.id)
        await db.refresh(refreshed)
        assert refreshed.status == TaskStatus.todo
        assert refreshed.completed_by is None
        assert refreshed.completed_at is None

    @pytest.mark.asyncio
    async def test_bulk_status_skips_invisible_task_for_non_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A non-admin cannot bulk-change a task they neither own nor are assigned."""
        carrier = await _make_carrier(db, "9990804")
        await _add_membership(db, admin_user, carrier)
        recruiter, recruiter_token = await _make_non_admin_member(
            db, carrier, admin_user, "recruiter-bulk@example.com"
        )
        # Task owned by admin, not visible to recruiter.
        task = await _make_task(
            db, carrier.id, title="Not yours", created_by=admin_user.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/bulk-status",
            headers={"Authorization": f"Bearer {recruiter_token}"},
            json={"task_ids": [task.id], "status": "done"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["updated_ids"] == []
        assert body["skipped_ids"] == [task.id]
        refreshed = await db.get(Task, task.id)
        await db.refresh(refreshed)
        assert refreshed.status != TaskStatus.done


class TestAttachmentUploadTyping:
    """Task attachments are typed from their bytes, not the client's header.

    ``_ALLOWED_CONTENT_TYPES`` deliberately excludes markup — HTML is accepted
    on entity *documents* only, where the download path is built to never hand
    it out inline.  Checking the header alone let an .html file in under a
    ``text/plain`` label: inert on the way out, but recorded under a MIME that
    lied about what the object held, and one allowlist edit away from being a
    real hole.
    """

    @pytest.mark.asyncio
    async def test_html_declared_as_text_plain_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "8886001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Upload typing task")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/upload",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={
                "file": (
                    "notes.txt",
                    b"<html><body><script>alert(1)</script></body></html>",
                    "text/plain",
                )
            },
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Unsupported file type"

    @pytest.mark.asyncio
    async def test_html_fragment_named_html_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A saved fragment has no document tag — the extension types it."""
        carrier = await _make_carrier(db, "8886002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Fragment task")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/upload",
            headers={"Authorization": f"Bearer {admin_token}"},
            files={
                "file": (
                    "mvr.html",
                    b"<table><tr><td>x</td></tr></table>",
                    "application/octet-stream",
                )
            },
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_upload_records_the_sniffed_type_not_the_declared_one(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A PNG posted as application/pdf is stored and recorded as a PNG."""
        from unittest.mock import MagicMock, patch

        carrier = await _make_carrier(db, "8886003")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Honest mime task")

        s3 = MagicMock()
        s3.upload_file.return_value = True

        with patch("src.api.v1.endpoints.tasks.get_s3_service", return_value=s3):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={
                    "file": (
                        "scan.pdf",
                        b"\x89PNG\r\n\x1a\nfake",
                        "application/pdf",
                    )
                },
            )

        assert response.status_code == 201, response.text
        assert response.json()["mime_type"] == "image/png"
        # Non-markup keeps its own headers — no forced disposition.
        content, _key, stored_type = s3.upload_file.call_args[0]
        assert stored_type == "image/png"
        assert s3.upload_file.call_args.kwargs["content_disposition"] is None

    @pytest.mark.asyncio
    async def test_pdf_upload_is_unaffected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from unittest.mock import MagicMock, patch

        carrier = await _make_carrier(db, "8886004")
        await _add_membership(db, admin_user, carrier)
        task = await _make_task(db, carrier.id, title="Pdf task")

        s3 = MagicMock()
        s3.upload_file.return_value = True

        with patch("src.api.v1.endpoints.tasks.get_s3_service", return_value=s3):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/attachments/upload",
                headers={"Authorization": f"Bearer {admin_token}"},
                files={"file": ("doc.pdf", b"%PDF-1.7 fake", "application/pdf")},
            )

        assert response.status_code == 201, response.text
        assert response.json()["mime_type"] == "application/pdf"


# ---------------------------------------------------------------------------
# Dispute link-and-stamp (Phase 4)
# ---------------------------------------------------------------------------


async def _make_lawyer(db: AsyncSession, client_id: int, **kwargs) -> Lawyer:
    defaults: dict = {
        "client_id": client_id,
        "name": "Pat Counsel",
        "email": f"pat-{client_id}@example.com",
    }
    defaults.update(kwargs)
    lawyer = Lawyer(**defaults)
    await lawyer.save(db)
    return lawyer


async def _make_dispute(db: AsyncSession, client_id: int, **kwargs) -> Dispute:
    defaults: dict = {
        "client_id": client_id,
        "status": DisputeStatus.open,
        "opened_at": datetime(2026, 4, 12, 15, 30, tzinfo=UTC),
    }
    defaults.update(kwargs)
    dispute = Dispute(**defaults)
    await dispute.save(db)
    return dispute


class TestTaskDisputeEnrichment:
    """Tasks linked to a dispute expose that dispute's status/date/lawyer."""

    @pytest.mark.asyncio
    async def test_create_and_get_stamp_linked_dispute(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "7114101")
        await _add_membership(db, admin_user, carrier)
        lawyer = await _make_lawyer(db, carrier.id)
        dispute = await _make_dispute(
            db,
            carrier.id,
            status=DisputeStatus.under_review,
            lawyer_id=lawyer.id,
            due_date=date(2026, 6, 1),
        )

        create = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "title": "Follow up on DataQ",
                "linked_entity_type": "dispute",
                "linked_entity_id": dispute.id,
            },
        )
        assert create.status_code == 201, create.text
        created = create.json()
        assert created["linked_entity_type"] == "dispute"
        assert created["linked_entity_id"] == dispute.id
        assert created["dispute_status"] == "under_review"
        assert created["dispute_opened_at"].startswith("2026-04-12")
        assert created["dispute_due_date"] == "2026-06-01"
        assert created["dispute_lawyer_name"] == "Pat Counsel"

        detail = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/{created['id']}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert detail.status_code == 200, detail.text
        data = detail.json()
        assert data["dispute_status"] == "under_review"
        assert data["dispute_opened_at"].startswith("2026-04-12")
        assert data["dispute_due_date"] == "2026-06-01"
        assert data["dispute_lawyer_name"] == "Pat Counsel"

    @pytest.mark.asyncio
    async def test_list_stamps_linked_and_nulls_unlinked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "7114102")
        await _add_membership(db, admin_user, carrier)
        lawyer = await _make_lawyer(db, carrier.id)
        dispute = await _make_dispute(
            db,
            carrier.id,
            lawyer_id=lawyer.id,
            due_date=date(2026, 7, 4),
        )
        linked = await _make_task(
            db,
            carrier.id,
            title="Linked dispute task",
            linked_entity_type="dispute",
            linked_entity_id=dispute.id,
        )
        unlinked = await _make_task(db, carrier.id, title="Plain task")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        items = {item["id"]: item for item in response.json()["items"]}

        stamped = items[linked.id]
        assert stamped["dispute_status"] == "open"
        assert stamped["dispute_opened_at"].startswith("2026-04-12")
        assert stamped["dispute_due_date"] == "2026-07-04"
        assert stamped["dispute_lawyer_name"] == "Pat Counsel"

        plain = items[unlinked.id]
        assert plain.get("dispute_status") is None
        assert plain.get("dispute_opened_at") is None
        assert plain.get("dispute_due_date") is None
        assert plain.get("dispute_lawyer_name") is None

    @pytest.mark.asyncio
    async def test_update_link_stamps_dispute(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "7114103")
        await _add_membership(db, admin_user, carrier)
        lawyer = await _make_lawyer(db, carrier.id)
        dispute = await _make_dispute(
            db,
            carrier.id,
            status=DisputeStatus.escalated,
            lawyer_id=lawyer.id,
        )
        task = await _make_task(db, carrier.id, title="Unlinked then linked")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "linked_entity_type": "dispute",
                "linked_entity_id": dispute.id,
            },
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["linked_entity_type"] == "dispute"
        assert data["linked_entity_id"] == dispute.id
        assert data["dispute_status"] == "escalated"
        assert data["dispute_lawyer_name"] == "Pat Counsel"

    @pytest.mark.asyncio
    async def test_complete_returns_the_stamp(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "7114113")
        await _add_membership(db, admin_user, carrier)
        lawyer = await _make_lawyer(db, carrier.id)
        dispute = await _make_dispute(db, carrier.id, lawyer_id=lawyer.id)
        task = await _make_task(
            db,
            carrier.id,
            title="Complete me",
            linked_entity_type="dispute",
            linked_entity_id=dispute.id,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["status"] == "done"
        assert data["dispute_status"] == "open"
        assert data["dispute_lawyer_name"] == "Pat Counsel"

    @pytest.mark.asyncio
    async def test_unlinking_clears_the_stamp(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, "7114106")
        await _add_membership(db, admin_user, carrier)
        dispute = await _make_dispute(db, carrier.id)
        task = await _make_task(
            db,
            carrier.id,
            title="Linked then unlinked",
            linked_entity_type="dispute",
            linked_entity_id=dispute.id,
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"linked_entity_type": None, "linked_entity_id": None},
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["linked_entity_type"] is None
        assert data["linked_entity_id"] is None
        assert data.get("dispute_status") is None
        assert data.get("dispute_opened_at") is None
        assert data.get("dispute_lawyer_name") is None

    @pytest.mark.asyncio
    async def test_create_rejects_foreign_dispute_link(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        ours = await _make_carrier(db, "7114107")
        theirs = await _make_carrier(db, "7114108")
        await _add_membership(db, admin_user, ours)
        foreign_dispute = await _make_dispute(db, theirs.id)

        response = await client.post(
            f"/api/v1/carriers/{ours.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "title": "Cross-tenant link attempt",
                "linked_entity_type": "dispute",
                "linked_entity_id": foreign_dispute.id,
            },
        )
        assert response.status_code == 422, response.text

    @pytest.mark.asyncio
    async def test_update_rejects_foreign_dispute_link(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        ours = await _make_carrier(db, "7114109")
        theirs = await _make_carrier(db, "7114110")
        await _add_membership(db, admin_user, ours)
        foreign_dispute = await _make_dispute(db, theirs.id)
        task = await _make_task(db, ours.id, title="Plain task")

        response = await client.put(
            f"/api/v1/carriers/{ours.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "linked_entity_type": "dispute",
                "linked_entity_id": foreign_dispute.id,
            },
        )
        assert response.status_code == 422, response.text

    @pytest.mark.asyncio
    async def test_unrelated_edit_of_legacy_bad_link_still_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Rows predating the link check must stay editable."""
        ours = await _make_carrier(db, "7114111")
        theirs = await _make_carrier(db, "7114112")
        await _add_membership(db, admin_user, ours)
        foreign_dispute = await _make_dispute(db, theirs.id)
        task = await _make_task(
            db,
            ours.id,
            title="Legacy bad link",
            linked_entity_type="dispute",
            linked_entity_id=foreign_dispute.id,
        )

        response = await client.put(
            f"/api/v1/carriers/{ours.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Renamed anyway"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["title"] == "Renamed anyway"

    @pytest.mark.asyncio
    async def test_foreign_dispute_id_does_not_leak(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        ours = await _make_carrier(db, "7114104")
        theirs = await _make_carrier(db, "7114105")
        await _add_membership(db, admin_user, ours)
        foreign_lawyer = await _make_lawyer(
            db, theirs.id, name="Other Firm", email="other@example.com"
        )
        foreign_dispute = await _make_dispute(
            db,
            theirs.id,
            lawyer_id=foreign_lawyer.id,
            due_date=date(2026, 8, 1),
        )
        task = await _make_task(
            db,
            ours.id,
            title="Spoofed link",
            linked_entity_type="dispute",
            linked_entity_id=foreign_dispute.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{ours.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["linked_entity_id"] == foreign_dispute.id
        assert data.get("dispute_status") is None
        assert data.get("dispute_opened_at") is None
        assert data.get("dispute_due_date") is None
        assert data.get("dispute_lawyer_name") is None


class TestLinkedEntityLabel:
    """`TaskRead.linked_entity_label` — the name behind a task's link chip.

    `linked_entity_*` is polymorphic and carries no foreign key, so a task can
    hold any id at all. These tests pin the two things that follow from that:
    the name is resolved for this carrier's own rows, and a row belonging to
    another carrier is never named even when its id is stored on the task.
    """

    @pytest.mark.asyncio
    async def test_driver_link_is_named(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A task linked to one of the carrier's drivers carries their name."""
        from fleetmule_core.models.driver import Driver

        carrier = await _make_carrier(db, "9993001")
        await _add_membership(db, admin_user, carrier)
        driver = Driver(client_id=carrier.id, first_name="James", last_name="Smith")
        await driver.save(db)
        await _make_task(
            db,
            carrier.id,
            title="Renew MVR",
            linked_entity_type="driver",
            linked_entity_id=driver.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()["items"][0]
        assert item["linked_entity_label"] == "James Smith"

    @pytest.mark.asyncio
    async def test_a_candidate_is_linked_and_labelled_as_a_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate is a driver in a hiring stage (ENG-947): a link sent with
        the deprecated ``candidate`` spelling is stored as ``driver``, found by
        either spelling, and labelled from ``drivers``."""
        from fleetmule_core.models.driver import Driver

        carrier = await _make_carrier(db, "9993002")
        await _add_membership(db, admin_user, carrier)
        candidate = Driver(client_id=carrier.id, first_name="Donna", last_name="Brown")
        await candidate.save(db)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers=headers,
            json={
                "title": "Onboard candidate",
                "linked_entity_type": "candidate",
                "linked_entity_id": candidate.id,
            },
        )
        assert created.status_code == 201
        assert created.json()["linked_entity_type"] == "driver"

        for asked_as in ("driver", "candidate"):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/tasks/",
                headers=headers,
                params={
                    "linked_entity_type": asked_as,
                    "linked_entity_id": candidate.id,
                },
            )

            assert response.status_code == 200, asked_as
            [item] = response.json()["items"]
            assert item["linked_entity_label"] == "Donna Brown", asked_as

    @pytest.mark.asyncio
    async def test_foreign_carriers_driver_is_never_named(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The tenant-isolation case, and the reason the lookup is scoped.

        A task holding another carrier's driver id must not pull that driver's
        name onto this carrier's response. Nothing at the database level stops
        the id being stored, so the scoping in the query is the only guard.
        """
        from fleetmule_core.models.driver import Driver

        other = await _make_carrier(db, "9993003", name="Other Carrier LLC")
        foreign_driver = Driver(
            client_id=other.id, first_name="Secret", last_name="Person"
        )
        await foreign_driver.save(db)

        carrier = await _make_carrier(db, "9993004")
        await _add_membership(db, admin_user, carrier)
        await _make_task(
            db,
            carrier.id,
            title="Task with a foreign link",
            linked_entity_type="driver",
            linked_entity_id=foreign_driver.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()["items"][0]
        assert item["linked_entity_label"] is None
        body = response.text
        assert "Secret" not in body and "Person" not in body

    @pytest.mark.asyncio
    async def test_dangling_and_unlinked_tasks_are_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A link to a row that no longer exists, and no link at all, both
        leave the field null so the UI can fall back to the id."""
        carrier = await _make_carrier(db, "9993005")
        await _add_membership(db, admin_user, carrier)
        await _make_task(
            db,
            carrier.id,
            title="Dangling link",
            linked_entity_type="driver",
            linked_entity_id=999_999,
        )
        await _make_task(db, carrier.id, title="No link at all")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        assert len(items) == 2
        assert all(i["linked_entity_label"] is None for i in items)
