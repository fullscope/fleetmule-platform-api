"""Integration tests for the scheduled tasks (automations) endpoints."""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# Base URL pattern: /api/v1/carriers/{client_id}/scheduled-tasks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str = "1230001") -> Client:
    carrier = Client(
        name="Test Carrier LLC",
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


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


class TestScheduledTasksCreate:
    """Test POST /api/v1/carriers/{client_id}/scheduled-tasks"""

    @pytest.mark.asyncio
    async def test_create_compliance_scan_as_admin_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — create a compliance_scan automation."""
        carrier = await _make_carrier(db, "1230001")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Daily Compliance Scan",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
                "delivery_channels": ["in_app"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Daily Compliance Scan"
        assert data["task_type"] == "compliance_scan"
        assert data["interval_minutes"] == 1440
        assert data["status"] == "active"
        assert data["next_run_at"] is not None
        assert data["run_count"] == 0
        assert data["client_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_create_cron_agent_with_prompt_and_tools_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — create a cron_agent with prompt and tools."""
        carrier = await _make_carrier(db, "1230002")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Driver Status Report",
                "task_type": "cron_agent",
                "interval_minutes": 1440,
                "agent_prompt": "List all drivers and their CDL expiry status",
                "agent_tools": ["list_drivers", "send_telegram_message"],
                "delivery_channels": ["in_app"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["task_type"] == "cron_agent"
        assert data["agent_prompt"] == "List all drivers and their CDL expiry status"
        assert data["agent_tools"] == ["list_drivers", "send_telegram_message"]

    @pytest.mark.asyncio
    async def test_create_weekly_kpi_report_with_config_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — create a weekly_kpi_report with config."""
        carrier = await _make_carrier(db, "1230003")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Bi-Weekly KPI Report",
                "task_type": "weekly_kpi_report",
                "interval_minutes": 720,
                "config": {"days": 14},
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["task_type"] == "weekly_kpi_report"
        assert data["config"] == {"days": 14}

    @pytest.mark.asyncio
    async def test_create_cron_agent_without_prompt_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — cron_agent without agent_prompt must be rejected."""
        carrier = await _make_carrier(db, "1230004")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Bad Agent",
                "task_type": "cron_agent",
                "interval_minutes": 1440,
                "agent_tools": ["list_drivers"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_cron_agent_without_tools_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — cron_agent without agent_tools must be rejected."""
        carrier = await _make_carrier(db, "1230005")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Bad Agent No Tools",
                "task_type": "cron_agent",
                "interval_minutes": 1440,
                "agent_prompt": "Do something",
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_cron_agent_with_too_short_interval_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — cron_agent with 120 min interval must be rejected (min 720 min / 12h)."""
        carrier = await _make_carrier(db, "1230006")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Too Frequent Agent",
                "task_type": "cron_agent",
                "interval_minutes": 120,
                "agent_prompt": "test prompt",
                "agent_tools": ["list_drivers"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_cron_agent_with_4h_interval_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — cron_agent with 240 min (4h) interval must be rejected."""
        carrier = await _make_carrier(db, "1230007")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "4h Agent",
                "task_type": "cron_agent",
                "interval_minutes": 240,
                "agent_prompt": "test prompt",
                "agent_tools": ["list_drivers"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_max_3_cron_agents_per_client_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — creating more than 3 cron_agents must be rejected."""
        carrier = await _make_carrier(db, "1230008")
        await _add_membership(db, admin_user, carrier)

        base_payload = {
            "task_type": "cron_agent",
            "interval_minutes": 1440,
            "agent_prompt": "Summarise driver status",
            "agent_tools": ["list_drivers"],
        }

        # Create 3 cron_agents — all should succeed
        for i in range(3):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={**base_payload, "name": f"Agent {i + 1}"},
            )
            assert resp.status_code == 201

        # 4th must be rejected
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={**base_payload, "name": "Agent 4"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_create_scheduled_task_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        """POST /scheduled-tasks — unauthenticated request must be rejected."""
        carrier = await _make_carrier(db, "1230009")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            json={
                "name": "No Auth Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_create_scheduled_task_missing_required_fields_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — missing required fields must return 422."""
        carrier = await _make_carrier(db, "1230010")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Incomplete Task"},  # missing task_type and interval_minutes
        )

        assert response.status_code == 422


class TestScheduledTasksList:
    """Test GET /api/v1/carriers/{client_id}/scheduled-tasks"""

    @pytest.mark.asyncio
    async def test_list_scheduled_tasks_returns_200_and_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /scheduled-tasks — list all tasks for the client."""
        carrier = await _make_carrier(db, "1231001")
        await _add_membership(db, admin_user, carrier)

        # Create a task first
        await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "List Test Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert len(data["items"]) >= 1
        assert data["items"][0]["name"] == "List Test Task"

    @pytest.mark.asyncio
    async def test_list_scheduled_tasks_empty_returns_empty_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /scheduled-tasks — empty list when no tasks exist."""
        carrier = await _make_carrier(db, "1231002")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_scheduled_tasks_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /scheduled-tasks — unauthenticated request must be rejected."""
        carrier = await _make_carrier(db, "1231003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
        )

        assert response.status_code == 401


class TestScheduledTasksGet:
    """Test GET /api/v1/carriers/{client_id}/scheduled-tasks/{id}"""

    @pytest.mark.asyncio
    async def test_get_scheduled_task_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /scheduled-tasks/{id} — retrieve a single task by id."""
        carrier = await _make_carrier(db, "1232001")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Get Test Task",
                "task_type": "weekly_kpi_report",
                "interval_minutes": 720,
                "config": {"days": 14},
            },
        )
        assert create_resp.status_code == 201
        task_id = create_resp.json()["id"]

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == task_id
        assert data["name"] == "Get Test Task"
        assert data["config"] == {"days": 14}

    @pytest.mark.asyncio
    async def test_get_scheduled_task_not_found_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /scheduled-tasks/{id} — non-existent task must return 404."""
        carrier = await _make_carrier(db, "1232002")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_scheduled_task_wrong_client_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET — task belonging to another client must return 404."""
        carrier_a = await _make_carrier(db, "1232003")
        carrier_b = await _make_carrier(db, "1232004")
        await _add_membership(db, admin_user, carrier_a)
        await _add_membership(db, admin_user, carrier_b)

        # Create task under carrier_a
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier_a.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Cross-tenant Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        # Attempt to fetch it via carrier_b
        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestScheduledTasksUpdate:
    """Test PATCH /api/v1/carriers/{client_id}/scheduled-tasks/{id}"""

    @pytest.mark.asyncio
    async def test_update_name_and_status_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — partial update of name and status."""
        carrier = await _make_carrier(db, "1233001")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Original Name",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Updated Name", "status": "paused"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Name"
        assert data["status"] == "paused"

    @pytest.mark.asyncio
    async def test_update_interval_recalculates_next_run_at(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH — changing interval_minutes must recalculate next_run_at."""
        carrier = await _make_carrier(db, "1233002")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Interval Update Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task = create_resp.json()
        original_next_run_at = task["next_run_at"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task['id']}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"interval_minutes": 10080},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["interval_minutes"] == 10080
        # next_run_at must have been updated (1w > 24h, so it will be later)
        assert data["next_run_at"] != original_next_run_at

    @pytest.mark.asyncio
    async def test_update_nonexistent_task_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — non-existent task must return 404."""
        carrier = await _make_carrier(db, "1233003")
        await _add_membership(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Ghost Update"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_ignores_unknown_fields(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH — extra/unknown fields must be silently ignored (extra='ignore')."""
        carrier = await _make_carrier(db, "1233004")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Ignore Extra Fields",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Clean Update", "unknown_field": "should_be_ignored"},
        )

        assert response.status_code == 200
        assert response.json()["name"] == "Clean Update"


class TestScheduledTasksDelete:
    """Test DELETE /api/v1/carriers/{client_id}/scheduled-tasks/{id}"""

    @pytest.mark.asyncio
    async def test_delete_scheduled_task_returns_204_and_gone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """DELETE /scheduled-tasks/{id} — task must be removed."""
        carrier = await _make_carrier(db, "1234001")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Delete Me",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert delete_resp.status_code == 204

        # Verify it is gone
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_nonexistent_task_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """DELETE /scheduled-tasks/{id} — non-existent task must return 404."""
        carrier = await _make_carrier(db, "1234002")
        await _add_membership(db, admin_user, carrier)

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Manual trigger
# ---------------------------------------------------------------------------


class TestScheduledTaskTrigger:
    """Test POST /api/v1/carriers/{client_id}/scheduled-tasks/{id}/trigger"""

    @pytest.mark.asyncio
    async def test_manual_trigger_creates_pending_run_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /trigger — must create a run record with triggered_by='manual'."""
        carrier = await _make_carrier(db, "1235001")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Trigger Test Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/trigger",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["triggered_by"] == "manual"
        assert data["status"] == "pending"
        assert data["scheduled_task_id"] == task_id
        assert data["client_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_trigger_nonexistent_task_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /trigger — non-existent task must return 404."""
        carrier = await _make_carrier(db, "1235002")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/999999/trigger",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_trigger_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /trigger — unauthenticated request must be rejected."""
        carrier = await _make_carrier(db, "1235003")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Auth Trigger Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/trigger",
        )

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Run history
# ---------------------------------------------------------------------------


class TestScheduledTaskRuns:
    """Test GET /api/v1/carriers/{client_id}/scheduled-tasks/{id}/runs"""

    @pytest.mark.asyncio
    async def test_list_runs_returns_200_and_list_after_trigger(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /runs — list execution history after a manual trigger."""
        carrier = await _make_carrier(db, "1236001")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Runs History Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        # Trigger twice
        for _ in range(2):
            await client.post(
                f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/trigger",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/runs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2
        assert all(r["scheduled_task_id"] == task_id for r in data)
        assert all(r["triggered_by"] == "manual" for r in data)
        assert all(r["status"] == "pending" for r in data)

    @pytest.mark.asyncio
    async def test_list_runs_empty_before_any_trigger(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /runs — empty list when task has never been triggered."""
        carrier = await _make_carrier(db, "1236002")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Never Triggered",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/runs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_list_runs_for_nonexistent_task_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /runs — non-existent task must return 404."""
        carrier = await _make_carrier(db, "1236003")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/999999/runs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Metadata endpoints
# ---------------------------------------------------------------------------


class TestScheduledTaskMetadata:
    """Test static metadata endpoints: available-tools and task-types."""

    @pytest.mark.asyncio
    async def test_available_tools_returns_200_and_valid_structure(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /available-tools — must return a list of tool dicts."""
        carrier = await _make_carrier(db, "1237001")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/available-tools",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        for tool in data:
            assert "name" in tool
            assert "description" in tool
            assert "category" in tool

    @pytest.mark.asyncio
    async def test_available_tools_contains_expected_tools(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /available-tools — must include key tools."""
        carrier = await _make_carrier(db, "1237002")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/available-tools",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        data = response.json()
        tool_names = {t["name"] for t in data}
        assert "list_drivers" in tool_names
        assert "send_telegram_message" in tool_names
        assert "create_notification" in tool_names

    @pytest.mark.asyncio
    async def test_task_types_returns_200_and_valid_structure(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /task-types — must return a list of task type dicts."""
        carrier = await _make_carrier(db, "1237003")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/task-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 5
        for task_type in data:
            assert "type" in task_type
            assert "name" in task_type
            assert "description" in task_type

    @pytest.mark.asyncio
    async def test_task_types_contains_expected_types(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /task-types — must include all known task type values."""
        carrier = await _make_carrier(db, "1237004")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/task-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        data = response.json()
        type_values = {t["type"] for t in data}
        expected = {
            "compliance_scan",
            "inactive_candidate_followup",
            "weekly_kpi_report",
            "document_ai_backfill",
        }
        assert expected.issubset(type_values)

    @pytest.mark.asyncio
    async def test_available_tools_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /available-tools — unauthenticated request must be rejected."""
        carrier = await _make_carrier(db, "1237005")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/available-tools",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_task_types_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        """GET /task-types — unauthenticated request must be rejected."""
        carrier = await _make_carrier(db, "1237006")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/task-types",
        )

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# System automations
# ---------------------------------------------------------------------------


async def _make_system_task(db: AsyncSession, carrier: Client) -> ScheduledTask:
    """Create a system compliance_scan task for testing."""
    from datetime import UTC, datetime

    task = ScheduledTask(
        client_id=carrier.id,
        name="Daily Compliance Scan",
        description="System: scans CDL and document expirations daily.",
        task_type=ScheduledTaskType.compliance_scan,
        interval_minutes=1440,
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        next_run_at=datetime.now(UTC),
        created_by=None,
        is_system=True,
    )
    await task.save(db)
    return task


class TestSystemAutomationGuards:
    """System automations cannot be modified or deleted."""

    @pytest.mark.asyncio
    async def test_delete_system_task_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """DELETE /scheduled-tasks/{id} — system tasks cannot be deleted."""
        carrier = await _make_carrier(db, "1238001")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(db, carrier)

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403
        assert "cannot be deleted" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_update_system_task_non_status_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — system tasks cannot have non-status fields modified."""
        carrier = await _make_carrier(db, "1238002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(db, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Hacked Name"},
        )

        assert response.status_code == 403
        assert "can only be paused or resumed" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_update_system_task_status_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — system tasks can have their status toggled."""
        carrier = await _make_carrier(db, "1238002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(db, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "paused"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "paused"

    @pytest.mark.asyncio
    async def test_trigger_system_task_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks/{id}/trigger — system tasks CAN be triggered."""
        carrier = await _make_carrier(db, "1238003")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}/trigger",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_response_includes_is_system_field(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /scheduled-tasks/{id} — response includes is_system field."""
        carrier = await _make_carrier(db, "1238004")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_system"] is True

    @pytest.mark.asyncio
    async def test_user_created_task_is_system_false(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — user-created tasks have is_system=false."""
        carrier = await _make_carrier(db, "1238005")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "My Custom Scan",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
                "delivery_channels": ["in_app"],
            },
        )

        assert response.status_code == 201
        assert response.json()["is_system"] is False


class TestEnsureComplianceScanTask:
    """Tests for ensure_compliance_scan_task idempotency."""

    @pytest.mark.asyncio
    async def test_creates_system_task_for_new_client(self, db: AsyncSession):
        """ensure_compliance_scan_task creates a task when none exists."""
        from fleetmule_core.services.compliance_service import (
            ensure_compliance_scan_task,
        )

        carrier = await _make_carrier(db, "1239001")
        await ensure_compliance_scan_task(db, carrier.id)

        from sqlmodel import select

        stmt = select(ScheduledTask).where(
            ScheduledTask.client_id == carrier.id,
            ScheduledTask.is_system.is_(True),
        )
        result = await db.exec(stmt)
        task = result.one_or_none()

        assert task is not None
        assert task.task_type == ScheduledTaskType.compliance_scan
        assert task.is_system is True
        assert task.delivery_channels == []
        assert task.interval_minutes == 1440

    @pytest.mark.asyncio
    async def test_idempotent_no_duplicate(self, db: AsyncSession):
        """Calling ensure_compliance_scan_task twice creates only one task."""
        from fleetmule_core.services.compliance_service import (
            ensure_compliance_scan_task,
        )

        carrier = await _make_carrier(db, "1239002")
        await ensure_compliance_scan_task(db, carrier.id)
        await ensure_compliance_scan_task(db, carrier.id)

        from sqlmodel import func, select

        stmt = (
            select(func.count())
            .select_from(ScheduledTask)
            .where(
                ScheduledTask.client_id == carrier.id,
                ScheduledTask.is_system.is_(True),
                ScheduledTask.task_type == ScheduledTaskType.compliance_scan,
            )
        )
        result = await db.execute(stmt)
        count = result.scalar_one()
        assert count == 1


class TestEnsureDocumentAiBackfillTask:
    """Tests for ensure_document_ai_backfill_task idempotency."""

    @pytest.mark.asyncio
    async def test_creates_system_task_for_new_client(self, db: AsyncSession):
        """ensure_document_ai_backfill_task creates a task when none exists."""
        from fleetmule_core.services.compliance_service import (
            ensure_document_ai_backfill_task,
        )

        carrier = await _make_carrier(db, "1239003")
        await ensure_document_ai_backfill_task(db, carrier.id)

        from sqlmodel import select

        stmt = select(ScheduledTask).where(
            ScheduledTask.client_id == carrier.id,
            ScheduledTask.is_system.is_(True),
            ScheduledTask.task_type == ScheduledTaskType.document_ai_backfill,
        )
        result = await db.exec(stmt)
        task = result.one_or_none()

        assert task is not None
        assert task.task_type == ScheduledTaskType.document_ai_backfill
        assert task.is_system is True
        assert task.delivery_channels == []
        assert task.interval_minutes == 1440

    @pytest.mark.asyncio
    async def test_idempotent_no_duplicate(self, db: AsyncSession):
        """Calling ensure_document_ai_backfill_task twice creates only one task."""
        from fleetmule_core.services.compliance_service import (
            ensure_document_ai_backfill_task,
        )

        carrier = await _make_carrier(db, "1239004")
        await ensure_document_ai_backfill_task(db, carrier.id)
        await ensure_document_ai_backfill_task(db, carrier.id)

        from sqlmodel import func, select

        stmt = (
            select(func.count())
            .select_from(ScheduledTask)
            .where(
                ScheduledTask.client_id == carrier.id,
                ScheduledTask.is_system.is_(True),
                ScheduledTask.task_type == ScheduledTaskType.document_ai_backfill,
            )
        )
        result = await db.execute(stmt)
        count = result.scalar_one()
        assert count == 1
