"""Integration tests for the scheduled tasks (automations) endpoints."""

import importlib.util
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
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


def _parse_ts(value: str) -> datetime:
    """Parse an API timestamp, reading an offset-less value as UTC.

    SQLite (the test database) drops tzinfo on ``DateTime(timezone=True)``
    round-trips, so the serialized value carries no offset; PostgreSQL keeps it.
    """
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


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
    async def test_create_cron_agent_with_prompt_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — create a cron_agent with just a prompt.

        cron_agent no longer uses a per-task tool registry — it runs the
        Molly orchestrator with full platform access. Only agent_prompt is
        required.
        """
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
                "delivery_channels": ["in_app"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["task_type"] == "cron_agent"
        assert data["agent_prompt"] == "List all drivers and their CDL expiry status"
        assert "agent_tools" not in data

    @pytest.mark.asyncio
    async def test_create_cron_agent_with_legacy_agent_tools_payload_succeeds(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — a payload still sending agent_tools (old
        frontend build) must succeed and the field must be silently dropped
        (extra="ignore") rather than persisted or echoed back.
        """
        carrier = await _make_carrier(db, "1230011")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Legacy Payload Agent",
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
        assert "agent_tools" not in data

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
    async def test_create_proactive_followup_directly_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks — proactive_followup is settings-managed only."""
        carrier = await _make_carrier(db, "1230099")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Manual Follow-Ups",
                "task_type": "proactive_followup",
                "interval_minutes": 1440,
            },
        )

        assert response.status_code == 422
        assert "Molly settings" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_patch_proactive_followup_status_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks — pausing the settings-managed follow-up
        task here would contradict the still-enabled Molly settings switch."""
        carrier = await _make_carrier(db, "1230098")
        await _add_membership(db, admin_user, carrier)

        task = ScheduledTask(
            client_id=carrier.id,
            name="Molly Follow-Ups",
            task_type=ScheduledTaskType.proactive_followup,
            interval_minutes=1440,
            delivery_channels=["in_app", "telegram"],
            is_system=True,
        )
        await task.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "paused"},
        )

        assert response.status_code == 403
        assert "Molly settings" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_trigger_proactive_followup_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST /scheduled-tasks/{id}/trigger — a manual trigger would bypass
        both the schedule and the paused status the settings toggle controls."""
        carrier = await _make_carrier(db, "1230097")
        await _add_membership(db, admin_user, carrier)

        task = ScheduledTask(
            client_id=carrier.id,
            name="Molly Follow-Ups",
            task_type=ScheduledTaskType.proactive_followup,
            interval_minutes=1440,
            delivery_channels=["in_app", "telegram"],
            is_system=True,
        )
        await task.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}/trigger",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403
        assert "Molly settings" in response.json()["detail"]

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

    @pytest.mark.asyncio
    async def test_update_status_null_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH — an explicit {"status": null} must be rejected with 422
        instead of reaching setattr and dying on the DB's NOT NULL/enum
        constraint."""
        carrier = await _make_carrier(db, "1233005")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Null Status Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": None},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_status_bogus_value_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH — a junk status value must be rejected with 422 instead of
        reaching setattr and dying on the DB's enum constraint."""
        carrier = await _make_carrier(db, "1233006")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Bogus Status Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "bogus"},
        )

        assert response.status_code == 422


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
    async def test_a_run_that_could_not_be_queued_is_closed_not_left_pending(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Nothing would ever execute it, and ``pending`` reads as still to come.

        The response's ``error_message`` is not asserted: the read schema
        replaces every run's message with a generic one.
        """
        carrier = await _make_carrier(db, "1235004")
        await _add_membership(db, admin_user, carrier)
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Unqueued Trigger Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        from src.workers.tasks.automation_runner import execute_automation

        with patch.object(
            execute_automation, "delay", side_effect=ConnectionError("broker down")
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/trigger",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "failed"
        assert data["started_at"] is not None
        assert data["started_at"] == data["finished_at"]
        run = await db.get(ScheduledTaskRun, data["id"])
        await db.refresh(run)
        assert run.status is RunStatus.failed

    @pytest.mark.asyncio
    async def test_a_run_a_runner_already_took_is_not_closed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A publish can raise after the broker took the message, and by the time
        the route closes the run a runner may be working it."""
        from fleetmule_core.models.scheduled_task import TriggeredBy

        from src.workers.run_failure import close_unqueued_run

        carrier = await _make_carrier(db, "1235005")
        await _add_membership(db, admin_user, carrier)
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Already Taken Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        run = ScheduledTaskRun(
            scheduled_task_id=create_resp.json()["id"],
            client_id=carrier.id,
            status=RunStatus.running,
            started_at=datetime.now(UTC),
            triggered_by=TriggeredBy.manual,
        )
        await run.save(db)

        await close_unqueued_run(db, run)

        assert run.status is RunStatus.running
        assert (run.error_message, run.finished_at) == (None, None)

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
    @pytest.mark.skipif(
        importlib.util.find_spec("fleetmule_core.models.domain_event") is None,
        reason="fleetmule-core pin predates domain_events",
    )
    async def test_a_run_names_the_event_that_caused_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The far end of the event-driven run: the UI shows the occurrence.

        The column and the UI can both be right while the *read schema* omits
        the field — and then the API simply never sends it. Nothing errors: the
        browser reads ``undefined`` where its type promised a number, and the
        run history says "(event #undefined)".
        """
        from fleetmule_core.models.domain_event import DomainEvent
        from fleetmule_core.models.scheduled_task import (
            RunStatus,
            ScheduledTaskRun,
            TriggeredBy,
        )

        carrier = await _make_carrier(db, "1236003")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Event Driven Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]

        event = DomainEvent(
            client_id=carrier.id, event_type="hiring_step_blocked", entity_type="driver"
        )
        await event.save(db)
        await ScheduledTaskRun(
            scheduled_task_id=task_id,
            client_id=carrier.id,
            status=RunStatus.success,
            triggered_by=TriggeredBy.event,
            trigger_event_id=event.id,
        ).save(db)
        await db.commit()

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/runs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        run = response.json()[0]
        assert run["triggered_by"] == "event"
        assert run["trigger_event_id"] == event.id

    @pytest.mark.asyncio
    async def test_a_scheduled_run_reports_no_event_rather_than_omitting_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """One representation for "no event": ``null``, present in the body.

        A missing key and a null are different values to the client, and the
        one that renders "(event #undefined)" is the missing one.
        """
        carrier = await _make_carrier(db, "1236004")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Manual Task",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
            },
        )
        task_id = create_resp.json()["id"]
        await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/trigger",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}/runs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        run = response.json()[0]
        assert "trigger_event_id" in run
        assert run["trigger_event_id"] is None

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
    async def test_available_tools_returns_200_and_empty_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET /available-tools — deprecated; cron_agent no longer uses a
        per-task tool registry (runs the Molly orchestrator instead). Must
        always return [] so older frontend builds auto-hide the tool picker.
        """
        carrier = await _make_carrier(db, "1237001")
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/available-tools",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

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


async def _make_system_task(
    db: AsyncSession,
    carrier: Client,
    *,
    task_type: ScheduledTaskType = ScheduledTaskType.compliance_scan,
    name: str = "Daily Compliance Scan",
    interval_minutes: int = 1440,
    status: ScheduledTaskStatus = ScheduledTaskStatus.active,
) -> ScheduledTask:
    """Create a system task for testing (defaults to a compliance_scan row)."""
    from datetime import UTC, datetime

    task = ScheduledTask(
        client_id=carrier.id,
        name=name,
        description="System: scans CDL and document expirations daily.",
        task_type=task_type,
        interval_minutes=interval_minutes,
        status=status,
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
    async def test_pause_system_compliance_scan_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — the compliance_scan system task is
        mandatory and can never be paused, regardless of the carrier's
        automation policy flag."""
        carrier = await _make_carrier(db, "1238002")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(db, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "paused"},
        )

        assert response.status_code == 403
        assert "compliance scan" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_pause_system_fmcsa_without_flag_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — pausing a non-compliance-scan system
        task (e.g. fmcsa_auto_sync) is forbidden unless the carrier's
        ``system_automations_pausable`` settings flag is set."""
        carrier = await _make_carrier(db, "1238006")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "paused"},
        )

        assert response.status_code == 403
        assert "mandatory" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_disable_system_fmcsa_without_flag_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — status='disabled' counts as pausing
        a system task, same as status='paused'."""
        carrier = await _make_carrier(db, "1238008")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "disabled"},
        )

        assert response.status_code == 403
        assert "mandatory" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_complete_system_fmcsa_without_flag_returns_403(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — status='completed' also counts as
        pausing a system task (any status other than 'active')."""
        carrier = await _make_carrier(db, "1238009")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "completed"},
        )

        assert response.status_code == 403
        assert "mandatory" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_pause_system_fmcsa_with_flag_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — pausing fmcsa_auto_sync succeeds once
        the carrier's automation policy flag allows it."""
        carrier = await _make_carrier(db, "1238007")
        carrier.settings = {"system_automations_pausable": True}
        await carrier.save(db)
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "paused"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "paused"

    @pytest.mark.asyncio
    async def test_resume_system_task_always_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — resuming (status=active) a paused
        system task is always allowed, even without the pausable flag."""
        carrier = await _make_carrier(db, "1238008")
        await _add_membership(db, admin_user, carrier)
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
            status=ScheduledTaskStatus.paused,
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "active"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "active"

    @pytest.mark.asyncio
    async def test_pause_non_system_compliance_scan_task_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH /scheduled-tasks/{id} — a user-created (non-system)
        compliance_scan task remains pausable like any custom automation."""
        carrier = await _make_carrier(db, "1238009")
        await _add_membership(db, admin_user, carrier)

        create_response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "My Custom Scan",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
                "delivery_channels": ["in_app"],
            },
        )
        assert create_response.status_code == 201
        task_id = create_response.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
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
        assert task.interval_minutes == 360
        assert task.name == "Compliance Scan"
        assert task.status == ScheduledTaskStatus.active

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

    @pytest.mark.asyncio
    async def test_normalizes_legacy_paused_daily_row(self, db: AsyncSession):
        """A pre-existing paused "Daily Compliance Scan" row (1440min) is
        normalized to active/360min/"Compliance Scan" — this is the mandatory
        6-hourly cadence migration, applied idempotently on every ensure call
        (startup + carrier create/update)."""
        from fleetmule_core.services.compliance_service import (
            ensure_compliance_scan_task,
        )

        carrier = await _make_carrier(db, "1239005")
        legacy_task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.compliance_scan,
            name="Daily Compliance Scan",
            interval_minutes=1440,
            status=ScheduledTaskStatus.paused,
        )

        await ensure_compliance_scan_task(db, carrier.id)
        await db.refresh(legacy_task)

        assert legacy_task.name == "Compliance Scan"
        assert legacy_task.interval_minutes == 360
        assert legacy_task.status == ScheduledTaskStatus.active


class TestEnsureFmcsaAutoSyncTask:
    """Tests for ensure_fmcsa_auto_sync_task's ``pausable`` normalization."""

    @pytest.mark.asyncio
    async def test_paused_row_force_resumed_when_not_pausable(self, db: AsyncSession):
        """A paused fmcsa_auto_sync row is force-resumed when the carrier is
        not flagged as pausable (the mandatory default)."""
        from fleetmule_core.services.compliance_service import (
            ensure_fmcsa_auto_sync_task,
        )

        carrier = await _make_carrier(db, "1239006")
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
            status=ScheduledTaskStatus.paused,
        )

        await ensure_fmcsa_auto_sync_task(db, carrier.id, pausable=False)
        await db.refresh(task)

        assert task.status == ScheduledTaskStatus.active

    @pytest.mark.asyncio
    async def test_flagged_carriers_paused_row_stays_paused(self, db: AsyncSession):
        """A paused fmcsa_auto_sync row is left untouched when the carrier's
        automation policy flag allows pausing."""
        from fleetmule_core.services.compliance_service import (
            ensure_fmcsa_auto_sync_task,
        )

        carrier = await _make_carrier(db, "1239007")
        carrier.settings = {"system_automations_pausable": True}
        await carrier.save(db)
        task = await _make_system_task(
            db,
            carrier,
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            name="FMCSA Auto-Sync",
            status=ScheduledTaskStatus.paused,
        )

        await ensure_fmcsa_auto_sync_task(db, carrier.id, pausable=True)
        await db.refresh(task)

        assert task.status == ScheduledTaskStatus.paused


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


# ---------------------------------------------------------------------------
# Schedule types — daily / weekly / once
# ---------------------------------------------------------------------------


class TestScheduleTypes:
    """schedule_type=daily|weekly|once on create, and their validation."""

    @pytest.mark.asyncio
    async def test_create_daily_computes_wall_clock_next_run(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A daily schedule stores HH:MM + timezone and lands next_run_at on it."""
        carrier = await _make_carrier(db, "1240001")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Morning Compliance Scan",
                "task_type": "compliance_scan",
                "schedule_type": "daily",
                "run_at_time": "06:30",
                "timezone": "America/Chicago",
            },
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["schedule_type"] == "daily"
        assert data["run_at_time"] == "06:30"
        assert data["timezone"] == "America/Chicago"
        assert data["interval_minutes"] is None
        assert data["schedule_summary"] == "Daily at 06:30 (America/Chicago)"

        next_run = _parse_ts(data["next_run_at"])
        assert next_run > datetime.now(UTC)
        # 06:30 America/Chicago is 11:30 or 12:30 UTC depending on DST.
        assert next_run.astimezone(ZoneInfo("America/Chicago")).strftime("%H:%M") == (
            "06:30"
        )

    @pytest.mark.asyncio
    async def test_create_weekly_stores_and_sorts_weekdays(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """days_of_week is de-duplicated and sorted; next_run lands on a chosen day."""
        carrier = await _make_carrier(db, "1240002")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Weekly KPI",
                "task_type": "weekly_kpi_report",
                "schedule_type": "weekly",
                "run_at_time": "09:00",
                "days_of_week": [4, 0, 4],
                "timezone": "UTC",
            },
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["days_of_week"] == [0, 4]
        assert data["schedule_summary"] == "Weekly at 09:00 on Mon, Fri (UTC)"

        next_run = _parse_ts(data["next_run_at"])
        assert next_run.weekday() in (0, 4)
        assert next_run.strftime("%H:%M") == "09:00"

    @pytest.mark.asyncio
    async def test_create_once_uses_run_once_at_verbatim(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A one-time automation's next_run_at is exactly its run_once_at."""
        carrier = await _make_carrier(db, "1240003")
        await _add_membership(db, admin_user, carrier)

        when = datetime.now(UTC).replace(microsecond=0) + timedelta(days=3)
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "One-off FMCSA sync",
                "task_type": "fmcsa_auto_sync",
                "schedule_type": "once",
                "run_once_at": when.isoformat(),
            },
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["schedule_type"] == "once"
        assert data["interval_minutes"] is None
        assert _parse_ts(data["next_run_at"]) == when
        assert _parse_ts(data["run_once_at"]) == when

    @pytest.mark.asyncio
    async def test_default_schedule_type_is_interval(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Omitting schedule_type keeps the pre-existing interval behaviour."""
        carrier = await _make_carrier(db, "1240004")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Hourly Scan",
                "task_type": "compliance_scan",
                "interval_minutes": 60,
            },
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["schedule_type"] == "interval"
        assert data["interval_minutes"] == 60
        assert data["schedule_summary"] == "Every 1h"

    @pytest.mark.asyncio
    async def test_list_endpoint_includes_schedule_summary(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The rendered summary is present on list reads, not just single reads."""
        carrier = await _make_carrier(db, "1240013")
        await _add_membership(db, admin_user, carrier)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Weekday briefing",
                "task_type": "compliance_scan",
                "schedule_type": "weekly",
                "run_at_time": "07:15",
                "days_of_week": [0, 1, 2, 3, 4],
                "timezone": "UTC",
            },
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        summaries = [item["schedule_summary"] for item in items]
        assert "Weekly at 07:15 on Mon, Tue, Wed, Thu, Fri (UTC)" in summaries

    @pytest.mark.asyncio
    async def test_unused_schedule_fields_are_cleared_on_create(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Fields belonging to another schedule type never make it into the row."""
        carrier = await _make_carrier(db, "1240005")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Daily with leftovers",
                "task_type": "compliance_scan",
                "schedule_type": "daily",
                "run_at_time": "07:00",
                # None of these belong to a daily schedule.
                "interval_minutes": 15,
                "days_of_week": [1, 2],
                "run_once_at": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
            },
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["interval_minutes"] is None
        assert data["days_of_week"] is None
        assert data["run_once_at"] is None

    @pytest.mark.asyncio
    async def test_interval_without_interval_minutes_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1240006")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "No cadence", "task_type": "compliance_scan"},
        )

        assert response.status_code == 422
        assert "interval_minutes is required" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_daily_without_run_at_time_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1240007")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Daily no time",
                "task_type": "compliance_scan",
                "schedule_type": "daily",
            },
        )

        assert response.status_code == 422
        assert "run_at_time is required" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_weekly_without_days_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1240008")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Weekly no days",
                "task_type": "compliance_scan",
                "schedule_type": "weekly",
                "run_at_time": "09:00",
                "days_of_week": [],
            },
        )

        assert response.status_code == 422
        assert "days_of_week is required" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_once_in_the_past_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1240009")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Already gone",
                "task_type": "compliance_scan",
                "schedule_type": "once",
                "run_once_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
            },
        )

        assert response.status_code == 422
        assert "must be in the future" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_unknown_timezone_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1240010")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Bad zone",
                "task_type": "compliance_scan",
                "schedule_type": "daily",
                "run_at_time": "09:00",
                "timezone": "Mars/Olympus_Mons",
            },
        )

        assert response.status_code == 422
        assert "not a recognised IANA timezone" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_cron_agent_daily_bypasses_the_12h_interval_floor(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A daily cron_agent is 24h apart, so the interval floor must not apply."""
        carrier = await _make_carrier(db, "1240011")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Morning briefing",
                "task_type": "cron_agent",
                "agent_prompt": "Summarise overnight compliance changes.",
                "schedule_type": "daily",
                "run_at_time": "07:00",
                "timezone": "America/Chicago",
            },
        )

        assert response.status_code == 201, response.text
        assert response.json()["schedule_type"] == "daily"

    @pytest.mark.asyncio
    async def test_cron_agent_short_interval_still_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1240012")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Too eager",
                "task_type": "cron_agent",
                "agent_prompt": "Do a thing.",
                "schedule_type": "interval",
                "interval_minutes": 60,
            },
        )

        assert response.status_code == 422
        assert "minimum interval of 12 hours" in response.json()["detail"]


class TestScheduleTypeUpdates:
    """Switching an existing automation between schedule shapes."""

    async def _create_interval_task(
        self, client: AsyncClient, carrier_id: int, token: str
    ) -> int:
        resp = await client.post(
            f"/api/v1/carriers/{carrier_id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "name": "Interval task",
                "task_type": "compliance_scan",
                "interval_minutes": 60,
            },
        )
        assert resp.status_code == 201, resp.text
        return resp.json()["id"]

    @pytest.mark.asyncio
    async def test_switch_interval_to_weekly_clears_interval_minutes(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1241001")
        await _add_membership(db, admin_user, carrier)
        task_id = await self._create_interval_task(client, carrier.id, admin_token)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "schedule_type": "weekly",
                "run_at_time": "09:00",
                "days_of_week": [0, 4],
                "timezone": "UTC",
            },
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["schedule_type"] == "weekly"
        assert data["interval_minutes"] is None
        assert data["days_of_week"] == [0, 4]
        assert _parse_ts(data["next_run_at"]).weekday() in (0, 4)

    @pytest.mark.asyncio
    async def test_switch_to_weekly_without_days_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1241002")
        await _add_membership(db, admin_user, carrier)
        task_id = await self._create_interval_task(client, carrier.id, admin_token)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"schedule_type": "weekly", "run_at_time": "09:00"},
        )

        assert response.status_code == 422
        assert "days_of_week is required" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_changing_only_run_at_time_recomputes_next_run(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A partial update validates the merged schedule, not just what was sent."""
        carrier = await _make_carrier(db, "1241003")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Daily task",
                "task_type": "compliance_scan",
                "schedule_type": "daily",
                "run_at_time": "06:00",
                "timezone": "UTC",
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"run_at_time": "21:45"},
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["run_at_time"] == "21:45"
        assert _parse_ts(data["next_run_at"]).strftime("%H:%M") == "21:45"

    @pytest.mark.asyncio
    async def test_resuming_a_paused_task_rearms_next_run(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """status → active recomputes next_run_at instead of firing on a stale one."""
        carrier = await _make_carrier(db, "1241004")
        await _add_membership(db, admin_user, carrier)
        task_id = await self._create_interval_task(client, carrier.id, admin_token)

        # Force a stale next_run_at, as a long-paused task would have.
        task = await ScheduledTask.find(db, task_id)
        task.status = ScheduledTaskStatus.paused
        task.next_run_at = datetime.now(UTC) - timedelta(days=2)
        await task.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "active"},
        )

        assert response.status_code == 200, response.text
        assert _parse_ts(response.json()["next_run_at"]) > datetime.now(UTC)

    @pytest.mark.asyncio
    async def test_reactivating_a_spent_one_time_task_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Re-arming a completed one-off needs a new future run_once_at."""
        carrier = await _make_carrier(db, "1241005")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "One-off",
                "task_type": "compliance_scan",
                "schedule_type": "once",
                "run_once_at": (datetime.now(UTC) + timedelta(hours=2)).isoformat(),
            },
        )
        task_id = create_resp.json()["id"]

        # Simulate the scheduler having consumed the single run.
        task = await ScheduledTask.find(db, task_id)
        task.status = ScheduledTaskStatus.completed
        task.next_run_at = None
        task.run_once_at = datetime.now(UTC) - timedelta(minutes=5)
        await task.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "active"},
        )

        assert response.status_code == 422
        assert "must be in the future" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_renaming_does_not_touch_the_schedule(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A non-schedule PATCH leaves next_run_at alone (and cannot 422)."""
        carrier = await _make_carrier(db, "1241006")
        await _add_membership(db, admin_user, carrier)
        task_id = await self._create_interval_task(client, carrier.id, admin_token)

        before = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        ).json()["next_run_at"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Renamed"},
        )

        assert response.status_code == 200
        assert response.json()["next_run_at"] == before

    @pytest.mark.asyncio
    async def test_out_of_range_weekday_is_reported_not_silently_dropped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Validation runs on the raw input, before weekday normalisation."""
        carrier = await _make_carrier(db, "1241007")
        await _add_membership(db, admin_user, carrier)
        task_id = await self._create_interval_task(client, carrier.id, admin_token)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "schedule_type": "weekly",
                "run_at_time": "09:00",
                # 7 is a common off-by-one for "Sunday" — 0=Monday … 6=Sunday.
                "days_of_week": [0, 7],
            },
        )

        assert response.status_code == 422
        assert "between 0 (Monday) and 6 (Sunday)" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_changing_only_weekdays_normalizes_them(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """days_of_week is sorted and de-duplicated even without schedule_type."""
        carrier = await _make_carrier(db, "1241008")
        await _add_membership(db, admin_user, carrier)

        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Weekly task",
                "task_type": "compliance_scan",
                "schedule_type": "weekly",
                "run_at_time": "09:00",
                "days_of_week": [0],
            },
        )
        task_id = create_resp.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"days_of_week": [5, 2, 5]},
        )

        assert response.status_code == 200, response.text
        assert response.json()["days_of_week"] == [2, 5]


class TestScheduledTaskTelegramDestinations:
    """The platform bot is in every carrier's groups, so a scheduled task may
    send only to chats its own carrier connected (ENG-993)."""

    async def _connected(
        self, db: AsyncSession, carrier: Client, group_id: str
    ) -> None:
        from fleetmule_core.models.bot_allowed_group import BotAllowedGroup

        await BotAllowedGroup(
            telegram_group_id=group_id,
            telegram_group_title="Ops",
            client_id=carrier.id,
            is_active=True,
        ).save(db)

    def _body(self, chat_ids: list[str]) -> dict:
        return {
            "name": "Weekly KPI",
            "task_type": "compliance_scan",
            "interval_minutes": 1440,
            "delivery_channels": ["telegram"],
            "telegram_chat_ids": chat_ids,
        }

    @pytest.mark.asyncio
    async def test_create_refuses_another_carriers_group(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        ours = await _make_carrier(db, "1239101")
        theirs = await _make_carrier(db, "1239102")
        await _add_membership(db, admin_user, ours)
        await self._connected(db, ours, "-100111")
        await self._connected(db, theirs, "-100222")
        url = f"/api/v1/carriers/{ours.id}/scheduled-tasks/"
        headers = {"Authorization": f"Bearer {admin_token}"}

        refused = await client.post(url, headers=headers, json=self._body(["-100222"]))
        accepted = await client.post(url, headers=headers, json=self._body(["-100111"]))

        assert refused.status_code == 422, refused.text
        assert "-100222" in refused.json()["detail"]
        assert accepted.status_code == 201, accepted.text

    @pytest.mark.asyncio
    async def test_update_checks_only_the_ids_it_adds(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A task already holding a since-disconnected chat stays editable."""
        ours = await _make_carrier(db, "1239103")
        theirs = await _make_carrier(db, "1239104")
        await _add_membership(db, admin_user, ours)
        await self._connected(db, theirs, "-100444")
        task = ScheduledTask(
            client_id=ours.id,
            name="Legacy",
            task_type=ScheduledTaskType.compliance_scan,
            interval_minutes=1440,
            delivery_channels=["telegram"],
            telegram_chat_ids=["-100333"],
        )
        await task.save(db)
        url = f"/api/v1/carriers/{ours.id}/scheduled-tasks/{task.id}"
        headers = {"Authorization": f"Bearer {admin_token}"}

        kept = await client.patch(
            url,
            headers=headers,
            json={"name": "Renamed", "telegram_chat_ids": ["-100333"]},
        )
        added = await client.patch(
            url, headers=headers, json={"telegram_chat_ids": ["-100333", "-100444"]}
        )

        assert kept.status_code == 200, kept.text
        assert added.status_code == 422, added.text
        await db.refresh(task)
        assert task.telegram_chat_ids == ["-100333"]
