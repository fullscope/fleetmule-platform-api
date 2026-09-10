"""Integration tests for the carrier automation-policy admin endpoint.

Covers:
  PATCH /api/v1/admin/carriers/{carrier_id}/automation-policy
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Automation Policy Co"
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_system_fmcsa_task(
    db: AsyncSession, carrier: Client, *, status: ScheduledTaskStatus
) -> ScheduledTask:
    from datetime import UTC, datetime

    task = ScheduledTask(
        client_id=carrier.id,
        name="FMCSA Auto-Sync",
        description="System: syncs FMCSA data daily.",
        task_type=ScheduledTaskType.fmcsa_auto_sync,
        interval_minutes=1440,
        status=status,
        delivery_channels=[],
        next_run_at=datetime.now(UTC),
        created_by=None,
        is_system=True,
    )
    await task.save(db)
    return task


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCarrierAutomationPolicyEndpoint:
    """PATCH /api/v1/admin/carriers/{carrier_id}/automation-policy"""

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="AUTP0001")
        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            json={"system_automations_pausable": True},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_regular_user_without_system_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A regular (manager-role) user has no system permission at all."""
        carrier = await _make_carrier(db, usdot="AUTP0002")
        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"system_automations_pausable": True},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_carrier_tier_only_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user with only a carrier-tier role (no system permission) on the
        target carrier still gets 403 — this is a system-tier-only endpoint."""
        carrier = await _make_carrier(db, usdot="AUTP0003")
        await _give_carrier_access(db, test_user, carrier)

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"system_automations_pausable": True},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_super_admin_sets_flag_returns_200_and_persists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AUTP0004")

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"system_automations_pausable": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["carrier_id"] == carrier.id
        assert data["system_automations_pausable"] is True

        await db.refresh(carrier)
        assert carrier.settings is not None
        assert carrier.settings.get("system_automations_pausable") is True

    @pytest.mark.asyncio
    async def test_admin_role_also_allowed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The ``admin`` system role also holds
        ``system.carriers.manage_automation_policy`` per the RBAC seed."""
        carrier = await _make_carrier(db, usdot="AUTP0005")

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"system_automations_pausable": True},
        )

        assert response.status_code == 200
        assert response.json()["system_automations_pausable"] is True

    @pytest.mark.asyncio
    async def test_unknown_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        response = await client.patch(
            "/api/v1/admin/carriers/999999/automation-policy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"system_automations_pausable": True},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_setting_false_force_resumes_paused_fmcsa_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Turning the flag back off immediately force-resumes any paused
        system fmcsa_auto_sync/document_ai_backfill tasks for the carrier."""
        carrier = await _make_carrier(db, usdot="AUTP0006")
        carrier.settings = {"system_automations_pausable": True}
        await carrier.save(db)
        task = await _make_system_fmcsa_task(
            db, carrier, status=ScheduledTaskStatus.paused
        )

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"system_automations_pausable": False},
        )

        assert response.status_code == 200
        assert response.json()["system_automations_pausable"] is False

        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.active

        await db.refresh(carrier)
        assert carrier.settings.get("system_automations_pausable") is False

    @pytest.mark.asyncio
    async def test_soft_deleted_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """A soft-deleted carrier must not be force-activated back into
        having live system automations via this endpoint — it should 404
        just like an unknown carrier."""
        carrier = await _make_carrier(db, usdot="AUTP0008")
        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"system_automations_pausable": True},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_success_records_audit_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AUTP0009")

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"system_automations_pausable": True},
        )
        assert response.status_code == 200

        result = await db.exec(
            select(AuditLog).where(
                AuditLog.action == "admin.carrier.automation_policy_updated",
                AuditLog.target_type == "carrier",
                AuditLog.target_id == str(carrier.id),
            )
        )
        entry = result.one_or_none()
        assert entry is not None
        assert entry.actor_user_id == super_admin_user.id
        assert entry.metadata_ == {"system_automations_pausable": True}

    @pytest.mark.asyncio
    async def test_setting_true_leaves_paused_fmcsa_task_paused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AUTP0007")
        task = await _make_system_fmcsa_task(
            db, carrier, status=ScheduledTaskStatus.paused
        )

        response = await client.patch(
            f"/api/v1/admin/carriers/{carrier.id}/automation-policy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"system_automations_pausable": True},
        )

        assert response.status_code == 200

        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.paused
