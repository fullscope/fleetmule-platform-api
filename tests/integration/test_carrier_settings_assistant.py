"""Integration tests for the assistant block of carrier settings.

Covers the ``proactive_followups_enabled`` toggle and its side effect: the
settings PATCH is the single management surface for the per-carrier
``proactive_followup`` system automation (created on first enable, paused
on disable, resumed on re-enable).
"""

import pytest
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


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Assistant Settings Co",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _get_followup_task(db: AsyncSession, client_id: int) -> ScheduledTask | None:
    result = await db.execute(
        select(ScheduledTask).where(
            ScheduledTask.client_id == client_id,
            ScheduledTask.task_type == ScheduledTaskType.proactive_followup,
        )
    )
    return result.scalars().one_or_none()


async def _patch_assistant(
    client: AsyncClient, token: str, carrier_id: int, body: dict
):
    return await client.patch(
        f"/api/v1/carriers/{carrier_id}/settings",
        json={"assistant": body},
        headers={"Authorization": f"Bearer {token}"},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestProactiveFollowupToggle:
    @pytest.mark.asyncio
    async def test_get_settings_defaults_to_disabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8891001")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["assistant"]["proactive_followups_enabled"] is False

    @pytest.mark.asyncio
    async def test_enable_creates_active_system_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8891002")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": True}
        )

        assert resp.status_code == 200
        assert resp.json()["assistant"]["proactive_followups_enabled"] is True

        task = await _get_followup_task(db, carrier.id)
        assert task is not None
        assert task.status == ScheduledTaskStatus.active
        assert task.is_system is True

    @pytest.mark.asyncio
    async def test_disable_pauses_and_reenable_resumes(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8891003")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": True}
        )
        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": False}
        )
        assert resp.status_code == 200

        task = await _get_followup_task(db, carrier.id)
        assert task is not None
        assert task.status == ScheduledTaskStatus.paused

        await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": True}
        )
        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.active

    @pytest.mark.asyncio
    async def test_unrelated_assistant_patch_creates_no_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8891004")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"alert_nudge_enabled": False}
        )

        assert resp.status_code == 200
        assert await _get_followup_task(db, carrier.id) is None

    @pytest.mark.asyncio
    async def test_clearing_assistant_block_pauses_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``assistant: null`` reverts to defaults, and the default is off."""
        carrier = await _make_carrier(db, usdot="8891005")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": True}
        )
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"assistant": None},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

        task = await _get_followup_task(db, carrier.id)
        assert task is not None
        assert task.status == ScheduledTaskStatus.paused
