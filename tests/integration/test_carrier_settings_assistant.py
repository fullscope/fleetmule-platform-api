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


class TestOneAssistantToggleDoesNotClobberTheOther:
    """The ``assistant`` block merges; every sibling block replaces wholesale.

    ``telegram_bot``, ``hiring_pipeline``, ``insurance_notification`` and the
    rest each overwrite their whole sub-object, so the UI sends the complete
    one. ``assistant`` is the exception — it merges field by field, which is
    what lets each switch send only itself.

    Nothing about the payload tells a caller which kind it is dealing with,
    and the cost of the endpoint quietly changing sides is a user turning one
    switch off and silently resetting the other. So both halves are pinned
    here: the merge, and the fact that it is a real exception rather than an
    accident of which fields happen to be set.
    """

    @pytest.mark.asyncio
    async def test_toggling_followups_leaves_the_heads_up_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8891020")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"alert_nudge_enabled": False}
        )
        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": True}
        )

        assert resp.status_code == 200
        body = resp.json()["assistant"]
        assert body["proactive_followups_enabled"] is True
        assert body["alert_nudge_enabled"] is False

    @pytest.mark.asyncio
    async def test_toggling_the_heads_up_leaves_followups_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The mirror case — a defence on one direction only is half a defence."""
        carrier = await _make_carrier(db, usdot="8891021")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"proactive_followups_enabled": True}
        )
        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"alert_nudge_enabled": False}
        )

        assert resp.status_code == 200
        body = resp.json()["assistant"]
        assert body["alert_nudge_enabled"] is False
        assert body["proactive_followups_enabled"] is True

    @pytest.mark.asyncio
    async def test_a_sibling_block_still_replaces_wholesale(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Pins the contrast, so "assistant merges" stays a stated exception.

        If a later refactor made every block merge, the two tests above would
        still pass while the reason the UI sends whole sub-objects everywhere
        else quietly stopped being true.
        """
        carrier = await _make_carrier(db, usdot="8891022")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"telegram_bot": {"read_all_messages": True}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"telegram_bot": {}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        await db.refresh(carrier)
        assert (carrier.settings or {}).get("telegram_bot") == {}
