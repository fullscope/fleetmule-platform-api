"""P4R-03: ``assistant.agent_tasks_enabled`` is settable through the settings API.

``AssistantSettings`` carries ``extra="ignore"``, so before the field was
declared a PATCH naming it answered 200 and dropped it: the gate read by
``is_agent_tasks_enabled`` could never be turned on for any carrier.
"""

import pytest
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.assistant_settings import is_agent_tasks_enabled
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.test_carrier_settings_assistant import (
    _make_carrier,
    _patch_assistant,
)


class TestAgentTasksEnabledRoundTrip:
    @pytest.mark.asyncio
    async def test_it_defaults_to_off(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8892001")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.json()["assistant"]["agent_tasks_enabled"] is False

    @pytest.mark.asyncio
    async def test_patch_persists_and_reads_back(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8892002")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"agent_tasks_enabled": True}
        )
        assert resp.status_code == 200
        assert resp.json()["assistant"]["agent_tasks_enabled"] is True

        after = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert after.json()["assistant"]["agent_tasks_enabled"] is True

        # The value the owned-work gates actually read.
        await db.refresh(carrier)
        assert is_agent_tasks_enabled(carrier.settings) is True

    @pytest.mark.asyncio
    async def test_a_partial_patch_preserves_the_other_assistant_keys(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8892003")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await _patch_assistant(
            client,
            admin_token,
            carrier.id,
            {"alert_nudge_enabled": True, "event_agents_enabled": True},
        )

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"agent_tasks_enabled": True}
        )

        assistant = resp.json()["assistant"]
        assert assistant["agent_tasks_enabled"] is True
        assert assistant["alert_nudge_enabled"] is True
        assert assistant["event_agents_enabled"] is True

        # And the reverse: flipping another key leaves this one alone.
        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"alert_nudge_enabled": False}
        )
        assistant = resp.json()["assistant"]
        assert assistant["agent_tasks_enabled"] is True
        assert assistant["alert_nudge_enabled"] is False

    @pytest.mark.asyncio
    async def test_turning_it_off_again_is_a_save_the_carrier_can_make(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8892004")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await _patch_assistant(
            client, admin_token, carrier.id, {"agent_tasks_enabled": True}
        )

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"agent_tasks_enabled": False}
        )

        assert resp.json()["assistant"]["agent_tasks_enabled"] is False
        await db.refresh(carrier)
        assert is_agent_tasks_enabled(carrier.settings) is False
