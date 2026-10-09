"""Integration tests for the assistant block of carrier settings.

Covers the ``proactive_followups_enabled`` toggle and its side effect: the
settings PATCH is the single management surface for the per-carrier
``proactive_followup`` system automation (created on first enable, paused
on disable, resumed on re-enable).
"""

from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services import assistant_settings as _assistant_settings
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# The event-agent half of this file needs a ``fleetmule-core`` newer than the
# pin. Skipped rather than imported at module scope: a name that is not there
# yet raises ``ImportError`` while the file is being collected, and pytest
# aborts the *entire run* on a collection error — so one premature import here
# makes the whole suite unrunnable for as long as the pin lags, which is the
# window this repo deliberately ships into.
_needs_event_agents = pytest.mark.skipif(
    not hasattr(_assistant_settings, "is_event_agents_enabled"),
    reason="fleetmule-core pin predates assistant.event_agents_enabled",
)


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


@_needs_event_agents
class TestSeedingTheEventTriggerCatalog:
    """The settings save also seeds the shipped event triggers.

    That catalog lives in ``fleetmule-core`` and arrives in three merges — the
    core change, its release tag and the pin bump, then this repo. Nothing
    enforces that order (the test job here is disabled), so for part of the
    window the import is simply absent.
    """

    @pytest.mark.asyncio
    async def test_the_gate_survives_the_round_trip(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The far end, and the failure this is here for.

        ``AssistantSettings`` carries ``extra="ignore"``, so a field the schema
        does not declare is dropped without a word: the PATCH answers 200, the
        UI re-reads the value it just sent and finds it unchanged, and
        ``is_event_agents_enabled`` stays False for ever — every gated trigger
        silently never fires. Asserting the status code proves none of that;
        reading the value back does.
        """
        carrier = await _make_carrier(db, usdot="8891012")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        # Off until somebody chooses otherwise: the first pass on a carrier
        # that never had it would announce a standing backlog as news.
        before = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert before.json()["assistant"]["event_agents_enabled"] is False

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"event_agents_enabled": True}
        )
        assert resp.status_code == 200
        assert resp.json()["assistant"]["event_agents_enabled"] is True

        after = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert after.json()["assistant"]["event_agents_enabled"] is True

        # And the value the dispatcher actually gates on.
        await db.refresh(carrier)
        assert _assistant_settings.is_event_agents_enabled(carrier.settings) is True

    @pytest.mark.asyncio
    async def test_turning_it_back_off_is_a_save_the_carrier_can_make(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The edit that switches the thing off must never be the one that
        cannot be saved."""
        carrier = await _make_carrier(db, usdot="8891013")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"event_agents_enabled": True}
        )
        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"event_agents_enabled": False}
        )

        assert resp.status_code == 200
        assert resp.json()["assistant"]["event_agents_enabled"] is False
        await db.refresh(carrier)
        assert _assistant_settings.is_event_agents_enabled(carrier.settings) is False

    @pytest.mark.asyncio
    async def test_the_triggers_are_seeded_on_a_settings_save(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8891010")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"event_agents_enabled": True}
        )

        seeded = (
            await db.exec(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == carrier.id,
                    ScheduledTask.task_type == ScheduledTaskType.event_agent,
                )
            )
        ).all()
        assert seeded, "no event triggers were seeded"

    @pytest.mark.asyncio
    async def test_a_core_without_the_catalog_does_not_break_the_save(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The exempt side: an absent catalog is skipped, not raised.

        Letting it propagate would turn saving *any* carrier setting into a 500
        for the length of the pin window — over an automation the person
        saving never asked about.
        """
        import builtins

        carrier = await _make_carrier(db, usdot="8891011")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        real_import = builtins.__import__

        def _no_catalog(name, *args, **kwargs):
            if name == "fleetmule_core.services.agent_trigger_catalog":
                raise ModuleNotFoundError(f"No module named {name!r}")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", _no_catalog):
            resp = await client.patch(
                f"/api/v1/carriers/{carrier.id}/settings",
                json={"assistant": {"event_agents_enabled": True}},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        # The setting itself still saved — only the seeding was skipped.
        assert resp.json()["assistant"]["event_agents_enabled"] is True
        seeded = (
            await db.exec(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == carrier.id,
                    ScheduledTask.task_type == ScheduledTaskType.event_agent,
                )
            )
        ).all()
        assert seeded == []


@_needs_event_agents
class TestManagingASeededEventTrigger:
    """What a carrier can and cannot do to a trigger the platform seeded.

    These rows are ``is_system``, so the only field anybody may change is
    ``status`` — and that one has to work, because the shipped LLM trigger
    arrives paused and switching it on is the *only* way anything ever reaches
    the orchestrator path.
    """

    @staticmethod
    async def _seed(client: AsyncClient, token: str, carrier_id: int) -> None:
        resp = await client.patch(
            f"/api/v1/carriers/{carrier_id}/settings",
            json={"assistant": {"event_agents_enabled": True}},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200

    async def _triggers(self, db: AsyncSession, carrier_id: int):
        return (
            await db.exec(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == carrier_id,
                    ScheduledTask.task_type == ScheduledTaskType.event_agent,
                )
            )
        ).all()

    @pytest.mark.asyncio
    async def test_the_paused_trigger_can_be_resumed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The edit that switches the thing on must be one the caller can save.

        An event trigger carries ``schedule_type=interval`` because that is the
        enum's default, and no ``interval_minutes`` because it has no schedule.
        Sending it through the ordinary schedule validation refuses the resume
        with "interval_minutes is required" — a 422 about a field that does not
        apply, on the one row whose entire purpose is to be switched on.

        Which door depends on what the row does. A handler-backed trigger costs
        nothing per event and resumes through the ordinary update route; the
        model-calling one goes through the untagged enablement route, because
        the update route is a Molly tool and the pause exists to keep the
        assistant from starting it. Both are exercised here so a gate that
        refused *everything* would fail rather than look like caution.
        """
        carrier = await _make_carrier(db, usdot="8891020")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await self._seed(client, admin_token, carrier.id)

        paused = [
            t
            for t in await self._triggers(db, carrier.id)
            if t.status == ScheduledTaskStatus.paused
        ]
        assert paused, "nothing ships paused, so this test proves nothing"

        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/scheduled-tasks"
        for task in paused:
            if (task.config or {}).get("mode") == "llm":
                resp = await client.post(
                    f"{base}/{task.id}/llm-enablement?enabled=true", headers=headers
                )
            else:
                resp = await client.patch(
                    f"{base}/{task.id}", json={"status": "active"}, headers=headers
                )
            assert resp.status_code == 200, resp.text
            await db.refresh(task)
            assert task.status == ScheduledTaskStatus.active
            # Still out of the scheduler's reach: ``poll_due_tasks`` selects on
            # ``next_run_at <= now``, which drops a NULL rather than matching.
            assert task.next_run_at is None

    @pytest.mark.asyncio
    async def test_an_active_trigger_can_be_paused_again(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The other side of the same switch."""
        carrier = await _make_carrier(db, usdot="8891021")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await self._seed(client, admin_token, carrier.id)

        active = next(
            t
            for t in await self._triggers(db, carrier.id)
            if t.status == ScheduledTaskStatus.active
        )
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{active.id}",
            json={"status": "paused"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200, resp.text
        await db.refresh(active)
        assert active.status == ScheduledTaskStatus.paused
        assert active.next_run_at is None

    @pytest.mark.asyncio
    async def test_the_config_is_not_editable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``is_system`` is what stops the agent rewriting its own subscription.

        This route is on the agent-tagged router, so without the guard the
        assistant could widen ``event_types``, raise ``max_runs_per_day`` or
        switch a deterministic trigger to ``llm`` — and the model call that
        follows is charged to the carrier.
        """
        carrier = await _make_carrier(db, usdot="8891022")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await self._seed(client, admin_token, carrier.id)

        task = (await self._triggers(db, carrier.id))[0]
        before = dict(task.config)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            json={"config": {**before, "mode": "llm", "max_runs_per_day": 500}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 403
        await db.refresh(task)
        assert task.config == before

    @pytest.mark.asyncio
    async def test_it_cannot_be_triggered_by_hand(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A run has to be *about* an event, and a manual one has none.

        Left unguarded it dispatches to the automation runner, which has no
        handler for the type, and the carrier reads "No handler for task type:
        event_agent" on a trigger that is working perfectly well.
        """
        carrier = await _make_carrier(db, usdot="8891023")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await self._seed(client, admin_token, carrier.id)

        task = (await self._triggers(db, carrier.id))[0]
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}/trigger",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 422
        assert "no event" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_one_cannot_be_created_by_hand(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Otherwise the assistant could author its own subscription."""
        carrier = await _make_carrier(db, usdot="8891024")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            json={
                "name": "Mine",
                "task_type": "event_agent",
                "interval_minutes": 1440,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 422
        assert await self._triggers(db, carrier.id) == []


@_needs_event_agents
class TestTheModelCallingTriggerNeedsAPerson:
    """The catalog's one ``mode="llm"`` entry ships paused, and stays that way
    until somebody starts it — not until something asks nicely.

    Molly acts as the signed-in user, so a permission check cannot tell the two
    apart; whether a route carries an ``agent:*`` tag is the only mechanism
    there is. That makes "which routes can resume this row" a question about
    the router, and one nobody re-asks when a write route is added later —
    hence the enumeration rather than three hand-written cases.
    """

    async def _llm_trigger(self, db: AsyncSession, carrier: Client) -> ScheduledTask:
        task = ScheduledTask(
            client_id=carrier.id,
            name="Summarise a screening result",
            task_type=ScheduledTaskType.event_agent,
            status=ScheduledTaskStatus.paused,
            is_system=True,
            config={"mode": "llm", "catalog_key": "screening_verdict_summary"},
        )
        await task.save(db)
        await db.commit()
        return task

    @pytest.mark.asyncio
    async def test_no_agent_reachable_write_route_can_resume_it(
        self,
        db: AsyncSession,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Every write route on the tagged router, called against a real row.

        Read rather than called, this would pass for a route whose body merely
        mentions ``event_agent`` in a comment — which is the shape a future
        author is most likely to write while leaving the gate open. The status
        code is the only thing that settles it.
        """
        from src.api.v1.endpoints import scheduled_tasks

        carrier = await _make_carrier(db, usdot="EA100001")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        task = await self._llm_trigger(db, carrier)

        prefix = f"/api/v1/carriers/{carrier.id}/scheduled-tasks"
        checked: list[str] = []
        unguarded: list[str] = []

        for route in scheduled_tasks.router.routes:
            methods = set(getattr(route, "methods", set())) & {
                "POST",
                "PATCH",
                "PUT",
                "DELETE",
            }
            if not methods or "{scheduled_task_id}" not in route.path:
                continue
            path = route.path.replace("{scheduled_task_id}", str(task.id))
            if "{" in path:
                continue
            for method in sorted(methods):
                response = await client.request(
                    method,
                    f"{prefix}{path}",
                    headers={"Authorization": f"Bearer {admin_token}"},
                    json={"status": "active"},
                )
                result = f"{method} {route.path} -> {response.status_code}"
                checked.append(result)
                if response.status_code not in (403, 422):
                    unguarded.append(result)

        assert checked, "no row-addressing write routes were exercised"
        assert not unguarded, (
            f"agent-reachable and does not refuse a model-calling trigger: {unguarded}"
        )

        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_a_person_can_start_it_through_the_untagged_route(
        self,
        db: AsyncSession,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """The other side of the exemption. A gate that refused both ways would
        leave the paused trigger unreachable by anyone, which is the finding
        the refusal test on its own would not show."""
        carrier = await _make_carrier(db, usdot="EA100002")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        task = await self._llm_trigger(db, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}"
            f"/llm-enablement?enabled=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.active
        # A subscription is not a schedule; a value here would put it on
        # ``poll_due_tasks`` as well.
        assert task.next_run_at is None

    @pytest.mark.asyncio
    async def test_pausing_it_needs_no_special_door(
        self,
        db: AsyncSession,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """The refusal is on resuming only. Stopping work is always allowed —
        a gate on that direction would be a control that cannot switch off the
        thing it started."""
        carrier = await _make_carrier(db, usdot="EA100003")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        task = await self._llm_trigger(db, carrier)
        task.status = ScheduledTaskStatus.active
        await task.save(db)
        await db.commit()

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            json={"status": "paused"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_a_handler_backed_trigger_is_resumable_as_before(
        self,
        db: AsyncSession,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """The gate is on ``mode="llm"``, not on ``event_agent``.

        Five of the six shipped triggers run a named function and cost nothing
        per event; refusing those would break the pause control the automations
        page ships, on the rows it was built for.
        """
        carrier = await _make_carrier(db, usdot="EA100004")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        task = ScheduledTask(
            client_id=carrier.id,
            name="Open a task for a stalled candidate",
            task_type=ScheduledTaskType.event_agent,
            status=ScheduledTaskStatus.paused,
            is_system=True,
            config={"mode": "handler", "handler": "candidate_stall_task"},
        )
        await task.save(db)
        await db.commit()

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            json={"status": "active"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        await db.refresh(task)
        assert task.status == ScheduledTaskStatus.active


class TestAgentTasksSwitch:
    """ISSUE-06: ``agent_tasks_enabled`` was undeclared, so every PATCH dropped
    it and no carrier could ever turn it on."""

    @pytest.mark.asyncio
    async def test_it_survives_the_round_trip(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8891020")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        before = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert before.json()["assistant"]["agent_tasks_enabled"] is False

        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"agent_tasks_enabled": True}
        )
        assert resp.status_code == 200
        assert resp.json()["assistant"]["agent_tasks_enabled"] is True

        await db.refresh(carrier)
        assert _assistant_settings.is_agent_tasks_enabled(carrier.settings) is True

    @pytest.mark.asyncio
    async def test_an_unrelated_assistant_save_leaves_it_alone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, usdot="8891021")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        await _patch_assistant(
            client, admin_token, carrier.id, {"agent_tasks_enabled": True}
        )
        resp = await _patch_assistant(
            client, admin_token, carrier.id, {"alert_nudge_enabled": False}
        )

        assert resp.json()["assistant"]["agent_tasks_enabled"] is True
