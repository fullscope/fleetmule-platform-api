"""The daily brief: the rollout gate, and the one-per-day guarantee.

The gate is the reason this file exists. The brief is seeded paused because
starting a recurring outbound message is a decision a human makes — and the
agent acts as the signed-in user, so no permission check can tell them apart.
The only thing that can is the ``agent:*`` tag, which is why enablement lives
on a router that has none.
"""

from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi import status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.compliance_service import ensure_daily_brief_task
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.v1 import api as api_module


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Brief Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _brief_row(db: AsyncSession, carrier_id: int) -> ScheduledTask | None:
    result = await db.exec(
        select(ScheduledTask).where(
            ScheduledTask.client_id == carrier_id,
            ScheduledTask.task_type == ScheduledTaskType.daily_brief,
        )
    )
    return result.one_or_none()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestSeeding:
    @pytest.mark.asyncio
    async def test_it_is_seeded_paused_on_a_daily_schedule(self, db: AsyncSession):
        """Paused, because nobody asked for it yet."""
        carrier = await _carrier(db, usdot="DB100001")

        await ensure_daily_brief_task(db, carrier.id)

        task = await _brief_row(db, carrier.id)
        assert task is not None
        assert task.status == ScheduledTaskStatus.paused
        assert task.is_system is True
        # Daily rather than interval: an interval drifts forward by the
        # scheduler's lateness on every run until a "morning" brief lands in
        # the afternoon.
        assert task.schedule_type == ScheduleType.daily
        assert task.run_at_time
        assert task.next_run_at is None

    @pytest.mark.asyncio
    async def test_seeding_twice_makes_one_row(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="DB100002")

        await ensure_daily_brief_task(db, carrier.id)
        await ensure_daily_brief_task(db, carrier.id)

        result = await db.exec(
            select(ScheduledTask).where(
                ScheduledTask.client_id == carrier.id,
                ScheduledTask.task_type == ScheduledTaskType.daily_brief,
            )
        )
        assert len(list(result.all())) == 1

    @pytest.mark.asyncio
    async def test_seeding_never_resumes_a_row_somebody_paused(self, db: AsyncSession):
        """Unlike the mandatory automations, which force themselves back on.

        This one sends messages to people. A re-seed that helpfully reactivated
        it would restart an outbound schedule somebody deliberately stopped.
        """
        carrier = await _carrier(db, usdot="DB100003")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)
        task.status = ScheduledTaskStatus.active
        await task.save(db)
        task.status = ScheduledTaskStatus.paused
        await task.save(db)

        await ensure_daily_brief_task(db, carrier.id)

        assert (await _brief_row(db, carrier.id)).status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_the_system_automation_sweep_seeds_it_and_leaves_it_alone(
        self, db: AsyncSession
    ):
        """The path existing carriers actually arrive by.

        ``seed_system_automations`` runs for every live carrier on startup, so
        it is what gives an already-existing carrier a brief row for the
        enablement route to switch — without it the feature ships inert and
        that route 404s for everyone. The sweep also forces the mandatory
        automations back to active; this asserts the brief is exempt, on the
        real path rather than on the helper called directly.

        Through this app's wrapper, not the core function, and that is the
        point: core seeds the row only for a caller that declares a handler for
        it, and this app's declaration is its own handler registry.
        """
        from src.services.system_automations import seed_system_automations

        carrier = await _carrier(db, usdot="DB100016")

        await seed_system_automations(db, carrier.id)

        task = await _brief_row(db, carrier.id)
        assert task is not None
        assert task.status == ScheduledTaskStatus.paused

        # A second sweep must not undo a carrier's choice, in either direction.
        task.status = ScheduledTaskStatus.active
        await task.save(db)
        await seed_system_automations(db, carrier.id)
        assert (await _brief_row(db, carrier.id)).status == ScheduledTaskStatus.active

    @pytest.mark.asyncio
    async def test_it_is_not_seeded_for_a_host_with_no_handler(self, db: AsyncSession):
        """The window a cross-repo release opens, closed at the seam.

        Core is tagged and pinned before the PR carrying the handler merges, so
        for however long that takes every carrier would hold a row for
        something nothing can run — described as a working feature, and one
        click from a failed run every morning. Core seeds it only for a caller
        that says it can run it.
        """
        from fleetmule_core.services.compliance_service import (
            ensure_system_automations,
        )

        carrier = await _carrier(db, usdot="DB100017")

        await ensure_system_automations(db, carrier.id, runnable_types=set())

        assert await _brief_row(db, carrier.id) is None

    @pytest.mark.asyncio
    async def test_the_mandatory_automations_are_seeded_regardless(
        self, db: AsyncSession
    ):
        """The other side of the gate, and the one it must not break.

        The three hygiene rows predate any declaration, and every host has run
        them for as long as they have existed — withholding those to protect a
        new type would switch off working automations.
        """
        from fleetmule_core.services.compliance_service import (
            ensure_system_automations,
        )

        carrier = await _carrier(db, usdot="DB100018")

        await ensure_system_automations(db, carrier.id, runnable_types=set())

        result = await db.exec(
            select(ScheduledTask).where(ScheduledTask.client_id == carrier.id)
        )
        seeded = {t.task_type for t in result.all()}
        assert ScheduledTaskType.compliance_scan in seeded
        assert ScheduledTaskType.daily_brief not in seeded


class TestRegistration:
    def test_the_handler_is_registered_for_the_new_task_type(self):
        """A missing registration fails only when a carrier switches this on.

        The runner raises "No handler for task type" at run time, so the gap
        would sit unnoticed until the first enablement — and then show up as a
        failed run rather than as a missing feature.
        """
        from src.workers.tasks.automation_runner import AUTOMATION_HANDLERS

        assert ScheduledTaskType.daily_brief in AUTOMATION_HANDLERS


class TestTheRolloutGate:
    """The agent must not be able to start this on a carrier nobody chose."""

    def test_the_enablement_route_is_not_an_agent_tool(self):
        """The whole gate, in one assertion.

        A route reaches the model if and only if its router carries an
        ``agent:*`` tag. Tagging this one — or folding it back into the tagged
        router — would hand the agent the switch this pause exists to hold.
        """
        brief_routes = [
            r
            for r in api_module.api_router.routes
            if "daily-brief" in getattr(r, "path", "")
        ]

        assert brief_routes, "the enablement route is missing"
        for route in brief_routes:
            agent_tags = [t for t in (route.tags or []) if str(t).startswith("agent:")]
            assert agent_tags == [], f"{route.path} is exposed to the agent"

    @pytest.mark.asyncio
    async def test_the_generic_update_route_refuses_the_brief(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The tagged route is the one the agent can reach, so it must refuse.

        Without this the pause is decorative: the agent would simply resume the
        row through the update endpoint it already has.
        """
        carrier = await _carrier(db, usdot="DB100004")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()
        task = await _brief_row(db, carrier.id)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            json={"status": "active"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 403
        assert "daily-brief/enablement" in resp.json()["detail"]
        assert (await _brief_row(db, carrier.id)).status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_the_agent_cannot_create_its_own_brief(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The seeded row's pause is worthless if a second row can be made.

        ``uq_daily_brief_per_carrier`` does not stop this — it covers
        ``is_system`` rows, and one created through this route is not one — so
        the refusal has to be in the handler.
        """
        carrier = await _carrier(db, usdot="DB100014")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            json={
                "name": "My own brief",
                "task_type": "daily_brief",
                "schedule_type": "daily",
                "run_at_time": "07:00",
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422
        assert "daily-brief/enablement" in resp.json()["detail"]
        result = await db.exec(
            select(ScheduledTask).where(
                ScheduledTask.client_id == carrier.id,
                ScheduledTask.task_type == ScheduledTaskType.daily_brief,
            )
        )
        assert len(list(result.all())) == 1

    @pytest.mark.asyncio
    async def test_the_agent_cannot_trigger_a_paused_brief(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """A trigger is not a schedule, but it still sends.

        And it sends to the carrier's Telegram groups, which the per-day dedup
        key does not cover — so a paused brief could be sent repeatedly.
        """
        carrier = await _carrier(db, usdot="DB100015")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()
        task = await _brief_row(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}/trigger",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 403
        assert "daily-brief/enablement" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_every_write_route_the_agent_can_reach_refuses_the_brief(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The durable form of the three tests around this one.

        A fourth write route added to the tagged router later will not know
        about the brief, and the failure is silent: the gate simply stops
        holding. Enumerating the routes from the router rather than from
        memory is what makes that show up here instead of in production.

        Each route is **called**, not read. A source-text match — "does the
        body mention ``daily_brief`` or ``task.is_system``" — passes for a
        route that merely names either in a comment, which is the shape a
        future author is most likely to write while leaving the gate open. The
        only thing that settles it is the status code the route returns when
        pointed at a real brief row.
        """
        carrier = await _carrier(db, usdot="DB100009")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()
        task = await _brief_row(db, carrier.id)

        from src.api.v1.endpoints import scheduled_tasks

        write_methods = {"POST", "PATCH", "PUT", "DELETE"}
        prefix = f"/api/v1/carriers/{carrier.id}/scheduled-tasks"
        checked: list[str] = []
        unguarded: list[str] = []

        for route in scheduled_tasks.router.routes:
            methods = set(getattr(route, "methods", set())) & write_methods
            if not methods:
                continue
            # The enablement route is the one sanctioned way in and has its own
            # tests above; the per-field carve-out on update likewise. Every
            # other write must refuse the brief outright.
            if "enablement" in route.path:
                continue
            path = route.path.replace("{scheduled_task_id}", str(task.id))
            if "{" in path:
                continue
            url = f"{prefix}{'' if path == '/' else path}"
            for method in sorted(methods):
                response = await client.request(
                    method,
                    url,
                    headers=_auth(admin_token),
                    # Status-only on purpose. A body carrying any other field
                    # is refused by the generic ``is_system`` guard whatever
                    # the task type, so a sweep sending one passes without ever
                    # exercising the brief's own refusal — and ``status`` alone
                    # is precisely what that guard permits, so it is the
                    # payload the gate has to hold against.
                    json={"status": "active"},
                )
                result = f"{method} {route.path} -> {response.status_code}"
                checked.append(result)
                # POST / creates a task rather than addressing this one, so it
                # cannot 403 on the brief — it is covered by the create-refusal
                # test above. Everything that addresses a row must refuse.
                if "{scheduled_task_id}" not in route.path:
                    continue
                if response.status_code != status.HTTP_403_FORBIDDEN:
                    unguarded.append(result)

        assert checked, "no write routes were exercised — the sweep found nothing"
        assert not unguarded, (
            f"agent-reachable and does not refuse the brief: {unguarded}"
        )

    @pytest.mark.asyncio
    async def test_a_carrier_can_move_the_hour_but_not_the_switch(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The brief is seeded at the platform default hour and zone.

        A carrier has no timezone column to seed one from, so `07:00
        America/Chicago` is a guess — and on the west coast it is a 5am push. A
        carrier that cannot move it turns the feature off instead, so *when* it
        arrives is theirs to change. The switch is not: that has its own route,
        which is what keeps it off the agent surface.
        """
        carrier = await _carrier(db, usdot="DB100020")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()
        task = await _brief_row(db, carrier.id)

        moved = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers=_auth(admin_token),
            json={"run_at_time": "06:30", "timezone": "America/Los_Angeles"},
        )
        assert moved.status_code == 200
        assert moved.json()["run_at_time"] == "06:30"
        assert moved.json()["timezone"] == "America/Los_Angeles"

        refused = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers=_auth(admin_token),
            json={"status": "active"},
        )
        assert refused.status_code == 403
        assert (await _brief_row(db, carrier.id)).status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_moving_the_hour_recomputes_when_it_next_runs(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """Otherwise the row says 06:30 and fires at the old time.

        ``next_run_at`` is precomputed, so a schedule edit that leaves it alone
        moves the label and not the brief.
        """
        carrier = await _carrier(db, usdot="DB100021")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()
        task = await _brief_row(db, carrier.id)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            headers=_auth(admin_token),
            json={"run_at_time": "06:30"},
        )

        assert response.status_code == 200
        assert response.json()["next_run_at"] is not None

    @pytest.mark.asyncio
    async def test_a_person_can_enable_and_disable_it(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="DB100005")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()

        on = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/daily-brief/enablement"
            "?enabled=true",
            headers=_auth(admin_token),
        )
        assert on.status_code == 200
        assert on.json()["status"] == "active"
        # A resumed row must not fire immediately on a stale timestamp.
        assert on.json()["next_run_at"] is not None

        off = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/daily-brief/enablement"
            "?enabled=false",
            headers=_auth(admin_token),
        )
        assert off.status_code == 200
        assert off.json()["status"] == "paused"

    @pytest.mark.asyncio
    async def test_a_carrier_without_the_row_is_not_sent_to_create_one(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The 404 has to not suggest the route that refuses.

        "No daily brief automation" reads as "make one", and the obvious next
        call — create_scheduled_task — is exactly the one guarded above. A
        reader following that lands on a 422; a model would report the feature
        as unavailable. The message says the row is seeded instead.
        """
        carrier = await _carrier(db, usdot="DB100017")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/daily-brief/enablement"
            "?enabled=true",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404
        assert "seeded automatically" in resp.json()["detail"]
        assert (
            "cannot be created through create_scheduled_task" in resp.json()["detail"]
        )

    @pytest.mark.asyncio
    async def test_enabling_needs_the_automations_permission(
        self, db: AsyncSession, client: AsyncClient, test_user: User, test_token: str
    ):
        carrier = await _carrier(db, usdot="DB100006")
        await ensure_daily_brief_task(db, carrier.id)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/daily-brief/enablement"
            "?enabled=true",
            headers=_auth(test_token),
        )

        assert resp.status_code == 403


class TestTheWindow:
    """What bounds "new since last time", and why it is not run status."""

    async def _run(self, db, task, *, started_at, delivered, created_at=None):
        from fleetmule_core.models.scheduled_task import (
            RunStatus,
            ScheduledTaskRun,
            TriggeredBy,
        )

        run = ScheduledTaskRun(
            scheduled_task_id=task.id,
            client_id=task.client_id,
            status=RunStatus.success,
            started_at=started_at,
            # Stamped to match, because the lookup orders on it: two runs
            # sharing a default timestamp would order arbitrarily and the
            # tests below would pass or fail on the database's whim.
            created_at=created_at or started_at or datetime.now(UTC),
            delivered_channels=delivered,
            triggered_by=TriggeredBy.scheduler,
        )
        await run.save(db)
        return run

    @pytest.mark.asyncio
    async def test_a_brief_that_failed_to_send_does_not_advance_the_window(
        self, db: AsyncSession
    ):
        """The bug this guards is silent and permanent.

        A run whose delivery failed is still recorded ``success``. Keyed on
        status, the next window would start after it — and the screenings that
        brief would have reported fall between two runs and are never mentioned
        again.
        """
        from src.workers.tasks.automation_runner import _last_delivered_run_at

        carrier = await _carrier(db, usdot="DB100009")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        delivered_at = datetime.now(UTC) - timedelta(days=3)
        await self._run(db, task, started_at=delivered_at, delivered=["in_app"])
        # Yesterday's run succeeded but reached nobody.
        await self._run(
            db, task, started_at=datetime.now(UTC) - timedelta(days=1), delivered=[]
        )

        assert await _last_delivered_run_at(db, task) == delivered_at

    @pytest.mark.asyncio
    async def test_a_skipped_run_does_not_advance_it_either(self, db: AsyncSession):
        """A quiet morning reports nothing, so it bounds nothing."""
        from src.workers.tasks.automation_runner import _last_delivered_run_at

        carrier = await _carrier(db, usdot="DB100010")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        delivered_at = datetime.now(UTC) - timedelta(days=2)
        await self._run(db, task, started_at=delivered_at, delivered=["telegram"])
        await self._run(db, task, started_at=datetime.now(UTC), delivered=None)

        assert await _last_delivered_run_at(db, task) == delivered_at

    @pytest.mark.asyncio
    async def test_before_any_delivery_there_is_no_boundary(self, db: AsyncSession):
        """Read by the caller as "look back a day", not "look back forever"."""
        from src.workers.tasks.automation_runner import _last_delivered_run_at

        carrier = await _carrier(db, usdot="DB100011")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        assert await _last_delivered_run_at(db, task) is None

    @pytest.mark.asyncio
    async def test_a_run_that_never_started_falls_back_to_when_it_was_queued(
        self, db: AsyncSession
    ):
        """``started_at`` is nullable; the boundary is not.

        Returning ``None`` here would read as "no delivery has ever happened"
        and widen the window to a day — reporting again what that very run
        already delivered.
        """
        from src.workers.tasks.automation_runner import _last_delivered_run_at

        carrier = await _carrier(db, usdot="DB100012")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        queued_at = datetime.now(UTC) - timedelta(days=2)
        await self._run(
            db, task, started_at=None, created_at=queued_at, delivered=["in_app"]
        )

        assert await _last_delivered_run_at(db, task) == queued_at

    @pytest.mark.asyncio
    async def test_the_ledger_lookback_is_bounded(self, db: AsyncSession):
        """Past the bound the window reaches back, it does not collapse.

        A run is *usually* undelivered because its brief was empty. But a run
        whose delivery failed records an empty ledger too, so an outage longer
        than the bound would otherwise drop the window to the caller's one-day
        default and lose every screening result in between — the exact failure
        this ledger exists to prevent, one row past the edge. The oldest run in
        view is the honest answer: conservative, possibly re-reporting, and
        never silently dropping a month.
        """
        from src.workers.tasks.automation_runner import (
            _BRIEF_LEDGER_LOOKBACK_RUNS,
            _last_delivered_run_at,
        )

        carrier = await _carrier(db, usdot="DB100013")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        base = datetime.now(UTC)
        await self._run(
            db,
            task,
            started_at=base - timedelta(days=_BRIEF_LEDGER_LOOKBACK_RUNS + 1),
            delivered=["in_app"],
        )
        oldest_in_view = base - timedelta(days=_BRIEF_LEDGER_LOOKBACK_RUNS - 1)
        for day in range(_BRIEF_LEDGER_LOOKBACK_RUNS):
            await self._run(
                db, task, started_at=base - timedelta(days=day), delivered=[]
            )

        found = await _last_delivered_run_at(db, task)
        assert found is not None, "the window must not collapse to the one-day default"
        # The oldest undelivered run in view, not the delivery beyond the bound
        # — the bound is still real, it just fails safe now.
        assert abs((found - oldest_in_view).total_seconds()) < 2

    @pytest.mark.asyncio
    async def test_a_task_that_has_never_run_has_no_window(self, db: AsyncSession):
        """``None`` still means "first brief", which is the caller's one day."""
        from src.workers.tasks.automation_runner import _last_delivered_run_at

        carrier = await _carrier(db, usdot="DB100019")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        assert await _last_delivered_run_at(db, task) is None


class TestTheBriefItself:
    @pytest.mark.asyncio
    async def test_an_empty_carrier_sends_nothing(self, db: AsyncSession):
        """No "all clear" — silence is the message on a quiet morning."""
        from src.workers.tasks.automation_runner import _handle_daily_brief

        carrier = await _carrier(db, usdot="DB100007")
        await ensure_daily_brief_task(db, carrier.id)
        task = await _brief_row(db, carrier.id)

        result = await _handle_daily_brief(db, task, None)

        assert result["skip_delivery"] is True
        assert result["output_data"]["reason"] == "nothing_outstanding"

    @pytest.mark.asyncio
    async def test_a_carrier_with_work_gets_a_dated_dedup_key(self, db: AsyncSession):
        """The #150 contract: carrier-scoped and per day.

        Scoped to the carrier because uniqueness is per recipient, and one user
        can work for two carriers — an unscoped key would deliver one of their
        two briefs.
        """
        from fleetmule_core.models.task import Task, TaskStatus

        from src.workers.tasks.automation_runner import _handle_daily_brief

        carrier = await _carrier(db, usdot="DB100008")
        await ensure_daily_brief_task(db, carrier.id)
        task_row = await _brief_row(db, carrier.id)
        await Task(
            client_id=carrier.id,
            title="Overdue thing",
            description="x",
            module="hiring",
            status=TaskStatus.todo,
            due_date=date.today() - timedelta(days=2),
        ).save(db)

        result = await _handle_daily_brief(db, task_row, None)

        assert result.get("skip_delivery") is not True
        assert result["notification_dedup_key"] == (
            f"brief:{carrier.id}:{datetime.now(UTC).date().isoformat()}"
        )
        assert "Overdue thing" in result["output_text"]
